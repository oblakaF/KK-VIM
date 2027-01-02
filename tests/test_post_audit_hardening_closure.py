"""KK-VIM-POST-AUDIT-HARDENING-CLOSURE-01: the findings N-1 and N-2 of KK-VIM-POST-AUDIT-HARDENING-QA-FINAL-01.

N-1. D-077.2 (D-075 never enters R6, D-070): one provenance rule (kkvim.cli_moments.d075_refusal) for the CLI and the GUI that takes
     the asked and the completed half-steps, the certificate record and the route into account and fails closed: a real certified
     CLI folder (s = 4) whose certificate block and asked half-steps were removed (the QA case, scripts/f1_gui_gap.py) is refused by
     ``python -m kkvim moments`` and by the GUI (view, report, export, a re-saved package); the permitted routes keep R6.
N-2. R10 / R12: everything shown, reported and saved comes from the bytes validated when the package was opened; a file changed on
     disk after that refuses the report, the saved copy and the references with the user's explanation (vk_package.PACKAGE_CHANGED);
     an unchanged package is exported byte for byte under its own integrity status (verified or legacy, never promoted).
No formula, discretisation, iteration order, tolerance or status is changed by these tests or by the code they check.
"""

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from kkvim import cli_moments
from kkvim.cli import main as kkvim_main
from kkvim_gui.backend import export, kkvim_adapter, saved_run
from kkvim_gui.backend import vk_package as vpk
from kkvim_gui.backend.request import RunRequest

CLI = ["--a", "1", "--b", "1", "--t", "0.01", "--E", "210e9", "--nu", "0.3", "--q", "1000", "--nx", "12", "--ny", "12"]
D075 = cli_moments.R6_REFUSED_D075
UNKNOWN = cli_moments.R6_REFUSED_D075_UNKNOWN


@pytest.fixture(scope="module")
def cli_runs(tmp_path_factory):
    """Real CLI folders: CCCC N = 2 K = 4 (certified continuation, s = 4; the QA folder n23_k4), K = 2 (permitted), CCCC N = 1 K = 4."""
    root = tmp_path_factory.mktemp("closure")
    assert kkvim_main(["run-cccc-n23", "--N", "2", *CLI, "--half-steps", "4", "--out", str(root / "k4")]) == 0
    assert kkvim_main(["run-cccc-n23", "--N", "2", *CLI, "--half-steps", "2", "--out", str(root / "k2")]) == 0
    assert kkvim_main(["run-cccc-n1", *CLI, "--half-steps", "4", "--out", str(root / "n1_k4")]) == 0
    doc = json.loads((root / "k4" / "result.json").read_text(encoding="utf-8"))
    assert doc["sequence_certificate"] is not None and doc["half_steps_completed"] == doc["field"]["half_step"] == 4
    return root


def edited(src: Path, dst: Path, edit) -> Path:
    shutil.copytree(src, dst)
    doc = json.loads((dst / "result.json").read_text(encoding="utf-8"))
    edit(doc)
    (dst / "result.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dst


def _drop(doc, *keys):
    for key in keys:
        parent, _, name = key.rpartition(".")
        (doc[parent] if parent else doc).pop(name)


def _set(doc, **values):
    for key, value in values.items():
        parent, _, name = key.replace("__", ".").rpartition(".")
        (doc[parent] if parent else doc)[name] = value


# QA N-1 (logs/f1_gui_gap.log): the three cases of the QA, and the other ways the provenance of the s = 4 field can be incomplete
K4_EDITS = {
    "cert_removed_half_steps_removed": lambda d: _drop(d, "sequence_certificate", "input.half_steps"),
    "cert_null_half_steps_null": lambda d: _set(d, sequence_certificate=None, input__half_steps=None),
    "cert_null_half_steps_2": lambda d: _set(d, sequence_certificate=None, input__half_steps=2),
    "cert_removed_asked_2_twice": lambda d: (_drop(d, "sequence_certificate"), _set(d, input__half_steps=2, half_steps_requested=2)),
    "cert_removed_all_asked_removed": lambda d: _drop(d, "sequence_certificate", "input.half_steps", "half_steps_requested"),
    "cert_removed_decisions_added": lambda d: (_drop(d, "sequence_certificate"), _set(d, input__half_steps=2, half_steps_requested=2,
                                                                                       decisions=["D-075"])),
}


@pytest.mark.parametrize("case", sorted(K4_EDITS))
def test_completed_s4_without_its_certificate_is_refused_by_the_cli_and_the_gui(cli_runs, tmp_path, case, capsys):
    folder = edited(cli_runs / "k4", tmp_path / case, K4_EDITS[case])
    before = sorted(p.name for p in folder.iterdir())
    assert kkvim_main(["moments", str(folder)]) == cli_moments.EXIT_MOMENTS_ERROR  # CLI: refused, nothing written
    assert "D-077.2" in capsys.readouterr().out and sorted(p.name for p in folder.iterdir()) == before
    o = saved_run.load(folder)  # GUI: the folder is still read (its deflection is a record), R6 is refused everywhere
    assert o.s == 4 and kkvim_adapter.r6_refusal(o) in (D075, UNKNOWN)
    assert any("R6" in note and "D-077.2" in note for note in o.notes)
    for entry in (kkvim_adapter.outcome_moments, kkvim_adapter.moment_files):  # view / report / export
        with pytest.raises(kkvim_adapter.MomentsUnavailable, match="D-077.2"):
            entry(o)
    paths = export.write_result(o, tmp_path / "export")
    assert "moments" not in paths and not list((tmp_path / "export").glob("moments*"))
    assert json.loads(paths["manifest"].read_text(encoding="utf-8"))["moments"]["available"] is False
    again = saved_run.load(tmp_path / "export")  # a re-saved package of it keeps the refusal
    with pytest.raises(kkvim_adapter.MomentsUnavailable, match="D-077.2"):
        kkvim_adapter.moment_files(again)


# a permitted folder (K = 2) whose records are missing or inconsistent: provenance is not established, R6 is refused (fail closed)
K2_EDITS = {
    "asked_removed": lambda d: _drop(d, "input.half_steps"),
    "requested_removed": lambda d: _drop(d, "half_steps_requested"),
    "completed_removed": lambda d: _drop(d, "half_steps_completed"),
    "field_half_step_removed": lambda d: _drop(d, "field.half_step"),
    "asked_records_differ": lambda d: _set(d, half_steps_requested=1),
    "completed_more_than_asked": lambda d: _set(d, input__half_steps=1, half_steps_requested=1),
    "field_of_another_half_step": lambda d: _set(d, field__half_step=1),
    "asked_text": lambda d: _set(d, input__half_steps="2"),
}


@pytest.mark.parametrize("case", sorted(K2_EDITS))
def test_missing_or_inconsistent_half_steps_never_enable_r6(cli_runs, tmp_path, case):
    folder = edited(cli_runs / "k2", tmp_path / case, K2_EDITS[case])
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert cli_moments.d075_refusal_of_document(doc) in (D075, UNKNOWN)
    with pytest.raises(cli_moments.MomentsError, match="D-077.2"):
        cli_moments.postprocess(folder)
    assert not list(folder.glob("moments*"))
    try:
        o = saved_run.load(folder)
    except saved_run.SavedRunError:  # the GUI reader refuses some of them as damaged already: nothing of it reaches R6
        return
    with pytest.raises(kkvim_adapter.MomentsUnavailable, match="D-077.2"):
        kkvim_adapter.moment_files(o)


def test_the_cli_and_the_gui_decide_alike(cli_runs, tmp_path):
    """On every folder of this module the GUI refuses R6 exactly when the CLI refuses it (genuine and edited)."""
    folders = [cli_runs / name for name in ("k4", "k2", "n1_k4")]
    folders += [edited(cli_runs / "k4", tmp_path / f"k4_{c}", e) for c, e in sorted(K4_EDITS.items())]
    folders += [edited(cli_runs / "k2", tmp_path / f"k2_{c}", e) for c, e in sorted(K2_EDITS.items())]
    for folder in folders:
        cli = cli_moments.d075_refusal_of_document(json.loads((folder / "result.json").read_text(encoding="utf-8")))
        try:
            gui = kkvim_adapter.r6_refusal(saved_run.load(folder))
        except saved_run.SavedRunError:
            assert cli is not None, folder.name  # the GUI reads nothing of it; the CLI refuses it as well
            continue
        assert (cli is None) == (gui is None), (folder.name, cli, gui)
    assert cli_moments.d075_refusal_of_document(json.loads((cli_runs / "k2" / "result.json").read_text(encoding="utf-8"))) is None


def test_the_rule_on_the_outcome_takes_the_completed_half_steps(cli_runs):
    """Fresh outcomes (kkvim_adapter.r6_refusal): the completed half-steps, the asked ones and their agreement are all required."""
    o = kkvim_adapter.execute(RunRequest(entered=(), a=1.0, b=1.0, t=0.01, E=210e9, nu=0.3, q=1000.0, n_x=12, n_y=12, N=2,
                                         supports="CCCC", half_steps=2))
    assert o.s == 2 and o.s_requested == 2 and kkvim_adapter.r6_refusal(o) is None  # positive control
    assert kkvim_adapter.r6_refusal(dataclasses.replace(o, s=4)) == D075  # completed s >= 3 without a certificate record
    assert kkvim_adapter.r6_refusal(dataclasses.replace(o, s=3, s_requested=3)) == D075
    assert kkvim_adapter.r6_refusal(dataclasses.replace(o, request=dataclasses.replace(o.request, half_steps=None),
                                                        s_requested=None)) == UNKNOWN
    assert kkvim_adapter.r6_refusal(dataclasses.replace(o, s_requested=1)) == UNKNOWN  # two different asked counts
    assert kkvim_adapter.r6_refusal(dataclasses.replace(o, provenance_refusal=D075)) == D075  # the rule found on the saved document


def test_the_rule_itself():
    rule = cli_moments.d075_refusal
    assert rule(continuation_route=True, half_steps=2, completed_half_steps=2, field_half_step=2, require_half_steps=True) is None
    assert rule(continuation_route=True, half_steps=2, completed_half_steps=0, require_half_steps=True) is None  # nothing computed
    assert rule(continuation_route=True, half_steps=2, completed_half_steps=4, require_half_steps=True) == D075
    assert rule(continuation_route=True, half_steps=None, completed_half_steps=4, require_half_steps=True) == D075
    assert rule(continuation_route=True, half_steps=None, completed_half_steps=2, require_half_steps=True) == UNKNOWN
    assert rule(continuation_route=True, half_steps=2, completed_half_steps=None, require_half_steps=True) == UNKNOWN
    assert rule(continuation_route=True, half_steps=1, completed_half_steps=2) == UNKNOWN
    assert rule(continuation_route=True, half_steps=2, completed_half_steps=2, field_half_step=1) == UNKNOWN
    assert rule(continuation_route=True, half_steps=2, also_asked=None, completed_half_steps=2, require_half_steps=True) == UNKNOWN
    assert rule(continuation_route=True, half_steps=True, completed_half_steps=2) == UNKNOWN
    assert rule(continuation_route=False, half_steps=None, completed_half_steps=9) is None  # other routes: as before
    assert rule(certificate={}) == D075 and rule(decisions=("D-077",)) == D075
    # the command check before a run (--moments) is unchanged
    assert cli_moments.d075_refusal_of_command("run-cccc-n23", 2) is None
    assert cli_moments.d075_refusal_of_command("run-cccc-n46", 3) == D075


def test_permitted_routes_keep_r6(cli_runs, tmp_path):
    """Positive controls: CCCC N = 2 K = 2 and CCCC N = 1 K = 4 read back in the GUI, the CLI moments of the same folders, and a GUI
    package of the permitted run re-saved and reopened."""
    for name in ("k2", "n1_k4"):
        o = saved_run.load(cli_runs / name)
        assert kkvim_adapter.r6_refusal(o) is None and o.provenance_refusal is None
        assert kkvim_adapter.moment_files(o)["csv"]
        folder = tmp_path / name
        shutil.copytree(cli_runs / name, folder)
        assert kkvim_main(["moments", str(folder)]) == 0 and (folder / "moments.json").is_file()
        paths = export.write_result(o, tmp_path / f"{name}_gui")
        assert "moments" in paths
        assert kkvim_adapter.r6_refusal(saved_run.load(tmp_path / f"{name}_gui")) is None


# ------------------------------------------------------------------------------------------------ N-2 (no Qt: the package object)

@pytest.fixture(scope="module")
def vk_packages(tmp_path_factory):
    root = tmp_path_factory.mktemp("vk_closure")
    assert kkvim_main(["run-vk-n1", "--a", "1.1", "--b", "0.7", "--t", "0.01", "--E", "2.1e11", "--nu", "0.3", "--bc", "SS-M1",
                       "--q", "500", "1000", "--nx", "10", "--ny", "8", "--out", str(root / "r10")]) == 0
    assert kkvim_main(["run-vk-ilyushin-n1", "--a", "1.1", "--b", "0.7", "--t", "0.02", "--sigma-s", "42e6", "--e-s", "0.0002",
                       "--bc", "CC-IMM", "--q", "16800", "--nx", "10", "--ny", "8", "--out", str(root / "r12")]) == 0
    return root


def as_legacy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    (dst / "integrity.json").unlink()
    edit = json.loads((dst / "result.json").read_text(encoding="utf-8"))
    edit.pop("integrity")
    edit["schema"] = edit["schema"][:-1] + "1"
    (dst / "result.json").write_text(json.dumps(edit, ensure_ascii=False), encoding="utf-8")
    return dst


def package_of(vk_packages, tmp_path, family, legacy):
    src = vk_packages / family
    return as_legacy(src, tmp_path / "pkg") if legacy else shutil.copytree(src, tmp_path / "pkg")


def digests(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("family", ["r10", "r12"])
def test_unchanged_package_is_copied_from_its_validated_bytes(vk_packages, tmp_path, family, legacy):
    folder = package_of(vk_packages, tmp_path, family, legacy)
    pkg = vpk.load(folder)
    assert set(pkg.snapshot) == {"result.json", *pkg.doc["files"]} | (set() if legacy else {"integrity.json"})
    assert pkg.changed_on_disk() == []
    copy = pkg.write_copy(tmp_path / "copy")
    assert digests(copy) == digests(folder)
    again = vpk.load(copy)
    assert again.integrity == (vpk.INTEGRITY_LEGACY if legacy else vpk.INTEGRITY_VERIFIED)  # never promoted


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("family", ["r10", "r12"])
@pytest.mark.parametrize("change", ["field", "history", "result", "removed"])
def test_a_package_changed_after_opening_is_not_copied(vk_packages, tmp_path, family, legacy, change):
    folder = package_of(vk_packages, tmp_path, family, legacy)
    pkg = vpk.load(folder)
    shown = pkg.fields(1)["w"].copy()
    name = {"field": pkg.level(1)["files"]["fields"], "history": "history_outer.csv", "result": "result.json",
            "removed": "attempts.csv"}[change]
    if change == "removed":
        (folder / name).unlink()
    else:
        with open(folder / name, "ab") as f:
            f.write(b"\n" if change == "result" else b"1,nan\n")
    assert pkg.changed_on_disk() == [name]
    with pytest.raises(vpk.PackageError, match="изменены на диске после его открытия") as err:
        pkg.write_copy(tmp_path / "copy")
    assert name in str(err.value) and "откройте пакет заново" in str(err.value)
    assert not (tmp_path / "copy").exists()
    assert (pkg.fields(1)["w"] == shown).all()  # the window keeps the values validated at opening
    if change == "field" and legacy:  # reopening revalidates: the changed legacy field is refused (F-4), a /2 package by its SHA-256
        assert 1 in vpk.load(folder).field_errors
    elif change == "removed" or not legacy:
        with pytest.raises(vpk.PackageError):
            vpk.load(folder)
    if change != "removed":
        with pytest.raises(vpk.PackageError, match="изменён после проверки"):
            pkg.read_text(name)


def test_restored_bytes_are_accepted_again(vk_packages, tmp_path):
    folder = package_of(vk_packages, tmp_path, "r10", False)
    pkg = vpk.load(folder)
    original = (folder / "history_outer.csv").read_bytes()
    (folder / "history_outer.csv").write_bytes(original + b"x")
    assert pkg.changed_on_disk() == ["history_outer.csv"]
    (folder / "history_outer.csv").write_bytes(original)
    assert pkg.changed_on_disk() == [] and digests(pkg.write_copy(tmp_path / "copy")) == digests(folder)
