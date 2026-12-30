"""External audit KK-VIM-EXTERNAL-AUDIT-REMEDIATION-01: integrity of saved results (HIGH-01, MEDIUM-02, LOW-01), the full
request round trip (MEDIUM-01) and the request validation before the solver (MEDIUM-03).

Every package and CLI folder here is written by a real production calculation (kkvim_adapter.execute, kkvim.cli.main) and
then changed on disk the way the audit demonstrated. Packages without the SHA-256 block (``legacy``) are used to show that
the content checks catch each change on their own, independently of the hashes."""

import csv
import io
import json
import shutil

import numpy as np
import pytest

from kkvim_gui.backend import export, kkvim_adapter, saved_run
from kkvim_gui.backend.request import RunRequest

VERIFIED, LEGACY, CLI = "verified", "legacy", "cli"  # saved_run.INTEGRITY_*
R3_KEYS = ("tol_inf", "tol_E", "s_min", "s_max", "strict")


def integrity(outcome):
    return (getattr(outcome, "source_integrity", None) or {}).get("state")


def unavailable(request):
    return getattr(request, "unavailable", None)

PLATE = dict(a=1.0, b=1.0, t=0.01, E=200e9, nu=0.3, q=100.0)


def req(supports="SSSS", N=1, n=16, **kw):
    base = dict(entered=(), **PLATE, n_x=n, n_y=n, N=N, supports=supports)
    if supports == "SSSS" and N == 1:
        base.update(tol_inf=1e-10, tol_E=1e-8, s_min=3, s_max=100)
    base.update(kw)
    return RunRequest(**base)


@pytest.fixture(scope="module")
def r3(tmp_path_factory):
    o = kkvim_adapter.execute(req())
    folder = tmp_path_factory.mktemp("r3") / "pkg"
    export.write_result(o, folder)
    return o, folder


def copy(src, tmp_path, name="case", legacy=False):
    dst = tmp_path / name
    shutil.copytree(src, dst)
    if legacy:  # a package as written before the digests: neither the SHA-256 block nor the binary64 quantities
        m = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
        del m["integrity"]
        m.pop("binary64_quantities", None)
        (dst / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return dst


def edit_field(folder, o, change):
    path = folder / export.field_file_name(o)
    path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")


def edit_manifest(folder, change):
    path = folder / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    change(m)
    path.write_text(json.dumps(m), encoding="utf-8")


def replace_cell(text, i, j, column, value):
    """The field text with column ``column`` of node (i, j) set to ``value``."""
    out = []
    for line in text.split("\n"):
        cells = line.split(",")
        if len(cells) == 6 and cells[0] == str(i) and cells[1] == str(j):
            cells[column] = value
            line = ",".join(cells)
        out.append(line)
    return "\n".join(out)


# --- HIGH-01 / MEDIUM-02 / LOW-01 ------------------------------------------------------------------------------------------

def test_valid_package_is_verified_and_reproduces_the_field(r3):
    o, folder = r3
    back = saved_run.load(folder)
    assert integrity(back) == VERIFIED
    assert np.array_equal(back.w, o.w) and np.array_equal(back.w_bar, o.w_bar) and back.field_role == o.field_role
    doc = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert doc["integrity"]["algorithm"] == "SHA-256" and export.field_file_name(o) in doc["integrity"]["files"]
    assert "manifest.json" not in doc["integrity"]["files"]


def test_hash_mismatch_is_refused(r3, tmp_path):
    o, folder = r3
    case = copy(folder, tmp_path)
    edit_field(case, o, lambda t: t + "\n")
    with pytest.raises(saved_run.SavedRunError, match="SHA-256"):
        saved_run.load(case)


def test_valid_legacy_package_without_hashes_still_opens(r3, tmp_path):
    o, folder = r3
    back = saved_run.load(copy(folder, tmp_path, legacy=True))
    assert integrity(back) == LEGACY
    assert np.array_equal(back.w, o.w) and np.array_equal(back.w_bar, o.w_bar)


def test_package_of_2026_11_without_model_still_opens(r3, tmp_path):
    """Packages written before the manifest had ``model`` (GUI of 2026-11) open as legacy; the route follows from supports and N."""
    o, folder = r3
    case = copy(folder, tmp_path, legacy=True)
    edit_manifest(case, lambda m: m.pop("model"))
    back = saved_run.load(case)
    assert integrity(back) == LEGACY and back.route == o.route and np.array_equal(back.w, o.w)


def test_new_package_with_its_digests_removed_is_not_downgraded_to_legacy(r3, tmp_path):
    """QA A13 / portability task: a package of this version (binary64 quantities recorded) without its SHA-256 block is refused."""
    o, folder = r3
    case = copy(folder, tmp_path)
    edit_manifest(case, lambda m: m.pop("integrity"))
    with pytest.raises(saved_run.SavedRunError, match="удалена"):
        saved_run.load(case)


AUDIT_CHANGES = {
    # HIGH-01 exactly as demonstrated: the w_bar column renamed and a duplicate centre node w = 9 m appended
    "renamed_w_bar_and_duplicate": lambda o: lambda t: t.replace("w_bar [1]", "w_bar_renamed [1]") + "8,8,0.5,0.5,9.0,0.0\n",
    "duplicate_node": lambda o: lambda t: t + f"8,8,0.5,0.5,{o.w[8, 8]!r},{o.w_bar[8, 8]!r}\n",
    "missing_node": lambda o: lambda t: "\n".join(ln for ln in t.split("\n") if not ln.startswith("3,4,")),
    "nonfinite_w": lambda o: lambda t: replace_cell(t, 3, 3, 4, "nan"),
    "infinite_w_bar": lambda o: lambda t: replace_cell(t, 3, 3, 5, "inf"),
    "negative_index": lambda o: lambda t: t + "-1,0,0.0,0.0,0.0,0.0\n",
    "index_out_of_grid": lambda o: lambda t: t + "17,0,1.0625,0.0,0.0,0.0\n",
    "wrong_coordinate": lambda o: lambda t: replace_cell(t, 3, 0, 2, "0.123"),
    "inconsistent_w_bar": lambda o: lambda t: replace_cell(t, 5, 5, 5, repr(float(o.w_bar[5, 5]) * 1.5)),
    "zeroed_w_bar": lambda o: lambda t: "\n".join(
        ",".join(c if k != 5 else "0.0" for k, c in enumerate(ln.split(","))) if ln[:1].isdigit() else ln
        for ln in t.split("\n")),
    "short_row": lambda o: lambda t: replace_cell(t, 2, 2, 5, "").replace(",\n", "\n", 1),
}


@pytest.mark.parametrize("name", sorted(AUDIT_CHANGES))
@pytest.mark.parametrize("legacy", [False, True], ids=["hashed", "legacy"])
def test_corrupted_field_is_refused(r3, tmp_path, name, legacy):
    o, folder = r3
    case = copy(folder, tmp_path, legacy=legacy)
    edit_field(case, o, AUDIT_CHANGES[name](o))
    with pytest.raises(saved_run.SavedRunError):
        saved_run.load(case)


MANIFEST_CHANGES = {
    "D": lambda m: m["results"]["D"].__setitem__("value", m["results"]["D"]["value"] * 2.0),
    "plate_a": lambda m: m["input"]["si"]["a"].__setitem__("value", 2.0),
    "grid": lambda m: m["input"]["grid"].__setitem__("n_x", 18),
    "s": lambda m: m["results"].__setitem__("s", m["results"]["s"] + 1),
    "missing_stop": lambda m: m["statuses"].pop("stop"),  # LOW-01: was a raw KeyError
    "not_a_dict": lambda m: m.__setitem__("results", []),
}


@pytest.mark.parametrize("name", sorted(MANIFEST_CHANGES))
def test_inconsistent_or_malformed_manifest_is_a_user_error(r3, tmp_path, name):
    o, folder = r3
    case = copy(folder, tmp_path, legacy=True)
    edit_manifest(case, MANIFEST_CHANGES[name])
    with pytest.raises(saved_run.SavedRunError):
        saved_run.load(case)


def test_garbage_files_give_a_user_error(r3, tmp_path):
    o, folder = r3
    case = copy(folder, tmp_path, legacy=True)
    (case / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(saved_run.SavedRunError):
        saved_run.load(case)
    case2 = copy(folder, tmp_path, "c2", legacy=True)
    (case2 / export.field_file_name(o)).write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(saved_run.SavedRunError):
        saved_run.load(case2)


@pytest.mark.parametrize("case", ["cccc_failed_certificate", "r4_research"])
def test_field_role_cannot_be_promoted(tmp_path, case):
    """A diagnostic field (CCCC N = 2, s = 3 whose certificate failed at P = 32 bit) and a research field (R4 normative,
    D-047) reopen with their own role; a manifest that claims a higher role is refused, with and without hashes."""
    if case == "r4_research":
        o, claims = kkvim_adapter.execute(req(N=2, r4_mode="normative", transform="fft", half_steps=4)), ("accepted",)
    else:
        o, claims = kkvim_adapter.execute(req(supports="CCCC", N=2, half_steps=3, cert_bits=32)), ("accepted", "research")
    folder = tmp_path / "pkg"
    export.write_result(o, folder)
    assert saved_run.load(folder).field_role == o.field_role
    for claim in claims:
        for legacy in (False, True):
            tampered = copy(folder, tmp_path, f"{claim}{legacy}", legacy=legacy)
            edit_manifest(tampered, lambda m: (m["statuses"].__setitem__("field_role", claim),
                                               m["results"].update(field_role=claim, requested_run_completed=True)))
            with pytest.raises(saved_run.SavedRunError):
                saved_run.load(tampered)


# --- MEDIUM-01: the complete request round trip ----------------------------------------------------------------------------

ROUND_TRIPS = {
    "R3": dict(tol_inf=1e-9, tol_E=1e-7, s_min=4, s_max=50, strict=False),
    "R4": dict(N=2, r4_mode="research_fixed", transform="dense", half_steps=6),
    "N46": dict(N=4, ssss_research=True, half_steps=4, n=40),
    "CCCC_certified": dict(supports="CCCC", N=2, half_steps=3, cert_bits=256, cert_time_limit_s=100.0, cert_memory_limit_mb=900.0),
    "CCCC_N1": dict(supports="CCCC", N=1, half_steps=5),
}


@pytest.mark.parametrize("name", sorted(ROUND_TRIPS))
def test_save_open_export_round_trip_restores_the_request(tmp_path, name):
    r = req(**ROUND_TRIPS[name])
    o = kkvim_adapter.execute(r)
    export.write_result(o, tmp_path / "a")
    back = saved_run.load(tmp_path / "a")
    keys = [k for k in ROUND_TRIPS[name] if k not in ("N", "n", "supports")]
    assert {k: getattr(back.request, k) for k in keys} == {k: getattr(r, k) for k in keys}
    assert unavailable(back.request) == () and kkvim_adapter.check_request(back.request) == []
    assert back.status == o.status and back.field_role == o.field_role and back.s == o.s
    export.write_result(back, tmp_path / "b")  # re-export of the reopened result
    again = saved_run.load(tmp_path / "b")
    assert again.request == back.request and np.array_equal(again.w, o.w) and np.array_equal(again.w_bar, o.w_bar)
    assert integrity(again) == VERIFIED


def test_historical_package_without_method_is_not_executable(r3, tmp_path):
    o, folder = r3
    case = copy(folder, tmp_path, legacy=True)
    edit_manifest(case, lambda m: m["input"].pop("method"))
    back = saved_run.load(case)
    assert set(unavailable(back.request) or ()) == set(R3_KEYS)
    assert any("неизвестн" in p or "недоступ" in p or "не записан" in p for p in kkvim_adapter.check_request(back.request))
    assert np.array_equal(back.w, o.w)  # the saved result itself is still shown
    with pytest.raises(kkvim_adapter.AdapterInputError):
        kkvim_adapter.execute(back.request)


def test_unavailable_parameters_survive_re_export(r3, tmp_path):
    o, folder = r3
    case = copy(folder, tmp_path, legacy=True)
    edit_manifest(case, lambda m: m["input"].pop("method"))
    back = saved_run.load(case)
    export.write_result(back, tmp_path / "again")
    again = saved_run.load(tmp_path / "again")
    assert unavailable(again.request) == unavailable(back.request) == R3_KEYS and kkvim_adapter.check_request(again.request)


# --- CLI folders ----------------------------------------------------------------------------------------------------------

def cli_args(command, extra, n=12):
    args = [command, *extra]
    for key, value in PLATE.items():
        args += [f"--{key}", repr(value)]
    return args + ["--nx", str(n), "--ny", str(n)]


CLI_RUNS = {
    "r3": ("run", []),
    "ssss_n2": ("run-ssss", ["--N", "2", "--half-steps", "2"]),
    "ssss_n4": ("run-ssss", ["--N", "4", "--half-steps", "2", "--research-only"]),
    "cccc_n1": ("run-cccc-n1", ["--half-steps", "3"]),
    "cccc_n23": ("run-cccc-n23", ["--N", "2", "--half-steps", "2"]),
    "cccc_n46": ("run-cccc-n46", ["--N", "4", "--half-steps", "1"]),
}


@pytest.fixture(scope="module")
def cli_folders(tmp_path_factory):
    from kkvim import cli

    root, out = tmp_path_factory.mktemp("cli"), {}
    for name, (command, extra) in CLI_RUNS.items():
        n = 40 if name == "ssss_n4" else 12
        folder = root / name
        code = cli.main(cli_args(command, extra, n) + ["--out", str(folder)])
        assert (folder / "result.json").is_file(), (name, code)
        out[name] = folder
    return out


def _cli_field(folder):
    return next(p for p in folder.glob("*.csv") if p.name != "history.csv" and "field" in p.name)


@pytest.mark.parametrize("name", sorted(CLI_RUNS))
def test_cli_folder_opens_with_its_method(cli_folders, name):
    back = saved_run.load(cli_folders[name])
    assert integrity(back) == CLI
    assert unavailable(back.request) == () or kkvim_adapter.check_request(back.request)
    assert np.all(np.isfinite(back.w)) and back.w_bar is not None


@pytest.mark.parametrize("name", sorted(CLI_RUNS))
def test_tampered_cli_field_is_refused(cli_folders, tmp_path, name):
    case = tmp_path / name
    shutil.copytree(cli_folders[name], case)
    path = _cli_field(case)
    lines = path.read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if ln.startswith("5,5,"))
    cells = lines[k].split(",")
    cells[5] = repr(float(cells[5]) * 1.5 if float(cells[5]) else 1.0)
    lines[k] = ",".join(cells)
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(saved_run.SavedRunError):
        saved_run.load(case)


def test_cli_result_with_wrong_D_or_unknown_schema_is_refused(cli_folders, tmp_path):
    for change in (lambda d: d["result"].__setitem__("D", d["result"]["D"] * 2.0) if "result" in d else d.__setitem__("D", 1.0),
                   lambda d: d.__setitem__("schema", "kkvim.cli.unknown/1")):
        case = tmp_path / f"c{id(change)}"
        shutil.copytree(cli_folders["r3"], case)
        doc = json.loads((case / "result.json").read_text(encoding="utf-8"))
        change(doc)
        (case / "result.json").write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(saved_run.SavedRunError):
            saved_run.load(case)


# --- MEDIUM-03: incomplete method requests are refused before the solver -----------------------------------------------------

@pytest.mark.parametrize("request_", [
    req(N=2, r4_mode="research_fixed", transform=None, half_steps=4),
    req(N=2, r4_mode="research_fixed", transform="dense", half_steps=None),
    req(N=2, r4_mode="no_such_mode", transform="fft", half_steps=4),
    RunRequest((), *PLATE.values(), 16, 16, 1),  # R3 without stopping parameters
    RunRequest((), *PLATE.values(), 16, 16, 1, tol_inf=1e-10, tol_E=1e-8, s_min=3, s_max=100, strict=None),
    RunRequest((), *PLATE.values(), 16, 16, 1, tol_inf=1e-10, tol_E=1e-8, s_min=50, s_max=10),
], ids=["r4_transform_none", "r4_half_steps_none", "r4_mode", "r3_no_stopping", "r3_strict_none", "r3_s_min_above_s_max"])
def test_incomplete_requests_are_refused_before_the_solver(request_):
    assert kkvim_adapter.check_request(request_)
    with pytest.raises(kkvim_adapter.AdapterInputError):
        kkvim_adapter.execute(request_)


def test_valid_default_requests_still_pass():
    for r in (req(), req(N=2, r4_mode="research_fixed", transform="fft", half_steps=4), req(supports="CCCC", N=1, half_steps=4)):
        assert kkvim_adapter.check_request(r) == []
