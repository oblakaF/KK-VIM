"""KK-VIM-POST-AUDIT-HARDENING-01 and -QA-FIX-01: the four engineering defects of KK-VIM-INDEPENDENT-FULL-PROGRAM-AUDIT-01 and the
findings F-1...F-6 of its independent QA, each with the reproduction (audit bundle control.py, budget_test.py, linear.py; QA scripts
vk_mutations.py, r6_probe_qa.py, reopen_old_limits.py, complex_probe_qa.py) and a valid-input positive control.

1. R10 / R12 field files are assembled by their (i, j) and validated before display (vk_package): order, uniqueness,
   completeness, range, units, finite values, coordinates exactly those of the writer (F-3); new packages (schema /2) carry the
   versioned integrity record covering result.json (F-2), genuine legacy ones (/1) are read and marked unverified (never promoted);
   a refused level is never shown or selected (F-4).
2. D-077.2: a D-075 certified-continuation result never enters R6 (D-070), fresh or reopened, in the GUI and the CLI (F-1); other
   routes keep R6. A historical record with a limit the current check refuses is read as a record, never run (F-5).
3. CertificateSettings refuses non-finite and non-positive limits; the CLI refuses them as usage errors; an unavailable memory
   measurement is reported as such, never as a passed memory budget.
4. kkvim.moments refuses complex-valued input before any conversion to float, also in the summaries and z (F-6).
No formula, discretisation, iteration order, tolerance or status is changed by these tests or by the code they check.
"""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from kkvim import cccc_n23
from kkvim import cccc_sequence_certificate as sc
from kkvim import cli_moments, package_integrity
from kkvim import moments as km
from kkvim.cli import main as kkvim_main
from kkvim_gui.backend import export, kkvim_adapter, saved_run
from kkvim_gui.backend import vk_package as vpk
from kkvim_gui.backend.request import R4_RESEARCH_FIXED, RunRequest

# ------------------------------------------------------------------------------------------------ 1. R10 / R12 fields

N = 8  # the synthetic grid of the audit (control.py): 9 x 9 nodes, w = 10 i + j
LEGACY = sorted(vpk.LEGACY_SCHEMAS)
CURRENT = sorted(set(vpk.SCHEMAS) - set(vpk.LEGACY_SCHEMAS))


def synthetic_package(folder: Path, schema, rows=None, header=None, a=1.0, b=1.0, levels=(1,)):
    """A minimal package of the schema (accepted levels ``levels``); w = 10 i + j (+ 1000 l for level l > 1: the markers of the
    audit), the other unknowns 0, the coordinates those of the writer; a package of schema /2 with its integrity record."""
    family = vpk.SCHEMAS[schema]
    folder.mkdir(parents=True, exist_ok=True)
    names = vpk.FIELD_REQUIRED[family]
    header = header or ["i", "j", "x [m]", "y [m]"] + [f"{n} [{vpk.FIELD_UNITS[family][n]}]" for n in names]
    x, y = vpk.node_coordinates(family, a, b, N, N)
    texts = {f: "level\n1\n" for f in ("load_deflection.csv", "history_outer.csv", "history_inner.csv", "attempts.csv")}
    out_rows = None
    for level in levels:
        r = rows if rows is not None and level == levels[0] else [
            [i, j, float(x[i]), float(y[j])] + [10 * i + j + 1000 * (level - 1) if n == "w" else 0.0 for n in names]
            for i in range(N + 1) for j in range(N + 1)]
        out_rows = out_rows or r
        texts[f"fields_{level}.csv"] = ",".join(header) + "\n" + "".join(
            ",".join(repr(v) if isinstance(v, float) else str(v) for v in row) + "\n" for row in r)
    doc = {"schema": schema, "input": {"a": {"value": a, "unit": "m"}, "b": {"value": b, "unit": "m"}, "n_x": N, "n_y": N},
           "status": "COMPLETED_ALL_LEVELS",
           "levels": [{"level": lv, "accepted": True, "files": {"fields": f"fields_{lv}.csv"}} for lv in levels], "files": sorted(texts)}
    for name, text in texts.items():
        (folder / name).write_bytes(text.encode("utf-8"))
    if schema in vpk.LEGACY_SCHEMAS:
        (folder / "result.json").write_text(json.dumps(doc), encoding="utf-8")
    else:
        doc["integrity"] = package_integrity.pointer()
        texts["result.json"] = json.dumps(doc)
        (folder / "result.json").write_bytes(texts["result.json"].encode("utf-8"))
        (folder / "integrity.json").write_bytes(package_integrity.manifest_text(texts, schema).encode("utf-8"))
    return out_rows


SCHEMAS = sorted(vpk.SCHEMAS)


def test_reader_contract_is_the_writer_contract():
    assert (vpk.INTEGRITY_CONTRACT, vpk.INTEGRITY_MANIFEST, vpk.INTEGRITY_ALGORITHM) == (
        package_integrity.CONTRACT, package_integrity.MANIFEST, package_integrity.ALGORITHM)
    from kkvim import cli_combined, cli_geometric

    assert {cli_geometric.SCHEMA, cli_combined.SCHEMA} == set(CURRENT)  # the writers write the current schema, never a legacy one


@pytest.mark.parametrize("schema", SCHEMAS)
def test_valid_field_is_read_as_written(tmp_path, schema):  # positive control (control.py «original»)
    synthetic_package(tmp_path, schema)
    pkg = vpk.load(tmp_path)
    d = pkg.fields(1)
    assert d["i"][4, 4] == 4 and d["j"][4, 4] == 4 and d["w"][4, 4] == 44 and vpk.display_values(pkg, 1, "w")[4, 4] == 44e3
    assert np.array_equal(d["x"], np.arange(N + 1) / N) and pkg.accepted and not pkg.field_errors
    assert pkg.integrity == (vpk.INTEGRITY_LEGACY if schema in vpk.LEGACY_SCHEMAS else vpk.INTEGRITY_VERIFIED)


@pytest.mark.parametrize("schema", LEGACY)
def test_reordered_rows_are_assembled_by_their_indices(tmp_path, schema):  # control.py «swap»: before, w[4,4] = 45 at j[4,4] = 5
    rows = synthetic_package(tmp_path, schema)
    rows[40], rows[41] = rows[41], rows[40]
    synthetic_package(tmp_path, schema, rows=rows)
    d = vpk.load(tmp_path).fields(1)
    assert d["j"][4, 4] == 4 and d["w"][4, 4] == 44 and d["w"][4, 5] == 45


@pytest.mark.parametrize("schema", SCHEMAS)
def test_non_finite_mandatory_value_is_refused_before_display(tmp_path, schema):  # control.py «nan»: before, NaN reached the view
    rows = synthetic_package(tmp_path, schema)
    rows[40][4] = float("nan")
    synthetic_package(tmp_path, schema, rows=rows)
    pkg = vpk.load(tmp_path)
    assert 1 in pkg.field_errors and not pkg.field_levels  # checked at loading, the level is not offered (QA F-4)
    with pytest.raises(vpk.PackageError, match="не конечное"):
        vpk.display_values(pkg, 1, "w")


def _malformed(case, rows, header, family):
    if case == "duplicate":
        rows[41] = list(rows[40])
    elif case == "missing":
        del rows[41]
    elif case == "out_of_range":
        rows[-1][0] = N + 1
    elif case == "not_integer":
        rows[40][0] = 4.5
    elif case == "coordinate":
        rows[40][2] = 0.123
    elif case == "text":
        rows[40][4] = "abc"
    elif case == "unit":
        header[4] = "w [mm]"
    elif case == "unknown_column":
        header[5] = "foo [m]"
    elif case == "required":
        header, rows = header[:5], [r[:5] for r in rows]
    elif case == "node_columns":
        header[2], header[3] = header[3], header[2]
    elif case == "intermediate_shift":  # QA F-3 x_whole_index_shifted_monotonic: every node of i = 5 moved by +0.004 m
        for r in rows:
            if r[0] == 5:
                r[2] += 0.004
    elif case == "end_one_ulp":  # QA F-3: the last coordinate off by 1e-13 a (accepted before, with rel_tol 1e-12)
        for r in rows:
            if r[0] == N:
                r[2] = r[2] * (1 + 1e-13)
    return rows, header


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("case", ["duplicate", "missing", "out_of_range", "not_integer", "coordinate", "text", "unit",
                                  "unknown_column", "required", "node_columns", "intermediate_shift", "end_one_ulp"])
def test_malformed_field_is_refused(tmp_path, schema, case):
    family = vpk.SCHEMAS[schema]
    rows = synthetic_package(tmp_path / "ok", schema)
    header = ["i", "j", "x [m]", "y [m]"] + [f"{n} [{vpk.FIELD_UNITS[family][n]}]" for n in vpk.FIELD_REQUIRED[family]]
    rows, header = _malformed(case, [list(r) for r in rows], header, family)
    synthetic_package(tmp_path / "bad", schema, rows=rows, header=header)
    pkg = vpk.load(tmp_path / "bad")  # written with its record: the reader's field checks, not the checksums, refuse it
    assert 1 in pkg.field_errors and pkg.field_levels == []
    with pytest.raises(vpk.PackageError):
        pkg.fields(1)


@pytest.mark.parametrize("family", ["R10", "R12"])
@pytest.mark.parametrize("a, b", [(1.0, 1.0), (1.1, 0.7), (0.3, 1.7), (2.5, 0.9), (1e-3, 3e-3), (7.0, 7.0)])
def test_node_coordinates_are_those_of_the_writer(family, a, b):
    """QA F-3: exact, without a tolerance: the reader recomputes the writer's binary64 operations (R10 through the writer's own
    geometric.operators.axis; R12 through h_x = 1 / n_x, h_y = lam / n_y of combined.discrete.Discrete)."""
    from kkvim.geometric.operators import axis

    for n_x, n_y in ((8, 8), (10, 8), (16, 24), (31, 7), (64, 256)):
        x, y = vpk.node_coordinates(family, a, b, n_x, n_y)
        if family == "R10":
            wx, wy = a * axis(n_x, 1.0, "odd").nodes(), a * axis(n_y, b / a, "odd").nodes()
        else:
            wx, wy = a * np.arange(n_x + 1) * (1.0 / n_x), a * np.arange(n_y + 1) * ((b / a) / n_y)  # cli_combined._level_texts
        assert np.array_equal(x, wx) and np.array_equal(y, wy) and x[0] == 0.0
        assert all(float(repr(float(v))) == v for v in x)  # the repr of the file reads back exactly


def _rewrite(folder, edit):
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    edit(doc)
    (folder / "result.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


def _manifest(folder, edit):
    rec = json.loads((folder / "integrity.json").read_text(encoding="utf-8"))
    edit(rec)
    (folder / "integrity.json").write_text(json.dumps(rec), encoding="utf-8")


MUTATIONS = {  # QA F-2: every change of a recognised /2 package is refused; none is read as a legacy package
    "status": lambda f: _rewrite(f, lambda d: d.update(status="ERROR_EDITED")),
    "accepted_level": lambda f: _rewrite(f, lambda d: d["levels"][0].update(accepted=False)),
    "scientific_status": lambda f: _rewrite(f, lambda d: d.update(application_status="ACCEPTED")),
    "integrity_key_removed": lambda f: _rewrite(f, lambda d: d.pop("integrity")),
    "integrity_null": lambda f: _rewrite(f, lambda d: d.update(integrity=None)),
    "integrity_other_contract": lambda f: _rewrite(f, lambda d: d["integrity"].update(contract="kkvim.package-integrity/0")),
    "file_sha256_instead": lambda f: _rewrite(f, lambda d: (d.pop("integrity"), d.update(file_sha256={}))),
    "manifest_removed": lambda f: (f / "integrity.json").unlink(),
    "manifest_not_json": lambda f: (f / "integrity.json").write_text("{", encoding="utf-8"),
    "manifest_null": lambda f: (f / "integrity.json").write_text("null", encoding="utf-8"),
    "manifest_key_removed": lambda f: _manifest(f, lambda r: r["files"].pop("fields_1.csv")),
    "manifest_result_removed": lambda f: _manifest(f, lambda r: r["files"].pop("result.json")),
    "manifest_extra_file": lambda f: _manifest(f, lambda r: r["files"].update({"other.csv": "0" * 64})),
    "manifest_malformed_sum": lambda f: _manifest(f, lambda r: r["files"].update({"fields_1.csv": "XYZ"})),
    "manifest_other_schema": lambda f: _manifest(f, lambda r: r.update(package_schema="kkvim.cli.r10_vk/1")),
    "manifest_other_algorithm": lambda f: _manifest(f, lambda r: r.update(algorithm="md5")),
    "field_rows_swapped": lambda f: (f / "fields_1.csv").write_bytes(
        b"".join((lambda L: L[:41] + [L[42], L[41]] + L[43:])((f / "fields_1.csv").read_bytes().splitlines(keepends=True)))),
    "history_changed": lambda f: (f / "history_outer.csv").write_text("level\n2\n", encoding="utf-8"),
    "schema_downgraded_with_manifest": lambda f: _rewrite(f, lambda d: (d.pop("integrity"), d.update(schema=d["schema"][:-1] + "1"))),
    "schema_downgraded_with_key": lambda f: _rewrite(f, lambda d: d.update(schema=d["schema"][:-1] + "1")),
}


@pytest.mark.parametrize("schema", CURRENT)
@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_changed_or_downgraded_package_is_refused(tmp_path, schema, mutation):
    synthetic_package(tmp_path, schema)
    assert vpk.load(tmp_path).integrity == vpk.INTEGRITY_VERIFIED
    MUTATIONS[mutation](tmp_path)
    with pytest.raises(vpk.PackageError):
        vpk.load(tmp_path)


@pytest.mark.parametrize("schema", CURRENT)
def test_a_file_changed_after_the_check_is_not_read(tmp_path, schema):
    synthetic_package(tmp_path, schema, levels=(1, 2))
    pkg = vpk.load(tmp_path)
    (tmp_path / "attempts.csv").write_text("level\n9\n", encoding="utf-8")
    with pytest.raises(vpk.PackageError, match="изменён после проверки"):
        pkg.read_text("attempts.csv")


@pytest.mark.parametrize("schema", LEGACY)
def test_legacy_package_with_a_trace_of_a_record_is_refused(tmp_path, schema):
    synthetic_package(tmp_path, schema)
    (tmp_path / "integrity.json").write_text("{}", encoding="utf-8")
    with pytest.raises(vpk.PackageError, match="понижение"):
        vpk.load(tmp_path)


@pytest.fixture(scope="module")
def real_packages(tmp_path_factory):
    """Real R10 and R12 packages of the CLI (the audit's cases: n = 16, one accepted level)."""
    root = tmp_path_factory.mktemp("vk")
    assert kkvim_main(["run-vk-n1", "--a", "1", "--b", "1", "--t", "0.01", "--E", "2.1e11", "--nu", "0.3", "--bc", "SS-M1",
                       "--q", "2100", "--nx", "16", "--ny", "16", "--out", str(root / "r10")]) == 0
    assert kkvim_main(["run-vk-ilyushin-n1", "--a", "1.1", "--b", "0.7", "--t", "0.02", "--sigma-s", "42e6", "--e-s", "0.0002",
                       "--bc", "CC-IMM", "--q", "16800", "--nx", "10", "--ny", "8", "--out", str(root / "r12")]) == 0
    return root


@pytest.mark.parametrize("family", ["r10", "r12"])
def test_real_package_is_verified_and_its_field_unchanged(real_packages, tmp_path, family):
    """Positive control on the writer's own output, and the same package written as a genuine legacy one (schema /1, no record):
    read with the same values, marked unverified, never promoted (the documented limit of legacy detection)."""
    import shutil

    folder = real_packages / family
    pkg = vpk.load(folder)
    assert pkg.integrity == vpk.INTEGRITY_VERIFIED and pkg.accepted and not pkg.field_errors
    assert sorted(json.loads((folder / "integrity.json").read_text(encoding="utf-8"))["files"]) == sorted(["result.json", *pkg.doc["files"]])
    lv = pkg.field_levels[-1]["level"]
    d = pkg.fields(lv)
    header, rows = vpk.read_csv(folder / pkg.level(lv)["files"]["fields"])
    data = np.array(rows, dtype=float)  # the writer's order is i-major: the plain reshape of the old reader is the reference here
    shape = d["w"].shape
    for k, name in enumerate(header[4:], start=4):
        assert np.array_equal(d[name.split(" [")[0]], data[:, k].reshape(shape))
    legacy = tmp_path / "legacy"
    shutil.copytree(folder, legacy)
    (legacy / "integrity.json").unlink()
    _rewrite(legacy, lambda doc: (doc.pop("integrity"), doc.update(schema=doc["schema"][:-1] + "1")))
    old = vpk.load(legacy)
    assert old.integrity == vpk.INTEGRITY_LEGACY and old.doc["status"] == pkg.doc["status"]  # read as before, marked unverified
    assert np.array_equal(old.fields(lv)["w"], d["w"]) and "не проверена" in vpk.identity(old)
    assert "SHA-256" in vpk.identity(pkg) and "не является аутентификацией" in vpk.identity(pkg)


# ------------------------------------------------------------------------------------------------ 2. D-077.2: D-075 never enters R6


def req(supports, N, K=None, n=12, **changes):
    return RunRequest(entered=(), a=1.0, b=1.0, t=0.01, E=210e9, nu=0.3, q=1000.0, n_x=n, n_y=n, N=N, supports=supports, half_steps=K,
                      **changes)


R3 = dict(tol_inf=1e-9, tol_E=1e-8, s_min=3, s_max=100)  # the R3 stopping input of tests/test_gui_adapter.py
R4 = dict(r4_mode=R4_RESEARCH_FIXED, transform="fft")


@pytest.fixture(scope="module")
def certified():
    o = kkvim_adapter.execute(req("CCCC", 2, 3))
    assert o.request.certified and o.certificate is not None and "D-075" in o.decisions
    return o


def test_certified_continuation_is_refused_by_every_r6_entry(certified, tmp_path):
    from kkvim_gui.backend.moments_view import MomentsData

    assert kkvim_adapter.r6_refusal(certified) == kkvim_adapter.R6_REFUSED_D075
    for entry in (kkvim_adapter.outcome_moments, kkvim_adapter.moment_files):  # analysis view / report / export
        with pytest.raises(kkvim_adapter.MomentsUnavailable, match="D-077.2"):
            entry(certified)
    assert MomentsData(certified).moments is None and "D-077.2" in MomentsData(certified).reason
    paths = export.write_result(certified, tmp_path / "pkg")
    doc = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert doc["moments"] == {"available": False, "reason": kkvim_adapter.R6_REFUSED_D075} and "moments" not in paths
    assert not list((tmp_path / "pkg").glob("moments*"))
    back = saved_run.load(tmp_path / "pkg")  # reopened: the same refusal
    assert kkvim_adapter.r6_refusal(back) == kkvim_adapter.R6_REFUSED_D075
    with pytest.raises(kkvim_adapter.MomentsUnavailable, match="D-077.2"):
        kkvim_adapter.outcome_moments(back)


def test_reopened_cli_folder_of_a_certified_run_is_refused(tmp_path):
    out = tmp_path / "cli"
    assert kkvim_main(["run-cccc-n23", "--a", "1", "--b", "1", "--t", "0.01", "--E", "210e9", "--nu", "0.3", "--q", "1000", "--N", "2",
                       "--nx", "12", "--ny", "12", "--half-steps", "3", "--out", str(out)]) == 0
    back = saved_run.load(out)
    with pytest.raises(kkvim_adapter.MomentsUnavailable, match="D-077.2"):
        kkvim_adapter.moment_files(back)


@pytest.mark.parametrize("supports, N, K, changes", [("SSSS", 1, None, R3), ("CCCC", 1, 2, {}), ("CCCC", 2, 2, {}), ("SSSS", 2, 4, R4)])
def test_permitted_r6_routes_are_unchanged(supports, N, K, changes):  # positive controls: R3, CCCC N = 1, CCCC N = 2 K = 2, R4
    o = kkvim_adapter.execute(req(supports, N, K, **changes))
    assert o.certificate is None and not o.request.certified
    assert kkvim_adapter.r6_refusal(o) is None
    m = kkvim_adapter.outcome_moments(o)
    assert np.all(np.isfinite(m.Mx)) and kkvim_adapter.moment_files(o)["csv"]


CLI_N23 = ["--a", "1", "--b", "1", "--t", "0.01", "--E", "210e9", "--nu", "0.3", "--q", "1000", "--nx", "12", "--ny", "12"]


@pytest.mark.parametrize("command, N, K", [("run-cccc-n23", 2, 4), ("run-cccc-n23", 3, 3), ("run-cccc-n46", 4, 3)])
def test_cli_moments_with_the_certified_continuation_is_refused_before_the_run(tmp_path, command, N, K, capsys):
    """QA F-1: before, the CLI wrote moments_research.csv / moments.json of a D-075 field; now nothing is computed or written."""
    out = tmp_path / "run"
    assert kkvim_main([command, "--N", str(N), *CLI_N23, "--half-steps", str(K), "--out", str(out), "--moments"]) == 2
    assert not out.exists() and "D-077.2" in capsys.readouterr().err


@pytest.fixture(scope="module")
def certified_cli(tmp_path_factory):
    """A certified CLI run (K = 3, no --moments: the ordinary certified calculation is kept) and a protective stop of a certified run
    (K = 4, a time limit that stops the certificate: CERTIFICATE_EXECUTION_FAILURE, a diagnostic field of s = 2)."""
    root = tmp_path_factory.mktemp("d075")
    assert kkvim_main(["run-cccc-n23", "--N", "2", *CLI_N23, "--half-steps", "3", "--out", str(root / "k3")]) == 0
    code = kkvim_main(["run-cccc-n23", "--N", "2", *CLI_N23, "--half-steps", "4", "--certificate-time-limit", "1e-9",
                       "--out", str(root / "stop")])
    assert code == 7 and json.loads((root / "stop" / "result.json").read_text(encoding="utf-8"))["field"]["role"] == "diagnostic"
    return root


@pytest.mark.parametrize("case", ["k3", "stop"])
def test_cli_moments_of_a_saved_certified_run_is_refused(certified_cli, tmp_path, case, capsys):
    import shutil

    folder = tmp_path / case
    shutil.copytree(certified_cli / case, folder)
    before = sorted(p.name for p in folder.iterdir())
    assert kkvim_main(["moments", str(folder)]) == cli_moments.EXIT_MOMENTS_ERROR
    assert "D-077.2" in capsys.readouterr().out and sorted(p.name for p in folder.iterdir()) == before
    with pytest.raises(cli_moments.MomentsError, match="D-077.2"):
        cli_moments.postprocess(folder, overwrite=True)
    with pytest.raises(kkvim_adapter.MomentsUnavailable, match="D-077.2"):  # the GUI reopening of the same folder: the same rule
        kkvim_adapter.moment_files(saved_run.load(folder))


@pytest.mark.parametrize("edit", ["no_certificate_block", "half_steps_missing", "half_steps_text", "field_half_step_only"])
def test_the_provenance_rule_fails_closed_on_an_edited_document(certified_cli, tmp_path, edit):
    import shutil

    folder = tmp_path / "edited"
    shutil.copytree(certified_cli / "k3", folder)
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    doc.pop("sequence_certificate")
    if edit == "half_steps_missing":
        doc["input"].pop("half_steps")
    elif edit == "half_steps_text":
        doc["input"]["half_steps"] = "3"
    elif edit == "field_half_step_only":
        doc["input"]["half_steps"] = 2
    (folder / "result.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(cli_moments.MomentsError, match="D-077.2"):
        cli_moments.postprocess(folder)
    assert not list(folder.glob("moments*"))


def test_permitted_cli_r6_routes_are_unchanged(tmp_path):  # positive controls of the CLI: CCCC N = 2 K = 2 and K = 1, CCCC N = 1, R3
    for k, argv in enumerate((["run-cccc-n23", "--N", "2", *CLI_N23, "--half-steps", "2"],
                              ["run-cccc-n23", "--N", "2", *CLI_N23, "--half-steps", "1"],
                              ["run-cccc-n1", *CLI_N23, "--half-steps", "2"], ["run", *CLI_N23])):
        out = tmp_path / f"route_{k}"
        assert kkvim_main([*argv, "--out", str(out), "--moments"]) == 0, argv
        assert (out / "moments.json").is_file() and (out / "moments_research.csv").is_file()
        assert json.loads((out / "moments.json").read_text(encoding="utf-8"))["status"] == km.STATUS


def test_one_rule_for_the_cli_and_the_gui():
    assert kkvim_adapter.R6_REFUSED_D075 == cli_moments.R6_REFUSED_D075
    assert cli_moments.d075_refusal_of_command("run-cccc-n23", 3) == cli_moments.R6_REFUSED_D075
    assert cli_moments.d075_refusal_of_command("run-cccc-n46", 32) == cli_moments.R6_REFUSED_D075
    assert cli_moments.d075_refusal_of_command("run-cccc-n23", 2) is None and cli_moments.d075_refusal_of_command("run-cccc-n1", 4) is None
    assert cli_moments.d075_refusal_of_command("run", None) is None
    assert cli_moments.d075_refusal(decisions=("D-063", "D-075")) == cli_moments.R6_REFUSED_D075
    assert cli_moments.d075_refusal(certificate={}) == cli_moments.R6_REFUSED_D075


# ------------------------------------------------------------------------------------------------ 3. certificate limits


@pytest.mark.parametrize("name", ["memory_limit_mb", "time_limit_s"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, "10"])
def test_invalid_resource_limit_is_refused_at_construction(name, value):  # budget_test.py: before, NaN passed Budget.check
    with pytest.raises(sc.CertificateSettingsError):
        sc.CertificateSettings(**{name: value})


def test_valid_limits_keep_the_budget():  # positive control: the defaults and small positive limits still work as before
    budget = sc.Budget(sc.CertificateSettings())
    budget.check("контроль")
    assert budget.memory_checks == 1
    with pytest.raises(sc.CertificateFailure) as exc:
        sc.Budget(sc.CertificateSettings(time_limit_s=1e-12)).check("контроль")  # the TIME_LIMIT failure is unchanged
    assert exc.value.kind == sc.TIME_LIMIT


def test_unavailable_memory_is_reported_not_passed(monkeypatch):
    monkeypatch.setattr(sc, "peak_memory_mb", lambda: None)
    budget = sc.Budget(sc.CertificateSettings(memory_limit_mb=1.0))  # 1 MB would fail if it could be measured
    budget.check("контроль")
    assert budget.memory_measurement() == sc.MEMORY_UNAVAILABLE and budget.peak_mb is None
    o = kkvim_adapter.execute(req("CCCC", 2, 3))
    record = o.certificate["document"]
    assert record["outcome"] == "CERTIFIED"  # the certificate itself is unchanged (D-075)
    assert record["memory_measurement"] == sc.MEMORY_UNAVAILABLE and record["memory_limit_verified"] is False
    assert record["memory_note"] == sc.MEMORY_NOTES[sc.MEMORY_UNAVAILABLE]
    assert all(r["memory_measurement"] == sc.MEMORY_UNAVAILABLE for r in record["rows"])
    assert o.certificate["timing"]["certificate_memory_limit_verified"] is False
    assert "предел памяти сертификата не проверен" in o.certificate["summary"]["text"]


def test_measured_memory_is_reported_as_verified(certified):  # positive control on this machine
    if sc.peak_memory_mb() is None:
        pytest.skip("peak memory cannot be measured here")
    record = certified.certificate["document"]
    assert record["memory_measurement"] == sc.MEMORY_MEASURED and record["memory_limit_verified"] is True
    assert "memory_note" not in record


@pytest.mark.parametrize("flag", ["--certificate-memory-limit", "--certificate-time-limit"])
@pytest.mark.parametrize("value", ["nan", "inf", "0", "-5"])
def test_cli_refuses_invalid_limits_as_usage_errors(tmp_path, flag, value, capsys):
    out = tmp_path / "cli"
    with pytest.raises(SystemExit) as exc:
        kkvim_main(["run-cccc-n23", "--a", "1", "--b", "1", "--t", "0.01", "--E", "210e9", "--nu", "0.3", "--q", "1000", "--N", "2",
                    "--nx", "12", "--ny", "12", "--half-steps", "3", flag, value, "--out", str(out)])
    assert exc.value.code == 2 and not out.exists() and "конечным числом больше нуля" in capsys.readouterr().err


@pytest.mark.parametrize("key, value", [("time_limit_s", 0.0), ("time_limit_s", -1.0), ("memory_limit_mb", 0.0)])
def test_historical_invalid_limit_is_read_as_a_record_not_as_damage(certified_cli, tmp_path, key, value):
    """QA F-5: the base CLI accepted --certificate-time-limit 0 / -1 and --certificate-memory-limit 0 and wrote an honest failure record;
    such a folder is read (not reported as damaged), its limits are named as invalid, and a run with them is still refused."""
    import shutil

    folder = tmp_path / "old"
    shutil.copytree(certified_cli / "stop", folder)
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    doc["sequence_certificate"]["settings"][key] = value  # the record of a base-revision run with this limit
    (folder / "result.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    back = saved_run.load(folder)
    assert back.status == "CERTIFICATE_EXECUTION_FAILURE" and back.certificate is not None
    assert any(n.startswith("Исторические параметры сертификата D-075") for n in back.notes)
    assert any("конечным числом больше нуля" in p for p in kkvim_adapter.check_request(back.request))  # never executed with it
    with pytest.raises(sc.CertificateSettingsError):  # the current validation is unchanged
        kkvim_adapter.certificate_settings(back.request)


def test_a_limit_recorded_in_an_invalid_form_is_still_refused_as_damaged(certified_cli, tmp_path):
    import shutil

    folder = tmp_path / "bad"
    shutil.copytree(certified_cli / "stop", folder)
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    doc["sequence_certificate"]["settings"]["time_limit_s"] = "abc"  # no writer ever wrote a text here
    (folder / "result.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(saved_run.SavedRunError, match="недопустимом виде"):
        saved_run.load(folder)


# ------------------------------------------------------------------------------------------------ 4. complex fields in kkvim.moments


def test_complex_field_is_refused_before_conversion():  # linear.py: before, W[20,20] = 1j gave Mx = 0 with a ComplexWarning
    W = np.zeros((41, 41), complex)
    W[20, 20] = 1j
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no ComplexWarning: refused before the cast
        with pytest.raises(km.MomentsInputError, match="complex"):
            km.plate_moments(W, 1, 1, 1, 0.3, "SS")
        with pytest.raises(km.MomentsInputError, match="complex"):
            km.principal(W, W.real, W.real)
        with pytest.raises(km.MomentsInputError, match="complex"):
            km.moments_from_factors(np.ones((41, 1), complex), np.ones((41, 1)), 1, 1, 1, 0.3, "SS")


def test_real_field_and_complex_dtype_with_zero_imaginary_part():
    x = np.linspace(0.0, 1.0, 41)
    W = np.outer(np.sin(math.pi * x), np.sin(math.pi * x))
    W[0], W[-1], W[:, 0], W[:, -1] = 0.0, 0.0, 0.0, 0.0
    m = km.plate_moments(W, 1, 1, 1, 0.3, "SS")  # positive control: the real field as before
    assert m.Mx[20, 20] > 0
    with pytest.raises(km.MomentsInputError, match="complex"):  # a complex array is refused even with a zero imaginary part
        km.plate_moments(W.astype(complex), 1, 1, 1, 0.3, "SS")


def _qa_field():  # the field of the QA probe (complex_probe_qa.py): its real positive control is compared exactly
    n = 20
    x, y = np.linspace(0, 1, n + 1), np.linspace(0, 1.25, n + 1)
    W = np.outer(np.sin(np.pi * x), np.sin(np.pi * y / 1.25)) * 1e-3
    W[0, :] = W[-1, :] = W[:, 0] = W[:, -1] = 0.0
    return W, x, y


def test_remaining_complex_conversions_are_refused():  # QA F-6: before, the imaginary part was dropped with a ComplexWarning only
    W, x, y = _qa_field()
    M = km.plate_moments(W, 1.0, 1.25, 1.0, 0.3, "SS")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for call in (lambda: km.field_summary(M.Mx + 1j, x, y), lambda: km.field_summary(M.Mx, x + 1j, y),
                     lambda: km.sampled_extrema(M.Mx, x + 1j, y), lambda: km.sampled_extrema(M.Mx, x, y + 0j),
                     lambda: km.stresses_at(M, 0.01, np.complex128(0.001 + 1e-3j)), lambda: km.stresses_at(M, 0.01, 0.001 + 0j)):
            with pytest.raises(km.MomentsInputError, match="complex"):
                call()


def test_real_summaries_and_stresses_are_unchanged():  # positive control: the values of the QA probe on 9df9029 and e893760
    W, x, y = _qa_field()
    M = km.plate_moments(W, 1.0, 1.25, 1.0, 0.3, "SS")
    s = km.field_summary(M.Mx, x, y)
    assert s["centre"]["value"] == 0.011740398408476665 and s["max"] == {"value": 0.011740398408476665, "i": 10, "j": 10, "x": 0.5,
                                                                          "y": 0.625}
    assert km.field_summary(M.Mx, list(x), list(y)) == s  # lists as before
    sx, sy, txy = km.stresses_at(M, 0.01, 0.005)
    assert np.array_equal(sx, 12.0 * 0.005 / 0.01**3 * M.Mx) and np.array_equal(txy, -12.0 * 0.005 / 0.01**3 * M.Mxy)
    assert np.array_equal(km.stresses_at(M, 0.01, np.float64(0.005))[1], sy)
