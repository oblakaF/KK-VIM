"""KK-VIM-POST-AUDIT-HARDENING-01: the four engineering defects of KK-VIM-INDEPENDENT-FULL-PROGRAM-AUDIT-01, each with the audit
reproduction (bundle control.py, budget_test.py, linear.py) and a valid-input positive control.

1. R10 / R12 field files are assembled by their (i, j) and validated before display (vk_package): order, uniqueness,
   completeness, range, units, coordinates, finite values; new packages carry SHA-256 of their files, legacy ones are read and
   marked as unverified (never promoted).
2. D-077.2: a D-075 certified-continuation result never enters R6 (D-070), fresh or reopened; other routes keep R6.
3. CertificateSettings refuses non-finite and non-positive limits; the CLI refuses them as usage errors; an unavailable memory
   measurement is reported as such, never as a passed memory budget.
4. kkvim.moments refuses complex-valued input before any conversion to float.
No formula, discretisation, iteration order, tolerance or status is changed by these tests or by the code they check.
"""

import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from kkvim import cccc_n23
from kkvim import cccc_sequence_certificate as sc
from kkvim import moments as km
from kkvim.cli import main as kkvim_main
from kkvim_gui.backend import export, kkvim_adapter, saved_run
from kkvim_gui.backend import vk_package as vpk
from kkvim_gui.backend.request import R4_RESEARCH_FIXED, RunRequest

# ------------------------------------------------------------------------------------------------ 1. R10 / R12 fields

N = 8  # the synthetic grid of the audit (control.py): 9 x 9 nodes, w = 10 i + j


def synthetic_package(folder: Path, schema, rows=None, header=None, checksums=False, a=1.0, b=1.0):
    """A minimal package of the schema with one accepted level; w = 10 i + j (the markers of the audit), the other unknowns 0."""
    family = vpk.SCHEMAS[schema]
    folder.mkdir(parents=True, exist_ok=True)
    names = vpk.FIELD_REQUIRED[family]
    header = header or ["i", "j", "x [m]", "y [m]"] + [f"{n} [{vpk.FIELD_UNITS[family][n]}]" for n in names]
    if rows is None:
        rows = [[i, j, a * i / N, b * j / N] + [10 * i + j if n == "w" else 0.0 for n in names] for i in range(N + 1) for j in range(N + 1)]
    texts = {f: "level\n1\n" for f in ("load_deflection.csv", "history_outer.csv", "history_inner.csv", "attempts.csv")}
    texts["fields_1.csv"] = ",".join(header) + "\n" + "".join(",".join(repr(v) if isinstance(v, float) else str(v) for v in r) + "\n"
                                                              for r in rows)
    doc = {"schema": schema, "input": {"a": {"value": a, "unit": "m"}, "b": {"value": b, "unit": "m"}, "n_x": N, "n_y": N},
           "levels": [{"level": 1, "accepted": True, "files": {"fields": "fields_1.csv"}}], "files": sorted(texts)}
    if checksums:
        doc["file_sha256"] = {n: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in texts.items()}
    for name, text in texts.items():
        (folder / name).write_bytes(text.encode("utf-8"))
    (folder / "result.json").write_text(json.dumps(doc), encoding="utf-8")
    return rows


SCHEMAS = sorted(vpk.SCHEMAS)


@pytest.mark.parametrize("schema", SCHEMAS)
def test_valid_field_is_read_as_written(tmp_path, schema):  # positive control (control.py «original»)
    synthetic_package(tmp_path, schema)
    pkg = vpk.load(tmp_path)
    d = pkg.fields(1)
    assert d["i"][4, 4] == 4 and d["j"][4, 4] == 4 and d["w"][4, 4] == 44 and vpk.display_values(pkg, 1, "w")[4, 4] == 44e3
    assert np.array_equal(d["x"], np.arange(N + 1) / N) and pkg.accepted and pkg.integrity == vpk.INTEGRITY_LEGACY


@pytest.mark.parametrize("schema", SCHEMAS)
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
    return rows, header


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("case", ["duplicate", "missing", "out_of_range", "not_integer", "coordinate", "text", "unit",
                                  "unknown_column", "required", "node_columns"])
def test_malformed_field_is_refused(tmp_path, schema, case):
    family = vpk.SCHEMAS[schema]
    rows = synthetic_package(tmp_path / "ok", schema)
    header = ["i", "j", "x [m]", "y [m]"] + [f"{n} [{vpk.FIELD_UNITS[family][n]}]" for n in vpk.FIELD_REQUIRED[family]]
    rows, header = _malformed(case, [list(r) for r in rows], header, family)
    synthetic_package(tmp_path / "bad", schema, rows=rows, header=header)
    pkg = vpk.load(tmp_path / "bad")
    with pytest.raises(vpk.PackageError):
        pkg.fields(1)


@pytest.mark.parametrize("schema", SCHEMAS)
def test_checksums_refuse_a_changed_file_and_mark_a_verified_package(tmp_path, schema):
    synthetic_package(tmp_path, schema, checksums=True)
    assert vpk.load(tmp_path).integrity == vpk.INTEGRITY_VERIFIED
    text = (tmp_path / "fields_1.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    text[41], text[42] = text[42], text[41]  # the same reordering as above: a valid order, but not the file that was written
    (tmp_path / "fields_1.csv").write_text("".join(text), encoding="utf-8", newline="")
    with pytest.raises(vpk.PackageError, match="SHA-256"):
        vpk.load(tmp_path)


@pytest.fixture(scope="module")
def real_packages(tmp_path_factory):
    """Real R10 and R12 packages of the CLI (the audit's cases: n = 16, one accepted level)."""
    root = tmp_path_factory.mktemp("vk")
    assert kkvim_main(["run-vk-n1", "--a", "1", "--b", "1", "--t", "0.01", "--E", "2.1e11", "--nu", "0.3", "--bc", "SS-M1",
                       "--q", "2100", "--nx", "16", "--ny", "16", "--out", str(root / "r10")]) == 0
    assert kkvim_main(["run-vk-ilyushin-n1", "--a", "1", "--b", "1", "--t", "0.02", "--sigma-s", "42e6", "--e-s", "0.0002",
                       "--bc", "CC-IMM", "--q", "16800", "--nx", "16", "--ny", "16", "--out", str(root / "r12")]) == 0
    return root


@pytest.mark.parametrize("family", ["r10", "r12"])
def test_real_package_is_verified_and_its_field_unchanged(real_packages, tmp_path, family):
    """Positive control on the writer's own output, and a legacy copy (no checksums) read with the same values, unpromoted."""
    import shutil

    folder = real_packages / family
    pkg = vpk.load(folder)
    assert pkg.integrity == vpk.INTEGRITY_VERIFIED and pkg.accepted
    lv = pkg.field_levels[-1]["level"]
    d = pkg.fields(lv)
    header, rows = vpk.read_csv(folder / pkg.level(lv)["files"]["fields"])
    data = np.array(rows, dtype=float)  # the writer's order is i-major: the plain reshape of the old reader is the reference here
    for k, name in enumerate(header[4:], start=4):
        assert np.array_equal(d[name.split(" [")[0]], data[:, k].reshape(17, 17))
    legacy = tmp_path / "legacy"
    shutil.copytree(folder, legacy)
    doc = json.loads((legacy / "result.json").read_text(encoding="utf-8"))
    del doc["file_sha256"]
    (legacy / "result.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    old = vpk.load(legacy)
    assert old.integrity == vpk.INTEGRITY_LEGACY and old.doc["status"] == pkg.doc["status"]  # read as before, marked unverified
    assert np.array_equal(old.fields(lv)["w"], d["w"]) and "не проверена" in vpk.identity(old)
    assert "проверены по SHA-256" in vpk.identity(pkg)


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
