"""KK-VIM-SAVED-RESULT-PORTABILITY-FIX-01: saved results do not depend on the pow() of the reading platform (QA D-1) and their
digested bytes do not depend on the operating system (QA D-2). Qt-free: runs in the Linux and the Windows CI job.

Inputs of the QA report whose t**3 or a**4 are not correctly rounded by the Windows UCRT pow(): a = 1.271 m, t = 11.85 mm and
23.7 mm, rectangular plates, both load signs. The reading platform is MODELLED by replacing ``kkvim_adapter.powers`` (the
only pow() of the checks) with a correctly rounded pow (exact rational arithmetic) and with values that differ in the last
bits or grossly. This is arithmetic emulation in one process, not an execution on a second platform."""

import io
import json
import math
import shutil
import zipfile
from fractions import Fraction

import numpy as np
import pytest

from kkvim_gui.backend import export, kkvim_adapter, saved_run
from kkvim_gui.backend.request import RunRequest

E, NU = 2.1e11, 0.3
THIS_PLATFORM = kkvim_adapter.powers  # pow() of this process, before any substitution
CASES = {
    "R3_a1271_t01185": dict(a=1.271, b=0.9, t=0.01185, q=500.0, N=1, tol_inf=1e-10, tol_E=1e-8, s_min=3, s_max=100),
    "R3_t0237_neg": dict(a=1.0, b=0.8, t=0.0237, q=-500.0, N=1, tol_inf=1e-10, tol_E=1e-8, s_min=3, s_max=100),
    "R4_a1271_neg": dict(a=1.271, b=1.0, t=0.01185, q=-250.0, N=2, r4_mode="research_fixed", transform="fft", half_steps=4),
    "N46_t0237": dict(a=1.271, b=1.271, t=0.0237, q=500.0, N=4, ssss_research=True, half_steps=3, n=40),
    "CCCC_N1_t01185_neg": dict(a=1.2, b=0.9, t=0.01185, q=-500.0, N=1, supports="CCCC", half_steps=4),
    "CCCC_N2_cert_a1271": dict(a=1.271, b=0.9, t=0.01185, q=500.0, N=2, supports="CCCC", half_steps=3, cert_bits=256,
                               cert_time_limit_s=100.0, cert_memory_limit_mb=900.0),
}


def request(case):
    kw = dict(CASES[case])
    n = kw.pop("n", 16)
    return RunRequest((), kw.pop("a"), kw.pop("b"), kw.pop("t"), E, NU, kw.pop("q"), n, n, kw.pop("N"), **kw)


def correctly_rounded(t, nu, a):
    """t**3, nu**2, a**4 correctly rounded (exact rationals; Fraction -> float rounds to nearest): a conforming pow()."""
    return tuple(float(Fraction(x) ** k) for x, k in ((t, 3), (nu, 2), (a, 4)))


def last_bits_off(t, nu, a):
    """Every pow() value one binary64 step away from this platform's: another libm in the last bit."""
    return tuple(math.nextafter(v, math.inf) for v in THIS_PLATFORM(t, nu, a))


def grossly_off(t, nu, a):
    """Values far from any pow(): the checks of a package of this version must not use the reader's pow() at all."""
    return tuple(2.0 * v for v in THIS_PLATFORM(t, nu, a))


READERS = {"this_platform": None, "correctly_rounded": correctly_rounded, "last_bits_off": last_bits_off,
           "grossly_off": grossly_off}


def reader(monkeypatch, name):
    if READERS[name] is not None:
        monkeypatch.setattr(kkvim_adapter, "powers", READERS[name])


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    root, out = tmp_path_factory.mktemp("portability"), {}
    for case in CASES:
        r = request(case)
        o = kkvim_adapter.execute(r)
        assert o.has_field and o.quantities is not None, (case, o.status)
        export.write_result(o, root / case)
        out[case] = (r, o, root / case)
    return out


def same_result(back, r, o):
    assert np.array_equal(back.w, o.w) and np.array_equal(back.w_bar, o.w_bar)
    assert np.array_equal(back.x, o.x) and np.array_equal(back.y, o.y)
    assert back.request == r and back.status == o.status and back.field_role == o.field_role and back.s == o.s
    assert back.D == o.D and back.quantities["D"] == o.D
    assert (back.certificate or {}).get("summary") == (o.certificate or {}).get("summary")


# --- D-1 ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("reader_name", sorted(READERS))
@pytest.mark.parametrize("case", sorted(CASES))
def test_valid_package_opens_under_any_reader_arithmetic(packages, monkeypatch, case, reader_name):
    r, o, folder = packages[case]
    reader(monkeypatch, reader_name)
    back = saved_run.load(folder)
    same_result(back, r, o)
    assert back.source_integrity["state"] == saved_run.INTEGRITY_VERIFIED
    assert back.quantities == o.quantities  # the writer's values, never the reader's
    arithmetic = back.source_integrity["arithmetic"]
    assert arithmetic == saved_run.ARITHMETIC_SAME if reader_name == "this_platform" else arithmetic
    if reader_name in ("last_bits_off", "grossly_off"):
        assert "другие последние биты" in arithmetic


@pytest.mark.parametrize("case", sorted(CASES))
def test_re_export_on_another_arithmetic_keeps_the_writer_quantities(packages, monkeypatch, tmp_path, case):
    r, o, folder = packages[case]
    reader(monkeypatch, "last_bits_off")
    back = saved_run.load(folder)
    export.write_result(back, tmp_path / "again")
    doc = json.loads((tmp_path / "again" / "manifest.json").read_text(encoding="utf-8"))
    assert doc["binary64_quantities"]["a_fourth"] == o.quantities["a_fourth"]
    monkeypatch.undo()
    same_result(saved_run.load(tmp_path / "again"), r, o)


def test_qa_inputs_are_nontrivial_and_the_legacy_check_is_platform_exact(packages, monkeypatch, tmp_path):
    """The old check (no recorded quantities: pow() of the reader) refuses a valid package exactly where the reader's pow()
    differs from the writer's — the D-1 defect, kept only for folders that record no quantities (owner decision pending)."""
    differing = 0
    for case, (r, o, folder) in packages.items():
        legacy = tmp_path / case
        shutil.copytree(folder, legacy)
        m = json.loads((legacy / "manifest.json").read_text(encoding="utf-8"))
        del m["integrity"], m["binary64_quantities"]
        (legacy / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        assert saved_run.load(legacy).source_integrity["arithmetic"] == saved_run.ARITHMETIC_LOCAL
        here = THIS_PLATFORM(r.t, r.nu, r.a)
        with monkeypatch.context() as mp:
            mp.setattr(kkvim_adapter, "powers", correctly_rounded)
            if here == correctly_rounded(r.t, r.nu, r.a):
                saved_run.load(legacy)
            else:
                differing += 1
                with pytest.raises(saved_run.SavedRunError):
                    saved_run.load(legacy)
    print(f"cases whose pow() here differs from the correctly rounded value: {differing} of {len(packages)}")


# --- corruption is still refused --------------------------------------------------------------------------------------------

def redigest(folder):
    """Recompute every digest of the package (a coordinated change of files and manifest: only the content checks remain)."""
    path = folder / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    paths = {name: folder / name for name in m["integrity"]["files"]}
    m["integrity"] = export.integrity_block(paths, m)
    path.write_text(json.dumps(m), encoding="utf-8")


def set_quantity(folder, key, value):
    path = folder / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    if key == "D":
        m["results"]["D"]["value"] = value
    elif key in ("a", "t"):
        m["input"]["si"][key]["value"] = value
    else:
        m["binary64_quantities"][key] = value
    path.write_text(json.dumps(m), encoding="utf-8")


CHANGES = {"D_plus_1ulp": ("D", lambda q: math.nextafter(q["D"], math.inf)),
           "a_fourth_plus_1ulp": ("a_fourth", lambda q: math.nextafter(q["a_fourth"], math.inf)),
           "t_cubed_minus_1ulp": ("t_cubed", lambda q: math.nextafter(q["t_cubed"], 0.0)),
           "scale_plus_1ulp": ("scale", lambda q: math.nextafter(q["scale"], math.inf)),
           "a_changed": ("a", lambda q: 1.272), "t_changed": ("t", lambda q: 0.0119)}


@pytest.mark.parametrize("coordinated", [False, True], ids=["digest", "content"])
@pytest.mark.parametrize("change", sorted(CHANGES))
@pytest.mark.parametrize("case", ["R3_a1271_t01185", "N46_t0237", "CCCC_N2_cert_a1271"])
def test_changed_quantities_are_refused(packages, monkeypatch, tmp_path, case, change, coordinated):
    r, o, folder = packages[case]
    key, value = CHANGES[change]
    tampered = tmp_path / "t"
    shutil.copytree(folder, tampered)
    set_quantity(tampered, key, value(o.quantities))
    if coordinated:
        redigest(tampered)
    reader(monkeypatch, "correctly_rounded")
    if coordinated and change == "t_changed":
        # t enters D only through t**3: without the reader's pow() nothing ties t to the recorded t_cubed. A plain change is
        # refused by the digest (variant "digest"); a change WITH every digest recomputed is the documented limit of digests
        # in the same folder (QA A14 / A30) and is shown, not hidden: the arithmetic note names t³ as not reproduced here.
        back = saved_run.load(tampered)
        assert "t³" in back.source_integrity["arithmetic"] and "другие последние биты" in back.source_integrity["arithmetic"]
        return
    with pytest.raises(saved_run.SavedRunError):
        saved_run.load(tampered)


@pytest.mark.parametrize("coordinated", [False, True], ids=["digest", "content"])
def test_changed_field_is_refused_under_another_arithmetic(packages, monkeypatch, tmp_path, coordinated):
    r, o, folder = packages["R3_a1271_t01185"]
    tampered = tmp_path / "t"
    shutil.copytree(folder, tampered)
    path = tampered / export.field_file_name(o)
    lines = path.read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if ln.startswith("5,5,"))
    cells = lines[k].split(",")
    cells[5] = repr(math.nextafter(float(cells[5]), math.inf))  # w_bar + 1 ulp at one node
    lines[k] = ",".join(cells)
    path.write_bytes("\n".join(lines).encode("utf-8"))
    if coordinated:
        redigest(tampered)
    reader(monkeypatch, "grossly_off")
    with pytest.raises(saved_run.SavedRunError):
        saved_run.load(tampered)


def test_digests_removed_from_a_new_package_is_refused_not_legacy(packages, tmp_path):
    r, o, folder = packages["CCCC_N1_t01185_neg"]
    case = tmp_path / "c"
    shutil.copytree(folder, case)
    m = json.loads((case / "manifest.json").read_text(encoding="utf-8"))
    del m["integrity"]
    (case / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(saved_run.SavedRunError):
        saved_run.load(case)


# --- D-2: deterministic bytes, byte-preserving transfer ----------------------------------------------------------------------

def test_package_text_files_are_utf8_with_lf_only(packages):
    for case, (_, _, folder) in packages.items():
        for path in folder.iterdir():
            data = path.read_bytes()
            assert b"\r" not in data, (case, path.name)
            data.decode("utf-8")


def test_zip_transfer_preserves_bytes_and_verification(packages, tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for case, (_, _, folder) in packages.items():
            for path in sorted(folder.iterdir()):
                z.write(path, f"{case}/{path.name}")
    with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as z:
        z.extractall(tmp_path / "unpacked")
    for case, (r, o, folder) in packages.items():
        moved = tmp_path / "unpacked" / case
        assert all((moved / p.name).read_bytes() == p.read_bytes() for p in folder.iterdir())
        back = saved_run.load(moved)
        assert back.source_integrity["state"] == saved_run.INTEGRITY_VERIFIED
        same_result(back, r, o)


@pytest.mark.parametrize("name", ["history.csv", "field", "moments"])
def test_text_conversion_in_transfer_is_refused_not_downgraded(packages, tmp_path, name):
    """A copy with CRLF line ends (git autocrlf, FTP ASCII) of a digested file is a changed package: refused with the SHA-256
    message, never opened as legacy."""
    r, o, folder = packages["R3_t0237_neg"]
    case = tmp_path / "crlf"
    shutil.copytree(folder, case)
    path = case / {"field": export.field_file_name(o), "moments": "moments.json"}.get(name, name)
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(saved_run.SavedRunError, match="SHA-256"):
        saved_run.load(case)


def test_manifest_is_checked_by_content_not_by_its_line_ends(packages, tmp_path):
    """manifest.json carries the digests and is checked by its parsed content (manifest_quantities, consistency with the
    files): a CRLF copy with the same content opens; a changed number in it is refused (test_changed_quantities_are_refused)."""
    r, o, folder = packages["R3_t0237_neg"]
    case = tmp_path / "crlf"
    shutil.copytree(folder, case)
    path = case / "manifest.json"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    same_result(saved_run.load(case), r, o)


def test_fresh_quantities_are_the_solver_arithmetic():
    """with_quantities records only values that reproduce the run's own D and field exactly (+ - * / on the pow() values)."""
    for case in ("R3_a1271_t01185", "N46_t0237"):
        r = request(case)
        o = kkvim_adapter.execute(r)
        q = o.quantities
        assert q["D"] == o.D == kkvim_adapter.stiffness_from(r.E, q["t_cubed"], q["nu_squared"])
        assert kkvim_adapter.quantities_problem(q, r.E, r.q, o.w, o.w_bar, o.D) is None
        assert (q["t_cubed"], q["nu_squared"], q["a_fourth"]) == kkvim_adapter.powers(r.t, r.nu, r.a)
