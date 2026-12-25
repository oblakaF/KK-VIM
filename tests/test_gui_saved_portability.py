"""KK-VIM-SAVED-RESULT-PORTABILITY-FIX-01: saved results do not depend on the pow() of the reading platform (QA D-1) and their
digested bytes do not depend on the operating system (QA D-2). Qt-free: runs in the Linux and the Windows CI job.

Inputs of the QA report whose t**3 or a**4 are not correctly rounded by the Windows UCRT pow(): a = 1.271 m, t = 11.85 mm and
23.7 mm, rectangular plates, both load signs. The reading platform is MODELLED by replacing ``kkvim_adapter.powers`` (the
only pow() of the checks) with a correctly rounded pow (exact rational arithmetic) and with values that differ in the last
bits or grossly. This is arithmetic emulation in one process, not an execution on a second platform.

Packages and CLI folders that record no binary64 quantities are checked by the owner's Q-120 criterion: one combination of
the RD/RU bounds of the exact t**3, nu**2, a**4 must reproduce the saved D and the complete field."""

import io
import json
import math
import shutil
import zipfile
from pathlib import Path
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


def as_legacy(folder, target):
    """A copy of ``folder`` as a package of the earlier format: no digests, no binary64 quantities (as written before)."""
    shutil.copytree(folder, target)
    m = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    del m["integrity"], m["binary64_quantities"]
    (target / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return target


def test_qa_inputs_have_non_representable_powers():
    """Platform-independent: the QA inputs are the nontrivial case (t**3 and a**4 are not binary64 numbers: RD < RU)."""
    for kw in CASES.values():
        assert len(kkvim_adapter.power_bounds(kw["t"], 3)) == 2
    assert len(kkvim_adapter.power_bounds(1.271, 4)) == 2 and len(kkvim_adapter.power_bounds(NU, 2)) == 2
    differing = [c for c, kw in CASES.items()
                 if THIS_PLATFORM(kw["t"], NU, kw["a"]) != correctly_rounded(kw["t"], NU, kw["a"])]
    print(f"cases whose pow() here differs from the correctly rounded value: {len(differing)} of {len(CASES)}: {differing}")


@pytest.mark.parametrize("reader_name", sorted(READERS))
@pytest.mark.parametrize("case", sorted(CASES))
def test_legacy_package_opens_under_any_reader_arithmetic(packages, monkeypatch, tmp_path, case, reader_name):
    """Q-120: a package without recorded quantities opens whatever the reader's pow() (the D-1 defect for old packages)."""
    r, o, folder = packages[case]
    legacy = as_legacy(folder, tmp_path / case)
    reader(monkeypatch, reader_name)
    back = saved_run.load(legacy)
    same_result(back, r, o)
    assert back.source_integrity["state"] == saved_run.INTEGRITY_LEGACY
    arithmetic = back.source_integrity["arithmetic"]
    assert "Q-120" in arithmetic and back.quantities["role"] == kkvim_adapter.QUANTITIES_ROLE_ENVELOPE
    assert kkvim_adapter.envelope_problem(back.quantities, r.t, r.nu, r.a) is None
    assert back.quantities["D"] == o.D
    if reader_name == "this_platform":  # the writer's own combination is among the consistent ones
        assert saved_run.ENVELOPE_LOCAL_SAME in arithmetic
    with monkeypatch.context() as mp:  # the combination recorded does not depend on the reader's pow()
        mp.setattr(kkvim_adapter, "powers", THIS_PLATFORM)
        assert saved_run.load(legacy).quantities == back.quantities
    if reader_name == "grossly_off":
        assert "другую комбинацию" in arithmetic


# --- Q-120: the RD/RU envelope ------------------------------------------------------------------------------------------------

BOUND_INPUTS = [(0.01185, 3), (0.0237, 3), (1.271, 4), (0.3, 2), (0.9, 4), (1.2, 4), (0.1, 3), (7.3e-3, 3), (12.5, 4),
                (0.5, 3), (0.25, 2), (2.0, 4), (1.5, 4), (3.0, 3)]


@pytest.mark.parametrize("x, n", BOUND_INPUTS)
def test_power_bounds_are_rd_and_ru_of_the_exact_power(x, n):
    exact = Fraction(x) ** n
    bounds = kkvim_adapter.power_bounds(x, n)
    if Fraction(float(exact)) == exact:  # representable: RD = RU, one value
        assert bounds == (float(exact),)
        return
    rd, ru = bounds
    assert Fraction(rd) < exact < Fraction(ru) and ru == math.nextafter(rd, math.inf)  # adjacent binary64 enclosing it
    nearest = float(exact)
    assert nearest in bounds  # the correctly rounded value is one of them ...
    far_side = math.nextafter(nearest, -math.inf) if nearest == rd else math.nextafter(nearest, math.inf)
    assert far_side not in bounds  # ... its neighbour on the side away from the exact value is not in the envelope


def test_exactly_representable_powers_give_one_combination(tmp_path):
    """t = 1/16, nu = 1/4, a = 2: every power is a binary64 number, the envelope is one combination (the only one admitted)."""
    r = RunRequest((), 2.0, 1.0, 0.0625, E, 0.25, -500.0, 16, 16, 1, tol_inf=1e-10, tol_E=1e-8, s_min=3, s_max=100)
    found = kkvim_adapter.envelope_quantities(r.route, r.t, r.E, r.nu, r.a, r.q)
    assert len(found) == 1 and (found[0]["t_cubed"], found[0]["nu_squared"], found[0]["a_fourth"]) == (0.0625**3, 0.0625, 16.0)
    o = kkvim_adapter.execute(r)
    export.write_result(o, tmp_path / "new")
    back = saved_run.load(as_legacy(tmp_path / "new", tmp_path / "legacy"))
    assert "t³ = точное, ν² = точное, a⁴ = точное" in back.source_integrity["arithmetic"]
    assert "1 из 1" in back.source_integrity["arithmetic"] and back.D == o.D


@pytest.mark.parametrize("case", sorted(CASES))
def test_envelope_has_at_most_eight_combinations(case):
    r = request(case)
    found = kkvim_adapter.envelope_quantities(r.route, r.t, r.E, r.nu, r.a, r.q)
    sizes = [len(kkvim_adapter.power_bounds(x, n)) for x, n in ((r.t, 3), (r.nu, 2), (r.a, 4))]
    assert len(found) == sizes[0] * sizes[1] * sizes[2] <= 8


def rewrite_w_bar(folder, name, w_bar_of):
    """Set column w_bar of every node of the field file to ``w_bar_of(i, j, w)`` (repr: the program's own format)."""
    path = folder / name
    out = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        cells = line.split(",")
        if len(cells) == 6 and cells[0].isdigit():
            cells[5] = repr(float(w_bar_of(int(cells[0]), int(cells[1]), float(cells[4]))))
            line = ",".join(cells)
        out.append(line)
    path.write_bytes("\n".join(out).encode("utf-8"))


def forge_legacy(folder, o, D, w_bar_of):
    """A legacy package as another writer would have saved it: D and w̄ (w unchanged) of another arithmetic."""
    rewrite_w_bar(folder, export.field_file_name(o), w_bar_of)
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    m["results"]["D"]["value"] = D
    ext = m["results"].get("extremum_by_nodes")
    if ext:
        ext["w_bar"]["value"] = float(w_bar_of(ext["i"], ext["j"], ext["w"]["value"]))
    (folder / "manifest.json").write_text(json.dumps(m), encoding="utf-8")


W_BAR_CASES = ["R3_a1271_t01185", "R3_t0237_neg", "R4_a1271_neg", "CCCC_N1_t01185_neg", "CCCC_N2_cert_a1271"]


@pytest.mark.parametrize("case", W_BAR_CASES)
def test_legacy_written_with_another_rd_ru_combination_opens(packages, tmp_path, case):
    """A package of a writer whose faithful pow() gave the other bound: one other combination explains D and every node."""
    r, o, folder = packages[case]
    found = kkvim_adapter.envelope_quantities(r.route, r.t, r.E, r.nu, r.a, r.q)
    other = [c for c in found if c["D"] != o.D]
    assert other, "the QA inputs have a combination with another D"
    c = other[-1]
    legacy = as_legacy(folder, tmp_path / "legacy")
    W = o.w
    forge_legacy(legacy, o, c["D"], lambda i, j, w: W[i, j] * c["D"] / c["scale"])
    back = saved_run.load(legacy)
    assert back.D == c["D"] and back.quantities["D"] == c["D"] and np.array_equal(back.w, o.w)
    assert kkvim_adapter.pair_problem(back.quantities["convention"], back.w, back.w_bar, back.D, back.quantities["scale"]) is None
    assert "другую комбинацию" in back.source_integrity["arithmetic"]


@pytest.mark.parametrize("case", ["R3_a1271_t01185", "CCCC_N1_t01185_neg"])
def test_field_mixing_two_combinations_is_refused(packages, tmp_path, case):
    """Each node alone is explained by some combination, the whole field by none: refused (no per-node selection)."""
    r, o, folder = packages[case]
    found = kkvim_adapter.envelope_quantities(r.route, r.t, r.E, r.nu, r.a, r.q)
    scales = sorted({c["scale"] for c in found if c["D"] == o.D})
    assert len(scales) == 2, scales
    W, half, ny = o.w, o.w.shape[0] // 2, o.w.shape[1]
    lo = any(W[i, j] * o.D / scales[0] != W[i, j] * o.D / scales[1] for i in range(half) for j in range(ny))
    hi = any(W[i, j] * o.D / scales[0] != W[i, j] * o.D / scales[1] for i in range(half, W.shape[0]) for j in range(ny))
    assert lo and hi  # each half alone singles out its own combination
    legacy = as_legacy(folder, tmp_path / "legacy")
    forge_legacy(legacy, o, o.D, lambda i, j, w: W[i, j] * o.D / (scales[0] if i < half else scales[1]))
    with pytest.raises(saved_run.SavedRunError, match="Q-120"):
        saved_run.load(legacy)


def beyond(bounds):
    return math.nextafter(bounds[-1], math.inf)


@pytest.mark.parametrize("power", ["t_cubed", "nu_squared"])
@pytest.mark.parametrize("case", ["R3_a1271_t01185", "CCCC_N1_t01185_neg"])
def test_legacy_D_outside_the_envelope_is_refused(packages, tmp_path, case, power):
    """D (and w̄ consistent with it) of a power beyond RU (the first steps that change D): no combination reproduces it."""
    r, o, folder = packages[case]
    t3, nu2 = o.quantities["t_cubed"], o.quantities["nu_squared"]
    if power == "t_cubed":
        t3 = beyond(kkvim_adapter.power_bounds(r.t, 3))
    else:
        nu2 = beyond(kkvim_adapter.power_bounds(r.nu, 2))
    inside = {c["D"] for c in kkvim_adapter.envelope_quantities(r.route, r.t, r.E, r.nu, r.a, r.q)}
    D = kkvim_adapter.stiffness_from(r.E, t3, nu2)
    for _ in range(64):  # one step of nu**2 can vanish in the rounding of D: go on beyond RU until D leaves the envelope
        if D not in inside:
            break
        t3, nu2 = (math.nextafter(t3, math.inf), nu2) if power == "t_cubed" else (t3, math.nextafter(nu2, math.inf))
        D = kkvim_adapter.stiffness_from(r.E, t3, nu2)
    assert D not in inside
    S, W = o.quantities["scale"], o.w
    legacy = as_legacy(folder, tmp_path / "legacy")
    forge_legacy(legacy, o, D, lambda i, j, w: W[i, j] * D / S)
    with pytest.raises(saved_run.SavedRunError, match="Q-120"):
        saved_run.load(legacy)


@pytest.mark.parametrize("power", ["t_cubed", "nu_squared", "a_fourth"])
@pytest.mark.parametrize("case", ["R3_a1271_t01185", "R4_a1271_neg", "CCCC_N2_cert_a1271"])
def test_new_package_with_a_power_outside_the_envelope_is_refused(packages, tmp_path, case, power):
    """Recorded quantities consistent among themselves and with the field (all digests recomputed) but one power beyond RU of
    the exact power of the recorded input: refused (the quantities do not represent this calculation)."""
    r, o, folder = packages[case]
    q = dict(o.quantities)
    x, n = {"t_cubed": (r.t, 3), "nu_squared": (r.nu, 2), "a_fourth": (r.a, 4)}[power]
    q[power] = beyond(kkvim_adapter.power_bounds(x, n))
    q["D"] = kkvim_adapter.stiffness_from(r.E, q["t_cubed"], q["nu_squared"])
    q["scale"] = kkvim_adapter.scale_from(q["convention"], r.q, q["a_fourth"], q["D"])
    tampered = tmp_path / "t"
    shutil.copytree(folder, tampered)
    W = o.w
    rewrite_w_bar(tampered, export.field_file_name(o), lambda i, j, w: W[i, j] * q["D"] / q["scale"])
    m = json.loads((tampered / "manifest.json").read_text(encoding="utf-8"))
    m["binary64_quantities"] = q
    m["results"]["D"]["value"] = q["D"]
    ext = m["results"].get("extremum_by_nodes")
    if ext:
        ext["w_bar"]["value"] = float(W[ext["i"], ext["j"]] * q["D"] / q["scale"])
    (tampered / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    redigest(tampered)
    with pytest.raises(saved_run.SavedRunError, match="Q-120"):
        saved_run.load(tampered)


@pytest.mark.parametrize("case", sorted(CASES))
def test_re_export_of_a_legacy_package_keeps_the_original_values(packages, monkeypatch, tmp_path, case):
    """Legacy -> open (Q-120 combination) -> save: the field, request, status and certificate are the original ones, the
    recorded quantities are the combination found (marked as reconstructed), and the new package opens on another reader."""
    r, o, folder = packages[case]
    back = saved_run.load(as_legacy(folder, tmp_path / "legacy"))
    export.write_result(back, tmp_path / "again")
    doc = json.loads((tmp_path / "again" / "manifest.json").read_text(encoding="utf-8"))
    assert doc["binary64_quantities"] == back.quantities
    assert doc["binary64_quantities"]["role"] == kkvim_adapter.QUANTITIES_ROLE_ENVELOPE
    reader(monkeypatch, "grossly_off")
    again = saved_run.load(tmp_path / "again")
    same_result(again, r, o)
    assert again.source_integrity["state"] == saved_run.INTEGRITY_VERIFIED and again.quantities == back.quantities


# --- CLI folders (no recorded quantities: Q-120) --------------------------------------------------------------------------

CLI_PLATE = dict(a=1.271, b=0.9, t=0.01185, E=E, nu=NU, q=-500.0)
CLI_RUNS = {"run": ("run", [], 12), "run_ssss_n2": ("run-ssss", ["--N", "2", "--half-steps", "2"], 12),
            "run_ssss_n4": ("run-ssss", ["--N", "4", "--half-steps", "2", "--research-only", "--b", "1.271"], 40),
            "run_cccc_n1": ("run-cccc-n1", ["--half-steps", "3"], 12)}


@pytest.fixture(scope="module")
def cli_folders(tmp_path_factory):
    from kkvim import cli

    root, out = tmp_path_factory.mktemp("cli"), {}
    for name, (command, extra, n) in CLI_RUNS.items():
        args = [command, *extra] + [a for k, v in CLI_PLATE.items() if f"--{k}" not in extra for a in (f"--{k}", repr(v))]
        folder = root / name
        cli.main(args + ["--nx", str(n), "--ny", str(n), "--out", str(folder)])
        assert json.loads((folder / "result.json").read_text(encoding="utf-8")).get("field"), name
        out[name] = folder
    return out


def set_cli_D(folder, D):
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if isinstance(doc.get("D"), dict):
        doc["D"]["value"] = D
    else:
        doc["D"] = D
    (folder / "result.json").write_text(json.dumps(doc), encoding="utf-8")
    return doc


@pytest.mark.parametrize("reader_name", sorted(READERS))
@pytest.mark.parametrize("name", sorted(CLI_RUNS))
def test_cli_folder_opens_under_any_reader_arithmetic(cli_folders, monkeypatch, name, reader_name):
    here = saved_run.load(cli_folders[name])
    reader(monkeypatch, reader_name)
    back = saved_run.load(cli_folders[name])
    assert back.source_integrity["state"] == saved_run.INTEGRITY_CLI and "Q-120" in back.source_integrity["arithmetic"]
    assert np.array_equal(back.w, here.w) and np.array_equal(back.w_bar, here.w_bar) and back.D == here.D
    assert back.request == here.request and back.status == here.status and back.quantities == here.quantities


@pytest.mark.parametrize("name", sorted(CLI_RUNS))
def test_cli_folder_with_D_outside_the_envelope_is_refused(cli_folders, tmp_path, name):
    here = saved_run.load(cli_folders[name])
    folder = tmp_path / name
    shutil.copytree(cli_folders[name], folder)
    Ds = {c["D"] for c in kkvim_adapter.envelope_quantities(here.route, CLI_PLATE["t"], E, NU, CLI_PLATE["a"], CLI_PLATE["q"],
                                                             name == "run_ssss_n2")}
    D = math.nextafter(max(Ds), math.inf)
    assert D not in Ds
    set_cli_D(folder, D)
    with pytest.raises(saved_run.SavedRunError, match="Q-120"):
        saved_run.load(folder)


def test_cli_folder_of_another_rd_ru_writer_opens(cli_folders, tmp_path):
    here = saved_run.load(cli_folders["run"])
    folder = tmp_path / "run"
    shutil.copytree(cli_folders["run"], folder)
    found = kkvim_adapter.envelope_quantities(here.route, CLI_PLATE["t"], E, NU, CLI_PLATE["a"], CLI_PLATE["q"])
    c = next(c for c in reversed(found) if c["D"] != here.D)
    doc = set_cli_D(folder, c["D"])
    W = here.w
    rewrite_w_bar(folder, Path(doc["field"]["file"]).name, lambda i, j, w: W[i, j] * c["D"] / c["scale"])
    back = saved_run.load(folder)
    assert back.D == c["D"] and np.array_equal(back.w, here.w) and "другую комбинацию" in back.source_integrity["arithmetic"]
    assert back.source_integrity["state"] == saved_run.INTEGRITY_CLI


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
    elif key in ("a", "t", "nu", "E"):
        m["input"]["si"][key]["value"] = value
    else:
        m["binary64_quantities"][key] = value
    path.write_text(json.dumps(m), encoding="utf-8")


CHANGES = {"D_plus_1ulp": ("D", lambda q: math.nextafter(q["D"], math.inf)),
           "a_fourth_plus_1ulp": ("a_fourth", lambda q: math.nextafter(q["a_fourth"], math.inf)),
           "t_cubed_minus_1ulp": ("t_cubed", lambda q: math.nextafter(q["t_cubed"], 0.0)),
           "scale_plus_1ulp": ("scale", lambda q: math.nextafter(q["scale"], math.inf)),
           "a_changed": ("a", lambda q: 1.272), "t_changed": ("t", lambda q: 0.0119),
           "nu_changed": ("nu", lambda q: 0.31), "E_changed": ("E", lambda q: 2.0e11)}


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
    # t and nu enter D only through t**3 and nu**2: a change with every digest recomputed is refused by Q-120 (the recorded
    # power is not RD/RU of the exact power of the new input), not by a pow() of the reader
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


def test_removed_quantities_with_the_digest_kept_are_refused(packages, monkeypatch, tmp_path):
    """QA portability N-1 (I3/I4): only ``binary64_quantities`` removed, ``integrity.manifest_quantities`` kept, E, q and D doubled
    consistently (w and w_bar unchanged, the file digests still match). Before the fix the digest was skipped without the block
    and the package opened as verified by Q-120. The digest covers that block, so the removal is refused; a package whose
    writer recorded no quantities (digest over ``binary64_quantities: null``) still opens."""
    r, o, folder = packages["R3_a1271_t01185"]
    reader(monkeypatch, "this_platform")
    tampered = tmp_path / "t"
    shutil.copytree(folder, tampered)
    path = tampered / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    del m["binary64_quantities"]
    for key in ("E", "q"):
        m["input"]["si"][key]["value"] *= 2.0
    m["results"]["D"]["value"] *= 2.0  # exact in binary64: the doubled D is that of the doubled E under the same powers
    assert "manifest_quantities" in m["integrity"]
    path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(saved_run.SavedRunError, match="SHA-256 не совпадает"):
        saved_run.load(tampered)
    # the legitimate format without quantities: the writer's digest over binary64_quantities = null
    legit = tmp_path / "legit"
    shutil.copytree(folder, legit)
    path = legit / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    del m["binary64_quantities"]
    m["integrity"]["manifest_quantities"] = export.canonical_sha256(export.quantity_subject(m))
    path.write_text(json.dumps(m), encoding="utf-8")
    back = saved_run.load(legit)
    assert back.source_integrity["state"] == saved_run.INTEGRITY_VERIFIED
    assert np.array_equal(back.w, o.w) and back.D == o.D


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
        assert kkvim_adapter.envelope_problem(q, r.t, r.nu, r.a) is None
