"""R8/R9 (D-072): solver vs the independent references and vs the existing Kirchhoff solvers. Not a qualification.

Tolerances fixed before the comparison: the same discrete problem assembled twice must agree to the rounding of the sparse solve
(1e-11 relative); printed reviewed values to half a unit of the last digit; refinement behaviour is checked as observed
second order (error ratio in [3, 5] per halving), the thin limit by the decrease of the distance to Kirchhoff under refinement.
"""

import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from kkvim.shear import kkvim_system as ks
from kkvim.shear import run as sr
from kkvim.shear.energy import Discretization
from kkvim_reference import shear_full2d, shear_navier, shear_ritz


def disc(theory, bc, nx, ny=None, t=0.1, b=1.0):
    return Discretization(theory, bc, nx, ny or nx, 1.0, b, t, 1.0, 0.3, 5 / 6 if theory == "fsdt" else None, 1.0)


@pytest.mark.parametrize("theory,bc", [("fsdt", "SSH"), ("fsdt", "CC"), ("tsdt", "SSH"), ("tsdt", "CC")])
def test_same_discrete_problem_twice(theory, bc):
    d = disc(theory, bc, 24, 20, b=1.3)
    w = d.grid(spla.spsolve(d.K.tocsc(), d.F), "w") * d.const["D"]
    r = shear_full2d.full2d(theory, bc, 24, 20, 1.0, 1.3, 0.1, 1.0, 0.3, 1.0, 5 / 6)
    assert np.abs(w - r["w_bar_field"]).max() <= 1e-11 * np.abs(w).max()


def test_tsdt_cc_2d_rv89_d6():
    """rv89 [D6] scheme B, a/t = 10: 1.5503167e-3, 1.5123653e-3, 1.5020139e-3 (n = 32, 64, 128)."""
    for n, v in ((32, 1.5503167e-3), (64, 1.5123653e-3), (128, 1.5020139e-3)):
        assert abs(shear_full2d.full2d("tsdt", "CC", n, n, 1, 1, 0.1, 1, 0.3, 1)["w_bar_centre"] - v) <= 5e-11


@pytest.mark.parametrize("theory", ["fsdt", "tsdt"])
def test_second_order_against_navier_ssh(theory):
    ref = shear_navier.solve(theory, t=0.1)["w_bar"]
    err = [abs(shear_full2d.full2d(theory, "SSH", n, n, 1, 1, 0.1, 1, 0.3, 1)["w_bar_centre"] - ref) for n in (16, 32, 64)]
    assert 3.0 <= err[0] / err[1] <= 5.0 and 3.0 <= err[1] / err[2] <= 5.0


def test_fsdt_cc_second_order_against_ritz():
    ref = shear_ritz.converged_cc("fsdt", t=0.1)["w_bar"]
    err = [abs(shear_full2d.full2d("fsdt", "CC", n, n, 1, 1, 0.1, 1, 0.3, 1)["w_bar_centre"] - ref) for n in (16, 32, 64)]
    assert 3.0 <= err[0] / err[1] <= 5.0 and 3.0 <= err[1] / err[2] <= 5.0


def test_kkvim_n1_close_to_2d_and_energy_above():
    for theory, bc in (("fsdt", "SSH"), ("tsdt", "CC")):
        d = disc(theory, bc, 32)
        o = ks.run(d, ks.Settings(N=1, s_max=20))
        u2 = spla.spsolve(d.K.tocsc(), d.F)
        e2, _ = d.energy_terms(u2)
        assert o.history[-1]["Pi"] >= e2 - o.history[-1]["delta_eval"]
        rel = abs(o.history[-1]["w_centre"] / d.grid(u2, "w")[16, 16] - 1)
        assert rel < 0.02  # the N = 1 method error of the reviewed checks (rv89 [D1]: 1.4e-3 FSDT SSH, 1.8e-3 TSDT CC)


def test_compare_package(tmp_path):
    res = sr.run(sr.Request("fsdt", 1.0, 1.0, 0.1, 2.1e11, 0.3, 1e4, "SSH", 16, 16))
    from kkvim import cli_shear
    files = cli_shear.package(type("A", (), {})(), ["run-fsdt"], res)
    out = tmp_path / "pkg"
    cli_shear.save(out, files)
    p = subprocess.run([sys.executable, "-I", "-m", "kkvim_reference.shear_full2d", "--package", str(out), "--out", str(tmp_path / "r.json")],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    r = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert r["full2d"]["residual"] < 1e-10
    assert abs(r["separation"]["kkvim_error"]) < 1e-2 and r["three_d"]["w_bar_centre"] is not None
    assert r["separation"]["model_error"] == pytest.approx(0.0057, abs=5e-4)  # OD-R8-5: +0.56 % at a/t = 10


def _kirchhoff_centre(tmp_path, bc, n, t):
    out = tmp_path / f"k_{bc}_{n}"
    out.parent.mkdir(parents=True, exist_ok=True)
    common = ["--a", "1", "--b", "1", "--t", repr(t), "--E", "2.1e11", "--nu", "0.3", "--q", "1e4", "--nx", str(n), "--ny", str(n), "--out", str(out)]
    cmd = ["run"] + common if bc == "SSH" else ["run-cccc-n1"] + common + ["--half-steps", "8"]  # D-061 domain: 1..8 half-steps
    p = subprocess.run([sys.executable, "-I", "-m", "kkvim"] + cmd, capture_output=True, text=True, encoding="utf-8")
    assert p.returncode in (0, 1), p.stderr
    name = next(f for f in ("field.csv", "field_research.csv", "field_diagnostic.csv") if (out / f).exists())
    with open(out / name, encoding="utf-8") as f:
        rows = [r for r in csv.reader(line for line in f if not line.startswith("#"))]
    header = rows[0]
    iw = next(i for i, h in enumerate(header) if h.startswith("w ") or h == "w" or h.startswith("w ["))
    for r in rows[1:]:
        if int(r[0]) == n // 2 and int(r[1]) == n // 2:
            return float(r[iw])
    raise AssertionError("centre not found")


@pytest.mark.parametrize("bc", ["SSH", "CC"])
def test_thin_limit_against_existing_kirchhoff_solver(tmp_path, bc):
    """t/a = 1e-3: R8 and R9 KK-VIM N = 1 against the accepted Kirchhoff KK-VIM N = 1 (run / run-cccc-n1) of the same grid.
    The schemes (and the number of half-steps: 20 vs 8 for CCCC, D-061) differ, so the ratio is not 1 on a grid; it must approach 1 under refinement (no locking)."""
    t = 1e-3
    for theory in ("fsdt", "tsdt"):
        dist = []
        for n in (16, 32):
            wk = _kirchhoff_centre(tmp_path / theory, bc, n, t)
            r = sr.run(sr.Request(theory, 1.0, 1.0, t, 2.1e11, 0.3, 1e4, bc, n, n))
            dist.append(abs(r.doc["result"]["w_centre"] / wk - 1))
        assert dist[1] < dist[0]
