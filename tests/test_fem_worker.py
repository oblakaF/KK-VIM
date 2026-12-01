"""The live independent FEM (kkvim_fem_worker, scikit-fem Morley) and its GUI backend, without Qt (GUI-VIM-N16-COMPARISON-01).

Checked: the stored FEM benchmark is reproduced by the same forms on the same mesh; boundary DOFs (SSSS: w only, CCCC: w and
dw/dn); exact linearity in q; mesh integrity; energy of exactly representable quadratics; the moment sign convention of
R6; refusals; the process contract; package save/reopen with SHA-256; the CLI; the worker never loads kkvim or
kkvim_reference. No accuracy threshold against the analytical references is asserted (none is approved).
"""

import json
import subprocess
import sys

import pytest

pytest.importorskip("skfem")

import kkvim_fem_worker as fw  # noqa: E402
from kkvim_gui.backend import fem_job  # noqa: E402

PLATE = {"a": 1.0, "b": 1.0, "t": 0.01, "E": 2.1e11, "nu": 0.3}


def request(supports="CCCC", q=1000.0, m=16, **over):
    return fem_job.worker_input(supports, {**PLATE, **over}, q, m, m)


def test_stored_fem_benchmark_is_reproduced_by_the_same_forms():
    out = fw.compute(request("CCCC", m=16))
    assert out["state"] == "ok", out["reason"]
    stored = {kind: beta for kind, _, _, beta in fem_job.stored_references(out["inputs"])}
    assert "FEM_stored" in stored and "published" in stored
    assert out["result"]["beta_a"] == pytest.approx(stored["FEM_stored"], rel=1e-12)  # D-025: round-off, not bitwise


def test_boundary_dofs_mesh_and_energy():
    c = fw.compute(request("CCCC", m=8))
    s = fw.compute(request("SSSS", m=8))
    for out in (c, s):
        ch = out["checks"]
        assert ch["all_finite"] and ch["mesh_nondegenerate"] and ch["mesh_euler_characteristic"] == 1
        assert ch["mesh_area_rel_err"] < 1e-12 and ch["total_load_rel_err"] < 1e-12
        assert all(ch[f"energy_{k}_rel_err"] < 1e-8 for k in ("x2", "xy", "y2"))
        assert out["mesh"]["triangles"] == 2 * 8 * 8 and out["mesh"]["vertices"] == 81
    assert c["boundary"]["constrained_w"] == 32 and c["boundary"]["constrained_w_n"] == 32 and c["boundary"]["free_boundary_w_n"] == 0
    assert s["boundary"]["constrained_w"] == 32 and s["boundary"]["constrained_w_n"] == 0 and s["boundary"]["free_boundary_w_n"] == 32
    assert c["checks"]["boundary_w_dofs_zero"] and c["checks"]["boundary_wn_dofs_zero"]
    assert s["checks"]["boundary_w_dofs_zero"] and not s["checks"]["boundary_wn_dofs_zero"]  # SSSS: slopes free (M_n = 0 natural)


def test_linear_in_the_load_and_moment_convention():
    one = fw.compute(request("SSSS", q=1000.0, m=16))
    two = fw.compute(request("SSSS", q=2000.0, m=16))
    assert two["result"]["w_centre_m"] == pytest.approx(2 * one["result"]["w_centre_m"], rel=1e-12)
    assert two["result"]["beta_a"] == pytest.approx(one["result"]["beta_a"], rel=1e-12)
    rec = fem_job.fem_record(one)
    mx = rec["arrays"]["recovered_Mx"]
    assert mx[8, 8] > 0  # L-107: M_x = -D(w_xx + nu w_yy) > 0 at the centre of a plate loaded by q > 0 (w > 0 downward)
    sx = rec["arrays"]["element_sigma_x_bottom"]
    assert (sx * rec["arrays"]["element_Mx"] >= 0).all()  # bottom surface z = +t/2: sigma_x has the sign of M_x
    assert rec["w_centre_m"] > 0 and rec["arrays"]["field"].shape == (17, 17)


def test_refusals_and_odd_mesh():
    assert fw.compute(request("SCSC"))["state"] == "rejected"
    assert fw.compute(request(nu=0.5))["state"] == "rejected"
    assert fw.compute(fem_job.worker_input("CCCC", PLATE, 1000.0, 300, 300))["state"] == "out_of_scope"
    assert fw.compute({"contract": "other"})["state"] == "rejected"
    odd = fw.compute(fem_job.worker_input("CCCC", PLATE, 1000.0, 7, 7))
    assert odd["state"] == "ok" and odd["result"]["w_centre_m"] is None and "not a mesh vertex" in odd["result"]["centre_reason"]


def test_contract_package_and_tampering(tmp_path):
    sent = request("CCCC", m=8)
    text = json.dumps(fw.compute(sent))
    assert fem_job.parse_output(text, sent)["state"] == "ok"
    assert fem_job.parse_output(text, {**sent, "q": 2000.0})["state"] == fem_job.FAILED  # an answer for other inputs
    rec = fem_job.fem_record(fem_job.parse_output(text, sent))
    folder = fem_job.save_package(rec, tmp_path / "pkg")
    assert fem_job.is_package(folder)
    back = fem_job.load_package(folder)
    assert back["beta_a"] == rec["beta_a"] and (back["arrays"]["field"] == rec["arrays"]["field"]).all()
    (folder / "w_vertex.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(fem_job.PackageError):
        fem_job.load_package(folder)


def test_process_cli_and_independence(tmp_path):
    job = fem_job.FEMJob(request("SSSS", m=8))
    record = None
    for _ in range(600):
        record = job.poll()
        if record is not None:
            break
        import time

        time.sleep(0.1)
    assert record is not None and record["state"] == "ok" and record["timing"]["wall_s"] > record["timing"]["worker_s"] > 0
    probe = ("import sys, json, kkvim_fem_worker as f; "
             "r = f.compute({'contract': f.CONTRACT, 'supports': 'CCCC', 'a': 1.0, 'b': 2.0, 't': 0.01, 'E': 2.1e11, 'nu': 0.3, "
             "'q': 1000.0, 'm_x': 8, 'm_y': 8}); "
             "print(json.dumps([r['state'], sorted(m for m in sys.modules if m.split('.')[0] in ('kkvim', 'kkvim_reference', 'kkvim_gui'))]))")
    out = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=True)
    state, loaded = json.loads(out.stdout.strip().splitlines()[-1])
    assert state == "ok" and loaded == []
    cli = subprocess.run([sys.executable, "-I", "-m", "kkvim_fem_worker", "--supports", "CCCC", "--a", "1", "--b", "1", "--t", "0.01",
                          "--E", "2.1e11", "--nu", "0.3", "--q", "1000", "--mesh", "8", "8", "--out", str(tmp_path / "a.json")],
                         capture_output=True, text=True)
    assert cli.returncode == 0 and json.loads(cli.stdout)["state"] == "ok"
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))["result"]["field_m"]
