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


# --- KK-VIM-GUI-UNIFIED-COMPARISON-INTEGRATION-01: zero load (QA M-1) and package validation (QA M-2) -------------------

@pytest.mark.parametrize("supports", ["SSSS", "CCCC"])
def test_zero_load_gives_the_zero_field_and_an_undefined_beta(supports):
    out = fw.compute(request(supports, q=0.0, m=8))
    assert out["state"] == "ok", out["reason"]
    res = out["result"]
    assert res["w_centre_m"] == 0.0 and all(v == 0.0 for row in res["field_m"] for v in row)  # K w = 0 exactly
    assert res["beta_a"] is None and "undefined" in res["beta_reason"]
    assert out["checks"]["total_load_rel_err"] is None  # normalized by the load: not reported for q = 0
    rec = fem_job.fem_record(fem_job.parse_output(json.dumps(out), out["inputs"]))
    assert rec["state"] == fem_job.OK and rec["beta_a"] is None and rec["beta_reason"]
    assert fw.compute(request(supports, q=1000.0, m=8))["result"]["beta_reason"] == ""


def _saved(tmp_path, q=1000.0):
    sent = request("CCCC", q=q, m=8)
    rec = fem_job.fem_record(fem_job.parse_output(json.dumps(fw.compute(sent)), sent))
    return fem_job.save_package(rec, tmp_path / "pkg")


def _edit_manifest(folder, change):
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_zero_load_package_reopens(tmp_path):
    back = fem_job.load_package(_saved(tmp_path, q=0.0))
    assert back["w_centre_m"] == 0.0 and back["beta_a"] is None


@pytest.mark.parametrize("change", [
    lambda m: m.pop("files_sha256"),  # no digests: never accepted as "nothing to check"
    lambda m: m["files_sha256"].pop("arrays.npz"),  # a partial list
    lambda m: m.update(files_sha256={}),
    lambda m: m["record"].update(w_centre_m=m["record"]["w_centre_m"] * 10),  # a saved value changed
    lambda m: m["record"].update(beta_a=m["record"]["beta_a"] * 1.000001),
    lambda m: m["record"].update(D=m["record"]["D"] * 2),
    lambda m: m["record"]["w_max_abs_vertex"].update(w_m=1.0),
    lambda m: m["record"]["element_extrema"]["Mx"].update(value=0.5),
    lambda m: m["record"]["inputs"].update(m_x=10),
    lambda m: m["record"].update(state="error"),
    lambda m: m.update(record=None),
])
def test_inconsistent_package_is_refused(tmp_path, change):
    folder = _saved(tmp_path)
    fem_job.load_package(folder)  # unchanged: opens
    _edit_manifest(folder, change)
    with pytest.raises(fem_job.PackageError):
        fem_job.load_package(folder)


def test_damaged_files_are_refused(tmp_path):
    folder = _saved(tmp_path)
    (folder / "manifest.json").write_text("{\"format\": \"kkvim-fem-pack", encoding="utf-8")
    with pytest.raises(fem_job.PackageError):
        fem_job.load_package(folder)
    folder = _saved(tmp_path / "b")
    (folder / "element_values.csv").unlink()
    with pytest.raises(fem_job.PackageError):
        fem_job.load_package(folder)


def test_arrays_and_digest_replaced_together_are_still_checked_against_the_manifest(tmp_path):
    """A consistent-looking package whose field was replaced (digest updated) is refused by the value check."""
    import hashlib

    import numpy as np

    folder = _saved(tmp_path)
    with np.load(folder / "arrays.npz") as data:
        arrays = {k: np.array(data[k]) for k in data.files}
    arrays["field"] = arrays["field"] * 2
    np.savez(folder / "arrays.npz", **arrays)
    _edit_manifest(folder, lambda m: m["files_sha256"].update(
        {"arrays.npz": hashlib.sha256((folder / "arrays.npz").read_bytes()).hexdigest()}))
    with pytest.raises(fem_job.PackageError):
        fem_job.load_package(folder)
