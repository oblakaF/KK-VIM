"""``python -m kkvim run-vk-n1`` (R10, D-073): package contract, GN-9, exit codes. A non-zero exit code is never a PASS."""

import json
import re
import subprocess
import sys

BASE = ["--a", "1", "--b", "1", "--t", "0.01", "--E", "2.1e11", "--nu", "0.3", "--nx", "32", "--ny", "32"]


def kkvim(*args):
    return subprocess.run([sys.executable, "-I", "-m", "kkvim", "run-vk-n1", *args], capture_output=True, text=True, encoding="utf-8")


def test_package_and_gn9(tmp_path):
    out = tmp_path / "ss"
    p = kkvim(*BASE, "--bc", "SS-M1", "--q-bar", "25", "250", "--out", str(out))
    assert p.returncode == 0, p.stderr
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert doc["schema"] == "kkvim.cli.r10_vk/2" and doc["application_status"] == "RESEARCH / NOT_QUALIFIED" and doc["decision"] == "D-073"
    bc = doc["model"]["boundary"]
    assert bc["label"] == "SS-M1" and "u_t = c_e = const" in bc["membrane"] and "F_nn = 0" in bc["membrane"]
    assert [lv["status"] for lv in doc["levels"]] == ["CONVERGED", "CONVERGED"]
    pol = doc["numerical_policy"]
    assert pol["tau_out"]["status"].startswith("PROPOSED_RESEARCH") and pol["n_max"]["status"].startswith("ENGINEERING_DEFAULT")
    assert sorted(doc["files"]) == sorted(p.name for p in out.iterdir() if p.name not in ("result.json", "integrity.json"))
    for name in list(doc["files"]) + ["result.json"]:
        assert not re.search(r"\b(SSSS|CCCC)\b(?!-)", (out / name).read_text(encoding="utf-8")), name
    lv = doc["levels"][1]
    assert abs(lv["w_centre_over_t"] - lv["w_bar_centre"]) <= 1e-12 * lv["w_bar_centre"]
    assert lv["edge_checks"]["w_edge_max_abs"] == 0.0 and lv["edge_checks"]["F_edge_max_abs"] == 0.0


def test_user_supplied_and_protective_exit(tmp_path):
    out = tmp_path / "cc"
    p = kkvim(*BASE, "--bc", "CC-M2", "--q-bar", "25", "--n-max", "2", "--out", str(out))
    assert p.returncode == 6
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert doc["levels"][0]["status"] == "MAX_OUTER" and doc["levels"][0]["role_of_field"] == "diagnostic"
    assert doc["numerical_policy"]["n_max"]["status"].startswith("USER_SUPPLIED")
    assert (out / "fields_diagnostic_1.csv").is_file() and not (out / "fields_1.csv").exists()


def test_refusals(tmp_path):
    out = tmp_path / "x"
    out.mkdir()
    (out / "a").write_text("x")
    p = kkvim(*BASE, "--bc", "SS-M1", "--q-bar", "25", "--out", str(out))
    assert p.returncode == 2 and "R10 не перезаписывает" in p.stderr and "R11" not in p.stderr, p.stderr
    assert sorted(x.name for x in out.iterdir()) == ["a"] and (out / "a").read_text() == "x"
    assert kkvim(*BASE, "--bc", "SS-M1", "--q-bar", "25", "--linearisation", "MMNK_LEVEL_START", "--no-subdivision",
                 "--out", str(tmp_path / "y")).returncode == 2
    assert kkvim(*BASE, "--bc", "SSSS", "--q-bar", "25", "--out", str(tmp_path / "z")).returncode == 2
    p = kkvim(*BASE[:-4], "--nx", "32", "--ny", "32", "--bc", "SS-M1", "--q-bar", "250", "25", "--out", str(tmp_path / "w"))
    assert p.returncode == 3 and not (tmp_path / "w").exists()
