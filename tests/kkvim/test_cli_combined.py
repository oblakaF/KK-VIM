"""``python -m kkvim run-vk-ilyushin-n1`` (R12, D-074): package contract, statuses, exit codes. A non-zero exit code is never a PASS."""

import json
import re
import subprocess
import sys

BASE = ["--a", "1", "--b", "1", "--t", "0.02", "--sigma-s", "4.2e7", "--e-s", "8e-4", "--nx", "10", "--ny", "10"]


def kkvim(*args):
    return subprocess.run([sys.executable, "-I", "-m", "kkvim", "run-vk-ilyushin-n1", *args], capture_output=True, text=True, encoding="utf-8",
                          check=False)


def test_package_contract(tmp_path):
    out = tmp_path / "cc"
    p = kkvim(*BASE, "--bc", "CC-IMM", "--q-bar", "1", "5", "--out", str(out))
    assert p.returncode == 0, p.stderr
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert doc["schema"] == "kkvim.cli.r12_combined/2" and doc["decision"] == "D-074" and doc["application_status"] == "RESEARCH / NOT_QUALIFIED"
    m = doc["model"]
    assert m["boundary"]["label"] == "CC-IMM" and m["boundary"]["membrane"].startswith("u = 0, v = 0") and "CC-M2" in m["boundary"]["not_to_identify_with"]
    assert {k: v["kind"] for k, v in m["descent_conditions"].items() if isinstance(v, dict)}["C5"] == "runtime"
    pol = doc["numerical_policy"]
    assert pol["tau_out"]["status"].startswith("PROPOSED_RESEARCH") and pol["c_round"]["status"].startswith("ENGINEERING_DEFAULT")
    assert [lv["status"] for lv in doc["levels"]] == ["CONVERGED", "CONVERGED"]
    assert any("C2b" in h for h in doc["retained_history"]) and "H-R12-1" in doc["open_questions"]
    assert sorted(doc["files"]) == sorted(p.name for p in out.iterdir() if p.name not in ("result.json", "integrity.json"))
    for name in list(doc["files"]) + ["result.json"]:
        assert not re.search(r"\b(SSSS|CCCC)\b(?!-)", (out / name).read_text(encoding="utf-8")), name
    lv = doc["levels"][1]
    assert lv["files"]["gauss"] == "gauss_2.csv" and abs(lv["w_centre_over_t"] - lv["diagnostics"]["w_bar_centre"]) <= 1e-12 * lv["w_centre_over_t"]
    header = (out / "fields_2.csv").read_text(encoding="utf-8").splitlines()
    header = next(line for line in header if not line.startswith("#"))
    for col in ("w [m]", "u [m]", "Nx [N/m]", "Mx [N]", "e_i_max [1]", "Es_over_E0_min [1]", "sigma_i_bottom [Pa]"):
        assert col in header


def test_existing_folder_is_kept_and_the_message_names_r12(tmp_path):
    out = tmp_path / "full"
    out.mkdir()
    (out / "a").write_text("x")
    p = kkvim(*BASE, "--bc", "CC-IMM", "--q-bar", "1", "--out", str(out))
    assert p.returncode == 2 and "R12 не перезаписывает" in p.stderr and "R11" not in p.stderr, p.stderr
    assert sorted(x.name for x in out.iterdir()) == ["a"] and (out / "a").read_text() == "x"


def test_protective_and_refusals(tmp_path):
    out = tmp_path / "p"
    p = kkvim(*BASE, "--bc", "CC-IMM", "--q-bar", "5", "--n-max", "2", "--out", str(out))
    assert p.returncode == 6
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert doc["levels"][0]["status"] == "MAX_OUTER" and doc["levels"][0]["role_of_field"] == "diagnostic"
    assert (out / "fields_diagnostic_1.csv").is_file() and doc["numerical_policy"]["n_max"]["status"].startswith("USER_SUPPLIED")
    assert kkvim(*BASE, "--bc", "CC-M2", "--q-bar", "5", "--out", str(tmp_path / "x")).returncode == 2
    p = kkvim(*BASE, "--bc", "CC-IMM", "--q-bar", "5", "1", "--out", str(tmp_path / "y"))
    assert p.returncode == 3 and not (tmp_path / "y").exists()
