"""R11 (D-071): ``python -m kkvim run-nonlinear-cccc-n1`` — files, statuses, exit codes, saving, the unchanged linear commands."""

import csv
import json
import subprocess
import sys

import pytest

from kkvim import cli, cli_nonlinear

T, SS, ES = 0.02, 4.2e7, 2e-4  # E_0 = 210 GPa; q_bar = q a^4 / (E_0 t^4) = q / 33600 Pa at a = 1 m
QB = SS / ES * T**4
BASE = ["run-nonlinear-cccc-n1", "--a", "1", "--b", "1", "--t", repr(T), "--sigma-s", repr(SS), "--e-s", repr(ES), "--nx", "16", "--ny", "16"]


def run(tmp_path, name, q, *extra):
    out = tmp_path / name
    code = cli.main(BASE + ["--q", *[repr(x * QB) for x in q], "--out", str(out), *extra])
    return code, out


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def test_complete_loading_package(tmp_path):
    code, out = run(tmp_path, "ok", (0.5, 1.0, 2.0))
    assert code == 0
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert doc["schema"] == cli_nonlinear.SCHEMA and doc["application_status"] == "RESEARCH / NOT_QUALIFIED"
    assert doc["status"] == "COMPLETED_ALL_LEVELS" and doc["levels_accepted"] == 3 and doc["decision"] == "D-071"
    assert doc["nonlinear"]["model"] == "ILY-INC-EXP" and doc["nonlinear"]["c_J"] == pytest.approx(4 / 3)
    assert doc["numerical_policy"]["tau_out"]["status"].startswith("PROPOSED")
    assert doc["numerical_policy"]["tau_res"]["status"].startswith("NOT_SET")
    names = set(doc["files"]) | {"result.json"}
    assert names == {p.name for p in out.iterdir()}
    for k in (1, 2, 3):
        assert {f"factors_{k}.csv", f"field_{k}.csv", f"nonlinear_fields_{k}.csv", f"stiffness_cells_{k}.csv"} <= names
    ld = rows(out / "load_deflection.csv")
    assert [r["status"] for r in ld] == ["STOP_CRITERIA_MET"] * 3
    assert [float(r["q_bar [1]"]) for r in ld] == pytest.approx([0.5, 1.0, 2.0], rel=1e-14)
    w = [float(r["w_centre [m]"]) for r in ld]
    assert w[0] < w[1] < w[2] and w[2] / w[0] > 4.0  # softening: more than proportional
    level = doc["levels"][0]
    assert float(ld[0]["w_centre [m]"]) == level["w_centre"]  # repr round trip
    assert level["checks"]["stress_intensity_identity"] <= 1e-13 and level["checks"]["moment_from_stresses_Mx"] <= 1e-12
    fields = rows(out / "nonlinear_fields_1.csv")
    assert len(fields) == 17 * 17 and "sigma_i_bottom [Pa]" in fields[0] and "J [N·m]" in fields[0]
    assert len(rows(out / "history_outer.csv")) == sum(lv["n"] for lv in doc["levels"])
    assert len(rows(out / "history_inner.csv")) == sum(lv["half_steps"] for lv in doc["levels"])
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]  # no partial folder left


def test_protective_stop_keeps_diagnostic_files_and_stops_loading(tmp_path):
    code, out = run(tmp_path, "stop", (1.0, 2.0, 3.0), "--n-max", "4")
    assert code == cli_nonlinear.EXIT_PROTECTIVE_STOP
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert doc["status"] == "STOPPED_AT_LEVEL" and doc["levels"][0]["status"] == "MAX_OUTER" and len(doc["not_run"]) == 2
    assert doc["levels"][0]["role"] == "diagnostic" and not doc["levels"][0]["accepted"]
    assert doc["numerical_policy"]["n_max"]["status"].startswith("USER_SUPPLIED")
    assert (out / "field_diagnostic_1.csv").is_file() and not (out / "field_1.csv").exists()
    assert "DIAGNOSTIC" in (out / "nonlinear_fields_diagnostic_1.csv").read_text(encoding="utf-8").splitlines()[0]


def test_refusals_and_existing_folder(tmp_path, capsys):
    code, out = run(tmp_path, "bad", (2.0, 1.0))
    assert code == cli.EXIT_SOLVER_ERROR and not out.exists()
    code, out = run(tmp_path, "dom", (1.0,), "--rho-max", "1.5")
    assert code == cli.EXIT_USAGE and not out.exists()
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x.txt").write_text("keep", encoding="utf-8")
    capsys.readouterr()
    code, out = run(tmp_path, "full", (1.0,))
    assert code == cli.EXIT_USAGE and (out / "x.txt").read_text(encoding="utf-8") == "keep" and len(list(out.iterdir())) == 1
    assert "R11 не перезаписывает" in capsys.readouterr().err
    (tmp_path / "empty").mkdir()
    code, out = run(tmp_path, "empty", (1.0,))
    assert code == 0 and (out / "result.json").is_file()
    code = cli.main(BASE[:4] + ["2"] + BASE[5:] + ["--q", "1000", "--out", str(tmp_path / "ratio")])
    assert code == 0
    code = cli.main(BASE[:4] + ["6"] + BASE[5:] + ["--q", "1000", "--out", str(tmp_path / "out_of_domain")])
    assert code == cli.EXIT_USAGE and not (tmp_path / "out_of_domain").exists()


def test_no_linear_moments_flag_and_linear_commands_unchanged(tmp_path):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(BASE + ["--q", "1", "--out", str(tmp_path / "m"), "--moments"])
    for command in ("run", "run-ssss", "run-cccc-n1", "run-cccc-n23", "run-cccc-n46"):
        assert "--moments" in cli.build_parser()._subparsers._group_actions[0].choices[command].format_help()


def test_progress_lines_in_a_separate_process(tmp_path):
    out = tmp_path / "proc"
    proc = subprocess.run([sys.executable, "-I", "-m", "kkvim", *BASE, "--q", repr(QB), "--out", str(out), "--progress"],
                          capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert proc.returncode == 0, proc.stderr
    events = [json.loads(line[len(cli_nonlinear.PROGRESS_PREFIX):]) for line in proc.stdout.splitlines()
              if line.startswith(cli_nonlinear.PROGRESS_PREFIX)]
    assert events[0]["event"] == "level_start" and events[-1]["event"] == "level_end" and any(e["event"] == "outer" for e in events)
    assert (out / "result.json").is_file()
