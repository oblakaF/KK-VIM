"""R8/R9 (D-072): the commands run-fsdt and run-tsdt — package, exit codes, refusals, progress, saved values, existing commands."""

import json
import subprocess
import sys

import numpy as np
import pytest

from kkvim import cli

BASE = ["--a", "1", "--b", "1", "--t", "0.1", "--E", "2.1e11", "--nu", "0.3", "--q", "1e4", "--nx", "16", "--ny", "16"]


def run(args):
    p = subprocess.run([sys.executable, "-I", "-m", "kkvim"] + args, capture_output=True, text=True, encoding="utf-8")
    return p.returncode, p.stdout, p.stderr


@pytest.mark.parametrize("command,bc", [("run-fsdt", "SSH"), ("run-tsdt", "CC")])
def test_package_and_values(tmp_path, command, bc):
    out = tmp_path / "pkg"
    code, so, se = run([command] + BASE + ["--bc", bc, "--out", str(out), "--progress"])
    assert code == 1, se  # MAX_HALFSTEPS: the stopping tolerances are NOT_SET
    events = [json.loads(line.split(" ", 1)[1]) for line in so.splitlines() if line.startswith("KKVIM-PROGRESS ")]
    assert [e["s"] for e in events if e["phase"] == "main"] == list(range(1, 21))
    assert (len([e for e in events if e["phase"] == "second_grid"]) == 20) == (command == "run-tsdt")
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert set(doc["files"]) == {"result.json", "history.csv", "fields.npz", "factors.npz", "field_values.csv"}
    assert doc["status"] == "MAX_HALFSTEPS" and doc["application_status"] == "RESEARCH_ONLY / NOT_QUALIFIED" and doc["decision"] == "D-072"
    with np.load(out / "fields.npz") as z:
        w = z["w"]
        assert w[8, 8] == doc["result"]["w_centre"]
        assert z["profile_sigma_x"].shape == (17, 17, 21)
    with np.load(out / "factors.npz") as f:
        # factors are dimensionless (w' = w E / (q a), a = 1); w = 0 on the edges for SSH and CC
        assert np.abs(f["X_w"] @ f["Y_w"].T * 1e4 / 2.1e11 - w[1:-1, 1:-1]).max() <= 4e-16 * np.abs(w).max()
    if command == "run-tsdt":
        assert "DISCRETIZATION_ERROR_ESTIMATE" in doc["warnings"] and doc["second_grid"]["nx"] == 32
        assert "kappa2" not in doc["input"]
    else:
        assert doc["input"]["kappa2"]["value"] == 5 / 6 and doc["numerical_policy"]["kappa2"]["status"] == "REVIEWED_DEFAULT"
    lines = (out / "history.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# RESEARCH_ONLY") and len(lines) == 2 + 20 * (2 if command == "run-tsdt" else 1)


def test_converged_with_user_tolerances_exit_0(tmp_path):
    code, _, se = run(["run-fsdt"] + BASE + ["--bc", "SSH", "--eps-E", "1e-10", "--eps-w", "1e-8", "--s-max", "60", "--out", str(tmp_path / "c")])
    assert code == 0, se
    doc = json.loads((tmp_path / "c" / "result.json").read_text(encoding="utf-8"))
    assert doc["status"] == "CONVERGED" and doc["numerical_policy"]["eps_E"]["status"] == "USER_SUPPLIED"


def test_protective_status_saves_no_numbers(tmp_path):
    out = tmp_path / "e"
    code, _, se = run(["run-fsdt"] + BASE + ["--bc", "CC", "--tau-solve", "1e-30", "--out", str(out)])
    assert code == 6
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert doc["status"] == "ERROR_SOLVE_ACCURACY" and doc["result"] is None
    assert sorted(p.name for p in out.iterdir()) == ["history.csv", "result.json"]


def test_refusals(tmp_path):
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    assert run(["run-fsdt"] + BASE + ["--bc", "SSH", "--out", str(tmp_path / "full")])[0] == cli.EXIT_USAGE
    assert run(["run-fsdt"] + BASE + ["--bc", "SSS", "--out", str(tmp_path / "a")])[0] == cli.EXIT_USAGE  # argparse choice
    assert run(["run-tsdt"] + BASE + ["--bc", "SSH", "--kappa2", "0.8", "--out", str(tmp_path / "b")])[0] == cli.EXIT_USAGE
    code, _, se = run(["run-fsdt"] + BASE + ["--bc", "SSH", "--N", "2", "--out", str(tmp_path / "c")])
    assert code == 3 and "standard mode" in se
    code, _, _ = run(["run-tsdt"] + BASE[:-4] + ["--nx", "15", "--ny", "16", "--bc", "SSH", "--out", str(tmp_path / "d")])
    assert code == 3
    assert run(["run-fsdt"] + BASE + ["--bc", "SSH", "--moments", "--out", str(tmp_path / "m")])[0] == cli.EXIT_USAGE
    assert not any((tmp_path / n).exists() for n in ("a", "b", "c", "d", "m"))
    assert not list(tmp_path.glob(".*kkvim-partial*"))


def test_existing_commands_unchanged():
    choices = cli.build_parser()._subparsers._group_actions[0].choices
    for name in ("run", "run-ssss", "run-cccc-n1", "run-cccc-n23", "run-cccc-n46", "moments"):
        assert name in choices
    assert "--moments" in choices["run"].format_help() and "--moments" not in choices["run-fsdt"].format_help()
