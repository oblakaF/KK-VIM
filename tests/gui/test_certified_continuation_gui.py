"""The certified CCCC continuation of D-075 in the GUI (KK-VIM-UNIFIED-CERTIFIED-APPLICATION-01; D-077).

What is checked here is only the connection: the GUI passes the request and the engineering parameters of the certificate
(D-075.2) to the unchanged production solver, copies its result and its certificate record, keeps the solver's statuses
and failure semantics, and never lets a run that is not completed as requested become a point of a comparison curve.
The certificate itself is the solver's (verified by QA D075_PRODUCTION_QA_PASS); nothing of it is recomputed here.
"""

import json

import numpy as np
import pytest

from kkvim import cccc_n23, cccc_n46
from kkvim_gui.backend import export, kkvim_adapter, saved_run
from kkvim_gui.backend.request import RunRequest
from kkvim_gui.model import project_file
from kkvim_gui.model.setup_state import SetupState, to_config, to_request


def req(N, K, n=12, **changes):
    return RunRequest(entered=(), a=1.0, b=1.0, t=0.01, E=210e9, nu=0.3, q=1000.0, n_x=n, n_y=n, N=N, supports="CCCC",
                      half_steps=K, **changes)


@pytest.fixture(scope="module")
def certified_n2():
    r = req(2, 3)
    return r, kkvim_adapter.execute(r)


def test_certified_run_is_the_solvers_result_with_its_certificate(certified_n2):
    r, o = certified_n2
    assert r.certified and o.solver == "CCCC-N23" and o.status == cccc_n23.COMPLETED_FIXED_HALF_STEPS and o.s == 3
    assert o.field_role == "research" and o.requested_completed and o.stop_kind == "none"
    assert o.decisions == ("D-063", "D-065", "D-075", "D-077") and o.mark == "RESEARCH_ONLY / PROVISIONAL / NOT_QUALIFIED"
    # the same call with the production defaults gives the same field bit for bit: the GUI copies, never changes
    direct = cccc_n23.run_cccc_n23_physical(r.a, r.b, r.t, r.E, r.nu, r.q, r.n_x, r.n_y, 2, 3,
                                            certificate=cccc_n23.CertificateSettings())
    assert np.array_equal(o.w, direct.field()) and not o.w.flags.writeable
    cert = o.certificate
    assert cert["document"]["outcome"] == "CERTIFIED" and cert["document"]["certified_rows"] == 3
    assert cert["document"]["settings"]["bits"] == cccc_n23.CertificateSettings().bits
    assert cert["summary"]["certificate_s"] is not None and cert["summary"]["binary64_s_total"] > 0  # timed separately
    p = dict(o.parameters)
    assert p["certificate_bits_P"] == 2000 and p["certificate_time_limit_s"] == 3600.0 and p["certificate_memory_limit_mb"] == 4096.0
    assert p["certificate_parameters"].startswith("по умолчанию")
    row3 = o.history[2]
    assert row3["s"] == 3 and row3["e3_passed"] is True and row3["cert_verdict"] == "CERTIFIED"
    assert any(n.startswith("Сертификат D-075: CERTIFIED") for n in o.notes)
    assert any("s = 3…32 только по сертификату" in t for t in o.limitations)
    assert not any("s ≥ 3 не исполняется" in t for t in o.limitations)


def test_uncertified_run_keeps_only_a_diagnostic_field():
    o = kkvim_adapter.execute(req(2, 8, cert_bits=120))  # P too small for s = 6: E-2 not established (the solver decides)
    assert o.status == cccc_n23.STOPPED_RANK_GUARD_UNCERTIFIED and o.stop_kind == "not_met"
    assert o.field_role == "diagnostic" and not o.requested_completed and o.s < 8
    s = o.certificate["summary"]
    assert s["outcome"] != "CERTIFIED" and s["certified_rows"] < s["rows"] and s["failure_kind"] is None
    assert dict(o.parameters)["certificate_parameters"].startswith("заданы пользователем")


@pytest.mark.parametrize("changes, kind", [({"cert_bits": 32}, "INSUFFICIENT_PRECISION"),
                                           ({"cert_time_limit_s": 1e-9}, "TIME_LIMIT")])
def test_execution_failure_of_the_certificate_is_an_error_with_a_diagnostic_field(changes, kind):
    o = kkvim_adapter.execute(req(4, 6, n=12, **changes))
    assert o.solver == "CCCC-N46" and o.status == cccc_n46.CERTIFICATE_EXECUTION_FAILURE
    assert o.is_error and o.field_role == "diagnostic" and not o.requested_completed
    assert o.certificate["summary"]["failure_kind"] == kind and o.certificate["document"]["outcome"] == "EXECUTION_FAILURE"
    assert "Отказ исполнения сертификата" in o.stop_text
    # the solver's rank_guard_rule of N = 4-6 is copied unchanged; the GUI explains its stale clause about s >= 3
    assert dict(o.parameters)["rank_guard_rule"] == cccc_n46.RANK_GUARD_RULE and kkvim_adapter.N46_RULE_NOTE in o.notes


def test_grid_above_32_keeps_the_solvers_stop_before_s_2():
    o = kkvim_adapter.execute(req(3, 4, n=40))
    assert o.status == cccc_n23.STOPPED_RANK_GUARD_UNCERTIFIED and o.s == 1 and o.field_role == "diagnostic"
    assert o.certificate["document"] is None and o.certificate["summary"]["outcome"] == "NOT_REACHED"


def test_formal_problems_and_the_domain_are_refused_before_a_run():
    assert any("D-075.5" in p for p in kkvim_adapter.check_request(req(2, 33)))
    assert any("P должно быть" in p for p in kkvim_adapter.check_request(req(2, 3, cert_bits=0)))
    assert any("предел памяти" in p for p in kkvim_adapter.check_request(req(5, 3, cert_memory_limit_mb=-1.0)))
    assert any("NOT_EXECUTED_OUTSIDE_DOMAIN" in p for p in kkvim_adapter.check_request(req(5, 3, n=10)))  # 2N + 1 > 10
    assert kkvim_adapter.check_request(req(2, 2, cert_bits=0)) == []  # K <= 2: no certificate, its parameters are not used


def test_k_up_to_2_is_unchanged():
    o = kkvim_adapter.execute(req(2, 2))
    assert o.certificate is None and o.decisions == ("D-063", "D-065")
    assert not any(k.startswith("certificate") for k, _ in o.parameters)
    assert "cert_verdict" not in [c.key for c in o.columns]


def test_saved_package_and_reopening_keep_the_certificate(certified_n2, tmp_path):
    _, o = certified_n2
    paths = export.write_result(o, tmp_path / "pkg")
    doc = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert doc["schema_version"] == 2 and doc["sequence_certificate"]["document"]["outcome"] == "CERTIFIED"
    assert doc["input"]["method"] == {"half_steps": 3, "cert_bits": None, "cert_time_limit_s": None, "cert_memory_limit_mb": None}
    back = saved_run.load(tmp_path / "pkg")
    assert back.status == o.status and back.field_role == "research" and back.certificate["summary"] == o.certificate["summary"]
    assert np.array_equal(back.w, o.w)


def test_failed_package_reopens_as_diagnostic(tmp_path):
    o = kkvim_adapter.execute(req(2, 4, cert_bits=32))
    export.write_result(o, tmp_path / "f")
    back = saved_run.load(tmp_path / "f")
    assert back.status == cccc_n23.CERTIFICATE_EXECUTION_FAILURE and back.field_role == "diagnostic" and back.is_error
    assert back.certificate["summary"]["failure_kind"] == "INSUFFICIENT_PRECISION"


def test_cli_folder_of_a_certified_run_reopens(tmp_path):
    from kkvim.cli import main as kkvim_main

    out = tmp_path / "cli"
    code = kkvim_main(["run-cccc-n23", "--a", "1", "--b", "1", "--t", "0.01", "--E", "210e9", "--nu", "0.3", "--q", "1000", "--N", "2",
                       "--nx", "12", "--ny", "12", "--half-steps", "3", "--out", str(out)])
    assert code == 0
    back = saved_run.load(out)
    assert back.field_role == "research" and back.certificate["summary"]["outcome"] == "CERTIFIED"
    assert any(n.startswith("Сертификат D-075 (сохранён): CERTIFIED") for n in back.notes)


def test_project_records_only_non_default_certificate_parameters(tmp_path):
    base = SetupState().with_choice(supports="CCCC").with_choice(N=6).with_text("n_x", "16").with_text("n_y", "16")
    k32 = base.with_choice(cccc_half_steps=32)
    doc = json.loads(project_file.dumps(k32, "p"))
    assert "certificate" not in doc["setup"] and doc["setup"]["cccc_half_steps"] == 32
    assert doc["run_config"]["method"]["certificate"] == {"bits": 2000, "time_limit_s": 3600.0, "memory_limit_mb": 4096.0}
    assert project_file.loads(json.dumps(doc)).state == k32
    custom = k32.with_choice(cert_bits=3000, cert_time_limit_s=60.0)
    path = tmp_path / "c.kkv"
    project_file.write(path, custom)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["setup"]["certificate"] == {"bits": 3000, "time_limit_s": 60.0, "memory_limit_mb": 4096.0}
    assert project_file.read(path).state == custom and to_request(custom).cert_bits == 3000
    assert "certificate" not in to_config(base)["method"]  # K = 1: nothing of the certificate is recorded (earlier files unchanged)
    doc["setup"]["certificate"]["bits"] = 0
    with pytest.raises(project_file.ProjectError):
        project_file.loads(json.dumps(doc))
