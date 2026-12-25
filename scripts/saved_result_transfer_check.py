"""Real cross-platform check of saved GUI packages (KK-VIM-SAVED-RESULT-PORTABILITY-FIX-01; QA D-1, D-2).

Step 1, on platform A:   python scripts/saved_result_transfer_check.py write OUT_DIR
    computes the packages of the portability matrix (the inputs of the QA report: a = 1.271 m, t = 11.85 / 23.7 mm, both load
    signs, R3, R4, SSSS N = 4, CCCC N = 1, certified CCCC N = 2), writes them and OUT_DIR/packages.zip (byte-preserving) with
    OUT_DIR/expected.json (SHA-256 of every file, the field digest, statuses, request, quantities, the pow() values of A).
Step 2: copy packages.zip and expected.json to platform B as BINARY files (no text conversion).
Step 3, on platform B:   python scripts/saved_result_transfer_check.py read packages.zip expected.json
    extracts to a temporary folder, compares every byte with expected.json, opens each package with saved_run.load and checks
    the field, request, status, role, certificate summary and quantities; reports whether B's pow() agrees with A's.
    Also in the archive: every package as the earlier format wrote it (CASE__legacy: no digests, no quantities) and CLI
    folders of the same inputs (cli_*): both are checked by the Q-120 RD/RU criterion on B, and the combination B finds
    must be the one A found (it does not depend on the reader's pow()).
Exit 0 only if every package passes. Repeat in the reverse direction. This script runs real executions; the arithmetic
emulation of tests/test_gui_saved_portability.py is not a substitute for it."""

import hashlib
import json
import platform
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from kkvim_gui.backend import export, kkvim_adapter, saved_run
from kkvim_gui.backend.request import RunRequest

E, NU = 2.1e11, 0.3
MATRIX = {
    "R3_a1271_t01185": dict(a=1.271, b=0.9, t=0.01185, q=500.0, N=1, tol_inf=1e-10, tol_E=1e-8, s_min=3, s_max=100),
    "R3_t0237_neg": dict(a=1.0, b=0.8, t=0.0237, q=-500.0, N=1, tol_inf=1e-10, tol_E=1e-8, s_min=3, s_max=100),
    "R4_a1271_neg": dict(a=1.271, b=1.0, t=0.01185, q=-250.0, N=2, r4_mode="research_fixed", transform="fft", half_steps=4),
    "N46_t0237": dict(a=1.271, b=1.271, t=0.0237, q=500.0, N=4, ssss_research=True, half_steps=3, n=40),
    "CCCC_N1_t01185_neg": dict(a=1.2, b=0.9, t=0.01185, q=-500.0, N=1, supports="CCCC", half_steps=4),
    "CCCC_N2_cert_a1271": dict(a=1.271, b=0.9, t=0.01185, q=500.0, N=2, supports="CCCC", half_steps=3, cert_bits=256,
                               cert_time_limit_s=100.0, cert_memory_limit_mb=900.0),
}


CLI_PLATE = dict(a=1.271, b=0.9, t=0.01185, E=E, nu=NU, q=-500.0)
CLI_RUNS = {"cli_run": ["run", "--nx", "12", "--ny", "12"],
            "cli_run_ssss_n2": ["run-ssss", "--N", "2", "--half-steps", "2", "--nx", "12", "--ny", "12"],
            "cli_run_cccc_n1": ["run-cccc-n1", "--half-steps", "3", "--nx", "12", "--ny", "12"]}
INTEGRITY = {"": saved_run.INTEGRITY_VERIFIED, "__legacy": saved_run.INTEGRITY_LEGACY, "cli": saved_run.INTEGRITY_CLI}


def kind_of(name):
    return "cli" if name.startswith("cli_") else ("__legacy" if name.endswith("__legacy") else "")


def as_legacy(folder: Path, target: Path):
    """The package as the earlier format wrote it: no digests, no binary64 quantities."""
    shutil.copytree(folder, target)
    m = json.loads((target / "manifest.json").read_bytes().decode("utf-8"))
    del m["integrity"], m["binary64_quantities"]
    (target / "manifest.json").write_bytes(export.json_text(m).encode("utf-8"))


def request(case):
    kw = dict(MATRIX[case])
    n = kw.pop("n", 16)
    return RunRequest((), kw.pop("a"), kw.pop("b"), kw.pop("t"), E, NU, kw.pop("q"), n, n, kw.pop("N"), **kw)


def digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def environment():
    return {"platform": platform.platform(), "python": sys.version, "machine": platform.machine(),
            "libc": platform.libc_ver(), "numpy": np.__version__}


def summary(o):
    return {"status": o.status, "field_role": o.field_role, "s": o.s, "D": o.D, "w_sha256": digest(o.w),
            "w_bar_sha256": digest(o.w_bar), "request": o.request.as_dict(), "quantities": o.quantities,
            "certificate": (o.certificate or {}).get("summary")}


def write(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=False)
    expected = {"writer": environment(), "packages": {}}
    for case in MATRIX:
        r = request(case)
        o = kkvim_adapter.execute(r)
        paths = export.write_result(o, out / "packages" / case)
        expected["packages"][case] = {**summary(o), "pow_here": list(kkvim_adapter.powers(r.t, r.nu, r.a)),
                                      "files": {p.name: export.sha256_file(p) for p in paths.values()}}
        print("written", case, o.status, o.field_role)
        legacy = out / "packages" / f"{case}__legacy"
        as_legacy(out / "packages" / case, legacy)
        back = saved_run.load(legacy)
        expected["packages"][legacy.name] = {**summary(back), "pow_here": expected["packages"][case]["pow_here"],
                                             "files": {p.name: export.sha256_file(p) for p in legacy.iterdir()}}
    from kkvim import cli
    for name, args in CLI_RUNS.items():
        folder = out / "packages" / name
        cli.main(args + [a for k, v in CLI_PLATE.items() for a in (f"--{k}", repr(v))] + ["--out", str(folder)])
        back = saved_run.load(folder)
        expected["packages"][name] = {**summary(back), "pow_here": list(kkvim_adapter.powers(CLI_PLATE["t"], NU, CLI_PLATE["a"])),
                                      "files": {p.name: export.sha256_file(p) for p in folder.iterdir()}}
        print("written", name, back.status, back.field_role)
    with zipfile.ZipFile(out / "packages.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted((out / "packages").rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(out / "packages").as_posix())
    (out / "expected.json").write_bytes(json.dumps(expected, indent=1, sort_keys=True).encode("utf-8"))
    print("zip:", out / "packages.zip", "sha256", export.sha256_file(out / "packages.zip"))
    return 0


def read(archive: Path, expected_path: Path) -> int:
    expected = json.loads(expected_path.read_bytes().decode("utf-8"))
    reader, failures = environment(), 0
    print("writer:", expected["writer"]["platform"], "| reader:", reader["platform"])
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        for case, want in expected["packages"].items():
            folder = Path(tmp) / case
            problems = [f"{name}: bytes differ" for name, sha in want["files"].items()
                        if export.sha256_file(folder / name) != sha]
            try:
                o = saved_run.load(folder)
                got = summary(o)
                for key in ("status", "field_role", "s", "D", "w_sha256", "w_bar_sha256", "request", "quantities", "certificate"):
                    if json.loads(json.dumps(got[key])) != want[key]:
                        problems.append(f"{key} differs")
                if o.source_integrity["state"] != INTEGRITY[kind_of(case)]:
                    problems.append(f"integrity {o.source_integrity['state']}")
                arithmetic = o.source_integrity["arithmetic"]
            except saved_run.SavedRunError as exc:
                problems.append(f"refused: {exc}")
                arithmetic = ""
            if kind_of(case) == "cli":
                pow_same = list(kkvim_adapter.powers(CLI_PLATE["t"], NU, CLI_PLATE["a"])) == want["pow_here"]
            else:
                r = request(case.removesuffix("__legacy"))
                pow_same = list(kkvim_adapter.powers(r.t, r.nu, r.a)) == want["pow_here"]
            failures += bool(problems)
            print("PASS" if not problems else "FAIL", case, "| pow() of reader = writer:", pow_same, "|", arithmetic,
                  *(f"\n    {p}" for p in problems))
    print("OVERALL", "PASS" if not failures else f"FAIL ({failures})")
    return 0 if not failures else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "write":
        sys.exit(write(Path(sys.argv[2])))
    if len(sys.argv) == 4 and sys.argv[1] == "read":
        sys.exit(read(Path(sys.argv[2]), Path(sys.argv[3])))
    print(__doc__)
    sys.exit(2)
