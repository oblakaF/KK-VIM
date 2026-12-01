"""Published R10 benchmarks and the comparison rule fixed BEFORE the comparison (D-073, OD-R10-10; R10r 6.2, 6.4). No kkvim import.

Data (numbers verified against the page images by the Reviewer, R10r 1, BENCH_VERIFY):
- Zhang 2024 (L-061), Table 6, square, nu = 0.3, w_c/h at q_s = q0 Lx^4/(E h^4):
  SSSS-1 (N_n = N_ns = 0; = the membrane condition M2 for SS bending: SS-M2) and SSSS-2 (N_n = 0, u_s = 0; = SS-M1 only for a
  doubly symmetric problem, R10r 3.1);
- Zhang 2024, Table 5: SSSS-3 (u_n = u_s = 0, IMM), two values used by the Literature package (displacement form only);
- Levy TN 847 (L-052), Table 5: CC-NRM (u_n = 0, parallel displacement free), nu = 0.316, author's accuracy "< 2 percent"
  (observation, R10r R10-14), two values used by the Literature package;
- L-109 Tables 1, 3, 13 (group's later work): observation only (nu not stated; R10r 6.4).

Rule for Zhang (the Literature's prospective rule, unchanged; R10r 6.2): |dw| <= max(0.5 unit of the last printed digit, 5e-5 w).
The FAIL of SSSS-2 at q = 360 and 500 is a retained historical observation (Q-R10-3): it is reported, never re-tuned.
Levy: the author's accuracy 2 % is an observation, not a pass criterion here.

    python -m kkvim_reference.vk_benchmarks --out FILE.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

from kkvim_reference.vk_displacement import Displacement
from kkvim_reference.vk_galerkin import Galerkin

ZHANG_Q = (9, 25, 50, 80, 120, 170, 250, 360, 500)
ZHANG_T6 = {"SS-M2": ("SSSS-1", ("0.38837", "0.95255", "1.5609", "2.0765", "2.5976", "3.1135", "3.7739", "4.5008", "5.2546")),
            "SS-M1": ("SSSS-2", ("0.37590", "0.84527", "1.2905", "1.6469", "1.9955", "2.3317", "2.7516", "3.2037", "3.6648"))}
ZHANG_T5_SSSS3 = ((25.0, "0.66899"), (200.0, "1.6406"))
LEVY_847_T5 = ((63.4, 0.695), (402.0, 1.902))
L109 = (("L-109 табл. 1, ГУ (2), VIM1", "SS-M1", 70.0, 1.5225), ("L-109 табл. 1, ГУ (2), VIM1 + ABSM", "SS-M1", 70.0, 1.537),
        ("L-109 табл. 3, ГУ (4), VIM1", "CC-M2", 120.0, 1.3106), ("L-109 табл. 13, BGM N = 5", "SS-M1", 30.0, 0.9485))
RETAINED_FAIL = {("SS-M1", 360), ("SS-M1", 500)}   # Q-R10-3, R10r 6.2


def tolerance(text):
    value = float(text)
    decimals = len(text.split(".")[1])
    return max(0.5 * 10.0 ** (-decimals), 5e-5 * value)


def zhang_table6(K=14):
    rows = []
    for boundary, (label, values) in ZHANG_T6.items():
        ref = Galerkin(K, 1.0, 0.3, boundary).solve([float(q) for q in ZHANG_Q])
        for q, r, text in zip(ZHANG_Q, ref, values):
            d = r["w_bar_centre"] - float(text)
            tol = tolerance(text)
            rows.append({"boundary": boundary, "zhang": label, "q_bar": q, "published": text, "reference": r["w_bar_centre"],
                         "difference": d, "tolerance": tol, "verdict": "PASS" if abs(d) <= tol else "FAIL",
                         "retained_historical_fail": (boundary, q) in RETAINED_FAIL, "reference_status": r["status"]})
    return rows


def displacement_cases(K=12):
    rows = []
    out = Displacement(K, 1.0, 0.3, "SS", "IMM").solve([q for q, _ in ZHANG_T5_SSSS3])
    for (q, text), r in zip(ZHANG_T5_SSSS3, out):
        d = r["w_bar_centre"] - float(text)
        rows.append({"case": "SS-IMM vs Zhang SSSS-3 (табл. 5)", "q_bar": q, "published": text, "reference": r["w_bar_centre"],
                     "difference": d, "tolerance": tolerance(text), "verdict": "PASS" if abs(d) <= tolerance(text) else "FAIL",
                     "reference_status": r["status"]})
    out = Displacement(K, 1.0, 0.316, "CC", "NRM").solve([q for q, _ in LEVY_847_T5])
    for (q, value), r in zip(LEVY_847_T5, out):
        rows.append({"case": "CC-NRM vs Levy TN 847 (табл. 5, ν = 0,316)", "q_bar": q, "published": value, "reference": r["w_bar_centre"],
                     "relative_difference": r["w_bar_centre"] / value - 1.0, "verdict": "OBSERVATION (точность автора < 2 %)",
                     "reference_status": r["status"]})
    return rows


def run(K_mixed=14, K_disp=12) -> dict:
    t0 = time.perf_counter()
    z = zhang_table6(K_mixed)
    d = displacement_cases(K_disp)
    sym = Displacement(K_disp, 1.0, 0.3, "SS", "M1S").solve([25.0, 250.0])
    mix = Galerkin(K_mixed, 1.0, 0.3, "SS-M1").solve([25.0, 250.0])
    m1 = [{"q_bar": a["q_bar"], "displacement_M1S": a["w_bar_centre"], "mixed_M1": b["w_bar_centre"],
           "relative_difference": a["w_bar_centre"] / b["w_bar_centre"] - 1.0} for a, b in zip(sym, mix)]
    obs = []
    for name, boundary, q, value in L109:
        r = Galerkin(K_mixed, 1.0, 0.3, boundary).solve([q])[0]
        obs.append({"source": name, "boundary": boundary, "q_bar": q, "published": value, "continuum_mixed": r["w_bar_centre"],
                    "relative_difference": value / r["w_bar_centre"] - 1.0, "role": "observation (ν не указан в L-109)"})
    fails = sorted((r["boundary"], r["q_bar"]) for r in z if r["verdict"] == "FAIL")
    return {"contract": "kkvim-r10-benchmarks/1", "rule": "|dw| <= max(0.5 unit of the last printed digit, 5e-5 w) (prospective, unchanged)",
            "zhang_table6": z, "displacement": d, "m1_symmetric_identity": m1, "l109_observation": obs,
            "fails": [list(f) for f in fails], "unexpected_fails": [list(f) for f in fails if tuple(f) not in RETAINED_FAIL],
            "retained_fails_reproduced": all(tuple(f) in {tuple(x) for x in fails} for f in RETAINED_FAIL),
            "wall_s": time.perf_counter() - t0}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m kkvim_reference.vk_benchmarks")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    data = run()
    for r in data["zhang_table6"]:
        print(f"{r['boundary']} ({r['zhang']}) q̄ = {r['q_bar']}: {r['reference']:.7f} vs {r['published']} ({r['difference']:+.2e}, допуск "
              f"{r['tolerance']:.1e}) {r['verdict']}" + (" — сохранённый FAIL Q-R10-3" if r["retained_historical_fail"] else ""))
    for r in data["displacement"]:
        print(f"{r['case']} q̄ = {r['q_bar']}: {r['reference']:.7f} vs {r['published']} {r['verdict']}")
    for r in data["m1_symmetric_identity"]:
        print(f"M1 (u_t = 0, симметрия) против смешанной M1, q̄ = {r['q_bar']}: {r['relative_difference']:+.2e}")
    if args.out:
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"FAIL: {data['fails']}; неожиданные: {data['unexpected_fails']}")
    return 1 if data["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
