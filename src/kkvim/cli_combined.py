"""``python -m kkvim run-vk-ilyushin-n1``: R12, combined physical and geometric nonlinearity, ILY-INC-EXP-VK, (u, v, w), N = 1 (D-074).

    python -m kkvim run-vk-ilyushin-n1 --a 1 --b 1 --t 0.02 --sigma-s 4.2e7 --e-s 8e-4 --bc CC-IMM --q-bar 1 2 5 10 20 --nx 16 --ny 16 --out DIR

Calls ``kkvim.combined.loading.run_r12`` (V-1: load -> MPPU -> KK-VIM on the frozen problem -> Newton with line search; C1-C7) and
writes what it returns. Every result is RESEARCH / NOT_QUALIFIED; no load capacity is inferred from a stop. The stopping numbers
tau_out, tau_res, tau_E, j_floor, eps_lim are PROPOSED_RESEARCH (D-074) or user supplied; the rest are engineering defaults.

Files: result.json; load_deflection.csv; history_outer.csv (MPPU: residuals, Pi_h, frozen descent, Ebar); history_inner.csv (every
half-step: Newton, dPi_s, rho_in); attempts.csv; for every level with a field factors_<l>.csv, fields_<l>.csv /
fields_diagnostic_<l>.csv (nodes) and gauss_<l>.csv / gauss_diagnostic_<l>.csv (the Gauss points of the scheme).

Exit codes: 0 every requested level CONVERGED; 2 command line, outside the domain or the folder exists; 3 ERROR_INPUT,
ERROR_NONFINITE or ERROR_ENERGY_INCREASE; 4 saving; 5 internal error; 6 a protective status (the loading stopped there); 130
interrupted.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

import kkvim.cli as cli
from kkvim import package_integrity
from kkvim import combined as cb
from kkvim.cli_nonlinear import (
    EXIT_INTERRUPTED,
    EXIT_PROTECTIVE_STOP,
    PROGRESS_PREFIX,
    check_folder,
    save,
)
from kkvim.cli_ssss import software_provenance
from kkvim.combined import loading as ld
from kkvim.combined import results as rs
from kkvim.combined import solver as sv
from kkvim.combined.policy import ENGINEERING_VALUES, PROPOSED_VALUES, Policy

COMMAND = "run-vk-ilyushin-n1"
SCHEMA = "kkvim.cli.r12_combined/2"  # /2: with the integrity record kkvim.package-integrity/1 (integrity.json); /1: legacy, without it
REFERENCES = (
    "Ильюшин А. А., Пластичность, 1948 (L-021), (4.125)–(4.137′): интенсивность деформаций, деформационная теория (по рецензии R11)",
    "Биргер И. А., 1951 (L-023): метод переменных параметров упругости (МППУ, 2°) — по рецензии R11",
    "P82 (L-004), A12: закон σᵢ = σ_s(1 − exp(−eᵢ/e_s)); P81-S, с. 55–56: пары «МППУ + МВИ» без порядка вложения для совместной задачи",
    "Рецензия R12 (R12r разд. 2–9): модель проекта ILY-INC-EXP-VK, дискретный потенциал Π_h, вложенность V-1, условия спуска C1–C7",
    "Рецензия R10 (R10r 3.1): смысл M1 (u_t = const; u_t = 0 только при двоякой симметрии)",
)
LIMITS = (
    "RESEARCH / NOT_QUALIFIED (D-074): модель и алгоритм — постановка проекта; совместной постановки группы в библиотеке нет (БК-R12-2); "
    "опубликованного эталона совместной задачи нет (БК-R12-1).",
    "Спуск Π_h(zⁿ⁺¹) ≤ Π_h(zⁿ) доказан только при C1–C7 (R12r 5.2); сходимость итераций, ограниченность Π_h снизу и существование "
    "минимизатора не доказаны (БК-R12-3, Q-R12-3).",
    "Остановка решателя (MAX_OUTER, SLOW_CONTRACTION, STRAIN_LIMIT и др.) не означает предельной нагрузки; NEAR_LIMIT_LOAD — только "
    "предупреждение; конечность несущей способности SS-M1 — непроверенная гипотеза H-R12-1.",
    "Деформационная теория требует простого нагружения: при уменьшении eᵢ в нелинейной области уровень не принимается (UNLOADING_DETECTED, "
    "порог — инженерный выбор).",
    "R12 и R11 (вариант E) — разные дискретные задачи; совпадение изгибного предела — только на уровне континуума и только при q̄ ≤ 2 "
    "(Q-R12-1); прежние FAIL C2a, C2b, C3a сохраняются в истории (OD-R12-9).",
    "CC-IMM R12 (u = v = 0) — не CC-M2 R10 (свободные в плоскости кромки); сравнение с R10 возможно только при одинаковом мембранном "
    "условии, ν = ½ и на уровне континуума.",
    "N = 1: ошибка метода растёт с пластичностью; полная двумерная невязка — только диагностика. Сходимость по n_z при ε₀ ≠ 0 — Q-R12-2.",
)


class OptionError(Exception):
    pass


OPTION_NAMES = ("tau_out", "tau_res", "tau_E", "j_floor", "eps_lim", "n_max", "s_max", "newton_max", "tau_in", "m_diverging", "max_halvings",
                "n_z", "c_round", "tau_unl")
INTEGER = ("n_max", "s_max", "newton_max", "m_diverging", "max_halvings", "n_z")


def add_parser(commands) -> None:
    run = commands.add_parser(
        COMMAND, help="R12: совместная физическая и геометрическая нелинейность (ILY-INC-EXP-VK), N = 1; только исследование (D-074)",
        description="R12: нагрузка → МППУ → КК-МВИ (u, v, w) → Ньютон полушага с линейным поиском; ГУ CC-IMM или SS-M1. Результат всегда "
                    "RESEARCH / NOT_QUALIFIED. Единицы СИ.")
    for name, unit, text in (("a", "m", "сторона вдоль x"), ("b", "m", "сторона вдоль y"), ("t", "m", "толщина"),
                             ("sigma-s", "Pa", "σ_s закона A12"), ("e-s", "", "e_s закона A12")):
        run.add_argument(f"--{name}", type=float, required=True, metavar="VALUE", help=text + (f", {unit}" if unit else ""))
    run.add_argument("--bc", required=True, choices=cb.BOUNDARIES, help="полные граничные условия (изгиб + мембрана), D-074")
    loads = run.add_mutually_exclusive_group(required=True)
    loads.add_argument("--q", type=float, nargs="+", metavar="Q", help="уровни нагрузки, Па, строго возрастают")
    loads.add_argument("--q-bar", type=float, nargs="+", metavar="QB", help="уровни q̄ = q a⁴/(E₀ t⁴), E₀ = σ_s/e_s")
    run.add_argument("--nx", type=int, required=True, metavar="N", help=f"интервалов по x, чётное {ld.N_MIN}…{ld.N_MAX}")
    run.add_argument("--ny", type=int, required=True, metavar="N", help=f"интервалов по y, чётное {ld.N_MIN}…{ld.N_MAX}")
    run.add_argument("--out", type=Path, required=True, metavar="DIR", help="новая папка результатов")
    group = run.add_argument_group("численная политика", "По умолчанию — PROPOSED_RESEARCH (D-074) и инженерные значения; заданное — USER_SUPPLIED.")
    for name in OPTION_NAMES:
        default = PROPOSED_VALUES.get(name, ENGINEERING_VALUES.get(name))
        group.add_argument(f"--{name.replace('_', '-')}", type=int if name in INTEGER else float, metavar="VALUE",
                           help=f"по умолчанию {default!r} ({'PROPOSED_RESEARCH' if name in PROPOSED_VALUES else 'ENGINEERING_DEFAULT'})")
    run.add_argument("--progress", action="store_true", help=f"строки «{PROGRESS_PREFIX.strip()} {{json}}» после каждого шага МППУ")


def policy_of(args) -> Policy:
    values, user = {}, []
    for name in OPTION_NAMES:
        v = getattr(args, name, None)
        if v is not None:
            values[name] = v
            user.append(name)
    for name in ("tau_out", "tau_res", "tau_E", "j_floor", "tau_in", "tau_unl"):
        if name in values and (not math.isfinite(values[name]) or not 0 < values[name] < 1):
            raise OptionError(f"--{name.replace('_', '-')} должно быть в (0; 1)")
    for name in ("eps_lim", "c_round"):
        if name in values and (not math.isfinite(values[name]) or values[name] <= 0):
            raise OptionError(f"--{name.replace('_', '-')} должно быть положительным")
    for name in ("n_max", "s_max", "newton_max", "m_diverging"):
        if name in values and values[name] < 1:
            raise OptionError(f"--{name.replace('_', '-')} должно быть не меньше 1")
    if "s_max" in values and values["s_max"] < 2:
        raise OptionError("--s-max должно быть не меньше 2")
    if "max_halvings" in values and not 0 <= values["max_halvings"] <= 20:
        raise OptionError("--max-halvings должно быть в 0…20")
    if "n_z" in values and not 2 <= values["n_z"] <= 16:
        raise OptionError("--n-z должно быть в 2…16")
    return Policy(**values, user_set=tuple(user))


def _f(v):
    if v is None or isinstance(v, (bool, str)):
        return v
    v = float(v)
    return v if math.isfinite(v) else None


def q_levels_of(args):
    if args.q is not None:
        return list(args.q)
    E0 = args.sigma_s / args.e_s
    return [qb * E0 * args.t**4 / args.a**4 for qb in args.q_bar]


def _level_fields(result, lv):
    return rs.level_fields(result, lv.fac, lv.Ebar)


def level_record(result, lv, fields=None) -> dict:
    o = lv.outcome
    last = o.outer[-1] if o.outer else None
    rec = {"level": lv.index, "q": lv.q, "q_bar": lv.q_bar, "role": lv.role, "status": lv.status, "accepted": lv.accepted, "reason": lv.detail,
           "warnings": lv.warnings, "n": len(o.outer), "half_steps": o.s_total,
           "role_of_field": "research" if lv.accepted else ("diagnostic" if lv.fac is not None else None),
           "delta": None if last is None else _f(last["delta"]), "rho_hat": None if last is None else _f(last["rho_hat"]),
           "estimate": None if last is None else _f(last["estimate"]), "rho_X": None if last is None else _f(last["rho_X"]),
           "rho_Y": None if last is None else _f(last["rho_Y"]), "dEbar_max": None if last is None else _f(last["dEbar_max"]),
           "criteria": None if last is None else last["criteria"],
           "diagnostics": json.loads(json.dumps(lv.diagnostics, default=_f)) if lv.diagnostics else None}
    if lv.fac is not None and lv.Ebar is not None and fields is not None:
        tag = "" if lv.accepted else "diagnostic_"
        rec["files"] = {"factors": f"factors_{lv.index}.csv", "fields": f"fields_{tag}{lv.index}.csv", "gauss": f"gauss_{tag}{lv.index}.csv"}
        i, j = result.nx // 2, result.ny // 2
        rec["centre"] = {k: float(v[i, j]) for k, v in fields.items()}
        rec["extremes"] = {k: {"min": float(np.min(v)), "max": float(np.max(v))} for k, v in fields.items()}
        rec["w_centre"] = rec["centre"]["w"]
        rec["w_centre_over_t"] = rec["centre"]["w"] / result.t
        rec["w_bar_centre"] = rec["w_centre_over_t"]
        rec["w_max"] = float(np.abs(fields["w"]).max())
        rec["e_max_over_e_s"] = lv.diagnostics.get("e_max_over_e_s")
        rec["Ebar_min"] = lv.diagnostics.get("Ebar_min")
    return rec


def result_texts(args, argv, result) -> dict:
    texts, records = {}, []
    if result.disc is not None:
        ld_rows, out_rows, in_rows = [], [], []
        for lv in result.levels:
            fields, gauss = (None, None)
            if lv.fac is not None and lv.Ebar is not None:
                fields, gauss = _level_fields(result, lv)
                tag = "" if lv.accepted else "diagnostic_"
                note = f"уровень {lv.index}, статус {lv.status}" + ("" if lv.accepted else " — DIAGNOSTIC: уровень не принят")
                disc = result.disc
                frows = []
                for fname in ("u", "v", "w"):
                    ix, iy = disc.sets[fname]
                    X, Y = lv.fac[fname]
                    frows += [(f"X_{fname}", int(ix[k]), float(ix[k] * disc.hx * result.a), float(v)) for k, v in enumerate(X)]
                    frows += [(f"Y_{fname}", int(iy[k]), float(iy[k] * disc.hy * result.a), float(v)) for k, v in enumerate(Y)]
                texts[f"factors_{lv.index}.csv"] = cli._csv_text(("factor", "node", "coordinate [m]", "value"), frows,
                                                                 (f"{cb.APPLICATION_STATUS}; {note}; безразмерные (/a) множители: u/a = X_u ⊗ Y_u и т. д.",))
                x = result.a * np.arange(disc.nx + 1) * disc.hx
                y = result.a * np.arange(disc.ny + 1) * disc.hy
                header = ["i", "j", "x [m]", "y [m]"] + [f"{n} [{u}]" for n, u in rs.FIELD_COLUMNS]
                names = [n for n, _ in rs.FIELD_COLUMNS]
                texts[f"fields_{tag}{lv.index}.csv"] = cli._csv_text(
                    header, ([i, j, float(x[i]), float(y[j])] + [float(fields[k][i, j]) for k in names] for i in range(disc.nx + 1) for j in range(disc.ny + 1)),
                    (f"{cb.APPLICATION_STATUS}; {note}; узлы: u, v, w — узловые значения; остальные — среднее ячеек точек Гаусса (отображение); "
                     "напряжения граней по точному закону, низ z = +t/2.",))
                texts[f"gauss_{tag}{lv.index}.csv"] = cli._csv_text(
                    ["ig", "jg", "x [m]", "y [m]"] + [f"{c}" for c in rs.GAUSS_COLUMNS], gauss,
                    (f"{cb.APPLICATION_STATUS}; {note}; точки Гаусса схемы (2 × 2 на ячейку); κ = (−w_xx, −w_yy, −2w_xy), 1/m; N, Н/м; M, Н.",))
            records.append(level_record(result, lv, fields))
            last = lv.outcome.outer[-1] if lv.outcome.outer else None
            rec = records[-1]
            ld_rows.append((lv.index, lv.q, lv.q_bar, lv.role, lv.status, lv.accepted, rec.get("w_centre"), rec.get("w_centre_over_t"), rec.get("w_max"),
                            lv.diagnostics.get("e_max_over_e_s"), lv.diagnostics.get("Ebar_min"), len(lv.outcome.outer), lv.outcome.s_total,
                            None if last is None else last["rho_X"], None if last is None else last["rho_Y"], None if last is None else last["delta"],
                            lv.diagnostics.get("full_2d_residual"), ";".join(lv.warnings)))
            E0a3 = result.E0 * result.a**3
            for r in lv.outcome.outer:
                out_rows.append((lv.index, r["n"], r["s_inner"], r["inner_ok"], r["rho_in"], r["delta"], r["rho_hat"], r["estimate"], r["rho_X"],
                                 r["rho_Y"], r["dEbar_max"], r["Pi_h"] * E0a3, r["dPi_h"] * E0a3, r["Pi_h_rounding"] * E0a3, r["dPi_s_frozen"] * E0a3,
                                 r["Pi_s_rounding"] * E0a3, r["e_max_over_e_s"], r["Ebar_min"], r["w_centre"] / result.disc.t, r["criteria"]["a"],
                                 r["criteria"]["b"], r["criteria"]["c"], r["criteria_met"]))
            for r in lv.outcome.inner:
                in_rows.append((lv.index, r["n"], r["s"], r["direction"], r["newton"], r["halfstep_residual"], r["dPi_s"] * E0a3, r["rounding"] * E0a3,
                                r["rho_in"], r["floor"], r["w_centre"] / result.disc.t))
        texts["load_deflection.csv"] = cli._csv_text(
            ("level", "q [Pa]", "q_bar [1]", "role", "status", "accepted", "w_centre [m]", "w_centre_over_t [1]", "w_max [m]", "e_max_over_e_s",
             "Ebar_min", "n", "half_steps", "rho_X", "rho_Y", "delta", "full_2d_residual_diagnostic", "warnings"), ld_rows,
            (f"{cb.APPLICATION_STATUS}; R12 {result.boundary}; q_bar = q a^4 / (E_0 t^4), E_0 = sigma_s / e_s.",))
        texts["history_outer.csv"] = cli._csv_text(
            ("level", "n", "s_inner", "inner_ok", "rho_in", "delta", "rho_hat", "estimate", "rho_X", "rho_Y", "dEbar_max", "Pi_h [J]", "dPi_h [J]",
             "Pi_h_rounding [J]", "dPi_s_frozen [J]", "Pi_s_rounding [J]", "e_max_over_e_s", "Ebar_min", "w_bar_centre", "criterion_a",
             "criterion_b", "criterion_c", "criteria_met"), out_rows,
            (f"{cb.APPLICATION_STATUS}; dPi_s_frozen = Pi_s(z^(n+1); E^n) - Pi_s(z^n; E^n) (C5); dPi_h — истинная энергия (C7).",))
        texts["history_inner.csv"] = cli._csv_text(
            ("level", "n", "s", "direction", "newton", "halfstep_residual", "dPi_s [J]", "rounding [J]", "rho_in", "floor", "w_bar_centre"), in_rows,
            (f"{cb.APPLICATION_STATUS}; каждый полушаг: Ньютон с линейным поиском; dPi_s <= rounding (C5).",))
        texts["attempts.csv"] = cli._csv_text(("attempt", "target_q [Pa]", "from_q [Pa]", "warm_start", "status", "n", "s", "detail"),
                                              [(k + 1, a.target_q, a.from_q, a.warm, a.status, a.n, a.s, a.detail) for k, a in enumerate(result.attempts)],
                                              (f"{cb.APPLICATION_STATUS}; все попытки уровней.",))
    bc = cb.BOUNDARY[args.bc]
    disc = result.disc
    document = {
        "schema": SCHEMA, "model_family": "R12",
        "program": {"command": "python -m kkvim " + " ".join(argv), "argv": list(argv), "calls": ["kkvim.combined.loading.run_r12"]},
        "provenance": {**software_provenance(), "module": "kkvim.cli_combined"},
        "application_status": cb.APPLICATION_STATUS, "decision": cb.DECISION,
        "specification": {"file": cb.SPEC, "sha256": cb.SPEC_SHA256, "owner_decisions": cb.OWNER_DECISIONS, "owner_decisions_sha256": cb.OWNER_DECISIONS_SHA256,
                          "proposal": cb.PROPOSAL, "proposal_sha256": cb.PROPOSAL_SHA256, "r11_review_sha256": cb.R11_SPEC_SHA256,
                          "sections": "R12r 2–9; OD-R12-1, -2, -3, -5, -6, -8 (D-074)"},
        "model": {
            "name": cb.MODEL, "text": cb.MODEL_TEXT, "N_u": 1, "N_v": 1, "N_w": 1, "mu": 0.5,
            "law": "sigma_i = sigma_s (1 - exp(-e_i / e_s)) (A12; R11 ExpLaw)",
            "boundary": {"label": args.bc, "bending": bc["bending"], "membrane": bc["membrane"], "not_to_identify_with": bc["not"]},
            "algorithm": "V-1 (project extension, OD-R12-3): load level -> MPPU (secant Ebar frozen at every (gp, z), no relaxation) -> "
                         "KK-VIM Y1, X2, ... on the frozen geometrically nonlinear problem, started from z^n -> Newton with Armijo line search in a half-step",
            "discretization": "R12r 4: 2 x 2 Gauss points per cell; Q1 for u, v; w_x, w_y of the Q1 interpolant; kappa_x, kappa_y — Q1 "
                              "interpolation of nodal second differences with the ghost rule of the bending condition; w_xy — cell difference; "
                              "trapezoid load; discrete potential Pi_h (all strains at the same points)",
            "thickness": None if disc is None else f"composite Gauss-Legendre: {disc.layers} layers (split at z = 0) x n_z = {result.policy.n_z} points",
            "half_step_solver": "dense Cholesky of the restricted Hessian of Pi_s (SPD required; otherwise RESTRICTED_NOT_SPD); Armijo with the "
                                "rounding model of C7",
            "descent_conditions": result.conditions,
            "start": result.start,
            "scaling": "lengths / a, stresses / E_0, energy / (E_0 a^3); q_bar = q a^4/(E_0 t^4); w/t",
            "references": list(REFERENCES),
        },
        "input": {**{name: {"value": cli._number(v), "unit": unit} for name, v, unit in
                     (("a", args.a, "m"), ("b", args.b, "m"), ("t", args.t, "m"), ("sigma_s", args.sigma_s, "Pa"), ("e_s", args.e_s, "1"))},
                  "boundary": args.bc, "q_levels": {"value": [cli._number(q) for q in q_levels_of(args)], "unit": "Pa"},
                  "q_bar_levels": None if args.q_bar is None else [cli._number(v) for v in args.q_bar], "n_x": args.nx, "n_y": args.ny},
        "derived": None if disc is None else {
            "E0": {"value": result.E0, "unit": "Pa", "definition": "sigma_s / e_s"},
            "beta": {"value": args.e_s * min(args.a, args.b) ** 2 / args.t**2, "unit": "1", "definition": "e_s a^2 / t^2"},
            "D0": {"value": result.E0 * args.t**3 / 9.0, "unit": "N·m", "definition": "E_0 t^3 / 9 (nu = 1/2, the linear limit)"},
            "q_bar_definition": "q a^4 / (E_0 t^4)",
        },
        "numerical_policy": result.policy.record(),
        "status": result.status, "reason": result.reason,
        "levels_requested": len(result.q_levels), "levels_computed": len(result.levels), "levels_accepted": len(result.accepted),
        "attempts": len(result.attempts), "not_run": [cli._number(q) for q in result.not_run],
        "levels": records, "limits": list(LIMITS),
        "retained_history": ["C2a FAIL (5e-9 tolerance, actual 6.5e-8)", "C2b FAIL at q_bar = 4 (inconclusive, Q-R12-1)", "C3a FAIL at p = 2 (C3a' OBS)",
                             "D2 x 4: sign defect of the check, corrected D2' PASS", "Reviewer S4: run stopped manually (no EXIT line)"],
        "open_questions": ["Q-R12-1", "Q-R12-2", "Q-R12-3", "H-R12-1", "BK-R12-1", "BK-R12-2", "BK-R12-3", "BK-R12-4", "Q-R89-1"],
        "files": sorted(texts),
    }
    # QA F-2: the versioned integrity record (kkvim.package_integrity): SHA-256 of result.json and of every file of "files" in
    # integrity.json; the reader refuses a package of this schema without the record or with a changed file
    document["integrity"] = package_integrity.pointer()
    texts[cli.RESULT] = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False, default=_f) + "\n"
    texts[package_integrity.MANIFEST] = package_integrity.manifest_text(texts, SCHEMA)
    return texts


def exit_code(result) -> int:
    if result.status == ld.COMPLETED_ALL_LEVELS:
        return cli.EXIT_CONVERGED
    if result.status == ld.NOT_EXECUTED_OUTSIDE_DOMAIN:
        return cli.EXIT_USAGE
    if result.status == ld.ERROR_INPUT:
        return cli.EXIT_SOLVER_ERROR
    failed = result.failed
    if failed is not None and failed.status in (sv.ERROR_NONFINITE, sv.ERROR_ENERGY_INCREASE):
        return cli.EXIT_SOLVER_ERROR
    return EXIT_PROTECTIVE_STOP


def main(args, argv) -> int:
    try:
        policy = policy_of(args)
        check_folder(args.out, "R12")
    except (OptionError, cli.OutputExistsError) as exc:
        cli._say(sys.stderr, f"Расчёт не выполнен: {exc}")
        return cli.EXIT_USAGE
    progress = None
    if args.progress:
        def progress(event):
            cli._say(sys.stdout, PROGRESS_PREFIX + json.dumps(event, default=_f, allow_nan=False))
    try:
        result = ld.run_r12(args.a, args.b, args.t, args.sigma_s, args.e_s, args.bc, q_levels_of(args), args.nx, args.ny, policy, progress)
        texts = result_texts(args, argv, result)
    except KeyboardInterrupt:
        cli._say(sys.stderr, "Расчёт прерван пользователем; результаты не сохранены.")
        return EXIT_INTERRUPTED
    except Exception:  # noqa: BLE001 - an internal error, never a status of the solver
        return cli._internal_error("расчёт или подготовка результатов")
    code = exit_code(result)
    if result.disc is None:
        cli._say(sys.stderr, f"Расчёт не выполнен: {result.status}: {result.reason}")
        return code
    try:
        save(args.out, texts, "R12")
    except KeyboardInterrupt:
        cli._say(sys.stderr, "Сохранение прервано пользователем; папка результатов не создана.")
        return EXIT_INTERRUPTED
    except cli.OutputExistsError as exc:
        cli._say(sys.stderr, f"Результаты не сохранены: {exc}")
        return cli.EXIT_USAGE
    except OSError as exc:
        cli._say(sys.stderr, f"Результаты не сохранены: {exc}")
        return cli.EXIT_OUTPUT_ERROR
    stream = sys.stdout if code == 0 else sys.stderr
    cli._say(stream, f"R12 {args.bc}, N = 1, {cb.MODEL}: {cb.APPLICATION_STATUS}")
    cli._say(stream, f"Статус: {result.status}; принято уровней {len(result.accepted)} (запрошено {len(result.q_levels)})"
             + (f"; {result.reason}" if result.reason else ""))
    for lv in result.levels:
        w = lv.diagnostics.get("w_bar_centre")
        cli._say(stream, f"  уровень {lv.index} ({lv.role}): q̄ = {lv.q_bar:.6g}, {lv.status}, n = {len(lv.outcome.outer)}, полушагов "
                         f"{lv.outcome.s_total}" + ("" if w is None else f", w_c/t = {w!r}") + (f", {', '.join(lv.warnings)}" if lv.warnings else ""))
    cli._say(stream, f"Результаты: {args.out.resolve()}")
    return code
