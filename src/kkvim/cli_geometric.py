"""``python -m kkvim run-vk-n1``: R10, geometrically nonlinear (von Karman) plate, mixed form (w, F), N_w = N_F = 1 (D-073).

    python -m kkvim run-vk-n1 --a 1 --b 1 --t 0.01 --E 2.1e11 --nu 0.3 --bc SS-M1 --q-bar 25 100 250 --nx 32 --ny 32 --out DIR

The command calls ``kkvim.geometric.loading.run_r10`` (algorithm II: Newton-Kantorovich -> KK-VIM of the linearised coupled system)
and writes what it returns. Every result is RESEARCH / NOT_QUALIFIED. Boundary conditions are the complete pairs of D-073:
SS-M1 and CC-M2 (bending + membrane, R10r 3.3); the labels SSSS / CCCC are not used. The stopping numbers tau_out, tau_res, tau_in
are PROPOSED_RESEARCH (D-073) or user supplied; budgets are engineering defaults (``kkvim.geometric.policy``).

Saving: as R11 (``kkvim.cli_nonlinear.save``): ``--out`` must not exist or be empty; the package is written into a hidden sibling
folder and renamed at the end.

Files: result.json; load_deflection.csv; history_outer.csv; history_inner.csv; attempts.csv; for every level with a field
factors_<l>.csv and fields_<l>.csv (accepted) or fields_diagnostic_<l>.csv (not accepted, finite factors).

Exit codes: 0 every requested level CONVERGED; 2 command line, outside the domain or the folder exists; 3 ERROR_INPUT or
ERROR_NONFINITE at a level; 4 saving failed; 5 internal error; 6 a protective status at a level (MAX_OUTER, INNER_NOT_CONVERGED,
DIVERGING, RESTRICTED_NOT_SPD, LOAD_STEP_TOO_LARGE, ERROR_INADMISSIBLE_START; the loading stopped there); 130 interrupted.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

from kkvim import cli
from kkvim import package_integrity
from kkvim import geometric as gm
from kkvim.cli_nonlinear import (
    EXIT_INTERRUPTED,
    EXIT_PROTECTIVE_STOP,
    PROGRESS_PREFIX,
    check_folder,
    save,
)
from kkvim.cli_ssss import software_provenance
from kkvim.geometric import loading as ld
from kkvim.geometric import newton_kantorovich as nk
from kkvim.geometric import results as rs
from kkvim.geometric.policy import ENGINEERING_VALUES, PROPOSED_VALUES, Policy

COMMAND = "run-vk-n1"
SCHEMA = "kkvim.cli.r10_vk/2"  # /2: with the integrity record kkvim.package-integrity/1 (integrity.json); /1: legacy, without it
LOAD_DEFLECTION, HISTORY_OUTER, HISTORY_INNER, ATTEMPTS = "load_deflection.csv", "history_outer.csv", "history_inner.csv", "attempts.csv"
REFERENCES = (
    "P81-S (L-0xx, primary), с. 52–56: уравнения (1), (2); алгоритм II — структура «линеаризация → МВИ линеаризованной задачи» [А]; "
    "авторская линеаризация — модифицированный НК, формула не напечатана (R10r R10-1)",
    "L-109 (поздняя работа группы): (1)–(4), (65)–(74) — формулировка, ГУ (2) / (4), раздельные множители [ПОЗДН]",
    "Zhang 2024 (L-061), табл. 6: SSSS-1 / SSSS-2 — эталон; Levy TN 847 (L-052), табл. 5 — CC-NRM (форма в перемещениях)",
    "Рецензия R10-R12-COMPLETE-NONLINEAR-SCIENTIFIC-REVIEW-01, R10r разд. 2–8 (вывод проекта: функционал R10-2, J_h R10-3, ГУ 3.1–3.3, "
    "алгоритм 5.1–5.4)",
)
LIMITS = (
    "RESEARCH / NOT_QUALIFIED: сходимость, точность и квалификация не утверждаются (D-073). CONVERGED — операционный статус "
    "остановки при числах PROPOSED_RESEARCH или USER_SUPPLIED.",
    "N_w = N_F = 1: ошибка метода (отличие от двумерного решения той же сетки) растёт с нагрузкой (R10r 6.3: SS-M1 32 × 32 −1·10⁻³ → "
    "−3,6·10⁻² при q̄ = 1 → 250); полная двумерная невязка — только диагностика.",
    "Теорем сходимости КК-МВИ для нелинейной связанной задачи нет (Q-R10-2); одинаковые неподвижные точки алгоритма II и варианта "
    "L-109 не означают эквивалентности алгоритмов (R10r 5.5–5.6).",
    "Полный Ньютон–Канторович и раздельные множители — выбор проекта [Б]; авторская формула ММНК не напечатана (Q-R10-H2).",
    "SS-M1: u_t = const на кромках (не u_t = 0); сопоставление с Zhang SSSS-2 — только при двоякой симметрии (равномерная нагрузка, "
    "прямоугольник). Расхождение с Zhang SSSS-2 при q̄ = 360 и 500 (Q-R10-3) сохраняется.",
    "Ветви, прощёлкивание и устойчивость — вне R10: RESTRICTED_NOT_SPD останавливает уровень без числового результата.",
    "Пол округления проектированных невязок растёт примерно как u·n⁴: τ_in = 10⁻¹¹ (D-073) достижимо на сетках до ≈ 32–40; на более "
    "мелких сетках расчёт честно завершается INNER_NOT_CONVERGED или MAX_OUTER, либо пользователь задаёт τ (USER_SUPPLIED).",
)


class OptionError(Exception):
    pass


def add_parser(commands) -> None:
    run = commands.add_parser(
        COMMAND, help="R10: геометрически нелинейная пластина (фон Карман, w–F), N = 1; только исследование (D-073)",
        description="R10: алгоритм II (Ньютон–Канторович → КК-МВИ линеаризованной связанной системы), ГУ SS-M1 или CC-M2, монотонное "
                    "нагружение. Результат всегда RESEARCH / NOT_QUALIFIED. Единицы СИ.")
    for name, unit, text in (("a", "m", "сторона вдоль x"), ("b", "m", "сторона вдоль y"), ("t", "m", "толщина"),
                             ("E", "Pa", "модуль Юнга"), ("nu", "", "коэффициент Пуассона, [0; 0,5)")):
        run.add_argument(f"--{name}", type=float, required=True, metavar="VALUE", help=text + (f", {unit}" if unit else ""))
    run.add_argument("--bc", required=True, choices=gm.BOUNDARIES, help="полные граничные условия (изгиб + мембрана), D-073")
    loads = run.add_mutually_exclusive_group(required=True)
    loads.add_argument("--q", type=float, nargs="+", metavar="Q", help="уровни нагрузки, Па, строго возрастают")
    loads.add_argument("--q-bar", type=float, nargs="+", metavar="QB", help="уровни q̄ = q a⁴/(E t⁴), строго возрастают")
    run.add_argument("--nx", type=int, required=True, metavar="N", help=f"интервалов по x, чётное {ld.N_MIN}…{ld.N_MAX}")
    run.add_argument("--ny", type=int, required=True, metavar="N", help=f"интервалов по y, чётное {ld.N_MIN}…{ld.N_MAX}")
    run.add_argument("--out", type=Path, required=True, metavar="DIR", help="новая папка результатов (не должна существовать или должна быть пустой)")
    group = run.add_argument_group("численная политика", "По умолчанию — PROPOSED_RESEARCH (D-073) и инженерные значения; заданное — USER_SUPPLIED.")
    for name in ("tau_out", "tau_res", "tau_in"):
        group.add_argument(f"--{name.replace('_', '-')}", type=float, metavar="VALUE", help=f"по умолчанию {PROPOSED_VALUES[name]!r} (PROPOSED_RESEARCH)")
    for name in ("n_max", "s_max", "m_diverging", "max_halvings"):
        group.add_argument(f"--{name.replace('_', '-')}", type=int, metavar="N", help=f"по умолчанию {ENGINEERING_VALUES[name]!r} (ENGINEERING_DEFAULT)")
    group.add_argument("--linearisation", choices=("NK", "MMNK_LEVEL_START"), default="NK",
                       help="NK — полный Ньютон–Канторович (по умолчанию); MMNK_LEVEL_START — якобиан на начало уровня (интерпретация проекта, только с делением шага)")
    group.add_argument("--no-subdivision", action="store_true", help="не делить шаг нагрузки (только для NK)")
    run.add_argument("--progress", action="store_true", help=f"строки «{PROGRESS_PREFIX.strip()} {{json}}» в stdout после каждого шага НК")


def policy_of(args) -> Policy:
    values, user = {}, []
    for name in ("tau_out", "tau_res", "tau_in", "n_max", "s_max", "m_diverging", "max_halvings"):
        v = getattr(args, name, None)
        if v is not None:
            values[name] = v
            user.append(name)
    for name in ("tau_out", "tau_res", "tau_in"):
        if name in values and (not math.isfinite(values[name]) or not 0 < values[name] < 1):
            raise OptionError(f"--{name.replace('_', '-')} должно быть в (0; 1)")
    for name in ("n_max", "s_max", "m_diverging"):
        if name in values and values[name] < 1:
            raise OptionError(f"--{name.replace('_', '-')} должно быть не меньше 1")
    if "s_max" in values and values["s_max"] < 2:
        raise OptionError("--s-max должно быть не меньше 2 (ρ_in проверяется после s ≥ 2)")
    if "max_halvings" in values and not 0 <= values["max_halvings"] <= 20:
        raise OptionError("--max-halvings должно быть в 0…20")
    if args.linearisation == "MMNK_LEVEL_START" and args.no_subdivision:
        raise OptionError("MMNK_LEVEL_START допускается только с делением шага (R10r 5.8, D-073)")
    return Policy(**values, linearisation=args.linearisation, subdivision=not args.no_subdivision, user_set=tuple(user))


def _f(v):
    if v is None or isinstance(v, (bool, str)):
        return v
    v = float(v)
    return v if math.isfinite(v) else None


def q_levels_of(args):
    if args.q is not None:
        return list(args.q)
    return [qb * args.E * args.t**4 / args.a**4 for qb in args.q_bar]


def _centre(result, fields):
    i, j = result.nx // 2, result.ny // 2
    return {k: float(v[i, j]) for k, v in fields.items()}


def level_record(result, level) -> dict:
    last = level.outcome.outer[-1] if level.outcome.outer else None
    rec = {"level": level.index, "q": level.q, "q_bar": level.q_bar, "role": level.role, "status": level.status,
           "accepted": level.accepted, "reason": level.detail, "n": len(level.outcome.outer), "half_steps": level.outcome.s_total,
           "role_of_field": "research" if level.accepted else ("diagnostic" if level.factors is not None else None),
           "w_bar_centre": None if last is None else _f(last.w_centre), "delta": None if last is None else _f(last.delta),
           "rho_hat": None if last is None else _f(last.rho_hat), "rho_X": None if last is None else _f(last.rho_X),
           "rho_Y": None if last is None else _f(last.rho_Y), "rho_in": None if last is None else _f(last.rho_in),
           "criterion": None if last is None else last.criterion,
           "diagnostics": json.loads(json.dumps(level.diagnostics, default=_f)) if level.diagnostics else None}
    if level.factors is not None:
        tag = "" if level.accepted else "diagnostic_"
        rec["files"] = {"factors": f"factors_{level.index}.csv", "fields": f"fields_{tag}{level.index}.csv"}
        fields = rs.level_fields(result, level.factors)
        rec["centre"] = _centre(result, fields)
        rec["extremes"] = {k: {"min": float(np.min(v)), "max": float(np.max(v))} for k, v in fields.items()}
        rec["w_max"] = float(np.abs(fields["w"]).max())
        rec["w_centre"] = rec["centre"]["w"]
        rec["w_centre_over_t"] = rec["centre"]["w"] / result.t
        rec["edge_checks"] = rs.edge_checks(result, fields)
    return rec


def _load_deflection_csv(result) -> str:
    header = ("level", "q [Pa]", "q_bar [1]", "role", "status", "accepted", "w_centre [m]", "w_centre_over_t [1]", "w_max [m]",
              "linear_w_centre_over_t [1]", "n", "half_steps", "rho_X", "rho_Y", "delta", "full_2d_residual_diagnostic",
              "Nx_centre [N/m]", "Mx_centre [N]")
    rows = []
    for lv in result.levels:
        last = lv.outcome.outer[-1] if lv.outcome.outer else None
        c = _centre(result, rs.level_fields(result, lv.factors)) if lv.factors is not None else {}
        lin = None if result.linear_centre_per_qbar is None else result.linear_centre_per_qbar * lv.q_bar
        rows.append((lv.index, lv.q, lv.q_bar, lv.role, lv.status, lv.accepted, c.get("w"), None if not c else c["w"] / result.t,
                     None if lv.factors is None else float(np.abs(rs.level_fields(result, lv.factors)["w"]).max()), lin,
                     len(lv.outcome.outer), lv.outcome.s_total, None if last is None else last.rho_X, None if last is None else last.rho_Y,
                     None if last is None else last.delta, lv.diagnostics.get("full_2d_residual"), c.get("Nx"), c.get("Mx")))
    return cli._csv_text(header, rows, (f"{gm.APPLICATION_STATUS}; R10 {result.boundary}; q_bar = q a^4 / (E t^4); "
                                        "linear_w — линейная пластина той же сетки (D B w = q f).",))


def _history_outer_csv(result) -> str:
    header = ("level", "n", "s_inner", "rho_in", "inner_ok", "delta", "rho_hat", "estimate", "criterion", "rho_X", "rho_Y",
              "w_bar_centre", "J_h_scaled", "criteria_met")
    rows = [(lv.index, r.n, r.s_inner, r.rho_in, r.inner_ok, r.delta, r.rho_hat, r.estimate, r.criterion, r.rho_X, r.rho_Y, r.w_centre,
             r.energy, r.criteria_met) for lv in result.levels for r in lv.outcome.outer]
    return cli._csv_text(header, rows, (f"{gm.APPLICATION_STATUS}; J_h — значение седлового функционала (число, не критерий; R10r 5.3).",))


def _history_inner_csv(result) -> str:
    header = ("level", "n", "s", "direction", "rho_in", "schur_min", "inertia_pos", "inertia_neg", "solve_residual", "w_bar_centre")
    rows = [(lv.index, r.n, r.s, r.direction, r.rho_in, r.schur_min, r.n_pos, r.n_neg, r.solve_residual, r.w_centre)
            for lv in result.levels for r in lv.outcome.inner]
    return cli._csv_text(header, rows, (f"{gm.APPLICATION_STATUS}; инерция по Сильвестру: (+n_w, −n_F) при S ≻ 0.",))


def _attempts_csv(result) -> str:
    header = ("attempt", "target_q [Pa]", "from_q [Pa]", "warm_start", "status", "n", "s", "detail")
    rows = [(k + 1, a.target_q, a.from_q, a.warm, a.status, a.n, a.s, a.detail) for k, a in enumerate(result.attempts)]
    return cli._csv_text(header, rows, (f"{gm.APPLICATION_STATUS}; все попытки уровней, включая отклонённые при делении шага.",))


def _level_texts(result, lv) -> dict:
    tag = "" if lv.accepted else "diagnostic_"
    note = f"уровень {lv.index}, статус {lv.status}" + ("" if lv.accepted else " — DIAGNOSTIC: уровень не принят, значения только для диагностики")
    plate = result.plate
    xs, ys = result.a * plate.sx, result.b * plate.sy
    f = lv.factors
    rows = ([("X_w", k + 1, float(xs[k]), float(v)) for k, v in enumerate(f.X)] + [("Y_w", k + 1, float(ys[k]), float(v)) for k, v in enumerate(f.Y)]
            + [("Phi", k + 1, float(xs[k]), float(v)) for k, v in enumerate(f.Phi)] + [("Psi", k + 1, float(ys[k]), float(v)) for k, v in enumerate(f.Psi)])
    texts = {f"factors_{lv.index}.csv": cli._csv_text(("factor", "index", "coordinate [m]", "value"), rows,
                                                       (f"{gm.APPLICATION_STATUS}; {note}; безразмерные множители: w/t = X_w ⊗ Y_w, F/(E t³) = Phi ⊗ Psi.",))}
    fields = rs.level_fields(result, f)
    x, y = result.a * plate.wx.nodes(), result.a * plate.wy.nodes()
    header = ["i", "j", "x [m]", "y [m]"] + [f"{n} [{u}]" for n, u, _ in rs.FIELD_COLUMNS]
    names = [n for n, _, _ in rs.FIELD_COLUMNS]
    nx, ny = result.nx, result.ny
    texts[f"fields_{tag}{lv.index}.csv"] = cli._csv_text(
        header, ([i, j, float(x[i]), float(y[j])] + [float(fields[k][i, j]) for k in names] for i in range(nx + 1) for j in range(ny + 1)),
        (f"{gm.APPLICATION_STATUS}; {note}; напряжения: низ z = +t/2, верх z = −t/2; производные с «духами» ГУ.",))
    return texts


def result_texts(args, argv, result) -> dict:
    texts = {}
    if result.plate is not None:
        texts[LOAD_DEFLECTION] = _load_deflection_csv(result)
        texts[HISTORY_OUTER] = _history_outer_csv(result)
        texts[HISTORY_INNER] = _history_inner_csv(result)
        texts[ATTEMPTS] = _attempts_csv(result)
        for lv in result.levels:
            if lv.factors is not None:
                texts.update(_level_texts(result, lv))
    bc = gm.BOUNDARY[args.bc]
    document = {
        "schema": SCHEMA,
        "model_family": "R10",
        "program": {"command": "python -m kkvim " + " ".join(argv), "argv": list(argv), "calls": ["kkvim.geometric.loading.run_r10"]},
        "provenance": {**software_provenance(), "module": "kkvim.cli_geometric"},
        "application_status": gm.APPLICATION_STATUS,
        "decision": gm.DECISION,
        "specification": {"file": gm.SPEC, "sha256": gm.SPEC_SHA256, "owner_decisions": gm.OWNER_DECISIONS,
                          "owner_decisions_sha256": gm.OWNER_DECISIONS_SHA256, "proposal": gm.PROPOSAL, "proposal_sha256": gm.PROPOSAL_SHA256,
                          "sections": "R10r 2–8; OD-R10-1…-6, -8, -10, -11 (D-073)"},
        "model": {
            "name": gm.MODEL, "text": gm.MODEL_TEXT, "N_w": 1, "N_F": 1,
            "boundary": {"label": args.bc, "bending": bc["bending"], "membrane": bc["membrane"], "equivalent": bc["equivalent"],
                         "not_to_identify_with": bc["not"], "ghost_w": bc["w_ghost"], "ghost_F": bc["F_ghost"]},
            "algorithm": "II P81-S (structure [A]): load level -> Newton-Kantorovich linearisation -> KK-VIM half-steps Y1, X2, ... of the "
                         "linearised COUPLED system (Galerkin restriction, not a minimisation)",
            "linearisation": result.policy.linearisation,
            "levels_of_choice": {"A": "structure of algorithm II; half-step order (D-030)",
                                 "B": "full NK; separate factors for w and F (Q-R89-1 OPEN); coupled half-step; J_h (R10-3); scaling",
                                 "V": "dense symmetric indefinite solve (sytrf); Kronecker assembly; budgets; subdivision"},
            "discretization": "nodal energy scheme J_h (R10-3): second differences with odd (SS / M1) or even (CC / M2) ghost nodes, "
                              "trapezoid weights; F only at interior nodes",
            "half_step_solver": "LAPACK sytrf/sytrs (symmetric indefinite, Bunch-Kaufman); A_r Cholesky and Schur complement eigenvalues "
                                "for RESTRICTED_NOT_SPD; Cholesky of the mixed matrix is not used",
            "start": result.start,
            "zero_factor_rule": "a zero fixed factor is replaced by the default form of its own condition with zero amplitude (R10r 5.2)",
            "energy_criteria": "not applied (saddle functional, R10r 5.3)",
            "references": list(REFERENCES),
        },
        "input": {**{name: {"value": cli._number(v), "unit": unit} for name, v, unit in
                     (("a", args.a, "m"), ("b", args.b, "m"), ("t", args.t, "m"), ("E", args.E, "Pa"), ("nu", args.nu, "1"))},
                  "boundary": args.bc, "q_levels": {"value": [cli._number(q) for q in q_levels_of(args)], "unit": "Pa"},
                  "q_bar_levels": None if args.q_bar is None else [cli._number(v) for v in args.q_bar], "n_x": args.nx, "n_y": args.ny},
        "derived": None if result.plate is None else {
            "D": {"value": args.E * args.t**3 / (12 * (1 - args.nu**2)), "unit": "N·m", "definition": "E t^3 / (12 (1 - nu^2))"},
            "q_bar_definition": "q a^4 / (E t^4)", "lambda": args.b / args.a,
            "scaling": "a = t = E = 1 in the solve; w = t w_bar, F = E t^3 F_bar (R10r 2.1)",
            "linear_w_bar_centre_per_q_bar": result.linear_centre_per_qbar,
        },
        "numerical_policy": result.policy.record(),
        "status": result.status, "reason": result.reason,
        "levels_requested": len(result.q_levels), "levels_computed": len(result.levels), "levels_accepted": len(result.accepted),
        "attempts": len(result.attempts), "not_run": [cli._number(q) for q in result.not_run],
        "levels": [] if result.plate is None else [level_record(result, lv) for lv in result.levels],
        "limits": list(LIMITS),
        "open_questions": ["Q-R10-H1", "Q-R10-H2", "Q-R10-2", "Q-R10-3", "Q-R10-4", "Q-R89-1", "Q-118"],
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
    if failed is not None and failed.status == nk.ERROR_NONFINITE:
        return cli.EXIT_SOLVER_ERROR
    return EXIT_PROTECTIVE_STOP


def main(args, argv) -> int:
    try:
        policy = policy_of(args)
        check_folder(args.out, "R10")
    except (OptionError, cli.OutputExistsError) as exc:
        cli._say(sys.stderr, f"Расчёт не выполнен: {exc}")
        return cli.EXIT_USAGE
    progress = None
    if args.progress:
        def progress(event):
            cli._say(sys.stdout, PROGRESS_PREFIX + json.dumps(event, default=_f, allow_nan=False))
    try:
        result = ld.run_r10(args.a, args.b, args.t, args.E, args.nu, args.bc, q_levels_of(args), args.nx, args.ny, policy, progress)
        texts = result_texts(args, argv, result)
    except KeyboardInterrupt:
        cli._say(sys.stderr, "Расчёт прерван пользователем; результаты не сохранены.")
        return EXIT_INTERRUPTED
    except Exception:  # noqa: BLE001 - an internal error, never a status of the solver
        return cli._internal_error("расчёт или подготовка результатов")
    code = exit_code(result)
    if result.plate is None:
        cli._say(sys.stderr, f"Расчёт не выполнен: {result.status}: {result.reason}")
        return code
    try:
        save(args.out, texts, "R10")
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
    cli._say(stream, f"R10 {args.bc}, N = 1, {gm.MODEL}: {gm.APPLICATION_STATUS}")
    cli._say(stream, f"Статус: {result.status}; принято уровней {len(result.accepted)} (запрошено {len(result.q_levels)})"
             + (f"; {result.reason}" if result.reason else ""))
    for lv in result.levels:
        wc = lv.diagnostics.get("w_bar_centre")
        cli._say(stream, f"  уровень {lv.index} ({lv.role}): q̄ = {lv.q_bar:.6g}, {lv.status}, n = {len(lv.outcome.outer)}, "
                         f"полушагов {lv.outcome.s_total}" + ("" if wc is None else f", w_c/t = {wc!r}"))
    cli._say(stream, f"Результаты: {args.out.resolve()}")
    return code
