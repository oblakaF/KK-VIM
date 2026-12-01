"""``python -m kkvim run-nonlinear-cccc-n1``: physically nonlinear CCCC plate, N = 1, model ILY-INC-EXP, monotonic loading (D-071).

    python -m kkvim run-nonlinear-cccc-n1 --a 1 --b 1 --t 0.02 --sigma-s 4.2e7 --e-s 2e-4 --q 33600 67200 134400 --nx 24 --ny 24 --out DIR

The command calls ``kkvim.nonlinear.loading.run_nonlinear_cccc_n1`` and writes what it returns. Every result is RESEARCH / NOT_QUALIFIED;
the numbers of the stop are PROPOSED (review R11, 6.2) or user supplied, never accepted (``kkvim.nonlinear.policy``). c_J = 4/3 is fixed
(OD-1); the printed-P82 stiffness c_J = 1 (V-82) is blocked (OD-9) and not offered. Linear moments of R6 (``--moments``) are not offered:
they do not apply in the plastic zone; the moments and stresses of the model are in nonlinear_fields_*.csv.

Saving (review 9.2: no existing folder is overwritten): ``--out`` must not exist or be an empty folder. All files are written into a
new hidden folder next to it and renamed to ``--out`` at the end, so ``--out`` either holds a complete package or does not exist;
a killed process leaves only the hidden ``.<name>.kkvim-partial-*`` folder.

Files: result.json (model, inputs, policy, statuses, every level); load_deflection.csv; history_outer.csv; history_inner.csv; for every
level with a field factors_<l>.csv (X, Y), field_<l>.csv or field_diagnostic_<l>.csv (w), nonlinear_fields_<l>.csv or
nonlinear_fields_diagnostic_<l>.csv (J, P, curvatures, moments, e_i, stresses at z = +-t/2), stiffness_cells_<l>.csv (J_c, P_c).

Exit codes: 0 every requested level ended with STOP_CRITERIA_MET (the proposed criteria, not convergence); 2 command line, outside the
domain or the folder exists; 3 ERROR_INPUT or ERROR_NONFINITE; 4 saving failed; 5 internal error; 6 a protective status at a level
(the loading stopped there); 130 interrupted.
"""

import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import kkvim.cli as cli
from kkvim.cli_ssss import software_provenance
from kkvim.nonlinear import APPLICATION_STATUS, DECISION, MODEL, MODEL_TEXT, SPEC, SPEC_SHA256
from kkvim.nonlinear import loading as ld
from kkvim.nonlinear import outer as ou
from kkvim.nonlinear import results as rs
from kkvim.nonlinear import thickness as th
from kkvim.nonlinear.policy import OPTIONAL, PROPOSED_VALUES, Policy

COMMAND = "run-nonlinear-cccc-n1"
SCHEMA = "kkvim.cli.r11_nonlinear/1"
PROGRESS_PREFIX = "KKVIM-PROGRESS "
EXIT_PROTECTIVE_STOP = 6
EXIT_INTERRUPTED = 130
LOAD_DEFLECTION, HISTORY_OUTER, HISTORY_INNER = "load_deflection.csv", "history_outer.csv", "history_inner.csv"
REFERENCES = (
    "Ильюшин А. А., Пластичность, 1948 (L-021), с. 194–200, (4.125)–(4.137′): e_i, J = (4/3)J_3, моменты, уравнение равновесия",
    "Биргер И. А., 1951 (L-023), с. 765–770, (4.1)–(4.4), правило 1°–2° метода переменных параметров упругости",
    "P82 (L-004), A12: закон σ_i = σ_s(1 − exp(−e_i/e_s)); A13: старт МВИ на шаге n ≥ 2 (паспорт v2)",
    "Рецензия R11-COMPLETE-PHYSICAL-NONLINEARITY-SCIENTIFIC-REVIEW-01, разд. 3–9 (вывод проекта: замкнутая форма J, вариант E, критерии 6.1)",
)
LIMITS = (
    "RESEARCH / NOT_QUALIFIED: ни сходимость внешнего цикла, ни точность, ни квалификация не утверждаются (D-071; БК-1…БК-6 рецензии).",
    "Модель ILY-INC-EXP: деформационная теория Ильюшина, несжимаемость (μ = ½), без растяжения срединной поверхности, малые прогибы, "
    "простое (монотонное) нагружение; геометрической нелинейности нет.",
    "У дискретной задачи (вариант E) нет потенциала: это задача неподвижной точки R(w) = H_J(w) w − F = 0; монотонность энергии внешнего "
    "цикла не гарантирована, сходимость МППУ только наблюдается (рецензия 5.3).",
    "Оценка ошибки δ_n ρ̂/(1 − ρ̂) опирается на модель сжатия и не является строгой границей.",
    "N = 1 не совпадает с решением полной двумерной дискретной задачи; разность растёт с пластичностью (рецензия 8.2: 1,5·10⁻³ → 5,5·10⁻² на "
    "24 × 24). Полная двумерная невязка N = 1 — диагностика ошибки метода, а не мера остановки.",
    "E := σ_s/e_s (H-E) — гипотеза проекта; λ_max — только диагностика теоремы P82, не критерий. Предел нагрузки пластины не установлен; "
    "q_c полосы — нижняя граница безопасного диапазона (БК-3).",
    "Не воспроизводит эксперимент P82; параметры не калибровались по P82. Сертификаты ранга RN-5, RT-7 и пороги постоянного J не переносятся.",
)


class OptionError(Exception):
    pass


def add_parser(commands) -> None:
    run = commands.add_parser(
        COMMAND, help="физически нелинейная пластина CCCC, N = 1, ILY-INC-EXP, монотонное нагружение; только исследование (D-071)",
        description="R11: МППУ (внешний цикл) → КК-МВИ N = 1 (внутренний), закон σ_i = σ_s(1 − exp(−e_i/e_s)), c_J = 4/3. Результат всегда "
                    "RESEARCH / NOT_QUALIFIED. Единицы СИ. Числа остановки — PROPOSED (рецензия 6.2) или заданные пользователем.",
    )
    for name, unit, text in (("a", "m", "сторона вдоль x"), ("b", "m", "сторона вдоль y"), ("t", "m", "толщина"),
                             ("sigma-s", "Pa", "σ_s закона"), ("e-s", "", "e_s закона")):
        run.add_argument(f"--{name}", type=float, required=True, metavar="VALUE", help=text + (f", {unit}" if unit else ""))
    run.add_argument("--q", type=float, nargs="+", required=True, metavar="Q", help="уровни нагрузки, Па, строго возрастают")
    run.add_argument("--nx", type=int, required=True, metavar="N", help=f"интервалов по x, {ld.N_MIN}…{ld.N_MAX}")
    run.add_argument("--ny", type=int, required=True, metavar="N", help=f"интервалов по y, {ld.N_MIN}…{ld.N_MAX}")
    run.add_argument("--out", type=Path, required=True, metavar="DIR", help="новая папка результатов (не должна существовать или должна быть пустой)")
    group = run.add_argument_group("численная политика", "По умолчанию — предложенные рецензией 6.2 числа (PROPOSED, не утверждены). "
                                   "Остальные пороги не заданы: величины записываются, критерии не применяются.")
    for name in ("tau_out", "rho_max"):
        group.add_argument(f"--{name.replace('_', '-')}", type=float, metavar="VALUE", help=f"по умолчанию {PROPOSED_VALUES[name]!r} (PROPOSED)")
    for name in ("n_max", "s_max"):
        group.add_argument(f"--{name.replace('_', '-')}", type=int, metavar="N", help=f"по умолчанию {PROPOSED_VALUES[name]!r} (PROPOSED)")
    for name in OPTIONAL:
        kind = int if name == "m_diverging" else float
        group.add_argument(f"--{name.replace('_', '-')}", type=kind, metavar="VALUE", help="не задано по умолчанию (NOT_SET)")
    group.add_argument("--elastic-restart", action="store_true", help="вариант A (OD-3): упругий J в начале каждого уровня")
    group.add_argument("--relaxation", action="store_true", help="6.3: J ← (J_new + J_old)/2 как защитная мера при ρ̂ ≥ 1")
    run.add_argument("--progress", action="store_true", help=f"строки «{PROGRESS_PREFIX.strip()} {{json}}» в stdout после каждого внешнего шага")


def policy_of(args) -> Policy:
    values, user = {}, []
    for name in ("tau_out", "rho_max", "n_max", "s_max") + OPTIONAL:
        value = getattr(args, name, None)
        if value is not None:
            values[name] = value
            user.append(name)
    for name in ("tau_out", "rho_max", "tau_res", "tau_J", "j_floor", "eps_lim", "tau_P", "unloading_noise", "c_R"):
        if name in values and (not math.isfinite(values[name]) or values[name] <= 0):
            raise OptionError(f"--{name.replace('_', '-')} должно быть конечным и положительным")
    if "rho_max" in values and not values["rho_max"] < 1:
        raise OptionError("--rho-max должно быть меньше 1")
    for name in ("n_max", "s_max", "m_diverging"):
        if name in values and values[name] < 1:
            raise OptionError(f"--{name.replace('_', '-')} должно быть не меньше 1")
    if "s_max" in values and values["s_max"] < 2:
        raise OptionError("--s-max должно быть не меньше 2 (критерий проверяется после пары полушагов)")
    return Policy(**values, warm_start=not args.elastic_restart, relaxation=args.relaxation, user_set=tuple(user))


# --- texts -------------------------------------------------------------------------------------------------------------------

def _f(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _qbar(result, q):
    return q * result.problem.ax.length**4 / (result.E0 * result.problem.t**4)


def _w_max(level, problem):
    w = level.field()
    i, j = np.unravel_index(int(np.argmax(np.abs(w))), w.shape)
    return {"value": float(abs(w[i, j])), "i": int(i), "j": int(j), "x": float(i * problem.ax.h), "y": float(j * problem.ay.h)}


def level_record(result, level) -> dict:
    problem = result.problem
    last = level.outer_rows[-1] if level.outer_rows else None
    record = {
        "level": level.index, "q": level.q, "q_bar": _qbar(result, level.q), "status": level.status, "accepted": level.accepted,
        "reason": level.reason, "n": level.n, "half_steps": level.half_steps, "role": "research" if level.accepted else (
            "diagnostic" if level.has_field else None),
        "w_centre": None if last is None else _f(last.w_centre),
        "w_centre_over_t": None if last is None or last.w_centre is None else last.w_centre / problem.t,
        "w_max": _w_max(level, problem) if level.has_field else None,
        "e_max_over_e_s": None if last is None else _f(last.e_max_ratio), "lambda_max": None if last is None else _f(last.lambda_max),
        "theorem_domain": level.theorem_domain, "J_min_over_J0": None if last is None else _f(last.J_min_ratio),
        "rho_hat": None if last is None else _f(last.rho_hat), "error_estimate": None if last is None else _f(last.error_estimate),
        "residual_Y": None if last is None else _f(last.residual_Y), "residual_X": None if last is None else _f(last.residual_X),
        "dJ_max_over_J0": None if last is None else _f(last.dJ_max), "full_residual": _f(level.full_residual),
        "q_over_q_strip": level.q / result.q_strip, "above_safe_range": level.above_safe_range,
        "unloading_min_ratio": _f(level.unloading_min_ratio),
        "criteria": json.loads(json.dumps(level.criteria, default=_f)) if level.criteria else None,
    }
    if level.has_field:
        tag = "" if level.accepted else "diagnostic_"
        record["files"] = {"factors": f"factors_{level.index}.csv", "field": f"field_{tag}{level.index}.csv",
                           "nonlinear_fields": f"nonlinear_fields_{tag}{level.index}.csv", "stiffness_cells": f"stiffness_cells_{level.index}.csv"}
        fields = rs.level_fields(problem, level)
        record["checks"] = {"stress_intensity_identity": rs.stress_intensity_check(fields),
                            "moment_from_stresses_Mx": rs.moment_from_stress_check(problem, level)}
        record["extremes"] = {k: {"min": float(np.min(v)), "max": float(np.max(v))} for k, v in fields.items()}
    return record


def _load_deflection_csv(result) -> str:
    header = ("level", "q [Pa]", "q_bar [1]", "w_centre [m]", "w_centre_over_t [1]", "w_max [m]", "status", "accepted", "n", "half_steps",
              "e_max_over_e_s", "lambda_max", "J_min_over_J0", "rho_hat", "residual_Y", "residual_X", "error_estimate", "dJ_max_over_J0",
              "full_residual_diagnostic", "above_safe_range", "theorem_domain")
    rows = []
    for level in result.levels:
        last = level.outer_rows[-1] if level.outer_rows else None

        def g(name, last=last):
            return None if last is None else getattr(last, name)
        rows.append((level.index, level.q, _qbar(result, level.q), g("w_centre"), None if g("w_centre") is None else g("w_centre") / result.problem.t,
                     g("w_max"), level.status, level.accepted, level.n, level.half_steps, g("e_max_ratio"), g("lambda_max"), g("J_min_ratio"),
                     g("rho_hat"), g("residual_Y"), g("residual_X"), g("error_estimate"), g("dJ_max"), level.full_residual,
                     level.above_safe_range, level.theorem_domain))
    return cli._csv_text(header, rows, (f"{APPLICATION_STATUS}; {MODEL}; q_bar = q a^4 / (E_0 t^4), E_0 = sigma_s / e_s.",))


def _history_outer_csv(result) -> str:
    header = ("level", "n", "delta", "rho_hat", "error_estimate", "criterion_8a", "dJ_max_over_J0", "residual_Y", "residual_X", "J_min_over_J0",
              "e_max_over_e_s", "lambda_max", "s", "inner_status", "inner_residual", "tau_in", "inner_energy_increase_max", "w_centre", "w_max",
              "relaxed")
    rows = [(level.index, r.n, r.delta, r.rho_hat, r.error_estimate, r.criterion_8a, r.dJ_max, r.residual_Y, r.residual_X, r.J_min_ratio,
             r.e_max_ratio, r.lambda_max, r.s, r.inner_status, r.inner_residual, r.tau_in, r.inner_energy_increase_max, r.w_centre, r.w_max,
             r.relaxed) for level in result.levels for r in level.outer_rows]
    return cli._csv_text(header, rows, (f"{APPLICATION_STATUS}; residual_* — проектированные невязки с J(w^(n)) (6.1-8b).",))


def _history_inner_csv(result) -> str:
    header = ("level", "n", "s", "direction", "frozen_energy [N·m]", "energy_rounding [N·m]", "dw_inf", "projected_residual", "threshold")
    rows = [(level.index, n, r.s, r.direction, r.energy, r.energy_rounding, r.dw_inf, r.residual, r.threshold)
            for level in result.levels for n, r in level.inner_rows]
    return cli._csv_text(header, rows, (f"{APPLICATION_STATUS}; энергия замороженной задачи Π_J(n) после каждого полушага.",))


def _level_texts(result, level) -> dict:
    problem = result.problem
    tag = "" if level.accepted else "diagnostic_"
    status_note = f"уровень {level.index}, статус {level.status}" + ("" if level.accepted else
                                                                     " — DIAGNOSTIC: уровень не принят, значения только для диагностики")
    texts = {}
    rows = [("X", k + 1, float(v)) for k, v in enumerate(level.X)] + [("Y", k + 1, float(v)) for k, v in enumerate(level.Y)]
    texts[f"factors_{level.index}.csv"] = cli._csv_text(("factor", "index", "value"), rows, (f"{APPLICATION_STATUS}; {status_note}; w = X ⊗ Y на внутренних узлах.",))
    fields = rs.level_fields(problem, level)
    x, y = problem.ax.nodes(), problem.ay.nodes()
    nx, ny = problem.ax.n, problem.ay.n
    w = fields["w"]
    texts[f"field_{tag}{level.index}.csv"] = cli._csv_text(("i", "j", "x [m]", "y [m]", "w [m]"),
                                                            ((i, j, float(x[i]), float(y[j]), float(w[i, j])) for i in range(nx + 1) for j in range(ny + 1)),
                                                            (f"{APPLICATION_STATUS}; {status_note}.",))
    names = [name for name, _, _ in rs.FIELD_COLUMNS]
    header = ["i", "j", "x [m]", "y [m]"] + [f"{name} [{unit}]" for name, unit, _ in rs.FIELD_COLUMNS]
    texts[f"nonlinear_fields_{tag}{level.index}.csv"] = cli._csv_text(
        header, ([i, j, float(x[i]), float(y[j])] + [float(fields[k][i, j]) for k in names] for i in range(nx + 1) for j in range(ny + 1)),
        (f"{APPLICATION_STATUS}; {status_note}; напряжения по K-7 поточечно, низ z = +t/2, верх z = −t/2; линейные моменты R6 не применяются.",))
    Jc, Pc = level.J_cells, level.curv.P_cells
    texts[f"stiffness_cells_{level.index}.csv"] = cli._csv_text(
        ("c_x", "c_y", "x_centre [m]", "y_centre [m]", "J_c [N·m]", "P_c [1/m^2]", "kxy [1/m]"),
        ((cx, cy, float((cx + 0.5) * problem.ax.h), float((cy + 0.5) * problem.ay.h), float(Jc[cx, cy]), float(Pc[cx, cy]),
          float(level.curv.kxy_cells[cx, cy])) for cx in range(nx) for cy in range(ny)),
        (f"{APPLICATION_STATUS}; {status_note}; J_c на ячейках (вариант E).",))
    return texts


def result_texts(args, argv, result) -> dict:
    texts = {}
    if result.problem is not None:
        texts[LOAD_DEFLECTION] = _load_deflection_csv(result)
        texts[HISTORY_OUTER] = _history_outer_csv(result)
        texts[HISTORY_INNER] = _history_inner_csv(result)
        for level in result.levels:
            if level.has_field:
                texts.update(_level_texts(result, level))
    problem = result.problem
    document = {
        "schema": SCHEMA,
        "program": {"command": "python -m kkvim " + " ".join(argv), "argv": list(argv), "calls": ["kkvim.nonlinear.loading.run_nonlinear_cccc_n1"]},
        "provenance": {**software_provenance(), "module": "kkvim.cli_nonlinear"},
        "application_status": APPLICATION_STATUS,
        "decision": DECISION,
        "specification": {"file": SPEC, "sha256": SPEC_SHA256, "sections": "3–9", "owner_decisions": "OD-1…OD-5, OD-7, OD-8, OD-10 (D-071); OD-6 — числа не утверждены"},
        "nonlinear": {
            "model": MODEL, "model_text": MODEL_TEXT, "c_J": th.C_J, "mu": 0.5, "theory": "deformation theory, simple loading",
            "law": "sigma_i = sigma_s (1 - exp(-e_i / e_s))", "E_hypothesis": "H-E: E := sigma_s / e_s (OD-2, project hypothesis, diagnostic only)",
            "boundary": "CCCC", "N": 1, "scheme": "outer MPPU (Birger 2°, secant), inner KK-VIM N = 1 (Y1, X2, Y3, ...), D-022",
            "initial_state": "elastic J_0 = c_J E_0 t^3 / 12 (Birger 1°); X0 = sin^2(pi x / a); first half-step solves Y",
            "warm_start": "variant B: J, X of the previous accepted level" if result.policy.warm_start else "variant A: elastic J at every level",
            "discretization": "variant E (review 5.2): J_n at nodes, J_c on cells; discrete problem R(w) = H_J(w) w - F = 0 without a potential",
            "half_step_solver": "banded Cholesky (scipy.linalg.solveh_banded); DST-I, SMW, RN-5, RT-7, eta-guard not used",
            "references": list(REFERENCES),
            "full_2d_residual_role": "diagnostic of the N = 1 method error, not a stopping measure",
        },
        "input": {**{name: {"value": cli._number(value), "unit": unit} for name, value, unit in
                     (("a", args.a, "m"), ("b", args.b, "m"), ("t", args.t, "m"), ("sigma_s", args.sigma_s, "Pa"), ("e_s", args.e_s, "1"))},
                  "q_levels": {"value": [cli._number(q) for q in args.q], "unit": "Pa"}, "n_x": args.nx, "n_y": args.ny},
        "derived": None if problem is None else {
            "E0": {"value": result.E0, "unit": "Pa", "definition": "sigma_s / e_s"},
            "J0": {"value": result.J0, "unit": "N·m", "definition": "c_J E_0 t^3 / 12"},
            "q_strip": {"value": result.q_strip, "unit": "Pa", "definition": "q_c l^2 = 16 M_inf of the clamped strip, l = min(a, b); lower bound of the safe range (BK-3)"},
            "q_bar_definition": "q a^4 / (E_0 t^4)",
            "beta": args.e_s * min(args.a, args.b) ** 2 / args.t**2,
            "M_inf": th.moment_limit_cylindrical(args.sigma_s, args.t), "M0_biaxial": th.moment_limit_biaxial(args.sigma_s, args.t),
            "theorem_domain": "e_max < e_s ln 2 (lambda_max < 1/2 under H-E)",
        },
        "numerical_policy": result.policy.record(),
        "status": result.status,
        "reason": result.reason,
        "levels_requested": len(args.q),
        "levels_computed": len(result.levels),
        "levels_accepted": len(result.accepted),
        "not_run": [cli._number(q) for q in result.not_run],
        "levels": [] if problem is None else [level_record(result, level) for level in result.levels],
        "limits": list(LIMITS),
        "files": sorted(texts),
    }
    texts[cli.RESULT] = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return texts


# --- saving ------------------------------------------------------------------------------------------------------------------

def check_folder(out: Path, model: str = "R11") -> None:
    """``model``: the label in the message (R11 here; R10 and R12 share this check)."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise cli.OutputExistsError(f"{out} уже существует и не пуста: {model} не перезаписывает папки результатов; укажите новую папку")


def save(out: Path, texts: dict, model: str = "R11") -> Path:
    """Write the package into a hidden sibling folder and rename it to ``out`` (``out`` must not exist or be empty)."""
    parent = out.resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=parent, prefix=f".{out.name}.kkvim-partial-"))
    try:
        for name, text in texts.items():
            with open(stage / name, "x", encoding="utf-8", newline="") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
        check_folder(out, model)
        if out.exists():
            out.rmdir()
        os.rename(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return out


def exit_code(result) -> int:
    if result.status == ld.COMPLETED_ALL_LEVELS:
        return cli.EXIT_CONVERGED
    if result.status == ld.NOT_EXECUTED_OUTSIDE_DOMAIN:
        return cli.EXIT_USAGE
    if result.status == ld.ERROR_INPUT:
        return cli.EXIT_SOLVER_ERROR
    failed = result.failed
    if failed is not None and failed.status == ou.ERROR_NONFINITE:
        return cli.EXIT_SOLVER_ERROR
    return EXIT_PROTECTIVE_STOP


def main(args, argv) -> int:
    try:
        policy = policy_of(args)
        check_folder(args.out)
    except (OptionError, cli.OutputExistsError) as exc:
        cli._say(sys.stderr, f"Расчёт не выполнен: {exc}")
        return cli.EXIT_USAGE
    progress = None
    if args.progress:
        def progress(event):
            cli._say(sys.stdout, PROGRESS_PREFIX + json.dumps(event, default=_f, allow_nan=False))
    try:
        result = ld.run_nonlinear_cccc_n1(args.a, args.b, args.t, args.sigma_s, args.e_s, args.q, args.nx, args.ny, policy, progress)
        texts = result_texts(args, argv, result)
    except KeyboardInterrupt:
        cli._say(sys.stderr, "Расчёт прерван пользователем; результаты не сохранены.")
        return EXIT_INTERRUPTED
    except Exception:  # noqa: BLE001 - reported as an internal error, never as a status of the solver
        return cli._internal_error("расчёт или подготовка результатов")
    code = exit_code(result)
    if result.problem is None:
        cli._say(sys.stderr, f"Расчёт не выполнен: {result.status}: {result.reason}")
        return code
    try:
        save(args.out, texts)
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
    cli._say(stream, f"R11 CCCC N = 1, {MODEL}: {APPLICATION_STATUS}")
    cli._say(stream, f"Статус: {result.status}; принято уровней {len(result.accepted)} из {len(args.q)}" + (f"; {result.reason}" if result.reason else ""))
    for level in result.levels:
        last = level.outer_rows[-1] if level.outer_rows else None
        centre = "—" if last is None or last.w_centre is None else f"{last.w_centre!r} м"
        cli._say(stream, f"  уровень {level.index}: q = {level.q!r} Па, {level.status}, n = {level.n}, полушагов {level.half_steps}, w_centre = {centre}")
    cli._say(stream, f"Результаты: {args.out.resolve()}")
    return code
