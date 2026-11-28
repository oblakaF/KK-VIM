"""``python -m kkvim run-fsdt`` (R8) and ``python -m kkvim run-tsdt`` (R9): plates with transverse shear by the KK-VIM (D-072).

    python -m kkvim run-fsdt --a 1 --b 1 --t 0.1 --E 2.1e11 --nu 0.3 --q 1e4 --bc CC --nx 32 --ny 32 --out DIR
    python -m kkvim run-tsdt --a 1 --b 1 --t 0.1 --E 2.1e11 --nu 0.3 --q 1e4 --bc CC --nx 32 --ny 32 --out DIR

The commands call ``kkvim.shear.run.run`` and write what it returns. Every result is RESEARCH_ONLY / NOT_QUALIFIED. The numbers of
the stop are PROPOSED (the values of the reviewed checks) or NOT_SET; given explicitly they are USER_SUPPLIED
(``kkvim.shear.policy``). A CC calculation of R9 is always repeated on 2n and carries DISCRETIZATION_ERROR_ESTIMATE (review R9 5.3).

Saving: ``--out`` must not exist or be an empty folder; the files are written into a hidden sibling folder
``.<name>.kkvim-partial-*`` and renamed to ``--out`` at the end, so ``--out`` holds a complete package or does not exist.

Files: result.json (model, input, policy with the status of every number, status, warnings, result or null); history.csv
(every half-step: energy, rounding bound, delta_s, cond, changes per cycle); with a numerical result only: fields.npz (SI fields
on the nodes, through-thickness profiles, z), factors.npz (X_f, Y_f of every field), field_values.csv (nodal table).
A status ERROR_* writes result.json and history.csv without any field (no numerical result, review R8 9.3).

Exit codes (the convention of ``kkvim.cli``): 0 CONVERGED (eps_E and eps_w given and met); 1 MAX_HALFSTEPS (a saved result with a
label: no stopping criterion met or set); 2 command line or folder; 3 input outside the domain; 4 saving failed; 5 internal error;
6 a protective status ERROR_* (no numerical result); 130 interrupted.
"""

import csv
import io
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
from kkvim.shear import APPLICATION_STATUS, policy
from kkvim.shear import run as sr

COMMANDS = {"run-fsdt": "fsdt", "run-tsdt": "tsdt"}
SCHEMA = "kkvim.cli.shear/1"
PROGRESS_PREFIX = "KKVIM-PROGRESS "
EXIT_PROTECTIVE_STOP = 6
EXIT_INPUT = 3
EXIT_INTERRUPTED = 130
RESULT, HISTORY, FIELDS, FACTORS, VALUES = "result.json", "history.csv", "fields.npz", "factors.npz", "field_values.csv"
TABLE_COLUMNS = ("w", "psi_x", "psi_y", "Mx", "My", "Mxy", "Qx", "Qy", "sigma_x_bottom", "sigma_y_bottom", "tau_xy_bottom",
                 "tau_xz_kinematic_top", "tau_yz_kinematic_top", "Px", "Py", "Rx", "Ry")
UNITS = {"w": "m", "psi_x": "1", "psi_y": "1", "Mx": "N·m/m", "My": "N·m/m", "Mxy": "N·m/m", "Qx": "N/m", "Qy": "N/m",
         "Px": "N·m", "Py": "N·m", "Rx": "N·m", "Ry": "N·m"}


def add_parser(commands) -> None:
    for command, theory in COMMANDS.items():
        name = "R8 Уфлянд–Миндлин (FSDT)" if theory == "fsdt" else "R9 Редди (TSDT)"
        p = commands.add_parser(command, help=f"{name}: КК-МВИ для трёх полей; только исследование (D-072)",
                                description=f"{name}: статика, изотропная пластина, q = const, одинаковые условия SSH или CC на четырёх "
                                            "кромках. Результат всегда RESEARCH_ONLY / NOT_QUALIFIED. Единицы СИ.")
        for arg, unit, text in (("a", "m", "сторона вдоль x"), ("b", "m", "сторона вдоль y"), ("t", "m", "полная толщина"),
                                ("E", "Pa", "модуль упругости"), ("nu", "", "коэффициент Пуассона"), ("q", "Pa", "нагрузка (вниз)")):
            p.add_argument(f"--{arg}", type=float, required=True, metavar="VALUE", help=text + (f", {unit}" if unit else ""))
        p.add_argument("--bc", choices=("SSH", "CC"), required=True, help="SSH: w = ψ_s = 0; CC: " +
                       ("w = ψ_n = ψ_s = 0 (III.58)" if theory == "fsdt" else "w = ∂w/∂n = ψ_n = ψ_s = 0"))
        p.add_argument("--nx", type=int, required=True, metavar="N", help=f"интервалов по x, чётное, {policy.GRID_MIN}…{policy.GRID_MAX}")
        p.add_argument("--ny", type=int, required=True, metavar="N", help=f"интервалов по y, чётное, {policy.GRID_MIN}…{policy.GRID_MAX}")
        p.add_argument("--out", type=Path, required=True, metavar="DIR", help="новая папка результатов")
        if theory == "fsdt":
            p.add_argument("--kappa2", type=float, metavar="VALUE", help="κ², по умолчанию 5/6 (OD-R8-2); допустимо π²/12")
        g = p.add_argument_group("метод и численная политика", "Числа остановки NUMERICAL_SPEC не утверждены: без --eps-E и --eps-w "
                                 "расчёт делает s_max полушагов и заканчивается MAX_HALFSTEPS (результат с меткой).")
        g.add_argument("--N", type=int, default=1, metavar="N", help="число членов; 1 (стандарт), 2–3 только с --mode research")
        g.add_argument("--s-max", type=int, metavar="N", help=f"по умолчанию {policy.S_MAX_DEFAULT} (PROPOSED)")
        g.add_argument("--eps-E", type=float, metavar="VALUE", help="NOT_SET по умолчанию")
        g.add_argument("--eps-w", type=float, metavar="VALUE", help="NOT_SET по умолчанию")
        g.add_argument("--m-eval", type=float, metavar="VALUE", help=f"множитель оценки округления энергии, по умолчанию {policy.M_EVAL_DEFAULT:g} (PROPOSED)")
        g.add_argument("--rank-rtol", type=float, metavar="VALUE", help="порог ранга множителей (по умолчанию правило numpy)")
        g.add_argument("--tau-solve", type=float, metavar="VALUE", help="NOT_SET по умолчанию (ERROR_SOLVE_ACCURACY только если задано)")
        g.add_argument("--mode", choices=("standard", "research"), default="standard")
        g.add_argument("--start", choices=("compatible", "incompatible"), default="compatible",
                       help="incompatible — только research (review R8 5.2)")
        g.add_argument("--second-grid", action=argparse_bool(), default=None,
                       help="второй расчёт на сетке 2n (для R9 CC всегда)")
        p.add_argument("--progress", action="store_true", help=f"строки «{PROGRESS_PREFIX.strip()} {{json}}» после каждого полушага")


def argparse_bool():
    import argparse
    return argparse.BooleanOptionalAction


def request_of(args, theory) -> sr.Request:
    user = set()
    kw = {}
    for name in ("s_max", "eps_E", "eps_w", "m_eval", "rank_rtol", "tau_solve", "kappa2"):
        v = getattr(args, name, None)
        if v is not None:
            kw[name] = v
            user.add(name)
    return sr.Request(theory=theory, a=args.a, b=args.b, t=args.t, E=args.E, nu=args.nu, q=args.q, bc=args.bc, nx=args.nx,
                      ny=args.ny, N=args.N, mode=args.mode, start=args.start, second_grid=args.second_grid,
                      user=frozenset(user), **kw)


def _num(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    v = float(v)
    return v if math.isfinite(v) else None


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (str, type(None))):
        return obj
    return _num(obj)


HISTORY_COLUMNS = ("phase", "s", "direction", "visible", "Pi", "Pi_quadratic", "delta_eval", "delta_s", "dPi_prev", "increase_bound",
                   "rel_dPi_cycle", "rel_dw_cycle", "residual", "cond_orth", "rank_min", "w_centre", "w_bar_centre", "w_max_abs")


def history_csv(rows, note) -> str:
    buf = io.StringIO()
    buf.write(f"# {APPLICATION_STATUS}; {note}\n")
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(HISTORY_COLUMNS)
    for r in rows:
        wr.writerow(["" if r.get(c) is None else (repr(float(r[c])) if isinstance(r[c], float) else r[c]) for c in HISTORY_COLUMNS])
    return buf.getvalue()


def values_csv(arrays, status) -> str:
    buf = io.StringIO()
    buf.write(f"# {APPLICATION_STATUS}; status {status}; SI units; sigma/tau at z = +t/2 (bottom) or -t/2 (top), z downward\n")
    wr = csv.writer(buf, lineterminator="\n")
    cols = [c for c in TABLE_COLUMNS if c in arrays]
    wr.writerow(["i", "j", "x [m]", "y [m]"] + [f"{c} [{UNITS.get(c, 'Pa')}]" for c in cols])
    x, y = arrays["x"], arrays["y"]
    for i in range(x.size):
        for j in range(y.size):
            wr.writerow([i, j, repr(float(x[i])), repr(float(y[j]))] + [repr(float(arrays[c][i, j])) for c in cols])
    return buf.getvalue()


def npz_bytes(arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def package(args, argv, result: sr.Result) -> dict:
    doc = dict(result.doc)
    files = {HISTORY: history_csv(result.history + result.second_history, "energy and changes of every half-step (review R8 6.5, 6.6)")}
    if doc.get("result") is not None:
        files[FIELDS] = npz_bytes(result.arrays)
        files[FACTORS] = npz_bytes(result.factors)
        files[VALUES] = values_csv(result.arrays, doc["status"])
        doc["fields"] = sorted(k for k in result.arrays)
    doc = {"schema": SCHEMA, "program": {"command": "python -m kkvim " + " ".join(argv), "argv": list(argv),
                                         "calls": ["kkvim.shear.run.run"]},
           "provenance": {**software_provenance(), "module": "kkvim.cli_shear"}, **doc}
    doc["files"] = sorted(list(files) + [RESULT])
    files[RESULT] = json.dumps(_clean(doc), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return files


def check_folder(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise cli.OutputExistsError(f"{out} уже существует и не пуста: R8/R9 не перезаписывают папки результатов")


def save(out: Path, files: dict) -> Path:
    parent = out.resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=parent, prefix=f".{out.name}.kkvim-partial-"))
    try:
        for name, content in files.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            with open(stage / name, "xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        check_folder(out)
        if out.exists():
            out.rmdir()
        os.rename(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return out


def exit_code(status) -> int:
    if status == "CONVERGED":
        return cli.EXIT_CONVERGED
    if status == "MAX_HALFSTEPS":
        return cli.EXIT_NOT_CONVERGED
    if status == "CANCELLED":
        return EXIT_INTERRUPTED
    return EXIT_PROTECTIVE_STOP


def main(args, argv) -> int:
    theory = COMMANDS[args.command]
    try:
        check_folder(args.out)
    except cli.OutputExistsError as exc:
        cli._say(sys.stderr, f"Расчёт не выполнен: {exc}")
        return cli.EXIT_USAGE
    try:
        req = sr.check(request_of(args, theory))
    except sr.InputError as exc:
        cli._say(sys.stderr, f"Расчёт не выполнен (ввод вне области): {exc}")
        return EXIT_INPUT
    progress = None
    if args.progress:
        def progress(event):
            cli._say(sys.stdout, PROGRESS_PREFIX + json.dumps(_clean(event), allow_nan=False))
    try:
        result = sr.run(req, progress)
        files = package(args, argv, result)
    except KeyboardInterrupt:
        cli._say(sys.stderr, "Расчёт прерван пользователем; результаты не сохранены.")
        return EXIT_INTERRUPTED
    except Exception:  # noqa: BLE001 - an internal error, never a status of the solver
        return cli._internal_error("расчёт или подготовка результатов")
    status = result.doc["status"]
    code = exit_code(status)
    if code == EXIT_INTERRUPTED:
        cli._say(sys.stderr, "Расчёт остановлен; результаты не сохранены.")
        return code
    try:
        save(args.out, files)
    except KeyboardInterrupt:
        cli._say(sys.stderr, "Сохранение прервано пользователем; папка результатов не создана.")
        return EXIT_INTERRUPTED
    except cli.OutputExistsError as exc:
        cli._say(sys.stderr, f"Результаты не сохранены: {exc}")
        return cli.EXIT_USAGE
    except OSError as exc:
        cli._say(sys.stderr, f"Результаты не сохранены: {exc}")
        return cli.EXIT_OUTPUT_ERROR
    stream = sys.stdout if code in (0, 1) else sys.stderr
    doc = result.doc
    cli._say(stream, f"{doc['theory_name']}, {req.bc}, N = {req.N}: {APPLICATION_STATUS}")
    cli._say(stream, f"Статус: {status}; полушагов {doc['s']}" + (f"; {doc['detail']}" if doc.get("detail") else "")
             + (f"; предупреждения: {', '.join(doc['warnings'])}" if doc.get("warnings") else ""))
    if doc.get("result"):
        r = doc["result"]
        cli._say(stream, f"  w в центре = {r['w_centre']!r} м; w̄ = wD/(qa⁴) = {r['w_bar_centre']!r}")
        sg = doc.get("second_grid")
        if sg and sg.get("richardson_w_bar_centre") is not None:
            cli._say(stream, f"  сетка 2n: w̄ = {sg['w_bar_centre']!r}; Ричардсон {sg['richardson_w_bar_centre']!r}; "
                             f"оценка ошибки {sg['estimate_relative']:.3g} (DISCRETIZATION_ERROR_ESTIMATE)")
    else:
        cli._say(stream, "  Числового результата нет (защитная остановка); сохранены result.json и history.csv.")
    cli._say(stream, f"Результаты: {args.out.resolve()}")
    return code
