"""Machine-readable files of a result: manifest.json, history.csv and the field file (GUI_DESIGN.md, 3.3, 8.4). Qt-free.

- The field file is named by the field role of the outcome (``RunOutcome.field_role``, one rule of the adapter):
  field.csv — accepted R3 CONVERGED; field_research.csv — a research or PROVISIONAL run that ended as requested;
  field_diagnostic.csv — the field of the last completed half-step of a run that did not; no field — no file.
  The manifest (schema 2) states the role (code in ``statuses.field_role`` and ``results.field_role_code``; the text in
  ``results.field_role`` as in schema 1), the actual file name, the original solver status and reason, the
  scientific status, whether the requested run completed, the completed and the requested s, the route and its
  decisions and limits. ``read_manifest`` also reads schema 1 (written before the field roles) for the same keys.
- A result is written only into a new or empty folder: an existing package is never overwritten.

- Units are explicit: every dimensional value in JSON is {"value", "unit"}; every CSV column header
  carries its unit in brackets ("[1]" for dimensionless values).
- Statuses are explicit: data origin, solver status, stop, scientific status and, for R4, the mark
  PROVISIONAL / NOT_QUALIFIED in the manifest, in the first CSV line and in the R4 history column "mark".
- Demonstration data: first CSV line "# TEST DATA", ``data_origin: "demo"`` (GUI_DESIGN.md, 9).
- Numbers use the decimal point and Python's shortest round-trip representation (``repr``), so the
  exported values are bit-identical to the solver values; NaN and infinities are written as null/empty.
"""

import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from kkvim_gui import program_version
from kkvim_gui.backend.outcome import RunOutcome

SCHEMA_VERSION = 2
SCHEMA_VERSIONS_READ = (1, 2)
ROLE_TEXT = {
    "accepted": "accepted solver result: field of the last completed half-step of an R3 run with CONVERGED",
    "research": "research field: the run ended as requested; RESEARCH / PROVISIONAL / NOT_QUALIFIED, never a qualified result",
    "diagnostic": "diagnostic only: field of the last completed half-step of a run that did not end as requested; not a result",
}
SI_INPUT = {"a": "m", "b": "m", "t": "m", "E": "Pa", "nu": "1", "q": "Pa"}
FIELD_COLUMNS = (("i", ""), ("j", ""), ("x", "m"), ("y", "m"), ("w", "m"), ("w_bar", "1"))


def _plain(value):
    """JSON-compatible value: numpy scalars to Python, non-finite floats to None."""
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _cell(value):
    """CSV text of a value: repr for floats (round-trip), true/false, empty for None or non-finite."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return repr(value) if math.isfinite(value) else ""
    return str(value)


def _quantity(value, unit):
    return {"value": _plain(value), "unit": unit}


def marks(outcome: RunOutcome) -> list[str]:
    """Marks that every exported file of this result must carry, most important first."""
    out = []
    if outcome.is_demo:
        out.append("TEST DATA")
    if outcome.mark:
        out.append(outcome.mark)
    if outcome.diagnostic_only:
        out.append("DIAGNOSTIC: the run ended with a solver error; not a result" if outcome.is_error else
                   f"DIAGNOSTIC: the run stopped with {outcome.status}; field of the last completed half-step, not a result")
    elif outcome.is_error:
        out.append("DIAGNOSTIC: the run ended with a solver error; not a result")
    return out


def scientific_status(outcome: RunOutcome) -> str:
    """The scientific status written to the manifest (and to comparison.csv)."""
    return outcome.mark or "R3 ACCEPTED solver (D-043); a single run is not a scientific acceptance"


def field_file_name(outcome: RunOutcome) -> str | None:
    """The file name of the field of ``outcome`` (role, TEST DATA suffix), or None without a field."""
    if outcome.field_file is None:
        return None
    return f"{outcome.field_file}{'_TEST-DATA' if outcome.is_demo else ''}.csv"


def manifest(outcome: RunOutcome, run_meta: dict | None = None, log=(), files=None) -> dict:
    r = outcome.request
    extremum = outcome.extremum()
    field_name = (files or {}).get("field")
    data = {
        "schema_version": SCHEMA_VERSION,
        "data_origin": outcome.origin,
        "marks": marks(outcome),
        "created": datetime.now().isoformat(timespec="seconds"),
        "program": {"kkvim_gui": program_version(), "versions": _plain(outcome.versions)},
        "run": _plain(run_meta or {}),
        "input": {
            "entered": [{"key": k, "text": text, "unit": unit} for k, text, unit in r.entered],
            "si": {name: _quantity(getattr(r, name), unit) for name, unit in SI_INPUT.items()},
            "supports": r.supports,
            "load": "uniform",
            "theory": "Kirchhoff-Love",
            "N": r.N,
            "grid": {"n_x": r.n_x, "n_y": r.n_y},
            "method": _plain(_method(r)),
        },
        "model": {"theory": "Kirchhoff-Love", "supports": r.supports, "N": r.N, "route": outcome.route,
                  "decisions": list(outcome.decisions)},
        "solver": {"stage": outcome.solver, "call": outcome.call, "parameters": _plain(dict(outcome.parameters))},
        "statuses": {
            "solver_status": outcome.status,
            "solver_reason": outcome.reason,
            "error": outcome.error,
            "stop": {"kind": outcome.stop_kind, "text": outcome.stop_text},
            "scientific": {"kind": outcome.science_kind, "text": outcome.science_text},
            "scientific_status": scientific_status(outcome),
            "mark": outcome.mark,
            "requested_run_completed": outcome.requested_completed,
            "field_role": outcome.field_role,
            "field_file": field_name,
        },
        "results": {
            "D": _quantity(outcome.D, "N·m"),
            "s": outcome.s,
            "k": outcome.k,
            "half_steps": {"completed": outcome.s, "requested": outcome.s_requested},
            "field_available": outcome.has_field,
            "field_role": ROLE_TEXT.get(outcome.field_role),  # text, as in schema 1 ("diagnostic only: ..." for diagnostics)
            "field_role_code": outcome.field_role,
            "field_file": field_name,
            "requested_run_completed": outcome.requested_completed,
            "completed_without_error": not outcome.is_error,
            "extremum_by_nodes": None if extremum is None else {
                "i": extremum["i"], "j": extremum["j"], "x": _quantity(extremum["x"], "m"),
                "y": _quantity(extremum["y"], "m"), "w": _quantity(extremum["w"], "m"),
                "w_bar": _quantity(extremum["w_bar"], "1"),
            },
            "w_bar_definition": "w_bar = w D / (q a^4), MATH_SPEC 2.5",
        },
        "history_columns": [{"key": c.key, "title": c.title, "kind": c.kind,
                             "unit": (c.unit or "1") if c.kind == "number" else None} for c in outcome.columns],
        "diagnostics": _plain(dict(outcome.diagnostics)),
        "notes": list(outcome.notes),
        "limitations": list(outcome.limitations),
        "log": [{"time": t, "level": level, "text": text} for t, level, text in log],
        "files": files or {},
    }
    if outcome.certificate is not None:  # D-075: the certificate record of this run as kkvim wrote it (an optional key of schema 2)
        data["sequence_certificate"] = _plain(outcome.certificate)
    if outcome.source_integrity is not None:  # a result read back from a saved folder: how that folder was checked
        data["source_integrity"] = _plain(outcome.source_integrity)
    if outcome.quantities is not None:  # the binary64 values of D and the normalization of the run (portable reopening)
        data["binary64_quantities"] = _plain(outcome.quantities)
    return data


def _method(r) -> dict:
    """The method parameters of the request that its route uses (``request.method_keys``; R4 also its two derived flags).

    A request read back from a historical result keeps the names it could not restore in ``unavailable`` (their values
    are written as null): a later package of the same result never presents them as known."""
    from kkvim_gui.backend.request import ROUTE_R4, method_keys

    keys = method_keys(r.route, r.certified)
    if r.route == ROUTE_R4:
        keys = ("r4_mode", "research_mode", "stop_on_stabilization", "transform", "half_steps")
    method = {key: None if key in r.unavailable else getattr(r, key) for key in keys}
    if r.unavailable:
        method["unavailable"] = list(r.unavailable)
    return method


INTEGRITY_ALGORITHM = "SHA-256"
INTEGRITY_ROLE = ("SHA-256 of every listed file of the package, computed when it was written: detects an accidental change or "
                  "a damaged file. Ordinary digests kept in the same folder — not a signature, not a proof of the authenticity "
                  "or the scientific validity of the result; manifest.json itself is checked by its consistency with the files, "
                  "its input and binary64 quantities by 'manifest_quantities'. The digests are over the exact bytes: every text "
                  "file is UTF-8 with LF line ends; transfer a package without text conversion (a ZIP archive or a binary copy; "
                  "no line-end conversion by git, FTP ASCII mode or an editor), otherwise it is refused as changed.")
TRANSFER_NOTE = ("Переносите пакет без преобразования текста: ZIP-архивом или побайтным копированием. Преобразование концов "
                 "строк (git autocrlf, FTP в режиме ASCII, редактор) меняет байты файлов, и пакет не откроется: "
                 "контрольные суммы SHA-256 не совпадут.")


def write_text_file(path, text: str) -> Path:
    """Write ``text`` as UTF-8 bytes exactly (LF stays LF on every platform; no newline translation): the bytes under the
    SHA-256 digests of a package do not depend on the operating system (QA D-2)."""
    path = Path(path)
    path.write_bytes(text.encode("utf-8"))
    return path


def json_text(document) -> str:
    """The JSON text of a package file (UTF-8, indent 2, LF)."""
    return json.dumps(document, ensure_ascii=False, indent=2)


def quantity_subject(document: dict) -> dict:
    """The part of a manifest whose numbers the digest ``manifest_quantities`` covers: the input, D and the binary64 quantities."""
    inp, res = document.get("input") or {}, document.get("results") or {}
    return {"si": inp.get("si"), "grid": inp.get("grid"), "supports": inp.get("supports"), "N": inp.get("N"),
            "D": res.get("D"), "binary64_quantities": document.get("binary64_quantities")}


def canonical_sha256(obj) -> str:
    """SHA-256 of the canonical JSON of ``obj`` (sorted keys, no spaces, ASCII; repr of a float is the shortest round trip,
    the same text on every platform)."""
    import hashlib

    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def sha256_file(path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def integrity_block(paths: dict, document: dict | None = None) -> dict:
    """The ``integrity`` key of the manifest: SHA-256 of every written file of ``paths`` except the manifest itself and, with
    the manifest ``document``, of its input and binary64 quantities (``manifest_quantities``)."""
    files = {Path(p).name: sha256_file(p) for name, p in paths.items() if name != "manifest"}
    block = {"algorithm": INTEGRITY_ALGORITHM, "files": dict(sorted(files.items())), "role": INTEGRITY_ROLE,
             "transfer": TRANSFER_NOTE}
    if document is not None:
        block["manifest_quantities"] = canonical_sha256(quantity_subject(document))
    return block


def _header_lines(outcome: RunOutcome) -> list[str]:
    lines = [f"# {m}" for m in marks(outcome)]
    lines.append(f"# solver {outcome.solver} ({outcome.call}); status {outcome.status}; {outcome.request.supports}; "
                 f"N = {outcome.request.N}; grid {outcome.request.n_x} x {outcome.request.n_y}; "
                 f"s = {outcome.s} of {outcome.s_requested if outcome.s_requested is not None else '—'}; "
                 f"field role {outcome.field_role or 'none'}")
    return lines


def _write_csv(path: Path, comments, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        for line in comments:
            f.write(line + "\n")
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow([_cell(v) for v in row])


def write_history_csv(outcome: RunOutcome, path) -> Path:
    path = Path(path)
    header = [f"{c.key} [{c.unit or '1'}]" if c.kind == "number" and c.key not in ("s", "k") else c.key
              for c in outcome.columns]
    rows = ([row.get(c.key) for c in outcome.columns] for row in outcome.history)
    _write_csv(path, _header_lines(outcome), header, rows)
    return path


def write_field_csv(outcome: RunOutcome, path) -> Path:
    if not outcome.has_field:
        raise ValueError("the result has no field")
    path = Path(path)
    header = [name if not unit else f"{name} [{unit}]" for name, unit in FIELD_COLUMNS]
    x, y, w, w_bar = outcome.x, outcome.y, outcome.w, outcome.w_bar

    def rows():
        for i in range(len(x)):
            for j in range(len(y)):
                yield (i, j, x[i], y[j], w[i, j], w_bar[i, j])

    _write_csv(path, _header_lines(outcome), header, rows())
    return path


def new_folder(folder) -> Path:
    """Create ``folder``; an existing non-empty folder is refused (FileExistsError): a package is never overwritten."""
    folder = Path(folder)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise FileExistsError(f"папка уже существует и не пуста, расчёт в ней не перезаписывается: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def allocate_folder(parent, base: str) -> Path:
    """Create and return a new empty folder ``parent/base``, or ``base_2``, ``base_3``, ... when the name is taken.

    Each candidate is created with ``mkdir`` without ``exist_ok`` (atomic), so two reports of one calculation in the same second
    get two folders, and an existing report or calculation folder is never reused or overwritten (R89-REP-1)."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    for index in range(1, 10_000):
        folder = parent / (base if index == 1 else f"{base}_{index}")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
    raise FileExistsError(f"нет свободного имени папки: {parent / base}")


def write_result(outcome: RunOutcome, folder, run_meta=None, log=(), include_field=True) -> dict:
    """manifest.json, history.csv and (if requested and available) the field file of its role in a new ``folder``."""
    folder = new_folder(folder)
    suffix = "_TEST-DATA" if outcome.is_demo else ""
    paths = {"history": write_history_csv(outcome, folder / f"history{suffix}.csv")}
    moments = {"available": False, "reason": "поле не выгружается" if outcome.has_field else "поля нет"}
    if include_field and outcome.has_field:
        paths["field"] = write_field_csv(outcome, folder / field_file_name(outcome))
        moments = write_moments(outcome, folder, paths)
    files = {name: path.name for name, path in paths.items()}
    manifest_path = folder / f"manifest{suffix}.json"
    document = manifest(outcome, run_meta, log, files)
    document["moments"] = moments
    document["integrity"] = integrity_block(paths, document)
    write_text_file(manifest_path, json_text(document))
    paths["manifest"] = manifest_path
    return paths


def write_moments(outcome: RunOutcome, folder, paths: dict) -> dict:
    """R6: moments_research.csv or moments_diagnostic.csv and moments.json (the CLI text of kkvim.cli_moments) in
    ``folder``; ``paths`` gets "moments" and "moments_json". Returns the manifest block (status, files, or the reason)."""
    from kkvim_gui.backend import kkvim_adapter

    try:
        files = kkvim_adapter.moment_files(outcome)
    except kkvim_adapter.MomentsUnavailable as exc:
        return {"available": False, "reason": str(exc)}
    folder = Path(folder)
    suffix = "_TEST-DATA" if outcome.is_demo else ""
    stem = files["csv_name"][:-4]
    csv_path = folder / f"{stem}{suffix}.csv"
    csv_text = ("# TEST DATA" + chr(10) if outcome.is_demo else "") + files["csv"]
    write_text_file(csv_path, csv_text)
    doc = dict(files["json"], file=csv_path.name, data_origin=outcome.origin)
    json_path = folder / f"moments{suffix}.json"
    write_text_file(json_path, json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False))
    paths["moments"], paths["moments_json"] = csv_path, json_path
    return {"available": True, "status": doc["status"], "role": doc["role"], "file": csv_path.name,
            "document": json_path.name, "conventions": doc["conventions"],
            "note": "R6 research postprocessing; the status of the displacement result is not transferred"}


def _legacy_role(data: dict) -> str | None:
    """The field role of a schema 1 manifest by the rule of schema 2 (its file was always field.csv)."""
    results, statuses = data.get("results", {}), data.get("statuses", {})
    if not results.get("field_available"):
        return None
    if str(results.get("field_role") or "").startswith("diagnostic"):
        return "diagnostic"
    if statuses.get("solver_status") == "CONVERGED" and data.get("solver", {}).get("stage") == "R3":
        return "accepted"
    if statuses.get("mark"):  # R4: the files of schema 1 do not record the mode's end
        return "research" if statuses.get("stop", {}).get("kind") in ("met", "none") else "diagnostic"
    return "diagnostic"


def read_manifest(path) -> dict:
    """A manifest of schema 1 or 2 with the keys of schema 2 that every reader needs (field role and file, statuses).

    Schema 1 did not record the role: it is derived from its statuses by the rule of schema 2, its field file keeps
    its actual name (field.csv) and ``legacy`` is True. Another schema is refused (ValueError).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = data.get("schema_version")
    if version not in SCHEMA_VERSIONS_READ:
        raise ValueError(f"manifest schema {version!r} is not supported; supported: {SCHEMA_VERSIONS_READ}")
    statuses, results, files = data.get("statuses", {}), data.get("results", {}), data.get("files", {})
    role = statuses.get("field_role") if version == 2 else _legacy_role(data)
    return {
        "schema_version": version, "legacy": version == 1, "data_origin": data.get("data_origin"),
        "marks": data.get("marks", []), "supports": data.get("input", {}).get("supports"), "N": data.get("input", {}).get("N"),
        "solver_status": statuses.get("solver_status"), "solver_reason": statuses.get("solver_reason"),
        "scientific": statuses.get("scientific"), "mark": statuses.get("mark"),
        "requested_run_completed": results.get("requested_run_completed") if version == 2 else None,
        "field_role": role, "field_file": files.get("field"),
        "s_completed": results.get("s"), "s_requested": results.get("half_steps", {}).get("requested") if version == 2 else None,
    }
