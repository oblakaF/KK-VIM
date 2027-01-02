"""Integrity record of a saved R10 / R12 package (``kkvim.package-integrity/1``; post-audit QA F-2). Engineering level (AGENTS.md, level В).

A package of the schemas ``kkvim.cli.r10_vk/2`` and ``kkvim.cli.r12_combined/2`` is written with

- ``result.json`` holding ``"integrity": {"contract": CONTRACT, "manifest": MANIFEST, "algorithm": ALGORITHM}``;
- ``integrity.json`` (MANIFEST): the contract, the package schema, the algorithm and the SHA-256 of the bytes of ``result.json`` and
  of every file listed in ``result.json["files"]`` (exactly these names).

The reader (kkvim_gui.backend.vk_package) refuses a package of these schemas whose record is missing, null, malformed, incomplete or
does not match the bytes. The schemas ``/1`` (written before this contract) are read as legacy and marked unverified.

Trust boundary: the checksums detect an accidental or partial change of the files after saving (a file edited, replaced, truncated,
a key of result.json changed or removed). They are not an authentication: whoever rewrites the data files, result.json and
integrity.json consistently (or rewrites a package as a legacy one of schema /1 without the record) is not detected.
"""

import hashlib
import json

CONTRACT = "kkvim.package-integrity/1"
MANIFEST = "integrity.json"
ALGORITHM = "sha256"
SCOPE = ("SHA-256 of the bytes of result.json and of every file of result.json['files'] as written; detects a change of the files "
         "after saving, not an authentication (a consistent rewrite of the package with this record is not detected)")


def pointer() -> dict:
    """The block ``result.json["integrity"]`` of a package of this contract."""
    return {"contract": CONTRACT, "manifest": MANIFEST, "algorithm": ALGORITHM}


def manifest_text(texts: dict, schema: str) -> str:
    """The text of MANIFEST for the files ``texts`` ({name: text}, result.json included), written as UTF-8 without newline
    translation (kkvim.cli._write_temporary), so that the SHA-256 of the text is the SHA-256 of the file."""
    files = {name: hashlib.sha256(texts[name].encode("utf-8")).hexdigest() for name in sorted(texts)}
    return json.dumps({"contract": CONTRACT, "package_schema": schema, "algorithm": ALGORITHM, "files": files, "scope": SCOPE},
                      ensure_ascii=False, indent=2) + "\n"
