#!/bin/sh
# Pre-commit hook self-test of the CI (moved unchanged from the repo-guard job of ci.yml so that the PR gate and the
# push checks run the same commands). Guards against a self-test that passes vacuously: it must still exercise
# rejection of publications, archives and scratch/ files, plus the control case that an ordinary file is accepted.
set -e
log=$(mktemp)
trap 'rm -f "$log"' EXIT
status=0
sh .githooks/test-pre-commit.sh > "$log" 2>&1 || status=$?
cat "$log"
[ "$status" -eq 0 ] || { echo "hook self-test exited with $status"; exit "$status"; }
for desc in \
  "force-added PDF in references/" \
  "PDF content under a .txt name" \
  "DjVu file" \
  "DOC file" \
  "DOCX file" \
  "ZIP archive" \
  "7z archive" \
  "file in scratch/" \
  "file in nested scratch/"
do
  grep -qxF "PASS  reject  $desc" "$log" \
    || { echo "missing rejection case: $desc"; exit 1; }
done
grep -qxF "PASS  accept  plain Markdown document" "$log" \
  || { echo "missing acceptance control case"; exit 1; }
grep -qxF "pre-commit self-test: ALL PASSED" "$log"
