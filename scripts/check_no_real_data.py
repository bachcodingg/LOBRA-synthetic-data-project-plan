"""Data guard: block commits that could carry real data into git.

Fails when a tracked/staged file
  * lives under data/,
  * is a data file (.csv, .parquet, .xlsx, ...) outside tests/fixtures/,
  * is a fixture CSV with more than MAX_FIXTURE_ROWS rows (real data dumped as a "fixture"),
  * is a notebook with outputs (a df.head() on real data would leak rows).

    python scripts/check_no_real_data.py --staged   # pre-commit hook (make hooks)
    python scripts/check_no_real_data.py --all      # CI (make guard)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import PurePosixPath

DATA_SUFFIXES = {".csv", ".tsv", ".parquet", ".feather", ".xlsx", ".xls", ".pkl", ".sqlite", ".db"}
FIXTURE_DIR = "tests/fixtures/"
MAX_FIXTURE_ROWS = 200


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout


def notebook_has_outputs(text: str) -> bool:
    nb = json.loads(text)
    return any(
        cell.get("outputs") or cell.get("execution_count")
        for cell in nb.get("cells", [])
        if cell.get("cell_type") == "code"
    )


def find_problems(paths: Iterable[str], read: Callable[[str], str]) -> list[str]:
    problems = []
    for path in paths:
        p = PurePosixPath(path)
        suffix = p.suffix.lower()
        if p.parts and p.parts[0] == "data":
            problems.append(f"{path}: files under data/ must never be committed")
        elif suffix in DATA_SUFFIXES and not path.startswith(FIXTURE_DIR):
            problems.append(f"{path}: data files belong in data/ (gitignored), not in git")
        elif suffix == ".csv" and path.startswith(FIXTURE_DIR):
            rows = max(len(read(path).splitlines()) - 1, 0)
            if rows > MAX_FIXTURE_ROWS:
                problems.append(f"{path}: {rows} rows; fixtures must be small and fake "
                                f"(max {MAX_FIXTURE_ROWS})")
        elif suffix == ".ipynb" and notebook_has_outputs(read(path)):
            problems.append(f"{path}: clear notebook outputs before committing")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Block real data from entering git.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="check files staged for commit")
    mode.add_argument("--all", action="store_true", help="check every tracked file")
    args = parser.parse_args()

    if args.staged:
        paths = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR").split()
        read = lambda p: _git("show", f":{p}")  # noqa: E731  staged content
    else:
        paths = _git("ls-files").split()
        read = lambda p: open(p, encoding="utf-8").read()  # noqa: E731

    problems = find_problems(paths, read)
    for msg in problems:
        print(f"[data guard] {msg}", file=sys.stderr)
    if problems:
        print("[data guard] commit blocked. Real data stays in the Teams folder.", file=sys.stderr)
        return 1
    print(f"[data guard] OK ({len(paths)} files checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
