"""Install the git pre-commit hook that runs the data guard on staged files."""

import stat
import subprocess
import sys
from pathlib import Path

HOOK = """#!/bin/sh
# Installed by `make hooks`: block real data and notebook outputs.
PY=python; command -v "$PY" >/dev/null 2>&1 || PY=python3
exec "$PY" scripts/check_no_real_data.py --staged
"""

git_dir = Path(subprocess.run(["git", "rev-parse", "--git-dir"], check=True,
                              capture_output=True, text=True).stdout.strip())
hook = git_dir / "hooks" / "pre-commit"
hook.parent.mkdir(parents=True, exist_ok=True)
hook.write_text(HOOK, newline="\n")
hook.chmod(hook.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
print(f"installed {hook}", file=sys.stdout)
