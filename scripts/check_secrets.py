"""Refuse to commit secrets, credentials, large files or generated data.

Run by the git pre-commit hook in .githooks/ on staged files, and by
tests/test_repo_safety.py on every tracked file. Exit code 1 means a problem
was found; the offending path and rule are printed.

Usage:
    python scripts/check_secrets.py --staged
    python scripts/check_secrets.py --all
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 2_000_000

# Paths that hold downloads, caches, solver output or credentials and must never be committed.
FORBIDDEN_PATH_PREFIXES = ("data/", ".venv/")
FORBIDDEN_FILE_NAMES = (".env", "credentials.json", "settings.local.json", "f1auth.json")

# Patterns that look like credentials. The F1TV token is a JWT, so the JWT rule matters most here.
SECRET_PATTERNS = {
    "JSON web token": re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "AWS access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"),
    "Anthropic or OpenAI key": re.compile(r"sk-(ant-)?[A-Za-z0-9_-]{32,}"),
    "F1 password assignment": re.compile(r"F1_PASSWORD\s*[=:]\s*['\"]?[^\s'\"$]{4,}"),
}

# This file and its test must contain the pattern text itself.
SELF_EXEMPT = {"scripts/check_secrets.py"}


def staged_paths() -> list[str]:
    output = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line for line in output.splitlines() if line]


def tracked_paths() -> list[str]:
    output = subprocess.run(
        ["git", "ls-files"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line for line in output.splitlines() if line]


def problems_in_file(relative_path: str) -> list[str]:
    problems = []
    if relative_path.startswith(FORBIDDEN_PATH_PREFIXES):
        problems.append("generated or downloaded data must stay out of git")
    if Path(relative_path).name in FORBIDDEN_FILE_NAMES:
        problems.append("credential or local settings file")
    file_path = PROJECT_ROOT / relative_path
    if not file_path.is_file():
        return problems
    size_bytes = file_path.stat().st_size
    if size_bytes > MAX_FILE_BYTES:
        problems.append(f"file is {size_bytes / 1e6:.1f} MB, limit {MAX_FILE_BYTES / 1e6:.0f} MB")
    if relative_path in SELF_EXEMPT:
        return problems
    text = file_path.read_bytes().decode("utf-8", errors="ignore")
    for rule_name, pattern in SECRET_PATTERNS.items():
        if pattern.search(text):
            problems.append(f"looks like a {rule_name}")
    return problems


def scan(paths: list[str]) -> dict[str, list[str]]:
    findings = {path: problems_in_file(path) for path in paths}
    return {path: problems for path, problems in findings.items() if problems}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--staged", action="store_true", help="scan files staged for commit")
    group.add_argument("--all", action="store_true", help="scan every tracked file")
    args = parser.parse_args()

    findings = scan(staged_paths() if args.staged else tracked_paths())
    for path, problems in findings.items():
        for problem in problems:
            print(f"BLOCKED {path}: {problem}")
    if findings:
        print("Commit refused. Remove or unstage the files above.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
