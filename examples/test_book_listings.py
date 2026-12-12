#!/usr/bin/env python3
"""Extract and validate every Python lstlisting in final_book.tex."""

from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
TEX_PATH = ROOT / "final_book.tex"
LISTING_RE = re.compile(
    r"\\begin\{lstlisting\}\[(?P<options>[^]]*language=Python[^]]*)\]\n"
    r"(?P<code>.*?)\n\\end\{lstlisting\}",
    re.DOTALL,
)


def extract_listings() -> list[tuple[str, str]]:
    text = TEX_PATH.read_text(encoding="utf-8")
    listings: list[tuple[str, str]] = []
    for index, match in enumerate(LISTING_RE.finditer(text), start=1):
        options = match.group("options")
        label_match = re.search(r"label=\{([^}]+)\}", options)
        label = label_match.group(1) if label_match else f"listing_{index:02d}"
        listings.append((label, match.group("code")))
    return listings


def validate_syntax(listings: list[tuple[str, str]]) -> list[str]:
    failures: list[str] = []
    for label, code in listings:
        try:
            ast.parse(code, filename=label)
        except SyntaxError as exc:
            failures.append(f"{label}: {exc.msg} (line {exc.lineno})")
    return failures


def run_listings(listings: list[tuple[str, str]], timeout: int) -> list[str]:
    failures: list[str] = []
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    for label, code in listings:
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        if result.returncode != 0:
            tail = "\n".join(result.stdout.splitlines()[-8:])
            failures.append(f"{label}: exit {result.returncode}\n{tail}")
        else:
            print(f"RUN PASS  {label}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="execute each listing")
    parser.add_argument("--timeout", type=int, default=90, help="seconds per listing")
    args = parser.parse_args()

    listings = extract_listings()
    syntax_failures = validate_syntax(listings)
    print(f"Extracted {len(listings)} Python listings from {TEX_PATH.name}.")
    if syntax_failures:
        print("SYNTAX FAIL")
        print("\n".join(syntax_failures))
        return 1
    print(f"SYNTAX PASS {len(listings)}/{len(listings)}")

    if args.run:
        runtime_failures = run_listings(listings, args.timeout)
        if runtime_failures:
            print("RUNTIME FAIL")
            print("\n\n".join(runtime_failures))
            return 1
        print(f"RUNTIME PASS {len(listings)}/{len(listings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
