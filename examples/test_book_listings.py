#!/usr/bin/env python3
"""
AsciiDoc Book Code, Manuscript & HTML Lint Verifier for Learning for 3D Vision.

Usage:
  python examples/test_book_listings.py                        # AST syntax + manuscript lint
  python examples/test_book_listings.py --run                  # Execute pure PyTorch/NumPy listings
  python examples/test_book_listings.py --run --with-pytorch3d # Also execute PyTorch3D listings
  python examples/test_book_listings.py --lint-html index.html # Verify built HTML & manuscript
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX_ADOC = ROOT / "index.adoc"

PYTHON_BLOCK_RE = re.compile(
    r"\[source,\s*python[^\]]*\]\s*\n----\n(.*?)\n----",
    re.DOTALL,
)

FORBIDDEN_TYPOS = (
    "에러 메쉬지",
    "메쉬지 패싱",
    "방정위 식",
    "열 방정위",
    "직접 수위 식대로",
)


def get_ordered_adoc_files() -> list[Path]:
    if INDEX_ADOC.exists():
        text = INDEX_ADOC.read_text(encoding="utf-8")
        includes = re.findall(r"^include::([^\[]+)\[\]", text, flags=re.M)
        files = [ROOT / inc for inc in includes if (ROOT / inc).exists()]
        if files:
            return files
    return sorted(p for p in ROOT.glob("*.adoc") if p.name != "index.adoc")


def extract_listings() -> list[tuple[str, int, str]]:
    listings: list[tuple[str, int, str]] = []
    for path in get_ordered_adoc_files():
        text = path.read_text(encoding="utf-8")
        for idx, m in enumerate(PYTHON_BLOCK_RE.finditer(text), start=1):
            listings.append((path.name, idx, m.group(1)))
    return listings


def lint_manuscript() -> list[str]:
    """Check AsciiDoc source files for structural and typo regressions."""
    errors: list[str] = []
    files = get_ordered_adoc_files()
    if INDEX_ADOC.exists():
        files = [INDEX_ADOC] + files

    for path in files:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()

        # 1. Stray .[source,python]
        for lineno, line in enumerate(lines, start=1):
            if re.match(r"^\.\[source,", line.strip()):
                errors.append(f"{path.name}:{lineno}: Stray leading dot on source attribute: {line.strip()}")

        # 2. Missing blank line before === / ==== / == headings (outside fenced code/pass blocks)
        in_fence = False
        fence_delim = ""
        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped in ("----", "++++", "...."):
                if not in_fence:
                    in_fence = True
                    fence_delim = stripped
                elif stripped == fence_delim:
                    in_fence = False
                    fence_delim = ""
                continue
            if in_fence:
                continue
            if re.match(r"^={2,5}\s+\S", line) and lineno > 1:
                prev = lines[lineno - 2].strip()
                # Allow blank line, anchor [[...]], block attribute [...], or comment //
                if prev and not (
                    prev.startswith("[[")
                    or prev.startswith("[")
                    or prev.startswith("//")
                    or prev.startswith(":")
                ):
                    errors.append(
                        f"{path.name}:{lineno}: Missing blank line before heading '{line.strip()}' (prev: '{prev[:60]}')"
                    )

        # 3. Global typo regressions
        for typo in FORBIDDEN_TYPOS:
            if typo in text:
                errors.append(f"{path.name}: Found global typo regression '{typo}'")

    return errors


def lint_html(html_path: Path) -> list[str]:
    if not html_path.exists():
        return [f"HTML file not found: {html_path}"]
    html = html_path.read_text(encoding="utf-8")
    errors: list[str] = []

    raw_latexmath = re.findall(r"latexmath:\[", html)
    if raw_latexmath:
        errors.append(f"Found {len(raw_latexmath)} unprocessed 'latexmath:[' tokens in {html_path.name}")

    prose = re.sub(r"<(pre|code|script|style)[^>]*>.*?</\1>", "", html, flags=re.S)
    leaked_backticks = prose.count("`")
    if leaked_backticks:
        errors.append(f"Found {leaked_backticks} leaked backtick(s) in HTML prose")

    # Check raw \begin{equation} outside MathJax \[...\] blocks or unrendered [stem]
    unrendered_stem = re.findall(r"\[stem\]", prose)
    if unrendered_stem:
        errors.append(f"Found {len(unrendered_stem)} unrendered '[stem]' token(s) in {html_path.name}")

    # Check for raw \begin{equation} inside <p> or <pre> (from broken list continuation)
    for m in re.finditer(r"<p>([^<]*\\begin\{equation\}[^<]*)</p>", html):
        errors.append(f"Raw \\begin{{equation}} leaked in <p>: {m.group(1)[:80]}")
    for m in re.finditer(r"<pre[^>]*>([^<]*\\begin\{equation\}[^<]*)</pre>", html):
        errors.append(f"Raw \\begin{{equation}} leaked in <pre>: {m.group(1)[:80]}")

    # Check for swallowed === headings inside <p>
    for m in re.finditer(r"<p>(.*?)</p>", html, flags=re.S):
        p_text = m.group(1)
        if re.search(r"(?:^|\n)={2,5}\s+\S", p_text):
            snippet = p_text.strip().replace("\n", " ")[:100]
            errors.append(f"Swallowed AsciiDoc heading inside <p>: {snippet}")

    # Check for stray .[source,python] rendered as title
    if re.search(r'<div class="title">[^<]*\[source,', html):
        errors.append("Found stray '.[source,...]' rendered as a block title in HTML")

    # Check dead internal #anchor links
    defined_ids = set(re.findall(r'\bid="([^"]+)"', html))
    href_anchors = re.findall(r'href="#([^"]+)"', html)
    dead_anchors = sorted({a for a in href_anchors if a not in defined_ids})
    if dead_anchors:
        errors.append(f"Found {len(dead_anchors)} dead #anchor link(s) in {html_path.name}: {dead_anchors[:10]}")

    # Check global typo regressions in rendered HTML
    for typo in FORBIDDEN_TYPOS:
        if typo in html:
            errors.append(f"Found global typo regression '{typo}' in {html_path.name}")

    toc_m = re.search(r'<div id="toc".*?</div>\s*</div>', html, flags=re.S)
    if toc_m:
        raw_toc_tex = re.findall(r"\\[a-zA-Z]+", toc_m.group(0))
        if raw_toc_tex:
            errors.append(f"Found raw LaTeX command(s) in TOC: {raw_toc_tex[:5]}")

    for img_m in re.finditer(r"<img\s+[^>]*>", html):
        tag = img_m.group(0)
        if re.search(r'height="[^0-9"]', tag):
            errors.append(f"Malformed height attribute (unquoted comma in alt?): {tag[:100]}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify AsciiDoc Python code listings, manuscript, and HTML output.")
    parser.add_argument("--run", action="store_true", help="Execute extracted Python listings in subprocesses.")
    parser.add_argument("--with-pytorch3d", action="store_true", help="Do not skip listings importing pytorch3d.")
    parser.add_argument("--timeout", type=int, default=60, help="Per-listing execution timeout in seconds.")
    parser.add_argument("--lint-html", type=Path, default=None, help="Lint a built HTML file for markup leaks.")
    args = parser.parse_args()

    listings = extract_listings()
    print(f"Found {len(listings)} Python code listings across AsciiDoc chapters.")

    syntax_errors = 0
    for fname, idx, code in listings:
        try:
            ast.parse(code)
        except SyntaxError as exc:
            print(f"[SYNTAX ERROR] {fname} #{idx}: {exc}")
            syntax_errors += 1

    if syntax_errors:
        print(f"Syntax check FAILED ({syntax_errors} error(s)).")
        return 1
    print(f"Syntax check PASSED ({len(listings)}/{len(listings)}).")

    manuscript_errors = lint_manuscript()
    if manuscript_errors:
        for err in manuscript_errors:
            print(f"[MANUSCRIPT LINT ERROR] {err}")
        return 1
    print("Manuscript lint PASSED.")

    if args.lint_html is not None:
        html_errors = lint_html(args.lint_html)
        if html_errors:
            for err in html_errors:
                print(f"[HTML LINT ERROR] {err}")
            return 1
        print(f"HTML lint PASSED ({args.lint_html}).")

    if args.run:
        passed = 0
        skipped = 0
        failed = 0
        with tempfile.TemporaryDirectory() as tmpdir:
            for fname, idx, code in listings:
                if (not args.with_pytorch3d) and ("pytorch3d" in code):
                    print(f"[SKIP-PYTORCH3D] {fname} #{idx}")
                    skipped += 1
                    continue
                script = Path(tmpdir) / f"{fname.replace('.', '_')}_{idx}.py"
                script.write_text(code, encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                )
                if proc.returncode != 0:
                    print(f"[RUN FAIL] {fname} #{idx}:\n{proc.stderr.strip()}")
                    failed += 1
                else:
                    passed += 1
        print(f"Execution summary: {passed} passed, {skipped} skipped (PyTorch3D), {failed} failed.")
        if failed:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
