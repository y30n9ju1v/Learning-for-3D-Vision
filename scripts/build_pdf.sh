#!/usr/bin/env bash
# Publication-grade PDF builder for Learning for 3D Vision
# Uses Asciidoctor (HTML5 + MathJax) + Headless Chrome/Chromium Print-to-PDF
# so Korean CJK glyphs and all LaTeX equations render cleanly (no tofu boxes or raw LaTeX).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/3] Building HTML with strict AsciiDoc checks..."
asciidoctor --failure-level=WARN -a docinfo=shared index.adoc -o index.html

echo "[2/3] Running HTML lint & Python listing syntax checks..."
python3 examples/test_book_listings.py --lint-html index.html

CHROME_BIN=""
for candidate in \
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  "google-chrome" \
  "chromium" \
  "chromium-browser"; do
  if command -v "$candidate" >/dev/null 2>&1 || [ -x "$candidate" ]; then
    CHROME_BIN="$candidate"
    break
  fi
done

if [ -z "$CHROME_BIN" ]; then
  echo "ERROR: Chrome/Chromium not found. Install Chrome or Chromium to render MathJax + CJK PDF." >&2
  exit 1
fi

echo "[3/3] Rendering publication-grade PDF via Headless Chrome (MathJax + CJK)..."
"$CHROME_BIN" \
  --headless=new \
  --disable-gpu \
  --no-sandbox \
  --virtual-time-budget=15000 \
  --print-to-pdf="$ROOT_DIR/book.pdf" \
  --no-pdf-header-footer \
  "file://$ROOT_DIR/index.html"

echo "Done! Generated: $ROOT_DIR/book.pdf"
