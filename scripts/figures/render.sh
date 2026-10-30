#!/usr/bin/env bash
# Render figures/<name>.svg to PNG (2x) and vector PDF with headless Chrome.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NAME="${1:-cdr_architecture}"
SVG="$ROOT/figures/$NAME.svg"
W=$(grep -o 'viewBox="0 0 [0-9]* [0-9]*"' "$SVG" | head -1 | awk '{print $3}')
H=$(grep -o 'viewBox="0 0 [0-9]* [0-9]*"' "$SVG" | head -1 | awk '{print $4}' | tr -d '"')
export TMPDIR="$ROOT/.cache/tmp"
mkdir -p "$TMPDIR"
HTML="$TMPDIR/$NAME.html"
{
  echo "<html><head><style>@page{size:${W}px ${H}px;margin:0}html,body{margin:0;padding:0}</style></head><body>"
  cat "$SVG"
  echo "</body></html>"
} > "$HTML"
CHROME=(google-chrome --headless=new --no-sandbox --disable-gpu --hide-scrollbars --user-data-dir="$TMPDIR/chrome")
"${CHROME[@]}" --no-pdf-header-footer --print-to-pdf="$ROOT/figures/$NAME.pdf" "file://$HTML" >/dev/null 2>&1
pdftoppm -f 1 -l 1 -singlefile -png -r 192 "$ROOT/figures/$NAME.pdf" "$ROOT/figures/$NAME"
pdfinfo "$ROOT/figures/$NAME.pdf" | grep -E "Pages|Page size"
ls -l "$ROOT/figures/$NAME".{svg,png,pdf}
