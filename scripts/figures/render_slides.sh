#!/usr/bin/env bash
# Build a deck: SVG per slide -> PDF per slide -> one deck PDF, plus PNG previews.
# Usage: render_slides.sh [generator.py] [output dir] [deck name]
# Default builds the CDR deck: slides.py -> figures/slides/cdr_deck.pdf
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GEN="${1:-slides.py}"
DIR="$ROOT/${2:-figures/slides}"
DECK="${3:-cdr_deck}"
export TMPDIR="$ROOT/.cache/tmp"
mkdir -p "$TMPDIR"
python3 "$ROOT/scripts/figures/architecture.py" >/dev/null
python3 "$ROOT/scripts/figures/$GEN" >/dev/null
CHROME=(google-chrome --headless=new --no-sandbox --disable-gpu --hide-scrollbars --no-pdf-header-footer --user-data-dir="$TMPDIR/chrome")
pdfs=()
for svg in "$DIR"/slide_*.svg; do
  name="$(basename "$svg" .svg)"
  html="$TMPDIR/$name.html"
  {
    echo "<html><head><style>@page{size:1600px 900px;margin:0}html,body{margin:0;padding:0}</style></head><body>"
    cat "$svg"
    echo "</body></html>"
  } > "$html"
  "${CHROME[@]}" --print-to-pdf="$DIR/$name.pdf" "file://$html" >/dev/null 2>&1
  pdftoppm -f 1 -l 1 -singlefile -png -r 96 "$DIR/$name.pdf" "$DIR/$name"
  pdfs+=("$DIR/$name.pdf")
done
pdfunite "${pdfs[@]}" "$DIR/$DECK.pdf"
rm -f "${pdfs[@]}"
pdfinfo "$DIR/$DECK.pdf" | grep -E "Pages|Page size"
