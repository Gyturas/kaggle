#!/bin/bash
# report: print report/report.html to PDF with headless Chrome
# the PDF is only replaced when Chrome really wrote a new one
set -euo pipefail
cd "$(dirname "$0")"
OUT="流失预测方法说明.pdf"
TMP="$PWD/.print_tmp.pdf"
PROFILE="$(mktemp -d "${TMPDIR:-/tmp}/report-chrome.XXXXXX")"
trap 'rm -rf "$PROFILE"' EXIT
rm -f "$TMP"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --user-data-dir="$PROFILE" --print-to-pdf="$TMP" "file://$PWD/report.html"
if [ ! -s "$TMP" ]; then
  echo "Chrome did not write the PDF" >&2
  exit 1
fi
mv -f "$TMP" "$OUT"
ls -la "$PWD/$OUT"
