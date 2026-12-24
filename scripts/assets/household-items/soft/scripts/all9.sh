#!/bin/sh
cd "$(dirname "$0")/.."
scripts/bl.sh scripts/flat.py curtains | grep -E 'folds|stretch|scaled|rod centre|size|Error|Trace|line'
scripts/all8.sh
