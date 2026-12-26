#!/bin/sh
cd "$(dirname "$0")/.."
scripts/bl.sh scripts/throw.py | grep -E 'step|settled|inside|throw tris|mm per|Error|Trace|line|assert'
scripts/bl.sh scripts/export.py throw_blanket_dark_fringed | grep -E 'level|BUILT|Error|Trace|line'
scripts/bl.sh scripts/setview.py renders/set | grep -E 'Error|Trace|line'
