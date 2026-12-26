#!/bin/sh
cd "$(dirname "$0")/../.."
../../soft/scripts/c1/bl.sh scripts/basket.py | grep -E 'piece|faces|tris|BUILT|basket min|Error|Trace|line '
../../soft/scripts/c1/bl.sh scripts/c1/basket_shot.py "$PWD/out/laundry_basket_full/laundry_basket_full.glb" "$PWD/../../soft/renders/c1/basket" | grep -E 'Error|Trace|line '
