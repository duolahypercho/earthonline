#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mode=--play
case "${1-}" in
    --clip|--shots|--bench) mode=--play-look ;;
esac
exec ./target/release/eo-app "$mode" --look cinematic \
    --true-dark --source-lighting --true-lamp-colour --game-cinematic --no-shade-exposure \
    --screen-gi --wet-surfaces --clean-puddles --puddle-shore --wet-optics --standing-water --cluster-fit \
    --dynamic-lighting --ground-transport --gi-visibility --cache-visibility \
    --cine-camera --no-hyper-tonemap --one-camera --no-sensor-noise \
    --anamorphic --no-adapt-glare --no-lens-halation --no-signal-spill "$@"
