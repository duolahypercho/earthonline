#!/usr/bin/env bash
# Start the release game with traced lighting and a 60 fps GPU time target.
set -e
cd "$(dirname "$0")/.."

quality=high
fixed=false
extra=()
while (( $# )); do
    case "$1" in
        --quality)
            shift
            quality=${1:?--quality needs a tier}
            [[ $quality == ultra ]] && quality=hyper
            ;;
        --render-scale|--taau|--ssaa|--no-taa|--cmaa2|--no-sky)
            fixed=true
            extra+=("$1")
            ;;
        *) extra+=("$1") ;;
    esac
    shift
done

# Let explicit scaling and AA choices win. TSR reconstructs the full output
# from a smaller scene only while the GPU is over budget.
scale=()
if [[ $fixed == true ]]; then
    scale=(--no-dynamic-res)
elif [[ $quality == high || $quality == hyper ]]; then
    minimum=0.75
    [[ $quality == hyper ]] && minimum=0.85
    scale=(--tsr --render-scale 1 --dynamic-res 60 --drs-min "$minimum")
fi

# Some builds expose advanced material shading as an extra switch.
materials=()
if [[ $(./target/release/eo-app --help 2>&1) == *"--advanced-pbr"* ]]; then
    materials=(--advanced-pbr)
fi
exec ./target/release/eo-app --play --quality "$quality" "${materials[@]}" \
    --rt-shadows --path-trace --rt-reflect --adaptive-glass --glass-reproject \
    --msaa 1 "${scale[@]}" "${extra[@]}"
