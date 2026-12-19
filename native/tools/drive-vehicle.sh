#!/bin/zsh
set -eu

native=${0:A:h:h}
library=${EO_VEHICLE_LIBRARY_ROOT:-$native/../external/vehicles}
library=${library:A}

if [[ ${1:-} == --list || $# == 0 ]]; then
    for folder in "$library"/*(N/); do
        if [[ -f "$folder/active.json" || -f "$folder/coupe.provenance.json" ]]; then
            print -r -- "${folder:t}"
        fi
    done
    exit 0
fi

vehicle=$1
shift
if [[ "$vehicle" != --garage && ( -z "$vehicle" || "$vehicle" == *[^a-zA-Z0-9_-]* ) ]]; then
    print -u2 "Invalid vehicle ID: $vehicle"
    exit 2
fi

folder="$library/$vehicle"
typeset -a vehicle_args
vehicle_args=(--vehicle local-coupe --drive-golden-gate --vehicle-entry --vehicle-occupants
         --car-finish --coupe-optics --coupe-reflections --coupe-metallic
         --coupe-lens-glass --car-detail 1 --car-lamps --car-signals
         --rt-contact --car-rt --no-car-rt-maps)

if [[ "$vehicle" == --garage ]]; then
    setting="EO_VEHICLE_LIBRARY_ROOT=$library"
    vehicle_args+=(--vehicle-library --vehicle-workshop --vehicle-materials --gltf-materials
                   --workshop-instruments --windshield-washer --no-workshop-cockpit)
elif [[ -f "$folder/active.json" ]]; then
    setting="EO_VEHICLE_WORKSHOP_ROOT=$folder"
    vehicle_args+=(--vehicle-workshop --vehicle-materials --gltf-materials --workshop-instruments)
    if [[ "$vehicle" == ginkgo-gt ]]; then
        vehicle_args+=(--workshop-cockpit --windshield-washer)
    else
        vehicle_args+=(--no-workshop-cockpit)
    fi
elif [[ -f "$folder/coupe.glb" && -f "$folder/coupe.provenance.json" ]]; then
    setting="EO_LOCAL_COUPE_ROOT=$folder"
    vehicle_args+=(--no-vehicle-workshop)
else
    print -u2 "Missing vehicle export: $folder"
    exit 1
fi

default_runner=$HOME/Code/earth/eo-critic/tools/run-eo.sh
runner=${EO_RUN_WRAPPER:-${(q)default_runner}}
export EO_RUN_WRAPPER="/usr/bin/env ${(q)setting} $runner"
cd "$native"
exec tools/one_engine.sh --no-sync --window "${vehicle_args[@]}" "$@"
