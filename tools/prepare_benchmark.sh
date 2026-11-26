#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    printf 'Usage: bash %s TP2_DATASET_DIR GAP_ROAD_MTX OUTPUT_DIR\n' "$0" >&2
    exit 1
fi

tools_dir=$(cd -- "$(dirname -- "$0")" && pwd)
prepare_graph="$tools_dir/prepare-graph"
if [[ ! -x "$prepare_graph" ]]; then
    printf 'Build the converter first with make -C "%s"\n' "$tools_dir" >&2
    exit 1
fi

mkdir -p -- "$3"
while IFS=$'\t' read -r filename format direction seed expected_sha; do
    input="$2"
    options=()
    if [[ "$format" == tp2 ]]; then
        input="$1/$filename"
        options=("$direction" "$seed")
    fi
    digest=$(sha256sum < "$input")
    if [[ "${digest%% *}" != "$expected_sha" ]]; then
        printf 'Unexpected SHA-256 for %s\n' "$input" >&2
        exit 1
    fi

    output="$3/${filename%.*}.wcsr"
    printf '%s → %s\n' "$filename" "$output"
    "$prepare_graph" "$format" "$input" "$output" "${options[@]}"
    sha256sum -- "$output"
done < "$tools_dir/benchmark.tsv"
