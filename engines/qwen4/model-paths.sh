# Shared by the server, one-shot runner and memory-pressure sweep.
resolve_weights() {
    local root="$HOME/.magnitude/models/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots"
    local table=Qwen4-35B-A3B-ngram-Q8_0.gguf
    local -a files
    shopt -s nullglob
    if [[ ${1:-} == xl ]]; then
        [[ ! ${MODEL:-} ]] || { echo "Use either --q3-xl or MODEL, not both" >&2; return 1; }
        MODEL=${XDG_CACHE_HOME:-$HOME/.cache}/ram-altman/Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf
        [[ -r $MODEL ]] || { echo "Run engines/qwen4/fetch-q3-xl first" >&2; return 1; }
        files=("$root"/*/ngram/"$table")
        if [[ ! ${PLE:-} && ${#files[@]} == 1 ]]; then PLE=${files[0]}; fi
    elif [[ ! ${MODEL:-} ]]; then
        files=("$root"/*/*-IQ3_XXS-00001-of-00002.gguf)
        (( ${#files[@]} == 1 )) || { echo "Set MODEL to the first GGUF shard" >&2; return 1; }
        MODEL=${files[0]}
    fi
    PLE=${PLE:-$(dirname "$MODEL")/ngram/$table}
    [[ -r $MODEL && -r $PLE ]] || { echo "Check MODEL and PLE paths: $MODEL, $PLE" >&2; return 1; }
}
