# Source under the model lock. Estimates and controls: docs/long-agent.md#vram-target.
size_cache() {
    local base=$1 minimum=$2 fixed=$3
    shift 3
    local gpu total free reserve room mode=auto passthrough=0
    while (( $# )); do
        case "$1" in
            --moe-cache-mib|--moe-cache-mib=*)
                passthrough=1
                if [[ -n "$fixed" ]]; then echo "Specify only one expert cache size" >&2; return 2; fi
                if [[ "$1" == --moe-cache-mib ]]; then
                    shift
                    fixed=${1:?expected a cache size in MiB}
                else
                    fixed=${1#*=}
                fi
                [[ -n "$fixed" ]] || { echo "Empty expert cache size" >&2; return 2; }
                ;;
        esac
        shift
    done
    gpu=$(nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader,nounits)
    if [[ ! "$gpu" =~ ^([0-9]+),[[:blank:]]*([0-9]+)$ ]]; then
        echo "Expected a single GPU with numeric total and free MiB" >&2
        return 1
    fi
    total=${BASH_REMATCH[1]} free=${BASH_REMATCH[2]}
    reserve=$(( total > 10240 ? total - 9728 : 512 ))
    room=$(( free - reserve - base ))
    if (( free > total || room < minimum )); then
        echo "Insufficient VRAM: free=$free MiB, need $((reserve + base + minimum)) MiB for this profile" >&2
        return 1
    fi
    CACHE_MIB=$((room / 32 * 32))
    if [[ -n "$fixed" ]]; then
        if [[ ! "$fixed" =~ ^[1-9][0-9]{0,4}$ ]] || (( fixed < minimum || fixed > room )); then
            echo "Expected an expert cache of $minimum..$room MiB for this profile" >&2
            return 2
        fi
        mode=fixed
        CACHE_MIB=$fixed
    fi
    CACHE_FLAGS=()
    if (( ! passthrough )); then CACHE_FLAGS=(--moe-cache-mib "$CACHE_MIB"); fi
    echo "ram: vram total_mib=$total free_mib=$free reserve_mib=$reserve base_mib=$base cache_mib=$CACHE_MIB mode=$mode" >&2
}
