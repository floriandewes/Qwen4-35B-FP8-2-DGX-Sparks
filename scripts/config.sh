#!/usr/bin/env bash
# Configuration defaults for Qwen4-35B-A3B-FP8 on TensorFold (overridable via ./.env or environment)

# Environment wins over ./.env and scripts/local.sh. local.sh then wins over .env.
declare -A _cfg_env=()
while IFS= read -r _n; do _cfg_env[$_n]=${!_n}; done < <(compgen -e)
[[ -f ./.env ]] && { set -a; source ./.env; set +a; }
if [[ -f "$(dirname "${BASH_SOURCE[0]}")/local.sh" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$(dirname "${BASH_SOURCE[0]}")/local.sh"
  set +a
fi
for _n in "${!_cfg_env[@]}"; do
  [[ "${!_n-}" == "${_cfg_env[$_n]}" ]] || export "$_n=${_cfg_env[$_n]}"
done
unset _cfg_env _n

IMAGE="${IMAGE:-tensorfold:source}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-fp8-tp2}"
ORIGINAL_CONTAINER="${ORIGINAL_CONTAINER:-qwen4-35b-a3b-fp8}"

# Optional Cyber-Frost variant: 0 (default, Qwen4-35B-A3B) | 1 (Blackfrost-AI/Cyber-Frost-35B-FP8)
CYBER="${CYBER:-0}"
# Model precision: fp8 (default) | bf16 (opt-in, ignored when CYBER=1)
MODEL_PRECISION="${MODEL_PRECISION:-fp8}"
if [[ "$CYBER" == "1" ]]; then
  MODEL_ID="${MODEL_ID:-Blackfrost-AI/Cyber-Frost-35B-FP8}"
  SERVED_NAME="${SERVED_NAME:-Cyber-Frost-35B-FP8}"
  DFLASH_MODEL="${DFLASH_MODEL:-Blackfrost-AI/Cyber-Frost-35B-DFlash2}"
else
  case "$MODEL_PRECISION" in
    fp8)
      MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
      SERVED_NAME="${SERVED_NAME:-Qwen4-35B-FP8}"
      ;;
    bf16)
      MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B}"
      SERVED_NAME="${SERVED_NAME:-Qwen4-35B-BF16}"
      ;;
    *)
      printf '[%s] ERROR: Invalid MODEL_PRECISION=%s (expected: fp8 | bf16)\n' "$(date +%H:%M:%S)" "$MODEL_PRECISION" >&2
      exit 1
      ;;
  esac
fi
HF_CACHE="${HF_CACHE:-$HOME/models/hf}"
MODEL_DIR="${MODEL_DIR:-}"
STATE_DIR="${STATE_DIR:-./.state}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8891}"

# Rank 0 is this machine. Rank 1 is WORKER. Addresses and the NCCL HCA come from
# scripts/local.sh or the environment. --tp 2 splits the model. --pp stays 1:
# the engine refuses pipeline stages (#2005).
TP="${TP:-2}"
PP="${PP:-1}"
WORKER="${WORKER:-}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-29640}"
NCCL_IB_HCA="${NCCL_IB_HCA:-}"
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-}"
NCCL_CHANNELS="${NCCL_CHANNELS:-4}"
SSH_OPTS="${SSH_OPTS:--o BatchMode=yes -o ConnectTimeout=10}"
RANK_SECRET="${RANK_SECRET:-$HOME/.cache/qwen4-tp2/rank.key}"

CONTEXT="${CONTEXT:-524288}"  # 512K default; up to 1048576 (1M) supported
KV_DTYPE="${KV_DTYPE:-fp8}"
PARALLEL="${PARALLEL:-16}"
MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-2}"
DROP_CACHES="${DROP_CACHES:-1}"
KV_PAGES="${KV_PAGES:-256}"
KV_PAGES_ALL="${KV_PAGES_ALL:-0}"
VISION="${VISION:-1}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB-0}"  # drafts at --tp 2 require 0; empty leaves it to the engine
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
THINKING="${THINKING:-1}"
# MTP on --tp 2 stops rank 1 with UnexpectedTensor on the first completion.
# The plain forward answers. DRAFTS=1 turns the built-in drafter back on.
if (( TP > 1 )); then
  DRAFTS="${DRAFTS:-0}"
else
  DRAFTS="${DRAFTS:-1}"
fi
MTP_CONFIDENCE="${MTP_CONFIDENCE:--0.35}"
MTP_DRAFTS="${MTP_DRAFTS:-6}"
MTP_DRAFTS_GREEDY="${MTP_DRAFTS_GREEDY:-8}"
GRAPH_TAIL="${GRAPH_TAIL:-1}"
DECODE_GRAPH="${DECODE_GRAPH:-1}"
WINDOW_GRAPH_PARITY="${WINDOW_GRAPH_PARITY:-1}"
GATHER_EARLY="${GATHER_EARLY:-1}"
PREFILL_MTP_LEAN="${PREFILL_MTP_LEAN:-1}"
GDN_CHAIN_TPR="${GDN_CHAIN_TPR:-0}"
WARM_AHEAD="${WARM_AHEAD:-1}"
FUSED_SPLIT="${FUSED_SPLIT:-1}"
ATTN_LANES="${ATTN_LANES:-1}"
DENSE_FP8="${DENSE_FP8:-1}"
HC_FP8="${HC_FP8:-1}"
HEAD_FP8="${HEAD_FP8:-1}"
POOLED_FP8="${POOLED_FP8:-1}"
MOE_DECODE_FP8="${MOE_DECODE_FP8:-1}"
QMMF_HALF_BN="${QMMF_HALF_BN:-1}"
CHUNK="${CHUNK:-4352}"
PREFILL_SHARE="${PREFILL_SHARE:-0.68}"
PREFILL_BUDGET="${PREFILL_BUDGET:-}"
LOOP_PASSES="${LOOP_PASSES:-}"
LOOP_DIR="${LOOP_DIR:-}"
LOOP_CD_OMEGA="${LOOP_CD_OMEGA:-}"
DFLASH="${DFLASH:-1}"
DFLASH_MODEL="${DFLASH_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DFLASH_DIR="${DFLASH_DIR:-}"
DFLASH_TAP="${DFLASH_TAP:-6}"

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[%s] WARN: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }

# Load at startup. Parked boot only loads rank 0 on the first completion; rank 1
# has no load command and would run the forward on empty weights (CUDA illegal address).
# MEMORY_RESERVE_GIB stays at its default. Both ranks park together after the load.
export TF_PARK_BOOT="${TF_PARK_BOOT:-0}"
export TF_PARK_TOKEN="${TF_PARK_TOKEN:-}"
# An explicit token (the environment, local.sh, or .env) is kept. A start with none mints one.
if [[ -z "${TF_PARK_TOKEN//[[:space:]]/}" ]]; then
  TF_PARK_TOKEN=$(od -An -N24 -tx1 /dev/urandom | tr -d '[:space:]')
  export TF_PARK_TOKEN
fi

# Park node names for rank 0 and rank 1. Set them in scripts/local.sh or the environment.
export TF_PARK_HOLDER="${TF_PARK_HOLDER:-qwen}"
export TF_PARK_NODES="${TF_PARK_NODES:-}"
export TF_PARK_RANK_NODES="${TF_PARK_RANK_NODES:-}"
export TF_PARK_PEERS="${TF_PARK_PEERS:-}"
export TF_PARK_AUTO="${TF_PARK_AUTO:-1}"

# Under this much free memory for MEMGUARD_HOLD_S, park the weights and leave the containers up.
# ./stop.sh runs only if the shed does not bring MemAvailable back over the floor. MEMGUARD=0 turns it off.
MEMGUARD="${MEMGUARD:-1}"
MEMGUARD_FLOOR_GIB="${MEMGUARD_FLOOR_GIB:-1}"
MEMGUARD_HOLD_S="${MEMGUARD_HOLD_S:-4}"
MEMGUARD_INTERVAL_S="${MEMGUARD_INTERVAL_S:-2}"
