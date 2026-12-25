#!/usr/bin/env bash
set -euo pipefail
exec > >(tee run.log) 2>&1
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
for key in "${!HIPFIRE_@}"; do unset "$key"; done
export HIPFIRE_HOME="$PWD/state" HIPFIRE_KERNEL_CACHE="$PWD/kernels"
export HIPFIRE_KV_BACKEND=legacy HIPFIRE_KV_MODE=q8 HIPFIRE_STATE_QUANT=q8
export HIPFIRE_GRAPH=0 HIPFIRE_REPLAY_BACKEND=hip HIPFIRE_PREFILL_MAX_BATCH=512
case "$1" in
  gfx1151)
    export HIPFIRE_DEVICES=0000:c6:00.0 HIPFIRE_EMU=strix-point
    export HIPFIRE_EMU_HOST_BYTES=32212254720 HIPFIRE_EMU_GTT_BYTES=21474836480
    ;;
  gfx1100)
    export HIPFIRE_DEVICES=0000:07:00.0 HIPFIRE_EMU=rx7900xt
    export HIPFIRE_GFX1100_FA2_SPLIT_VERIFY=0
    ;;
  *) exit 2;;
esac
export PYTHONDONTWRITEBYTECODE=1
echo "arch=$1 head=$2"
env | grep -E '^HIPFIRE_(DEVICES|EMU|EMU_HOST_BYTES|EMU_GTT_BYTES|GFX1100_FA2_SPLIT_VERIFY|KV_MODE|KV_BACKEND|PREFILL_MAX_BATCH|STATE_QUANT|GRAPH|REPLAY_BACKEND)=' | sort
echo 'HIPFIRE_GFX11_FA2_PREFILL unset'
sha256sum -c PROGRAMS.sha256
model="/home/husrcf/.hipfire/models/qwen3.8-27b.mq4-xts"
sha256sum "$model"
source ./gpu-lock.sh
gpu_acquire tiered939 "$HIPFIRE_DEVICES"
gpu="/sys/bus/pci/devices/$HIPFIRE_DEVICES"
idle() {
    awk '$1>=524288000 {exit 1}' "$gpu/mem_info_vram_used" &&
      { grep -qx suspended "$gpu/power/runtime_status" || awk '$1>5 {exit 1}' "$gpu/gpu_busy_percent"; }
}
run_arm() {
    local key=$1
    shift
    for i in {1..30}; do if idle; then break; fi; sleep 1; done
    idle
    echo "BEGIN $key"
    python3 tiered_kv_vram_guard.py --pci-bdf "$HIPFIRE_DEVICES" --out "$key.guard.json" -- "$@" --out "$PWD/$key.json" 2>&1 | tee "$key.log"
    echo "OK $key"
}
run_section() {
    local name=$1 kind=$2
    shift 2
    local arms=(baseline identity bounded) inputs=()
    if [[ $kind == kv ]]; then arms+=(wrong-rope); fi
    for arm in "${arms[@]}"; do
        local key="$name-$arm"
        run_arm "$key" "./qwen35_tiered_${kind}_oracle" --mode "$arm" --model "$model" --prompt-file mq4v2_k5120_long_ar.txt --prefix-records 288 --window-blocks 8 --decode-tokens 1024 "$@"
        inputs+=("--$arm" "$PWD/$key.json" --guard "$arm=$PWD/$key.guard.json")
    done
    python3 "compare_tiered_${kind}_oracles.py" "${inputs[@]}" --out "$name-verified.json"
}
if [[ "$1" == gfx1151 ]]; then run_section decode kv; fi
run_section prefill prefill --chunk-tokens 257
if [[ "$1" == gfx1151 ]]; then run_section singleton prefill --chunk-tokens 343; fi
unset HIPFIRE_EMU HIPFIRE_EMU_GTT_BYTES HIPFIRE_EMU_HOST_BYTES
run_arm storage ./tiered_kv_storage_oracle --history-tokens 262144 --window-tokens 8192 --resident-reserve-bytes 12884901888
echo COMPLETE
