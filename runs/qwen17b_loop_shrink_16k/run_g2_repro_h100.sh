#!/usr/bin/env bash
set -euo pipefail

export LOOP_TRANSFORMER_ROOT="${LOOP_TRANSFORMER_ROOT:-/workspace/fudan/jiangyanzuo/Loop-Transformer}"
export TMPDIR=/tmp/h100_g2_repro
export TRITON_CACHE_DIR=$TMPDIR/triton
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
export CUDA_CACHE_PATH=$TMPDIR/nv
export XDG_CACHE_HOME=$TMPDIR/xdg
export HF_HOME=$TMPDIR/huggingface
export TORCH_EXTENSIONS_DIR=$TMPDIR/torch_extensions
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export NCCL_DEBUG=WARN

mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" \
    "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR"
cd "$LOOP_TRANSFORMER_ROOT"
python="$LOOP_TRANSFORMER_ROOT/.venv-loopres/bin/python"
script="$(cd "$(dirname "$0")" && pwd)/train_g2_repro.py"
eval_script="$(dirname "$script")/eval_g2_repro_h100.py"
run="$LOOP_TRANSFORMER_ROOT/artifacts/qwen17b_loop_shrink_16k/runs/G2_repro"
mkdir -p "$run"
exec 7>"$run/.h100_run.lock"
flock -n 7

evaluate_step() {
    local step=$1
    shift
    local benches=(math500 humaneval_plus mbpp_plus)
    local pids=()
    local i rc=0
    for i in 0 1 2; do
        CUDA_VISIBLE_DEVICES="$1" "$python" -B -u "$eval_script" generate --step "$step" --benchmark "${benches[i]}" \
            >"$run/eval_${step}_${benches[i]}.log" 2>&1 &
        pids+=("$!")
        shift
    done
    for i in "${pids[@]}"; do wait "$i" || rc=1; done
    test "$rc" -eq 0
    "$python" -B -u "$eval_script" collect --step "$step"
}

case "${1:-smoke}" in
smoke)
    "$python" -B -u "$script" identity
    echo "Frozen pack identity and training/validation denominators verified"
    "$python" -B -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 "$script" smoke --micro 1
    if "$python" -B -c 'import json,os; from pathlib import Path; r=json.loads((Path(os.environ["TMPDIR"])/"TRAIN_MB1.json").read_text()); raise SystemExit(r["peak_reserved_bytes"] >= 65*2**30)'; then
        if ! "$python" -B -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 "$script" smoke --micro 2 \
            >"$run/smoke_mb2.log" 2>&1; then
            if ! grep -Eiq 'CUDA out of memory|OutOfMemoryError' "$run/smoke_mb2.log"; then
                tail -n 60 "$run/smoke_mb2.log"
                exit 1
            fi
            echo "Optional microbatch 2 hit CUDA OOM; retaining measured microbatch 1"
        fi
    fi
    CUDA_VISIBLE_DEVICES=0 "$python" -B -u "$script" serving-smoke
    CUDA_VISIBLE_DEVICES=0 "$python" -B -u "$eval_script" profile
    "$python" -B -u "$script" finalize
    ;;
profile)
    CUDA_VISIBLE_DEVICES=0 "$python" -B -u "$eval_script" profile
    "$python" -B -u "$script" finalize
    ;;
train)
    micro="$("$python" -B -c 'import json; from pathlib import Path; print(json.loads(Path("artifacts/qwen17b_loop_shrink_16k/smoke/H100_G2_REPRO_SMOKE.json").read_text())["selected_microbatch"])')"
    "$python" -B -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 "$script" train --micro "$micro"
    evaluate_step 12000 0 1 2
    evaluate_step 4000 0 1 2 &
    first=$!
    evaluate_step 8000 3 4 5 &
    second=$!
    rc=0
    wait "$first" || rc=1
    wait "$second" || rc=1
    exit "$rc"
    ;;
*)
    printf 'Usage: %s {smoke|profile|train}\n' "$0" >&2
    exit 2
    ;;
esac
