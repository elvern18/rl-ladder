#!/usr/bin/env bash
# Single scripted 4x H100 burst for R6 (Disaggregated Async) + R7 (prime-rl & AReaL race).
# Estimated runtime: ~2.0-2.5 hrs on 4x H100 SXM (~USD 20-35).
# Pass --dry-run to validate every command and config locally with USD 0 spend.
set -euo pipefail

DRY_RUN="${1:-}"
OUT_DIR="results/h100_burst"
mkdir -p "$OUT_DIR"

run_cmd() {
    echo "+ $*"
    if [[ "$DRY_RUN" != "--dry-run" ]]; then
        eval "$@"
    fi
}

echo "=== [1/4] Environment & Topology Check (4x H100: 3 Rollout + 1 Trainer) ==="
run_cmd "nvidia-smi --query-gpu=index,name,memory.total --format=csv"

echo "=== [2/4] R6: Disaggregated Async Sweep (Delta={0,1,2,4}, wait vs /abort vs partial) ==="
for DELTA in 0 1 2 4; do
    for POLICY in wait abort partial; do
        run_cmd ".venv/bin/python -m rl_ladder.bench.r6_h100 --mode live --rollout-gpus 0,1,2 --trainer-gpu 3 --delta $DELTA --policy $POLICY --steps 40 --out $OUT_DIR/r6_d${DELTA}_${POLICY}.json"
    done
done
echo "=== [2b/4] R6: 1+1 Topology Sanity Check + NVLink NCCL vs LoRA vs XOR Sync ==="
run_cmd ".venv/bin/python -m rl_ladder.bench.r6_h100 --mode live --rollout-gpus 0 --trainer-gpu 1 --delta 2 --policy partial --steps 20 --out $OUT_DIR/r6_1plus1_check.json"

echo "=== [3/4] R7a: PrimeIntellect-ai/prime-rl (matched 3+1 H100, Qwen3-1.7B, Delta=2) ==="
run_cmd "uv run --directory /workspace/prime-rl rl @ $(pwd)/rl_ladder/bench/race_configs/prime_rl_4xh100.toml"

echo "=== [4/4] R7b: areal-project/AReaL (matched 3+1 H100, Qwen3-1.7B, Delta=2) ==="
run_cmd "python3 -m areal.launcher.local /workspace/AReaL/examples/math/gsm8k_grpo.py --config $(pwd)/rl_ladder/bench/race_configs/areal_4xh100.yaml"

echo "=== Burst script complete ($DRY_RUN) ==="
