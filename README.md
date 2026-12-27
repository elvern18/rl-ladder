# rl-ladder

A step-by-step, profiled RL-at-scale systems and train-inference mismatch engine built from scratch in pure PyTorch + `vLLM 0.34.0` (zero `TRL`, `PEFT`, or `veRL` wrappers).

Starting from a naive synchronous Hugging Face baseline (`103.43 s/step`), each rung isolates and eliminates one real bottleneck on a single `RTX 4070 SUPER` (`12 GB`, `USD 0`), reaching **`16.08 s/step` (`6.43x` faster)** and exposing the remaining **`71.8%` synchronous straggler bubble** that only disaggregated async execution can break.

Every rung is measured on:
- **Bimodal Synthetic (`90%` 256-tok + `10%` 2,048-tok stragglers, 3 seeds)**: exact 4-bucket GPU time (`rollout`, `straggler_bubble`, `train`, `weight_sync`).
- **Countdown-4 RLVR Canary (`<0.1 ms` exact Fraction AST verifier, fixed seed)**: reward, exact-match rate, `|log pi_train - log pi_roll|`, `max rho`, and `k3 KL`.

---

## 1. The Base RL Loop and 4-Bucket Ladder (`R0 -> R4b`)

![Base RL loop and measured 4-bucket ladder](docs/img/01-base-rl-loop-and-ladder.png)

- **Under the hood:** Given prompt tokens `t_0 .. t_p` (loss mask `0`), the rollout policy samples completion tokens `o_1 .. o_T` (loss mask `1`) while recording `log pi_roll(o_t)`. The trainer runs a prefill pass through the 28 Qwen3 blocks (`H = 2,048`, `I = 6,144`) and tied LM head (`V = 151,936`) to recompute `log pi_train(o_t)`, then updates weights `theta_k -> theta_{k+1}` and pushes them back to rollout.
- **Why naive RL crawls (`R0`, `103.43 s/step`):** Eager HF decode runs at `46.5 tok/s` (`93.57 s` total rollout wall), and waiting on a single `2,048`-token straggler leaves `9/10` batch slots idle (`71.2%` straggler bubble).
- **The bottleneck shift:** Every fix exposes the next wall:
  - `R0 -> R1`: `vLLM` slashes rollout `5.09x` (`93.6 s -> 18.4 s`), exposing **Disk weight sync (`59.7%` = `37.4 s`)**.
  - `R1 -> R2`: 1D packing + chunked FP32 log-prob cuts `train` `3.02x` (`6.88 s -> 2.28 s`, `0%` pad), leaving Disk sync at `79.3%`.
  - `R2 -> R3`: GPU-direct / LoRA sync crushes weight sync (`77.0 s -> 1.25 s / 0.037 s`), reaching **`20.67 s/step` (`5.00x`)**.
  - `R3 -> R4b`: Ada `sm_89` FP8 + FP8 KV boosts rollout to `296.8 tok/s` (**`16.08 s/step` = `6.43x`**), leaving **`71.8%` pure straggler bubble**.

---

## 2. Colocated `sleep(level=2)`, 1D Packing, and `LoRA Without Regret` (`R1 + R2`)

![Colocated sleep L2, 1D packing, and LoRA Without Regret](docs/img/02-sleep-l2-and-packing.png)

- **Virtual-address pinning (`sleep(level=2)`):** `vLLM 0.34.0`'s `CuMemAllocator` unmaps physical VRAM pages (`-6.06 GiB` freed) while keeping virtual pointers fixed so CUDA Graphs replay on wake without recapture. On WSL2 CUDA 13.0, **`sleep(L2)` took `75-120 ms` vs `2,493 ms` for `sleep(L1)` (`20.8x` faster)** because L1 copies weights to unpinned host RAM, whereas RL discards them anyway.
- **Zero-padding 1D packing without the `transformers 5.x` 4D mask trap:** Passing `attention_mask=None` into `transformers 5.x` allocates an `O(S^2)` `[1, 1, S, S]` bool mask. We register a custom mask function returning `None` in `O(1)` plus a sliced causal SDPA kernel over `cu_seqlens` (verified `< 1e-5` vs individual forwards with gradient checkpointing active).
- **256-token chunked FP32 LM head:** Slicing active response hidden states into `256`-token chunks caps FP32 logits at **`155.6 MB`** instead of **`6.42 GB`**, cutting R1's padded `6.88 s` train step to **`2.28 s` (`3.02x` faster)**.
- **`LoRA Without Regret` (custom 50-line `LoRALinear`):** Wrapping all 7 linear layers per block (`q/k/v/o + gate/up/down`) with `alpha/r` scaling and `10x` FullFT LR (`1e-4` vs `1e-5`) matched FullFT's exact Countdown-4 late reward on `Qwen3-0.6B` (**`0.0922` vs `0.0922`**) at **`2.53x` lower VRAM (`2,660` vs `6,738 MiB`)** and **`1.41x` faster steps**.

---

## 3. The 4-Way Weight Sync Spectrum (`R3`)

![4-way weight sync spectrum](docs/img/03-weight-sync-4way.png)

- **Disk safetensors (`3,281.7 MiB`):** `43.8 - 141.8 s` (`0.02 - 0.07 GB/s`) as WSL2 ext4 dirty-page writeback throttles.
- **In-memory GPU-direct (`3,281.7 MiB`):** **`119.3 ms` (`26.9 GB/s`, `367-1,189x` faster)**. Granular `wake_up(tags=["weights"])` fits `3.21 GiB` vLLM weights alongside the `3.47 GiB` LoRA trainer on a 12 GB GPU before KV wakes. *(WSL2 WDDM rejects cross-process `cuIpcOpenMemHandle_v2` with error 400; streaming `reload_weights(weights_iterator)` transfers zero-copy in-process while `IPCWeightSyncer` stays ready for native Linux/H100.)*
- **LoRA hot-swap (`33.3 MiB`, `98.6x` smaller):** **`37.1 ms` export** (`~110 ms` incl. first-gen load), shrinking weight sync on 12-step Countdown-4 to **`0.88%` (`0.039 s`)** of a `4.45 s` step.
- **Baseten bit-exact XOR + `zstd` (`Qwen3-0.6B` FullFT, `1,136.9 MiB`):** After 1 real RL step at `lr = 1e-6`, **`99.394%` of BF16 bytes stayed bit-identical**, crushing the delta to **`18.51 MiB` (`1.628%` BW, `bit_exact = True`)**. Raising LR `10x` to `1e-5` dropped identical bytes to `95.13%` and grew the delta `5.5x` (`101.94 MiB` / `8.97%`), proving why XOR sync shines specifically at RL's tiny learning rates.

---

## 4. Train-Inference Mismatch Forensics (`R4 + R5`)

![Train-inference mismatch forensics](docs/img/04-mismatch-forensics.png)

- **Controlled precision matrix (`16` identical prompts, `T = 1.0`, `Qwen3-1.7B`):**
  - `FP16 / FP16`: `|d log p| = 0.00162`, `k3 KL = 1.8e-5`, `clip = 0.0%` (`1,466 tok/s`).
  - `BF16 / BF16`: `|d log p| = 0.01106` (`6.8x` worse), `k3 KL = 7.4e-4` (`1,524 tok/s`).
  - `FP8 / BF16`: `|d log p| = 0.06136` (`38x` worse), `max rho = 50.8`, `k3 KL = 0.122` (**`2,038 tok/s` = `+33.7%`**).
  - `FP8+KV / BF16`: `|d log p| = 0.08637` (`53x` worse), `k3 KL = 0.732` (`1,975 tok/s`).
- **Why loss design matters (fork-token test `rho = 3.0, A = +1.0`):** Standard `GRPO` hits the flat clip ceiling and outputs **`grad = 0.0`** (dropping rare fork tokens). `TIS` (`-2.0`) and `CISPO` (`-1.2`) keep bounded gradients via detached IS weights; `GSPO` averages single-token FP8 jitter into a sequence-level geometric mean ratio `s_i = exp(mean_t log rho_t)`.
- **5-way 12-step Countdown-4 verdict:**
  - Under FP8 rollouts, **`FP32 + GSPO`** delivered the best FP8 reward (`0.1141`, `100%` format, `6x` exact vs naive GRPO, `51x` lower KL) and **`FP32 + TIS`** hit the highest exact match (`9.38%`, `9x` naive GRPO).
  - **`FP16 Control`** delivered **`58.8x` tighter mismatch (`0.00112`)**, **`0.0%` clipped tokens**, **`k3 KL = 1.7e-5`**, and the **#1 late reward (`0.1281`)** after fixing a live FP16 AdamW `eps = 1e-8` underflow bug by keeping FP32 master weights in `LoRALinear`.

---

## 5. Breaking the `71.8%` Straggler Bubble: Disaggregated Async & Race (`R6 + R7`)

![Disaggregated async pool and R7 race blueprint](docs/img/05-async-disaggregated-pool.png)

- **Live 1-GPU HTTP benchmark (`vllm serve Qwen/Qwen3-1.7B`, `9 x 256 + 1 x 2,048` tok):**
  - **`wait` (sync barrier):** `18.04 s`, `241 tok/s`, `mean len = 435.2` (9 short slots stall `15.7 s` on 1 straggler).
  - **`abort` (`/abort` tail cutoff at 85% quorum):** **`2.35 s` (`7.68x` faster)**, **`981 tok/s` (`4.07x`)**, **but collapses `mean len` to `256.0`** (destroying 100% of long reasoning trajectories).
  - **`partial` (`AReaL`-style interruptible rollouts, `chunk = 512`):** `17.83 s` total (`-0.21 s` vs `wait` via prefix caching), `3` resumes across policy versions `[0, 1, 2, 3]`, **`0` aborts**, and **`mean len = 435.2` preserved** while shipping all 9 short sequences to the trainer in `~2.3 s`.
- **4x H100 (`3 Rollout + 1 Trainer`) burst ready:** Matched [`prime_rl_4xh100.toml`](rl_ladder/bench/race_configs/prime_rl_4xh100.toml), [`areal_4xh100.yaml`](rl_ladder/bench/race_configs/areal_4xh100.yaml), and [`run_4xh100_burst.sh`](rl_ladder/bench/race_configs/run_4xh100_burst.sh) are 100% dry-run validated locally.

---

## Run Locally (`RTX 4070 SUPER`, `USD 0`)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python vllm==0.34.0 zstandard pytest hatchling editables
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .

# 1. Fast CPU unit suite (23 tests: LoRA, O(S) packing, losses, XOR+zstd, Countdown, async)
.venv/bin/pytest -v

# 2. Local GPU rungs (R0 -> R5 + R6 live HTTP)
.venv/bin/python -m rl_ladder.bench.runner --workload both --tag r0_qwen3_1p7b
.venv/bin/python -m rl_ladder.bench.colocated_runner --rung R1 --workload synthetic --gpu-util 0.60 --tag r1_qwen3_1p7b
.venv/bin/python -m rl_ladder.bench.r3_sync_ablation --arm xor
.venv/bin/python -m rl_ladder.bench.r5_mismatch_ablation --arm gspo_fp8 --steps 12
.venv/bin/python -m rl_ladder.bench.r6_h100 --mode local-gpu --rollout-gpus 0 --out results/r6_local_live_http.json
```

See [`results/SUMMARY.md`](results/SUMMARY.md) for full tables and the 5-part technical deep dive on [ElvStudy (`elvern18.github.io/ElvStudy/rl-ladder`)](https://elvern18.github.io/ElvStudy/rl-ladder/) (source in [`docs/writeup/elvstudy/`](docs/writeup/elvstudy/)).

## References

- Schulman et al., Thinking Machines Lab — *LoRA Without Regret*
- Ant Research — *AReaL: A Large-Scale Asynchronous Reinforcement Learning System*
- Prime Intellect — *prime-rl*
- Baseten — *RL Rollouts: Bit-Exact XOR + zstd Delta Weight Sync*
- MiniMax-M1 / Meta ScaleRL — *CISPO & FP32 LM Head Stabilization*
- Qwen Team — *GSPO: Group Sequence Policy Optimization*
- *Defeating the Training-Inference Mismatch via FP16*
- vLLM 0.34.0 — *Sleep Mode (`CuMemAllocator`) & Native Weight Transfer Engine*
