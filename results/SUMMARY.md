# `rl-ladder` Local Results Summary (RTX 4070 SUPER, USD 0)

Hardware: `NVIDIA GeForce RTX 4070 SUPER` (`12,282 MiB` VRAM, Ada `sm_89`), WSL2 Ubuntu, CUDA `13.0`, driver `610.88`, `torch 2.14.0+cu130`, `vllm 0.34.0`, `transformers 5.22.2`.
Primary model: `Qwen/Qwen3-1.7B` (`1,720.57M` params, `3.21 GiB` BF16; `r=16` all-7-linear LoRA = `17.43M` trainable / `33.3 MiB`).
Anchor model (FullFT & XOR delta): `Qwen/Qwen3-0.6B` (`596.05M` params, `1,136.9 MiB` BF16).

## 1. End-to-End 4-Bucket Synthetic Ladder (`9×256 + 1×2,048 = 4,352` tok/step, 3-seed median)

| Rung | Key Change | Step Time | vs R0 | Rollout Active | Straggler Bubble | Train | Weight Sync | Rollout `tok/s` | Pad Waste |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **R0** | Naive HF eager decode + padded BF16 | `103.43 s` | `1.00×` | `19.88 s` (`19.2%`) | `73.69 s` (`71.2%`) | `9.86 s` (`9.5%`) | `0.00 s` (`0.0%`) | `46.5` | `77.3%` |
| **R1** | `vLLM 0.34` + `sleep(L2)` + Disk reload | `62.63 s` | `1.65×` | `3.90 s` (`6.2%`) | `14.47 s` (`23.1%`) | `6.88 s` (`11.0%`) | `37.38 s` (`59.7%`) | `236.9` | `77.3%` |
| **R2** | 1D Packing + `O(S)` SDPA + 256-tok FP32 logprob | `97.08 s` | `1.07×` | `3.79 s` (`3.9%`) | `14.05 s` (`14.5%`) | **`2.28 s`** (`2.4%`) | `76.96 s` (`79.3%`) | `244.0` | **`0.0%`** |
| **R3** | Streaming GPU→GPU weight sync + `sleep(L2)` | **`20.67 s`** | **`5.00×`** | `3.78 s` (`18.3%`) | **`14.01 s` (`67.8%`)** | **`1.63 s`** (`7.9%`) | **`1.25 s`** (`6.1%`) | `244.6` | `0.0%` |
| **R4a** | Ada `sm_89` FP8 weights + resident LoRA sync | **`16.27 s`** | **`6.36×`** | `3.17 s` (`19.5%`) | **`11.73 s` (`72.1%`)** | `1.34 s` (`8.2%`) | **`0.034 s`** (`0.2%`) | `292.2` | `0.0%` |
| **R4b** | Ada `sm_89` FP8 weights + FP8 KV + LoRA sync | **`16.08 s`** | **`6.43×`** | `3.12 s` (`19.4%`) | **`11.55 s` (`71.8%`)** | `1.38 s` (`8.6%`) | **`0.036 s`** (`0.2%`) | **`296.8`** | `0.0%` |

## 2. R2 `LoRA Without Regret` vs. `FullFT` Parity (`Qwen/Qwen3-0.6B`, 12-step Countdown-4)

| Arm | LR | Trainable Params | Peak VRAM | Mean Train Step | Early → Late Reward | `k3 KL` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FullFT** | `1e-5` | `596.0M` (`100%`) | `6,737.5 MiB` | `0.568 s` | `0.0609 → 0.0922` | `0.00105` |
| **LoRA `r=16` (all 7 linears)** | `1e-4` (`10×`) | `10.1M` (`1.69%`) | **`2,659.8 MiB`** (`-60.5%`) | **`0.403 s`** (`1.41×`) | `0.0703 →` **`0.0922`** | **`0.00091`** |

## 3. R3 4-Way Weight Sync Ablation

| Method | Model | Wire Size | Median Latency | Effective BW / Ratio | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **Disk safetensors** | `Qwen3-1.7B` | `3,281.7 MiB` | `43.8–141.8 s` | `0.02–0.07 GB/s` | WSL2 ext4 dirty-page writeback cliff |
| **In-Memory GPU→GPU** | `Qwen3-1.7B` | `3,281.7 MiB` | **`119.3 ms`** | **`26.87 GB/s`** | Zero host copy (`0 extra GiB`); WSL2 WDDM blocks `cuIpcOpenMemHandle_v2` (err 400); `IPCWeightSyncer` ready for H100 |
| **LoRA Hot-Swap (`r=16`)** | `Qwen3-1.7B` | **`33.3 MiB`** (`98.6×` smaller) | **`37.1 ms`** (`~110 ms` w/ load) | `98.6×` smaller | Resident vLLM + packed trainer ran 12-step Countdown-4 in `4.45 s/step` (`0.88%` sync!) |
| **XOR + `zstd` (`lr=1e-6`)** | `Qwen3-0.6B` FullFT | **`18.51 MiB`** (`1,136.9` raw) | `pack 6.09 s / patch 1.36 s` | **`1.628%` BW** (`99.394%` same) | `bit_exact=True`; at `lr=1e-5`: `101.94 MiB` (`8.97%` BW, `95.13%` same) |

## 4. Controlled Precision Mismatch Matrix (`16` Identical Prompts, `Qwen/Qwen3-1.7B`, `T = 1.0`)

| Rollout / Train | Rollout `tok/s` | `\|Δlog p\|` | `max ρ` | `p99 ρ` | `k3 KL` | `clip_frac` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16 / FP16** | `1,466` | **`0.00162`** | **`1.06`** | **`1.024`** | **`1.8e-5`** | **`0.00%`** |
| **BF16 / BF16** | `1,524` | `0.01106` (`6.8×`) | `1.64` | `1.161` | `7.4e-4` (`41×`) | `0.74%` |
| **FP8 / BF16** | **`2,038`** (`+33.7%`) | `0.06136` (`38×`) | **`50.80`** | `1.769` | `0.122` (`6,800×`) | `4.10%` |
| **FP8+KV / BF16** | `1,975` (`+29.6%`) | `0.08637` (`53×`) | `9.02` | `1.825` | `0.732` (`40,650×`) | `4.14%` |

## 5. R5 5-Way Train–Inference Mismatch Forensics (`Qwen/Qwen3-1.7B`, 12-step Countdown-4, `seed=0`)

| Arm | Rollout / Train | Loss + Head | Step Time | `\|Δlog p\|` | `max ρ` | `k3 KL` | `clip_frac` | Exact Rate | Late Reward | Final Format | Grad Norm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo_fp8` | FP8 / BF16 | GRPO (BF16 head) | `0.72 s` | `0.0657` | `8.12` | `3,776.9` | `1.04%` | `1.04%` | `0.0703` | `100.0%` | `1.042` |
| `fp32_tis_fp8` | FP8 / BF16 | **TIS (`C=2.0`) + FP32** | `4.00 s` | `0.0581` | `10.70` | `57,809.9` | `0.35%` | **`9.38%`** (`9×`) | `0.0953` | `93.8%` | `0.229` |
| `cispo_fp8` | FP8 / BF16 | **CISPO (`±0.2`) + FP32** | `6.34 s` | **`0.0488`** | `9.28` | **`0.558`** (`6,768×`↓) | `7.08%` | `2.08%` | `0.0000` | `0.0%` | `0.038` |
| `gspo_fp8` | FP8 / BF16 | **GSPO (seq-mean) + FP32** | `1.85 s` | `0.0758` | `8.72` | `74.3` (`51×`↓) | `1.56%` | **`6.25%`** (`6×`) | **`0.1141`** | **`100.0%`** | `0.573` |
| `fp16_control` | **FP16 / FP16** | GRPO + FP32 + FP32 LoRA | `2.62 s` | **`0.00112`** (`59×`↓) | **`1.16`** | **`1.7e-5`** | **`0.00%`** | **`6.77%`** | **`0.1281`** | **`100.0%`** | `0.468` |

## 6. R6 Live 1-GPU HTTP Pool (`vllm serve Qwen/Qwen3-1.7B`, `9×256 + 1×2,048`) & Dry-Run Sweep

| Policy | Wall Time | Useful `tok/s` | Completed / Aborted | Partial Resumes | Mean Completed Len | Versions Seen |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`wait`** (sync barrier) | `18.04 s` | `241.3` | `10 / 0` | `0` | `435.2` | `[0]` |
| **`abort`** (`/abort` at 85% quorum) | **`2.35 s`** (`7.68×`) | **`981.0`** (`4.07×`) | `9 / 1` | `0` | **`256.0`** (length bias!) | `[0]` |
| **`partial`** (`AReaL` chunk=512) | `17.83 s` (`-0.21 s`) | `244.1` | `10 / 0` | **`3`** | **`435.2`** (`0` bias!) | `[0, 1, 2, 3]` |

Dry-run sweep (`Δ ∈ {0, 1, 2, 4}`): `partial` monotonically drops stale-prefix masking from `26.7%` (`Δ=0`) → `22.9%` (`Δ=1`) → `19.1%` (`Δ=2`) → `11.4%` (`Δ=4`).
