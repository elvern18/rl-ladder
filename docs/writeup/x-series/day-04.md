# RL-at-Scale Engineering (Day 4): FP8 Rollouts and 5-Way Mismatch Forensics

Turning on FP8 weights + FP8 KV in `vLLM` on our Ada `sm_89` RTX 4070 SUPER pushed `Qwen3-1.7B` rollout speed up **`+21.3%`** (`244.6 -> 296.8 tok/s`), grew KV capacity **`2.75x`**, and dropped total synthetic step time to **`16.08 s` (`6.43x` vs R0)**.

Then the bill arrived: **train-inference mismatch exploded.**

![Train-inference mismatch forensics](../../img/04-mismatch-forensics.png)

## 1. The Controlled Precision Matrix (`16` Identical Prompts, `T = 1.0`)

Before taking a single optimizer step, with identical weights on rollout and trainer:

- **`FP16 / FP16`** (10-bit mantissa): `|d log p| = 0.00162`, `k3 KL = 1.8e-5`, `clip = 0.0%` (`1,466 tok/s`)
- **`BF16 / BF16`** (7-bit mantissa): `|d log p| = 0.01106` (`6.8x` worse), `k3 KL = 7.4e-4` (`1,524 tok/s`)
- **`FP8 / BF16`**: `|d log p| = 0.06136` (`38x` worse), `max rho = 50.8`, `k3 KL = 0.122` (**`2,038 tok/s` = `+33.7%`**)
- **`FP8+KV / BF16`**: `|d log p| = 0.08637` (`53x` worse), `k3 KL = 0.732` (`1,975 tok/s`)

FP16's 10-bit mantissa gives `8x` finer rounding than BF16, and our live measurement matched that physics almost on the nose (`6.8x` tighter).

## 2. Why Naive GRPO Drops Fork Tokens

When FP8 mismatch pushes a high-advantage token (`A = +1.0`) to ratio `rho = 3.0`:
- **`GRPO`** hits the flat clip ceiling `1.2 * A` and outputs **`grad = 0.0`** (silently dropping the rare fork token!).
- **`TIS`** (`-2.0`) and **`CISPO`** (`-1.2`) detach the clipped IS weight so the fork token keeps a clean, bounded gradient.
- **`GSPO`** replaces noisy per-token `rho_t` with a sequence-level geometric mean `s_i = exp(mean_t log rho_t)`, averaging out single-token FP8 jitter.

## 3. R5 5-Way Head-to-Head on 12-Step Countdown-4

| Arm | `\|d log p\|` | `k3 KL` | Exact Rate | Late Reward | Final Format |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grpo_fp8` (raw) | `0.0657` | `3,777` | `1.04%` | `0.0703` | `100%` |
| `fp32_tis_fp8` | `0.0581` | `57,810` | **`9.38%`** (`9x`) | `0.0953` | `93.8%` |
| `cispo_fp8` | **`0.0488`** | **`0.558`** (`6,768x`↓) | `2.08%` | `0.0000` | `0.0%` |
| `gspo_fp8` | `0.0758` | `74.3` (`51x`↓) | **`6.25%`** (`6x`) | **`0.1141`** | **`100%`** |
| `fp16_control` | **`0.00112`** (`59x`↓) | **`1.7e-5`** | **`6.77%`** | **`0.1281`** | **`100%`** |

**Bonus live bug caught in R5:** Raw `float16` LoRA parameters caused AdamW's `eps = 1e-8` to underflow to `0.0` (`0/0 = NaN` on Step 1!). Keeping FP32 master weights in `LoRALinear` while running FP16 forward + FP16 vLLM fixed NaNs completely and delivered `0.00%` clipped tokens and the #1 reward.

Day 5: breaking the last wall standing (`71.8%` straggler bubble) with disaggregated async streaming.
