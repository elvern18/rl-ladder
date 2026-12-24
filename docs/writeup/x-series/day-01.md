# RL-at-Scale Engineering (Day 1): Why Naive LLM RL Wastes 90% of Your GPU

Most LLM post-training tutorials show a 30-line GRPO loss and call it a day. On a real GPU, the loss function is less than 1% of the problem. The other 99% is a systems scheduling game across four buckets: **Rollout Active**, **Straggler Bubble**, **Train**, and **Weight Sync**.

To see where every millisecond actually goes, I built `rl-ladder`: a pure-PyTorch + `vLLM 0.34.0` RL engine from scratch (no TRL, PEFT, or veRL black boxes) and climbed rung by rung on a single `RTX 4070 SUPER` (`12 GB`, `USD 0`) using `Qwen/Qwen3-1.7B`.

![Base RL loop and measured 4-bucket ladder](../../img/01-base-rl-loop-and-ladder.png)

## The Setup

Never benchmark RL on fixed-length batches. Reasoning models have heavy tails, so every rung runs the same controlled bimodal workload (`90%` 256-tok + `10%` 2,048-tok stragglers across 3 seeds) plus a `<0.1 ms` deterministic **Countdown-4** RLVR canary to verify learning and KL parity.

## What Naive Sync RL (`R0`) Actually Does

On `R0` (eager Hugging Face decode + padded BF16 trainer + in-process shared weights), one RL step took **`103.43 seconds`**:

- **Rollout Active:** `19.88 s` (`19.2%`) at just `46.5 tok/s`
- **Straggler Bubble:** `73.69 s` (`71.2%`) while 9 short sequences sit idle waiting on 1 long sequence
- **Train:** `9.86 s` (`9.5%`) with `77.3%` wasted pad tokens and `8.68 GiB` peak VRAM
- **Weight Sync:** `0.00 s` (`0.0%`) because rollout and trainer share the same Python object

Notice the trap: even before weight sync exists, **90.5% of the step is rollout wall time**, and **78.8% of that rollout wall is pure straggler idle time**.

## How the Bottleneck Moves (`R0 -> R4b`)

| Rung | Key Change | Step Time | vs R0 | What Breaks Next |
| --- | --- | ---: | ---: | --- |
| **R0** | HF eager + padded BF16 | `103.43 s` | `1.00x` | Rollout + Bubble (`90.5%`) |
| **R1** | `vLLM 0.34` + `sleep(L2)` + Disk | `62.63 s` | `1.65x` | **Disk Weight Sync (`59.7%`)** |
| **R2** | 1D Pack + Chunked FP32 LP | `97.08 s` | `1.07x` | **Disk Weight Sync (`79.3%`)** (Train 3x faster!) |
| **R3** | GPU-direct / LoRA sync | `20.67 s` | `5.00x` | **Straggler Bubble (`67.8%`)** |
| **R4b** | Ada FP8 + FP8 KV + LoRA | `16.08 s` | `6.43x` | **Straggler Bubble (`71.8%`)** |

Fixing one bucket always unmasks the next. In Day 2, we open up `R1` and `R2`: how `vLLM` sleeps in `75 ms` without losing CUDA Graphs, how we dodged a `transformers 5.x` `O(S^2)` mask bug, and why 50 lines of LoRA matched FullFT on `Qwen3-0.6B`.
