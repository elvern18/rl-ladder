# RL-at-Scale Engineering (`rl-ladder`)

A 5-part visual deep dive into why naive LLM reinforcement learning wastes 70-90% of GPU time, and how modern post-training stacks fix every bottleneck one layer at a time.

Every number in this series comes from real measurements on `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-0.6B` using a pure-PyTorch + `vLLM 0.34.0` engine ([`rl-ladder`](https://github.com/elvern18/rl-ladder), zero `TRL`/`PEFT`/`veRL` wrappers) on one `RTX 4070 SUPER` (`USD 0`), plus a 100% dry-run-verified `4x H100` disaggregated async race plan.

## Series Index

1. [The 4-Bucket RL Bottleneck (`R0 -> R4b`)](01-the-4-bucket-bottleneck.md) — why naive sync RL spends `90.5%` of step time in rollout and how each rung moves the bottleneck (`103.4 s -> 16.1 s`, `6.43x`).
2. [Colocated `sleep(L2)`, 1D Packing, and `LoRA Without Regret` (`R1 + R2`)](02-sleep-packing-and-lora.md) — virtual-address pinning (`20.8x` faster than L1 on WSL2), dodging the `transformers 5.x` `O(S^2)` mask trap, chunked FP32 logits (`6.42 GB -> 155.6 MB`), and exact `FullFT` parity at `2.53x` less VRAM.
3. [The 4-Way Weight Sync Spectrum (`R3`)](03-weight-sync-spectrum.md) — Disk (`44-142 s`) vs. GPU-direct (`119 ms`) vs. LoRA hot-swap (`33.3 MiB`, `37 ms`) vs. Baseten bit-exact XOR+`zstd` (`1.63%` BW at `lr=1e-6`).
4. [Train-Inference Mismatch Forensics (`R4 + R5`)](04-mismatch-forensics.md) — FP16 vs. BF16 vs. FP8 vs. FP8-KV mismatch matrix, the `rho = 3.0` fork-token trap, 5-way stabilization (`GRPO`, `TIS`, `CISPO`, `GSPO`, `FP16`), and the FP16 AdamW `eps` underflow lesson.
5. [Breaking the `71.8%` Straggler Bubble: Disaggregated Async & Race (`R6 + R7`)](05-disaggregated-async-and-race.md) — live HTTP comparison of `wait`, `/abort_request` length bias, and `AReaL` interruptible partial rollouts, plus matched `4x H100` configs for `prime-rl` and `AReaL`.
