# RL-at-Scale Engineering (Day 2): Sleep(L2), Zero-Pad Packing, and LoRA Without Regret

Switching from Hugging Face decode (`R0`) to `vLLM 0.34.0` (`R1`) slashed rollout time **`5.09x`** (`93.6 s -> 18.4 s`, `237 tok/s`). But cramming both `vLLM` and a `Qwen3-1.7B` trainer onto one `12 GB` GPU hits three immediate walls: colocation VRAM, padding/logits VRAM, and FullFT AdamW VRAM (`25.64 GiB`).

Here is how `R1` and `R2` break all three cleanly.

![Colocated sleep L2, 1D packing, and LoRA Without Regret](../../img/02-sleep-l2-and-packing.png)

## 1. Virtual-Address Pinning: Why `sleep(level=2)` Beat `level=1` by `20.8x`

Shutting down `vLLM` between RL steps costs a `111.8 s` cold reboot. Instead, `vLLM 0.34.0`'s `CuMemAllocator` calls `cuMemUnmap` to release **physical** VRAM pages while keeping **virtual addresses pinned**, so captured CUDA Graphs replay immediately on wake.

Measured live on our RTX 4070 SUPER (WSL2 CUDA 13.0):
- **`sleep(level=1)` (CPU offload):** Freed `5.08 GiB`, **but took `2,493 ms`** copying weights to unpinned host RAM.
- **`sleep(level=2)` (RL discard):** Freed `5.08 - 6.06 GiB` in **`75 - 120 ms` (`20.8x` faster!)**. In RL, the trainer is about to overwrite those weights anyway.
- **Wake-up:** `wake_up(tags=["weights"])` (`47-99 ms`) + `wake_up(tags=["kv_cache"])` (`60-100 ms`) = **`418x` faster than cold boot**.

## 2. 1D Packing + Chunked FP32 Logits (and Two Bugs Caught Live)

In `R1`, padding 10 sequences to `2,095` wasted `77.3%` of tokens, and unchunked FP32 logits (`[S, 151936]`) ate `1.28 GB` per sequence.

In `R2`, we concatenated all real tokens into one 1D stream (`0.0%` pad) and sliced active response hidden states into `256`-token chunks (`155.6 MB` peak logits). Two real pitfalls showed up immediately:
1. **`transformers 5.x` 4D mask trap:** Passing `attention_mask=None` silently allocates an `O(S^2)` `[1, 1, S, S]` mask. Registering a custom `O(1)` no-op mask function + sliced causal SDPA fixed it (`< 1e-5` exact parity).
2. **Gradient-checkpointing recomputation:** Exiting our `use_packed_sdpa` context before `.backward()` switched recomputation back to standard `sdpa` (`CheckpointError: 132 vs 69 tensors`). Keeping `.backward()` inside the context solved it cleanly.

Result: **Train time fell `3.02x` (`6.88 s -> 2.28 s`)** and FP32 LM head tightened `k3 KL` from `0.00111 -> 0.00088`.

## 3. `LoRA Without Regret` in 50 Lines of PyTorch

Following Thinking Machines Lab's recipe (all 7 linear layers per block, `alpha/r` scaling, `10x` FullFT LR), our custom `LoRALinear` on `Qwen3-0.6B` matched FullFT's exact Countdown-4 late reward (**`0.0922` vs `0.0922`**) using **`2.53x` less VRAM (`2,660` vs `6,738 MiB`)** and **`1.41x` faster steps**.

Day 3: tearing down the `79.3%` Disk weight-sync wall with GPU-direct, `33 MiB` LoRA hot-swap, and Baseten's `1.63%` XOR+`zstd` delta.
