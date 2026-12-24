# RL-at-Scale Engineering (Day 3): From 77 Seconds to 37 Milliseconds of Weight Sync

Once `vLLM` made rollout `5.09x` faster and packing made training `3.02x` faster, one ugly bucket took over `79.3%` of the entire RL step: writing `3.28 GiB` of BF16 weights to disk and reloading them into `vLLM`.

In `R3`, I measured all four modern weight-sync mechanisms head-to-head on `RTX 4070 SUPER`.

![4-way weight sync spectrum](../../img/03-weight-sync-4way.png)

## The 4-Way Weight Sync Table

| Method | Model | Wire Payload | Median Time | Takeaway |
| --- | --- | ---: | ---: | --- |
| **1. Disk safetensors** | `Qwen3-1.7B` | `3,281.7 MiB` | `43.8 - 141.8 s` | WSL2 ext4 dirty-page writeback cliff (`0.02-0.07 GB/s`) |
| **2. GPU-direct stream** | `Qwen3-1.7B` | `3,281.7 MiB` | **`119.3 ms`** | **`26.9 GB/s` (`367-1,189x` faster!)**, 0 host copy |
| **3. LoRA hot-swap (`r=16`)** | `Qwen3-1.7B` | **`33.3 MiB`** (`98.6x` less) | **`37.1 ms`** (`~110 ms` load) | Only `0.88%` of a Countdown-4 step! |
| **4. Baseten XOR + `zstd`** | `Qwen3-0.6B` FullFT | **`18.51 MiB`** (`1.63%` BW) | `bit_exact = True` | `99.394%` of BF16 bytes untouched at `lr=1e-6`! |

## Three Real Systems Findings

1. **Granular `wake_up(tags=["weights"])` is a superpower on small GPUs.** Waking *only* weights (before KV cache) fits `3.21 GiB` vLLM weights beside the `3.47 GiB` LoRA trainer on 12 GB VRAM. Streaming a Python generator into `reload_weights(weights_iterator=...)` transfers all 311 tensors in `119.3 ms` with `0` extra GiB allocated. *(Note: WSL2's WDDM driver rejects cross-process `cuIpcOpenMemHandle_v2` with error 400, so native Linux/H100 uses CUDA-IPC while WSL2 uses in-process streaming.)*
2. **LoRA hot-swap eliminates sleep/offload on Countdown-4.** Co-locating `vLLM` (`0.48` util) with our packed trainer cut Countdown-4 step time from `~40 s` (R1 Disk) down to **`4.45 s` (`0.039 s` weight sync = `0.88%`)**.
3. **Why Baseten's XOR + `zstd` delta only crushes FullFT at RL learning rates.** After one real FullFT RL step on `Qwen3-0.6B` (`1,136.9 MiB`):
   - At `lr = 1e-6`: **`99.394%` of BF16 bytes stayed bit-identical** -> XOR produces long `0x00` runs -> `zstd` shrinks the update to **`18.51 MiB` (`1.628%` BW)** with bit-exact reconstruction.
   - At `lr = 1e-5` (`10x` larger LR): identical bytes drop to `95.13%` and payload swells `5.5x` to `101.94 MiB` (`8.97%`).

End-to-end, `R3` cut synthetic step time from **`97.08 s` -> `20.67 s` (`5.00x` vs R0)**, leaving **`67.8%` straggler bubble** exposed. Day 4: turning on Ada FP8 rollouts and dissecting the resulting `12x` train-inference mismatch spike.
