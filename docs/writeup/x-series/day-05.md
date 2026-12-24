# RL-at-Scale Engineering (Day 5): Breaking the 71.8% Straggler Bubble

After four optimization rungs (`vLLM`, `sleep(L2)`, 1D packing, `LoRA Without Regret`, LoRA hot-swap, Ada FP8 + FP8 KV), our single-GPU step time on `Qwen/Qwen3-1.7B` dropped **`6.43x`** (`103.43 s -> 16.08 s`).

Yet **`71.8%` (`11.55 s`) of that step is still pure idle GPU time** waiting for one `2,048`-token straggler while nine `256`-token rollouts sit finished. No synchronous optimization can break that ceiling.

![Disaggregated async pool and R7 race blueprint](../../img/05-async-disaggregated-pool.png)

## Disaggregated Async Streaming (`R6`)

To kill the lockstep barrier, modern RL stacks (`AReaL`, `prime-rl`, `slime`) split GPUs into a **Rollout Pool** (e.g., 3 GPUs) streaming into a **Bounded Staleness Queue (`v_train - v_traj <= D`)** and a **Trainer Pool** (1 GPU) consuming ready batches non-stop and pushing weights back asynchronously.

That still leaves one crucial design question: **what do you do with a `2,048`-token straggler when a new weight version arrives?**

## Live HTTP Test on Real `vllm serve` (`Qwen/Qwen3-1.7B`, `9x256 + 1x2,048`)

Before renting any `4x H100` nodes, I booted a live `vllm serve` HTTP server locally and drove our `asyncio + httpx` pool across all three straggler policies:

| Policy | Wall Time | Useful `tok/s` | Aborted | Mean Completed Len | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| **`wait`** (sync barrier) | `18.04 s` | `241` | `0` | `435.2` | 9 slots stall `15.7 s` |
| **`abort`** (`/abort` at 85%) | **`2.35 s`** (`7.68x`!) | **`981`** (`4.07x`!) | `1` | **`256.0`!** | Kills bubble, **but deletes 100% of long chains!** |
| **`partial`** (`AReaL` chunk=512) | `17.83 s` | `244` | `0` | **`435.2`** | Short seqs ship in `~2.3 s`; straggler resumes across `v0..v3` with **0 length bias**! |

**Subtle async bug caught by our tests:** When a long partial rollout spans versions `v0 -> v1 -> v2 -> v3`, checking the **head** version (`v0`) at the staleness queue (`D = 2`) silently drops every long sequence on arrival! You must check the **tail** version (`v3`) for queue freshness while keeping per-token `token_versions` to mask only the stale prefix (in our dry-run sweep, stale-prefix masking drops monotonically from `26.7%` at `D=0` -> `19.1%` at `D=2` -> `11.4%` at `D=4`).

## Next: The `4x H100` Head-to-Head Race (`R6 + R7`)

Matched `3 Rollout + 1 Trainer` configs for `rl-ladder`, `prime-rl`, and `AReaL` (`Qwen/Qwen3-1.7B`, `D = 2`, `T = 1.0`) are already dry-run verified locally in `rl-ladder` (`23/23` tests passing), ready for a single scripted `4x H100` burst.
