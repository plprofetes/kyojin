# Qwen3.8-Flash-Next, EXL3 3.18 bpw (h6, ng8): first runs on Windows, dynamic GPU memory

Date: 2026-12-04. Machine: ASUS ProArt PX13, Ryzen AI Max+ 395 (gfx1151), 127.15 GiB RAM, Windows 11 26H2 build 26300.9974, driver 32.0.32029.2010, **dynamic** GPU memory (0.5 GiB dedicated). Branch `rebase/upstream-main-1.9.3-44` (commit `f0d075e`) plus changes committed after the runs: the fractional-K fix in `exllamav3/modules/moe_fused.py` and, in the second half of the day, the K3/K7 fused kernel below. Tags: **[V]** measured here, **[I]** inferred, **[?]** unknown.

## Pack

`turboderp/Qwen3.8-Flash-Next-exl3`, branch `3.18bpw_h6_ng8`, in `C:\models\flash-next-3p18` (24 files, 99.2 GiB).

| Part (from safetensors headers) | 3.18 bpw | 4.05 bpw |
|---|---|---|
| MoE experts | 43.9 GiB | 56.8 GiB |
| Attention | 2.2 | 1.9 |
| Other | 1.9 | 1.9 |
| MTP drafter | 1.0 | 1.3 |
| Token embedding | 1.2 | 1.2 |
| Vision (skipped with `--no-vision`) | 0.5 | 0.5 |
| N-gram table (streamed from SSD) | 48.3 | 36.4 |

Expert bit widths (`trellis.shape[2] / 16`, all 48 layers read) **[V]**:

| Layers | 3.18 routed / shared | 4.05 routed / shared |
|---|---|---|
| 0-3 and 44-47 (8) | K3.5 / K7 | K4 / K6 |
| 4-43 (40) | K3 / K7 | K4 / K6 |

## Runs

Locally built HIP runtime (2026-11-20, 1:1 memory accounting) through `scripts/windows/probes/serve_with_hip_dll.py`; `--cache-bits 8 --no-vision --no-thinking`; `EXL3_LOAD_DIAG=1`.

| ctx, drafting | GPU allocated / reserved | Result |
|---|---|---|
| 128K, `mix` | 48.9 / 49.6 GiB after 47 modules | error 719 while loading layer 45 |
| 32K, off | 50.4 / 51.2 | ready (start-up 51 s) |
| 128K, `mix` | 54.1 / 54.3 | error 719 in warm-up |
| 128K, off | 52.2 / 52.9 | error 719 right after warm-up |
| 32K, off | as above | ready in 42 s; benchmark and long prompt passed |

**Correction (later the same day):** dynamic mode is not reliable at this size, at either context and with or without the fused path (see "Stability" below). The two good 32K runs in this table were not representative.

## Speed (32K, drafting off)

`tools/bench.py`, corpus `doc/knobs.md` (2685 tokens), one pass, medians of 3:

| Measurement | Result |
|---|---|
| Prefill | 760.8 tok/s (722.5 to 904.1) |
| Decode prose / chat / code, 256 tokens | 13.1 / 13.2 / 12.4 tok/s |
| Prefill, one 23,484-token prompt | 880 tok/s |

For reference only, **not like for like**: 4.05 bpw on 1.8.26 in 96 GB dedicated mode decoded 19.9 tok/s and prefilled 1120-1160 tok/s ([report](qwen38-flash-next-4.05bpw-20261118.md)).

## Why a smaller pack decodes slower: the fused MoE path is off on every layer

Load log **[V]**:

```
[moe_fused] WARNING 48 of 48 MoE layers are NOT fused (slow path): layers 0-3,44-47: fractional K ...;
layers 4-43: routed K3 / shared K7 at this shape is not instantiated
```

The 4.05 bpw runs logged `[moe_fused] all 48 MoE layers run the fused half-layer` **[V, `logs/serve-flash-next-4p05-mtp.log`]**. The fused kernel is instantiated for fixed (routed, shared) pairs in `exllamav3_ext/quant/exl3_moe_fused_idx.h`; K3/K7 is not one of them, and its tile decoder rejects K7 (`static_assert` in `exl3_moe_fused7_mv.cuh`). This was measured the same day (next section): enabling the path on 40 layers raises decode by about 22 %.

## K3/K7 added to the fused kernel

Change **[V]**: a K7 tile decoder (`k7_words` in `exl3_moe_fused_idx.h`, `mf_dq8_k7`, one load branch in each of the two tiles) and the shapes `QwenK3S7` / `SmallK3S7` in `exl3_moe_fused.cu` and `exl3_moe_fused9.cu`. Incremental build 8.2 min. The load log then reads `8 of 48 MoE layers are NOT fused` (the K3.5 layers 0-3 and 44-47). The MTP drafter layer is K3/K7 too, so it is covered **[I: not loaded with the new build]**. Wide launches (5-8 rows in one) are not instantiated for K3/K7; such rounds split into calls of at most 4 rows **[V: source]**.

Checks **[V]**:

| Check | Result |
|---|---|
| CPU: K7 word extraction against the engine's `dq2x2<7>` and a bit-by-bit oracle, load bounds | 412,804 checks pass |
| CPU: existing proofs `k56_check`, `k6_check`, `k8_check`, `moe8_bounds`, `dec_k7_check` | pass |
| GPU: single K7 tile against the engine's dense reconstruction (K3 as control) | max error / max value 2.6e-4 to 3.3e-4 (half out), 2e-7 to 3e-7 (float out); same as K3 |
| GPU: 3000 half-layer launches, real shape, random weights, guard bytes | guards intact, repeatable, rows independent |
| GPU: real layers 4, 20, 43, fused against unfused, 25 random inputs per row count 1/2/4/8 | not bit-exact: max difference / max MLP update 4.4e-4 to 1.4e-3 |
| Control: the same on real 4.05 bpw layers (shipped K4/K6 path) | not bit-exact either: 2.1e-4 to 4.6e-4 |

So the new path differs from the unfused one by the same order of magnitude as the shipped path does, about twice as much. Greedy replies are therefore not guaranteed to match between the two paths; the first of the fixed prompts gave 105 tokens unfused and 111 fused. A full greedy comparison did not complete (the unfused run lost the GPU).

Speed **[V]**, one layer call alone, wall time with a sync after each call:

| Rows | 3.18 unfused | 3.18 fused | 4.05 unfused (control) | 4.05 fused (control) |
|---|---|---|---|---|
| 1 | 0.71-0.73 ms | 0.34-0.35 ms | 0.57-0.64 ms | 0.38-0.40 ms |
| 4 | 1.04-1.06 ms | 0.71-0.73 ms | 1.04-1.09 ms | 0.80-0.83 ms |

(CUDA event timing gave implausible figures, about 10 us per layer, and was discarded.)

Whole model, decode, drafting off: **12.4-13.4 tok/s unfused, 16.0-16.3 tok/s fused** (8 replies of 256 tokens at ctx 8192; one at 32K gave 16.1). The unfused figures are from the 32K benchmark and three replies at 8K. Prefill does not use this path.

Still below the 19.9 tok/s of 4.05 bpw, which was measured in another memory mode on an older build. Known differences: 8 layers still unfused (about 3 ms per token, from the layer timing **[I]**); shared against dedicated memory **[?]**. The 8-bit against 16-bit KV cache was not compared **[?]**.

## Attention projections: K7 costs about the same as K6

This pack spends more bits than 4.05 on attention (K7 against K6). Timed on single layers at 1 row, each call synced **[V]**: linear-attention layer 4, three projections, 0.53 ms (4.05: 0.55); full-attention layer 7, five projections, 0.68 ms (4.05: 0.66; its indexer projection is K4 there). So the wider attention weights do not explain the gap. This corrects an earlier version of this report that listed them as a known difference.

## GPU memory to assign (fixed carve-out)

Loaded size at ctx 131072, 8-bit KV, MTP drafter, before warm-up and working buffers:

| Pack | Loaded | Assign | Windows keeps |
|---|---|---|---|
| 3.18 bpw | 54.3 GiB reserved **[V, dynamic mode]** | 64 GB (not yet tested **[?]**) | about 63 GiB |
| 4.05 bpw | about 67 GiB **[I: 3.18 figure plus 12.8 GiB more weights]**, about 1.5 GiB more with the 16-bit KV cache | 96 GB (ran there on 2026-11-18 **[V]**) | about 31 GiB |

## Stability in dynamic mode

All with the locally built runtime, drafting off. Each loss is error 719; the GPU accepted work again after about a minute, no reboot **[V]**.

| ctx, MoE path | Served before the context was lost |
|---|---|
| 32K, unfused | first start: 14 requests, then stopped by my timeout; second start: benchmark and long prompt, not lost |
| 32K, fused | 6 requests |
| 8K, fused | 19 requests |
| 8K, unfused | 3 requests |

Too few runs to compare the two paths; the unfused path fails too, so the cause is not the new kernel alone **[I]**.

## Quality spot checks (greedy, run at 32K)

Correct: 120 km/h in m/s, 347 x 29, four capitals, an iterative Fibonacci function, a planted passphrase and one default value in a 23.5K-token document. Wrong: one terse no-thinking reply to "180 km in 1.5 hours, speed in m/s" said 40; the same question with thinking on said 33.33. No quality benchmark was run.

## Drafting, and why 3.18 trails 4.05 (evening, 96 GB dedicated, released backing)

Method, run table, layer timings and caveats: [S6-11](../windows/sprints/s6-scale-and-speed/11-flash-next-318-fixed-memory.md). Both packs, ctx 131072, 8-bit KV, same build, medians of 3, second pass **[V]**:

| Pack | Drafting | Decode prose / chat / code, tok/s |
|---|---|---|
| 3.18 | off (two starts) | 16.5 / 16.4 / 16.0 and 15.7 / 15.7 / 15.7 |
| 3.18 | `mix` (two starts) | 20.9 / 23.5 / 30.2 and 20.6 / 23.3 / 29.5 |
| 4.05 | off | 19.2 / 19.3 / 19.3 |
| 4.05 | `mix` | 27.0 / 30.7 / 38.7 |

The 8 unfused K3.5 layers cost about 2.0 ms per call at one row against 0.35 ms for a fused 4.05 layer, and account for the gap with and without drafting **[I from layer timings]**. This supersedes the "about 3 ms per token" estimate above.

## K3.5 layers fused (2026-12-07)

The 8 layers with K3.5 routed experts now run fused, so all 48 do. 96 GB dedicated, released backing, ctx 131072, 8-bit KV, `EXL3_RC_GB=0.25`; second benchmark pass **[V]**:

| Pack | Drafting | Decode prose / chat / code, tok/s |
|---|---|---|
| 3.18, K3.5 unfused (same-day control) | off | 15.3 / 15.4 / 15.4 |
| 3.18, all fused | off | 17.8 / 17.9 / 17.6 |
| 3.18, all fused | `mix` | 25.9 / 30.6 / 37.1 |

Later the same day the block graph was made to take the K3.5 layers: 19.5 / 19.6 / 19.6 without drafting and 25.9 / 30.8 / 37.3 with `mix`; 4.05bpw that day 20.5 / 20.4 / 20.3 and 27.7 / 30.4 / 38.3 **[V]**.

Two more width gaps were closed after that (K7 projections in one launch, K3.5 in the prompt path). Decode without drafting and prompt processing are then level with 4.05bpw in back-to-back runs (about 20 tok/s and 930-965 tok/s at ~2.7K, run to run differences of about 8 %); with `mix` 3.18bpw needs about 7 % more drafting rounds **[V]**.

This supersedes the 3.18 speeds above. Method, replies and the commit-headroom problem: [S6-11](../windows/sprints/s6-scale-and-speed/11-flash-next-318-fixed-memory.md).

## 64 GB

The planned fixed 64 GB split failed to load on 2026-12-04, before the released-backing launcher existed. Measured on 2026-12-07 under a cap on 96 GB, the pack's GPU use fits 64 GB (about 57.5 GiB); not run in a real 64 GB split. Runner and current state: [S6-11](../windows/sprints/s6-scale-and-speed/11-flash-next-318-fixed-memory.md).

Logs (gitignored): `logs/serve-flash-next-3p18-*.log`, `logs/bench-flashnext-3p18-*.md`. The throwaway check scripts and their outputs are in `logs/k7-checks/` (not committed).
