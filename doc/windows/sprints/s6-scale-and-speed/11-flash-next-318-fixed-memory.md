# Flash-Next 3.18bpw after the memory change: speed, drafting, KV width, and a like-for-like run against 4.05bpw

- Status: active
- Depends: S1-04
- Risk: MEDIUM: serving without a page file relies on the experimental released-backing launcher; the next kernel work (K3.5) is new GPU code.

Sprint: [Sprint 6: ship it and scale](README.md) · ID S6-11 · priority order 11 (written 2026-12-04, next to run)

**Marking:** **[V]** measured, **[I]** inferred, **[?]** unknown.

## Current state (end of 2026-12-04)

3.18bpw serves at 128K on **96 GB with no page file** through the released-backing launcher (experimental); see "serves at 128K" and "host memory growth" below for the checks and the start command. The 32 GB split under "Before the restart" was **not run**. Later the same day drafting was assessed in this mode (runs A, C, D, F, see "drafting and the gap to 4.05bpw" below): drafting works on 3.18bpw, and the speed gap to 4.05bpw is explained by the 8 unfused K3.5 layers. B and E not run. **2026-12-07:** the K3.5 layers are fused and the full model was run with them (see "K3.5 layers fused" and "full model" below).

## Resume here (2026-12-07)

**Daily setting (user, 2026-12-07):** stay at 96 GB and use `flash-next-4p05`, 128K, 16-bit KV (changed from 8-bit after the comparison below; the 3bpw runner stays 8-bit), `mix`, `EXL3_RC_GB=0.25`. 3.18bpw in a real 64 GB split with released backing was not tried (the 12-04 load failure there predates the launcher); its GPU use was measured to fit, see "does 3.18bpw fit 64 GB" below. Runners: `scripts/windows/serve-flash-next-4bpw.ps1` and `-3bpw.ps1`.

**Where it stands.** Decode without drafting and prompt processing are level with 4.05bpw. With `mix` 3.18bpw needs about 7 % more drafting rounds, which is the remaining difference; the 4.05bpw drafter recovers little of it ("the 4-bit drafter" below). No server was left running.

**Serving:** set `$env:EXL3_RC_GB='0.25'` before the start command below. With the default of 1 GiB, free commit ran out during the second benchmark pass on 2026-12-07 (twice). Even with 0.25 the lowest free commit that day was 1.25-4.4 GiB, so close other programs.

**Single-layer timing** (no server running; the script and the log it takes its environment from are in `logs/`, not in git; run from Git Bash, this PowerShell form not run):

```powershell
$env:PACK='C:/models/flash-next-3p18'; $env:TIME_ROWS='1,3,4,5,8'; $env:PYTHONPATH="$PWD"; $env:EXL3_ROCM_SDK="$PWD\.venv-win\Lib\site-packages\_rocm_sdk_devel"; .\.venv-win\Scripts\python.exe -X utf8 -u logs\k7-checks\layer_ab.py 0 3 20 44
```

**Serving with drafting:** the start command under "3.18bpw serves at 128K" below, with `--draft-policy mix` in place of `off`. Before it: 96 GB dedicated, sleep and hibernation off, other sizeable programs closed (free commit about 14 GiB or more once the arena is ready, as in these runs). The server never exits by itself; stop both of its `python.exe` processes (the venv launcher and its child).

**Other open points:** run B (fused off) and run E (16-bit KV); a prompt of 30K tokens or more and a soak with drafting; why 4.05bpw prefill and `mix` decode are below the 2026-11-18 figures; a second alternation of the two packs; `tests/` and a Linux build for the K3/K7 commit; the daily setting and whether to keep `flash-next-4p05` (user's decision).

## Goal

With numbers from one memory mode and one build: (1) does 3.18bpw serve reliably at 128K, (2) what do drafting and drafter-free lookup give, (3) does the 8-bit KV cache cost or gain speed against 16-bit, (4) is 3.18bpw faster than 4.05bpw, as the user expects of the smaller pack.

## Starting state (2026-12-04)

- Commits `6caa3cc` (fused MoE K3/K7, fractional-K fallback) and `3d279cd` (docs, launcher) on `rebase/upstream-main-1.9.3-44`, not pushed. This file and the last edit of the [3.18 report](../../../benchmarks/qwen38-flash-next-3.18bpw-20261204.md) are uncommitted.
- The built `.pyd` includes K3/K7. The previous one is `logs\pre-k7\exllamav3_ext.cp312-win_amd64.pyd`.
- Packs: `C:\models\flash-next-3p18`, `C:\models\flash-next-4p05`.
- Check helpers (gitignored, not committed): `logs\k7-checks\` (`gpu_health.py`, `moe_ab.py`, `layer_ab.py`, `k7_gpu.py`, `dense_ab.py`).

Figures to beat, all drafting off unless said **[V]**:

| Pack, mode, build | Decode tok/s | Prefill tok/s (~2.7K) |
|---|---|---|
| 3.18, dynamic, unfused | 12.4-13.4 | 760 |
| 3.18, dynamic, K3/K7 fused | 16.0-16.3 | 860-900 |
| 4.05, 96 GB, 1.8.26 | 19.9 | 1120-1160 |
| 4.05, 96 GB, 1.8.26, `mix` | 29-41 | 1030-1090 |

## Before the restart (user)

Decision (user, 2026-12-04): **no page file** (wanted: no chance of SSD traffic deciding speed). The commit limit is then the RAM Windows sees, so the split has to leave enough of it.

1. Set "Memory Allocated to GPU" to **32 GB** (MyASUS or Armoury Crate; 48 is not in the sister platform's list).
2. **Restart**, not Shut down.

Why 32 GB **[I, from the commit measurement below; this split has not been run]**:

| Carve-out | Commit limit (Windows RAM) | 3.18 at 128K, `mix`: commit needed about 78 GiB | Part of its about 57 GiB on the GPU that spills into shared memory |
|---|---|---|---|
| 64 GB | 63.6 GiB **[V]** | does not fit | none |
| **32 GB** | about 95.6 GiB | fits, about 17 GiB spare | about 25 GiB |
| 16 GB | about 111 GiB | fits | about 41 GiB, close to where dynamic mode lost the GPU (49 GiB and up) |

(57 GiB = 54.3 loaded plus an assumed 3 of working buffers; 78 adds about 16 for Windows and 4 for the server's own memory, both estimates.) 4.05 at 128K would need about 90 GiB of commit and about 38 GiB of shared memory: possible, tight **[I]**.

Open risk: whether shared allocations stay stable beside a 32 GB carve-out **[?]**. The residency wall (about 61 GiB) was measured with almost no carve-out and may scale with Windows RAM.

## 2026-12-04, first attempt: blocked on the page file

The machine came back with **64 GB** dedicated (not 96) and no page file; Windows sees 63.6 GiB, the runtime reports 87.87 GiB total, `check` PASS=4 **[V]**. Run A failed to load: `Insufficient VRAM in split for model and cache` at layer 40 with 44.1 GiB allocated **[V, `logs/s6-11/A-serve.log`]**.

Cause **[V, `logs/s6-11/sweep_commit.py`]**: every GPU allocation is also charged to the system commit, 1:1, even when it lands in the carve-out. Free commit fell from 47.97 GiB by exactly the size held, and `OutOfMemoryError` came at 47 GiB held with 0.50 GiB commit left, while free RAM stayed 52 GiB and the runtime still reported 40.7 GiB free GPU memory. Accounting against `mem_get_info` was 1:1. Without a page file the commit limit equals the RAM Windows sees, so a bigger carve-out lowers it. This replaces the earlier expectation in this file and in the report that 64 GB needs no page file.

A community write-up on the same chip states the same rule (WDDM wants committed backing for every GPU allocation) and offers only a page file ([Shawn206115/strix-halo-windows-llm](https://github.com/Shawn206115/strix-halo-windows-llm), read 2026-12-04; its numbers not verified here). No Microsoft source was found.

## 2026-12-04, second attempt: 96 GB without a page file

96 GiB dedicated, 31.6 GiB visible to Windows, commit limit 31.65 GiB (19.3 free), no page file **[V]**. A sweep stops at **18 GiB** held on the GPU **[V, `logs/s6-11/sweep_commit.py`]**. Commit is charged for every allocation call tried (4 GiB each: `hipMalloc` 4.08, `hipExtMallocWithFlags` fine-grained 4.05, `hipMallocManaged` 4.06, `hipHostMalloc` 3.95; the uncached flag call returned an error) **[V, `logs/s6-11/api_commit.py`]**. So without a page file a larger carve-out leaves less GPU memory usable: 47 GiB at 64 GB, 18 GiB at 96 GB. No model was started.

## 2026-12-04: where the commit comes from (96 GB, no page file)

- **Earlier setups that worked all had a page file** **[V, `logs/windows/*/report.json`, `pagefile_total_gb` = commit limit]**: with 31.6 GiB RAM the limit was 112.8 GiB (1-10 November) and 82.4 GiB (17 November); in dynamic mode 221-228 GiB (20 and 25 November). Windows logged llama-server using 105 GB of virtual memory on 4 November (event 2004).
- Direct3D 12 (default heap, no compute runtime) takes 8.06 GiB of commit for 8 GiB, RAM +0.05 **[V, `logs/s6-11/d3d12_commit.cpp`]**. llama.cpp b9939 Vulkan cannot load the 45 GiB Qwen3-Coder-Next GGUF, with or without mmap: `ErrorOutOfDeviceMemory` **[V, `logs/s6-11/llama-*.err`]**.
- No allocation call avoids it: the locally built runtime, `PAL_ALWAYS_RESIDENT=0`, `hipMemCreate` (4.04 GiB at create, in a fresh process) and torch expandable segments all take commit **[V]**. (A first reading of 0 for `hipMemCreate` was wrong: it reused memory freed just before.)
- **The commit is in our own address space** **[V, `logs/s6-11/backing_regions.py`, read only]**: 4 GiB `hipMalloc` adds 4.02 GiB of private commit as 34 regions (`PAGE_READWRITE | PAGE_WRITECOMBINE`), none resident.
- Candidate workaround, **not tried here, needs the user's consent**: release those regions with `VirtualFree(MEM_DECOMMIT)` and commit them again before `hipFree`. One user report on an RTX 3090 ([mw00/project-maya#1121](https://github.com/mw00/project-maya/issues/1121), read through a summary), not tested under load; its author warns of driver reset or corruption if the driver needs the backing, and says sleep or hibernation are unsafe while released.

## 2026-12-04: backing release test, with the user's consent (96 GB, no page file, sleep and hibernate off)

- **Only allocations of 4 GiB or more get user-space backing** **[V, `logs/s6-11/where_commit.py`]**: 4 and 8 GiB appear as 128 MiB private write-combined ranges; 1, 2 and 3 GiB take system commit with nothing in the process. So the planned 1 GiB test stopped at its own check and released nothing.
- **4 GiB release test passed** **[V, `logs/s6-11/release_test.py 4`]**: 32 of 32 ranges released with `VirtualFree(MEM_DECOMMIT)`, free commit 11.84 to 15.75 GiB; data correct right after, through 1372 in-place write rounds in 60 s with extra allocate/free, and after 20 s idle; all ranges committed again, data correct, GPU working. No display-driver, WHEA or bugcheck event.
- After free + `empty_cache` the commit is not returned until the process exits, with or without a release **[V, `logs/s6-11/free_baseline.py`]**.
- **Not tested:** more than 4 GiB released, memory pressure or eviction, a long run, real model kernels, freeing or exiting while released, sleep.
- Idea for loading 3.18 here **[I]**: allocate the GPU memory as 4 GiB blocks, release each at once, leave them in torch's cache for the loader to split; keep `empty_cache` from freeing a released block. Allocations under 4 GiB made outside these blocks still use commit (about 17 GiB free).

## 2026-12-04: 3.18bpw serves at 128K on 96 GB without a page file (released backing)

Consented by the user ("hacky, but let's try"). Launcher: [released_backing.py](../../../../scripts/windows/probes/released_backing.py) (experimental). Stock runtime, driver 32.0.32029.2010, sleep and hibernate set to never. All **[V]**, logs `logs/s6-11/stage*`.

| Stage | Result |
|---|---|
| 16 GiB released (4 blocks) | free commit 16.02 to 15.92; 306 write rounds and 32 full verifies in 61 s correct; `empty_cache` freed nothing; exit while released clean |
| 56 GiB released (14 blocks) | free commit 15.71; 220 rounds, 24 full verifies over 55.8 GiB in 154 s correct; exit clean |
| One 24 GiB `hipMalloc` | refused (commit is charged before anything can be released). 4 GiB `hipMemCreate` pieces also have releasable backing and map into one range; torch and the loader cannot use such an arena today |
| 3.18bpw, 128K, drafting off, 14 blocks | loads, replies identical to the unreleased fused run (6 of 6, logprob difference 0); commit fell to 1.2 GiB, partly through new GPU segments outside the arena |
| Same, **18 blocks (72 GiB)** | ready in 36 s; replies identical; 3 benchmark passes and a 33,281-token prompt (3 planted facts correct, 988 tok/s); 420 weight storages (47.90 GiB) unchanged from load to end; no errors, no driver, bugcheck or low-memory event; server killed with blocks released, no event |

Speed (18 blocks): prefill ~2.7K 865 / 849 / 821 tok/s; decode 15.6-16.3 tok/s.

**Commit headroom is thin:** 9.95 GiB free when ready, 1.31 GiB after the long prompt. The GPU stays flat at about 74 GiB; the server's own private memory grew from 6.0 to 13.7 GiB (shared GPU memory 1.5 to 5.5 GiB inside it), mostly in the first benchmark pass, then slowly. Not diagnosed.

**Not tested:** memory pressure or eviction, runs longer than about 15 minutes, drafting, other packs, a Windows or driver update, `Ctrl+C` shutdown. Keep sleep and hibernation off while it runs.

Start, from the repository root (run from Git Bash on 2026-12-04; this PowerShell form not run):

```powershell
$env:PYTHONPATH="$PWD"; $env:PYTHONUTF8=1; $env:EXL3_ROCM_SDK="$PWD\.venv-win\Lib\site-packages\_rocm_sdk_devel"; .\.venv-win\Scripts\python.exe -u scripts\windows\probes\released_backing.py serve 20 -- --model C:\models\flash-next-3p18 --port 8000 -c 131072 --draft-policy off --no-vision --no-thinking --cache-bits 8 --model-id qwen3.8-flash-next
```

## 2026-12-04: the server's host memory growth, traced and reduced

Measured by reading the server's address space from outside plus torch's counters after each request type (`logs/s6-11/growth.py`, `census.py`). All **[V]** unless marked.

1. **Bug:** `Job.stash_midchunk` (`exllamav3/generator/job.py`) called `.cpu()` on mid-chunk checkpoint copies that already were pinned host tensors, which returns them unchanged, so the recurrent cache kept pinned memory (3 MiB states rounded to 4 MiB by torch's pinned allocator). Each new long prompt added about 1.2 GiB pinned. Fixed with `.clone()`; not gated to Windows (same call on CUDA/Linux **[I]**, not run there).
2. **Cache size:** the recurrent checkpoint cache grows to its 4 GiB default. The launcher now defaults `EXL3_RC_GB=1`.
3. **Allocator:** torch's CPU allocator is mimalloc 2.4.1 (inside `c10.dll`); 1 GiB arenas held about 8.9 GiB of commit. A CPU-only churn test: 1.50 to 1.29 GiB while running, 1.43 to 0.65 after freeing, with `MIMALLOC_PURGE_DELAY=0`. The launcher now defaults it.

| Same request sequence from ready (30-45K new prompt tokens) | Pinned growth | Total commit taken | Free commit at the end |
|---|---|---|---|
| before | +4.8 GiB | 7.4 GiB | 2.6 GiB |
| bug fix + 1 GiB cache | +1.2 (reused) | 3.8 | 5.1 |
| + purge at once | +1.2 (reused) | 3.0 | 5.9 |

With the launcher's defaults, fresh start, 20 blocks (80 GiB): a soak of 30 new 2-8K prompts kept free commit between 3.3 and 5.4 GiB with no downward trend (before the changes the low point was 1.3). Replies 6 of 6 identical to the reference; 420 weight storages (47.90 GiB) unchanged; no errors or Windows events. Server private memory after a soak 12.3 to 7.3 GiB (measured with the same settings set by hand).

**Costs and open points:** prefill on the ~2.7K benchmark prompt was 778-792 tok/s against 821-900 earlier the same day, decode 15.4-16.3; cause not separated **[?]**. Prefix reuse from saved checkpoints returns correct answers (two resumes of 8192 tokens, repeat identical), but a prompt branching at about 4.5K tokens after other traffic was recomputed from zero; whether the 4 GiB cache would have kept it was not compared **[?]**. Longer runs than these were not made.

## 2026-12-04, evening: drafting and the gap to 4.05bpw (96 GB, no page file, released backing)

All **[V]** unless marked. Repository `89d21f6` (stock runtime, 20 blocks, launcher defaults), ctx 131072, 8-bit KV, no vision, thinking off, mains power, Steam and Edge closed. `tools/bench.py` (3 reps, 256 tokens, corpus `doc/knobs.md`), two passes per start. "Rewrite" is one extra request: reprint a 40-line function from the prompt with one variable renamed (755 tokens, greedy, sent twice). Logs: `logs/s6-11/draft/` (gitignored).

| Run (in time order) | Prefill pass 1 / 2, tok/s | Decode pass 2, prose / chat / code | Rewrite tok/s | Start-up |
|---|---|---|---|---|
| A2: 3.18, off | 876 / 827 | 16.5 / 16.4 / 16.0 | 15.9, 15.7 | 31 s |
| C1: 3.18, `mix` | 769 / 747 | 20.9 / 23.5 / 30.2 | 40.6, 40.9 | 129 s |
| D1: 3.18, off + `QWSPEC_PLAIN_LOOKUP=2,7,1` | 785 / 765 | 14.4 / 14.0 / 15.1 | 42.9, 43.1 | 31 s |
| F: 4.05, off | 893 / 852 | 19.2 / 19.3 / 19.3 | 19.0, 18.9 | 63 s |
| F: 4.05, `mix` | 913 / 927 | 27.0 / 30.7 / 38.7 | 55.3, 55.5 | 128 s |
| A3: 3.18, off, repeat | 783 / 769 | 15.7 / 15.7 / 15.7 | 15.6, 15.7 | 31 s |
| C2: 3.18, `mix`, repeat | 740 / 742 | 20.6 / 23.3 / 29.5 | 40.6, 40.9 | 39 s |

- **Drafting works on 3.18** (the MTP layer runs fused on K3/K7): `mix` against off gives about +30 % prose, +45 % chat, +85 % code, 2.6x on the rewrite. 4.05 on the same day: +40 %, +59 %, +100 %, 2.9x.
- **Acceptance is about the same:** 3.18 1476 of 2115 draft tokens per benchmark pass (70 %), 4.05 1526 of 2085 (73 %) (`/metrics`).
- **3.18 is slower than 4.05:** about 17 % without drafting, 22-24 % with `mix` on the benchmark prompts, 26 % on the rewrite.
- **Start-up with a drafter:** the first `mix` start spends the 90 s `warm_dense_gemm` tune budget (92.5 s for 3.18, 94 s for 4.05); the second 3.18 `mix` start took 7.1 s there.
- **Lookup without the drafter** (`2,7,1`): 4-15 % slower than off on the benchmark prompts (126 of 1049 draft tokens accepted, 12 %), 2.7x on the rewrite, where it also beat `mix`.
- **Prefill:** run-to-run spread for 3.18 off (769-876) covers the `mix` figures; a prefill cost of drafting is not established **[?]**.
- **Replies:** `moe_ab.py`, six greedy prompts. 3.18 `mix` against off: 3 identical; `mix` repeated: 6 identical; lookup against off: 5; 4.05 `mix` against off: 4. The openings of the differing replies that were read are wording variants with correct content. Plain-against-speculative differences are already tracked in [S6-10](10-plain-vs-speculative-exactness.md).
- **Against 4.05 on 2026-11-18** (1.8.26, page file, 16-bit KV): off 19.2-19.3 against 19.9; `mix` 27.0 / 30.7 / 38.7 against 29.7 / 32.3 / 41.1 (-5 to -9 %); prefill 852-927 against 1027-1124 (pass 2). Build, memory mode and KV width all changed, cause not separated **[?]**.
- **Safety:** no events 4101, 1001, 41 or 2004 during these runs. Free commit while serving: 5.2-8.1 GiB (3.18), 3.6-8.2 GiB (4.05).
- **A first baseline was discarded:** Edge and then Steam (install and download) were started during it. Free commit fell to 0.8 GiB, Windows logged a low virtual memory event (2004, 17:42) and decode fell to 12.6-14.9. Run nothing sizeable beside the server in this mode.

### Where the time goes

Single MoE layers, one call at a time with a sync, stock runtime, no arena (`logs/k7-checks/layer_ab.py` with `TIME_ROWS`):

| Layer, ms per call | 1 row | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|
| 3.18 K3.5 (layers 0, 3, 44; unfused) | 1.96-2.01 | 3.58-3.67 | 4.28-4.33 | 5.03-5.07 | 6.90-7.01 |
| 3.18 K3 (layer 20; fused) | 0.30 | 0.68 | 0.87 | 1.22 | 1.61 |
| 4.05 (layers 0, 3, 20, 44; fused) | 0.34-0.35 | 0.65-0.77 | 0.95-1.00 | 1.33-1.39 | 1.79-1.99 |

**[I]** (8 K3.5 layers and 40 K3 layers, each class taken as equal to the layers timed):

- Without drafting the layers predict 3.18 about 11 ms per token slower than 4.05; observed 62.5 against 51.9 ms.
- A `mix` round verifies about 3.5 rows. The layers predict 20-23 ms more per round at 3-4 rows; observed about 111 against 91 ms (decode time over rounds from `/metrics`).
- So the 8 unfused K3.5 layers account for the gap. Fused at about the 4.05 cost they would give roughly 20 tok/s without drafting and about 30 % more with `mix`, which is about 4.05 speed.
- The fused K3/K7 layer timed (20) is not slower than the 4.05 layers at any row count, including 5 and 8 rows, where K3/K7 splits into calls of at most 4 **[V]**.

## 2026-12-07: K3.5 layers fused (layer level)

All **[V]** unless marked. 96 GB, no page file, no server running, repository `8185173` plus the uncommitted change.

**Format.** K3.5 keeps the weight order and the mul1 codebook of the integer widths; widths alternate 3 and 4 bits, 16 weights take 56 bits, a 16 x 16 tile 28 u32 (`Fmt<7>` in `exl3_dec.cu`). A lane loads the wrap word and 4 own words, shifts them by 16 or 0 bits into 4 words, and then every group of 4 weights sits in one 32-bit window at shifts 13, 9, 6, 2 (`k35_words` in `exl3_moe_fused_idx.h`). The kernel takes the width as the code 35.

**Checks.**

- CPU: `tests/moe_fused/k35_check.cpp` (702,468 checks against the engine's format read bit by bit) and `tests/test_moe_fused_k35_cpu.py` (10 tests, three broken variants rejected). The earlier K5/K6/K7/K8 and bounds checkers still pass.
- Single tiles against the engine's dense reconstruction: max error 2.4e-7 to 3.7e-4 of the largest value, the same range as K3 and K7 in the same run (`logs/k35-checks/k35_gpu.py`).
- K3.5/K7 half-layer on random weights, small and full size: 400 and 3000 launches, guard bytes intact, repeatable, rows independent.
- Integer widths: 3.18bpw layer 20 and 4.05bpw layer 20 give the same difference figures as on 2026-12-04, to every printed digit.

**Real layers** (`logs/k7-checks/layer_ab.py 0 3 20 44 47`, output in `logs/k35-checks/layer_ab.out`):

| Layer | Unfused / fused, 1 row | Unfused / fused, 4 rows | Largest difference, relative to the MLP update (R = 1, 2, 4, 8) |
|---|---|---|---|
| 0 | 1.89 / 0.34 ms | 3.82 / 0.79 ms | 1.4e-3 |
| 3 | 1.88 / 0.38 ms | 3.78 / 0.79 ms | 7.9e-4 |
| 44 | 1.76 / 0.35 ms | 3.60 / 0.79 ms | 1.6e-3 |
| 47 | 1.78 / 0.35 ms | 3.64 / 0.78 ms | 8.6e-4 |
| 20 (K3, control) | 0.72 / 0.32 ms | 1.08 / 0.70 ms | 7.4e-4 |

- Not bit-exact, as for the other widths. Layers 0 and 44 differ about twice as much as the K3 control; which of the two paths is closer to the exact product was not measured **[?]**.
- Expected gain over 8 layers: about 12 ms per token without drafting and about 23 ms per 4-row round **[I from these timings]**.
- Not done at this level: a Linux build. 5-8 row launches are not instantiated for this shape (they split into 4-row calls, as for K3/K7).

## 2026-12-07: full model with the K3.5 layers fused (96 GB, no page file, released backing)

All **[V]** unless marked. Same server command, benchmark and requests as the evening runs of 2026-12-04, 20 blocks, `EXL3_RC_GB=0.25` (2026-12-04 used 1). Steam and Edge closed by the user. Logs: `logs/k35-checks/run/` (gitignored). "Control" is the previous extension (no K3.5 shape, so layers 0-3 and 44-47 fall back), same day and settings.

| Run | Prefill pass 1 / 2, tok/s | Decode pass 1, prose / chat / code | Decode pass 2 | Rewrite tok/s |
|---|---|---|---|---|
| Control, off | 784 / 761 | 15.6 / 15.6 / 15.6 | 15.3 / 15.4 / 15.4 | 15.4 |
| Fused, off | 848 / 844 | 18.1 / 18.0 / 18.1 | 17.8 / 17.9 / 17.6 | 17.9, 17.9 |
| Fused, `mix` | 787 / 771 | 27.2 / 31.7 / 38.3 | 25.9 / 30.6 / 37.1 | 54.2, 53.8 |

- **Gain:** about 15-18 % without drafting (about 9 ms per token). Against 2026-12-04 `mix` (20.6-20.9 / 23.3-23.5 / 29.5-30.2, rewrite 40.6-40.9) about +25-30 %; no same-day `mix` control was run.
- **Less than estimated without drafting:** the layer timings predicted about 12 ms per token and 20 tok/s. Cause not separated **[?]**.
- **Against 4.05bpw:** same-day figures without drafting are in the next section. The 2026-12-04 `mix` figures (27.0 / 30.7 / 38.7) are not a fair reference, since 4.05bpw without drafting ran about 6 % faster on 2026-12-07 than then.
- **Draft acceptance** 2978 of 4194 (71 %), as before.
- **Replies** (`moe_ab.py`, six greedy prompts): control against 2026-12-04 off 6 of 6 identical, logprob difference 0. Fused against control 3 of 6 identical; the three others part at a near-even token and read as correct variants. Fused `mix` against 2026-12-04 `mix` 5 of 6, against fused off 2 of 6.
- **Commit headroom, `EXL3_RC_GB=1`:** first attempt (Steam still running, 10.2 GiB free at arena start) answered HTTP 500 in the second pass, `DefaultCPUAllocator: not enough memory`, free commit 0, event 2004. Second (12.7 GiB at start) fell from 2.8 to 0.7 GiB during the new prompts of the second pass and was stopped by a watcher at 1.2 GiB. Both on 2026-12-04 started with 14.2-14.5 GiB.
- **Commit headroom, `EXL3_RC_GB=0.25`:** lowest free 3.0 GiB (off), 4.4 GiB (`mix`), 3.4 GiB (control). (First written as 4.0 and 4.8: the minimum had been sorted without the decimals.) The difference to the 1 GiB runs is larger than the 0.75 GiB the setting accounts for **[?]**. GPU reservation stayed 80.22 GiB, pinned host memory 0.03 GiB.
- Not done: a prompt of 30K tokens or more, a soak, `mix` control, 4.05bpw on the same day.

## 2026-12-07: why 3.18 trails 4.05, and where the commit goes

All **[V]** unless marked. Logs: `logs/k35-checks/run/`.

**Same day, drafting off:** 4.05bpw 20.2-20.5 tok/s (rewrite 19.3), 3.18bpw 17.6-18.1 (rewrite 17.9). About 7 ms per token on the benchmark prompts.

**Not the cause:**

- Weight widths. A token reads about 3.95 GB of weights from 3.18bpw and 3.85 GB from 4.05bpw **[I, from tensor shapes]**: only the routed experts are narrower (K3 / K3.5 against K4), attention and shared experts are wider (K7 against K6).
- Single layers, 1 row, summed over all 48: attention projections 27.19 against 26.05 ms, fused MoE half 14.05 against 16.16 ms. 3.18bpw comes out about 1 ms ahead.
- N-gram rows, 16 per token from the SSD: 2.7 against 2.8 ms cold, 3.8 against 3.9 ms with the GPU decode (table 48.3 against 36.4 GiB).

**Found:** the block graph does not capture layers 0-2 and 44-46. `BlockGraph._mlp_io_ok` takes a MoE block only with `support_hip_grouped`, `support_hip_prefill` or the batch-1 dec route, and K3.5 is in none of their width lists, although the fused half-layer now runs these layers. `EXL3_CPROF` over 100 decode steps: graph replays 30 against 36 per step, eager `mf9.half` 18 against 12, `exl3_dec_gemv` 79 against 25. How much of the 7 ms this is, is not measured **[?]**. (`EXL3_TORCH_PROF` records no GPU kernels on this Windows build.)

**Commit (`growth.py`, 3.18bpw, `EXL3_RC_GB` default):** Windows commits about 18 GiB before the server starts. Private memory 7.07 GiB when ready, 8.68 after one 3.3K prompt, 10.59 after an 8.7K prompt; the watcher stopped the server in the following step. Steps are large resident blocks of which checkpoint tensors are a small part **[I: allocator retention]**. GPU dedicated 81.5-81.7 GiB throughout.

## 2026-12-07: graph fix for the K3.5 layers

All **[V]** unless marked. `BlockGraphRunner._mlp_io_ok` now also accepts a block whose fused half-layer is built and takes the call (`_fused_moe_ok`). Logs: `logs/k35-checks/graph/`. Same server commands and requests as the runs above, `EXL3_RC_GB=0.25`, second benchmark pass.

| Run | Decode prose / chat / code, tok/s | Rewrite tok/s | Prefill |
|---|---|---|---|
| 3.18 off, before the fix | 17.8 / 17.9 / 17.6 | 17.9 | 844 |
| 3.18 off, with the fix | 19.5 / 19.6 / 19.6 | 19.7, 19.4 | 837 |
| 4.05 off | 20.5 / 20.4 / 20.3 | 19.3 | 886 |
| 3.18 `mix`, before | 25.9 / 30.6 / 37.1 | 54.2, 53.8 | 771 |
| 3.18 `mix`, with the fix | 25.9 / 30.8 / 37.3 | 52.3, 52.7 | 767 |
| 4.05 `mix` | 27.7 / 30.4 / 38.3 | 54.3, 55.1 | 900 |

- Replies identical to before the fix, off and `mix` (6 of 6, logprob difference 0). `EXL3_CPROF`: graph replays 36 per step (was 30), eager `mf9.half` 12 (was 18).
- `mix` does not change: the graphs cover single-token steps only (`BLOCK_GRAPH_MAX_Q` = 1).
- `tests/test_hip_block_graph.py`: 4 passed, 11 skipped (gfx12 only), including the new case.
- **Remaining difference:** `exl3_dec_gemv` runs 61 times per step against 25 for 4.05bpw. The q/k/v multi launch is refused for K7 (`dec_proj_ok`); what it is worth is not measured **[?]**.
- Lowest free commit: 1.7 GiB (off), 2.4 GiB (`mix`), 3.6 GiB (4.05 `mix`), 1.25 GiB (4.05 off, earlier). The off run dipped during the new prompts of the second pass and recovered within a minute. It started with 0.8 GiB less than the run without the fix; whether the fix itself takes commit is not established **[?]**.

## 2026-12-07: one-launch K7 and the time budget

All **[V]** unless marked. `dec_proj_ok` (`mla_attn.py`) now takes K7 mul1, as the dense route does, so `qkv`+`z` (36 layers) and `q`, `k`, `v` (12 layers) run in one launch. Logs: `logs/k35-checks/k7multi/`.

- Bit-exact against separate launches at 1, 4 and 8 rows (25 of 25 each, layers 0, 4, 7, 47). Saves 0.03 ms per linear-attention and 0.04 ms per full-attention layer at one row.
- Server replies identical to before, off and `mix` (6 of 6). `EXL3_CPROF`: 36 replays, 25 `exl3_dec_gemv`, 12 multi per step, the same as 4.05bpw.

**Decode without drafting, back-to-back pairs** (prose / chat / code, rewrite):

| Pair | 3.18bpw | 4.05bpw |
|---|---|---|
| 1 | 19.9 / 19.9 / 19.9, 19.3-19.6 | 18.7 / 18.8 / 18.8, 18.8-19.0 |
| 2 | 18.4 / 18.9 / 19.2, 18.8 | 18.1 / 18.7 / 18.8, 18.7 |

The same 4.05bpw server did 20.4 an hour earlier: this machine drifts by about 8 % between runs, so only back-to-back runs compare.

**Why the smaller pack is not faster** (one row, isolated layers summed; n-gram read with decode):

| Part | 3.18bpw | 4.05bpw |
|---|---|---|
| MoE half, 48 layers | 14.1 ms | 16.2 ms |
| Attention projections, 48 layers | 27.2 ms | 26.1 ms |
| N-gram rows | 3.8 ms | 3.9 ms |

Only the routed experts are narrower, and 10 of 512 are read per token; the most the pack can gain is about 1 ms in 50.

**`mix`:** 3.18 25.7 / 30.0 / 37.7, rewrite 53.2; 4.05 28.6 / 32.0 / 40.0, rewrite 57.3. At 4 rows the 3.18bpw layers are not slower (estimate over 48 layers 53.1 against 54.8 ms). On 2026-12-04 the same prompts took 864 rounds against 814 (1476 of 2115 against 1526 of 2085 draft tokens accepted); the 3.18bpw drafter is 3-bit, the 4.05bpw one 4-bit (taken here as the cause; disproved later the same day, see "the 4-bit drafter").

**Prompt processing:** without drafting about equal in the servers (3.09-3.30 against 3.02-3.20 s for about 2.7K tokens); with `mix` 3.38-3.51 against 2.67-2.84 s. In isolation at 2048 rows the K3.5 MoE half takes 102 ms against 20-23 ms for every other layer measured (K3.5 is not in the `support_hip_grouped` width list), which the no-drafting server figures do not reflect. Not reconciled **[?]**.

## 2026-12-07: prompt processing with K3.5

All **[V]** unless marked. Logs: `logs/k35-checks/prefill/` (before), `logs/k35-checks/pfk35/` (after).

**Cause.** Synced timers around each part inside the running `mix` server (8.7K-token prompt): the MoE half of layers 0-3 and 44-47 took 1.8 s against 0.6 s for 4.05bpw; the other 40 layers (2.8 against 2.9 s) and attention (2.6 against 2.6 s) were level. `support_hip_wmma` (`block_sparse_mlp.py`) did not list K3.5, although the `mpw` kernels have it (K 3 + half). The no-drafting servers had looked level because the n-gram reads swing between 0.2 and 1.3 s with the file cache **[I]**.

**Fix:** 3.5 added to that list.

- Layers 0, 3, 44, 47, MoE module alone: 9 rows 1.9 ms (was 5), 2048 rows 18-20 ms (was 83-122), 4096 rows 34 ms (was 129-147).
- Against the exact-weight rebuild: relative error 2e-5 to 6.8e-4 (old path 3e-6 to 3e-4); the K3 control layer on the same kernel 2e-5 to 3.2e-4.
- Servers, 3 fixed prompts (3.3K / 8.7K / 8.7K tokens), 3.18 against 4.05: `mix` 3.02 / 7.42 / 7.43 against 3.03 / 7.54 / 7.49 s; off 3.33 / 7.62 / 7.60 against 3.32 / 7.57 / 7.72 s. `bench.py` prefill with `mix` 965 tok/s (was 737; 4.05: 938).
- 8.2K-token prompt with three planted facts: 3 of 3 in every run. Greedy replies 4 of 6 identical to before, in both modes; the others differ in a word or a unit.

**`mix` rounds, same session:** 2343 tokens in 875 rounds against 817 (1468 of 2134 against 1526 of 2092 draft tokens accepted). Prose 27.9 against 30.0 tok/s, so the time per round is the same.

## 2026-12-07: the 4-bit drafter on 3.18bpw: not worth it

All **[V]** unless marked. Hybrid pack: hard links to the 3.18bpw files plus `zz-mtp4.safetensors` with the 4.05bpw `mtp.*` tensors (same names; a later file overrides), 6203 tensors overridden at load. It was removed afterwards. Logs: `logs/k35-checks/draft4/`.

| Workload | Rounds, own 3-bit / 4-bit drafter | Accepted | ms per round |
|---|---|---|---|
| Benchmark prompts, 2340 tokens | 872 / 854 | 69.0 / 70.2 % | 82.9 / 83.0 |
| Six chat prompts, 543 tokens | 134 / 135 | 83.6 / 81.8 % | 104 / 104 |
| Code rewrite, 1510 tokens | 200 / 200 | 95.3 / 95.3 % | 131 / 130 |

- About 1.4 % fewer rounds overall, for 0.29 GiB more GPU memory and a hand-made pack.
- 4.05bpw took 817 rounds on the benchmark prompts, so the drafter accounts for about a third of the 3.18bpw gap there; the rest follows the main model **[I: its coarser experts make its choices harder to predict]**.
- Replies between the two drafters: 4 of 6 identical.

## 2026-12-07: does 3.18bpw fit 64 GB; runners

All **[V]** unless marked. 96 GB split, released backing, ctx 131072, 8-bit KV, `mix`, no vision, one session. Load: idle, a 55,879-token and a 92,784-token prompt (three planted facts each, all correct), a 755-token code rewrite. Logs: `logs/k35-checks/fit64/`.

| torch cap / blocks | Peak allocated | Peak reserved | Rewrite tok/s |
|---|---|---|---|
| none / 20 | 56.21 GiB | 80.22 (the arena) | 58.1 |
| 60.5 GiB / 15 | 56.20 | 60.22 | 57.8 |
| 58 GiB / 14 | 56.09 | 56.59 | 55.3 |

- Outside torch the server holds about 0.9 GiB of dedicated memory; other processes held about 1.3 GiB (adapter total; the per-process counter showed 2.75 GiB for `dwm` alone). So about 57.5 GiB for the server in a 64 GiB split **[I: not run in a real one]**.
- 4.05bpw would need about 69 GiB **[I]**.
- Runners: `serve-flash-next-4bpw.ps1` (full) and `-3bpw.ps1` (wrapper), both through `probes/released_backing.py`; tested on 127.0.0.1: ready, 401 without the key, a reply, slot save, `-Stop`. A first version died on the first Python warning when its output was redirected (Windows PowerShell stderr with `$ErrorActionPreference = 'Stop'`); fixed. The first start from PowerShell spends the 90 s dense-GEMM tune budget (a separate tune cache from Git Bash runs). `-OpenFirewall` and a LAN client were not run.

## 2026-12-07: 8-bit against 16-bit K/V cache on 4.05bpw

All **[V]** unless marked. 96 GB split, ctx 131072, `mix`, no vision. Logs: `logs/k35-checks/kv/`.

| | 8-bit (`--cache-bits 8`) | 16-bit (`--cache-bits 0`) |
|---|---|---|
| GPU allocated after load / peak with a 92,784-token prompt | 67.8 / 69.1 GiB | 69.1 / 70.3 GiB |
| Decode prose / chat / code, pair 1 (8-bit first) | 29.7 / 33.2 / 41.4 | 27.7 / 30.4 / 39.2 |
| Decode, pair 2 (16-bit first) | 27.3 / 31.3 / 39.1 | 27.4 / 30.2 / 38.8 |
| Rewrite tok/s, both pairs | 59.9, 57.5 | 57.4, 55.7 |
| Prefill ~2.7K | 927, 923 | 927, 935 |
| Planted facts, 55.9K and 92.8K prompts | 3/3, 3/3 | 3/3, 3/3 |

- Greedy replies 4 of 6 identical between the two; largest logprob difference on common prefixes 0.11, the same order as the changes of GPU kernel with unchanged weights earlier that day.
- No quality benchmark was run **[?]**.
- The user made 16-bit the default of the 4bpw runner. Started and read back from the server's command line: 4bpw default 16-bit, 3bpw default 8-bit, 3bpw `-CacheBits 0` 16-bit.

## Steps

### 0. Verify the machine

```powershell
Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -ErrorAction SilentlyContinue | Where-Object DriverDesc -like '*8060S*' | Select-Object DriverDesc, DriverVersion, @{n='DedicatedGiB';e={[math]::Round($_.'HardwareInformation.qwMemorySize'/1GB,1)}}
```

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object @{n='RamGiB';e={[math]::Round($_.TotalVisibleMemorySize/1MB,1)}}, @{n='CommitGiB';e={[math]::Round($_.TotalVirtualMemorySize/1MB,1)}}
```

```powershell
uv run --no-project python scripts/windows/kyojin_win.py check
```

Expected: dedicated about 32, RAM about 95.6, commit limit equal to RAM, `check` PASS=4. All runs use the locally built runtime (correct accounting for memory that spills into shared; the stock one double-counts it).

Then, before any server: allocate up to 60 GiB with a kernel on every chunk and watch commit. This shows whether the split holds at all.

```powershell
$env:HIPDLL="$env:USERPROFILE\.kyojin\hip-build\amdhip64_7.dll"; .\.venv-win\Scripts\python.exe -X utf8 -u logs\s6-11\sweep_commit.py
```

Pass: 60 GiB held, no error 719. Also time one real layer (`logs\k7-checks\layer_ab.py`) with 40 GiB held and with nothing held, to see whether shared memory is slower than the carve-out **[?]**; if it is, record which modules land there.

### 1. Server and benchmark commands

Server (run A; the other runs change only what the table says), from the repository root. No timeout on the server process.

```powershell
$env:HIPDLL="$env:USERPROFILE\.kyojin\hip-build\amdhip64_7.dll"; $env:PYTHONPATH="$PWD"; $env:EXL3_ROCM_SDK="$PWD\.venv-win\Lib\site-packages\_rocm_sdk_devel"; .\.venv-win\Scripts\python.exe -X utf8 -u scripts\windows\probes\serve_with_hip_dll.py --model C:\models\flash-next-3p18 --port 8000 -c 131072 --draft-policy off --no-vision --no-thinking --cache-bits 8 --model-id qwen3.8-flash-next
```

Benchmark, twice per start (the first pass is warm-up), output kept in `logs\`:

```powershell
.\.venv-win\Scripts\python.exe -X utf8 tools\bench.py --base http://127.0.0.1:8000/v1 --reps 3 --max-tokens 256 --corpus doc\knobs.md --json
```

Greedy outputs with logprobs, and comparison of two such files:

```powershell
.\.venv-win\Scripts\python.exe -X utf8 logs\k7-checks\moe_ab.py run logs\k7-checks\ab-A.json
```

```powershell
.\.venv-win\Scripts\python.exe -X utf8 logs\k7-checks\moe_ab.py cmp logs\k7-checks\ab-A.json logs\k7-checks\ab-B.json
```

Record from every start: the `[moe_fused]` line, start-up time, GPU memory, any error.

### 2. Runs, in this order

| Run | Pack | Change from run A | Answers |
|---|---|---|---|
| A | 3.18 | none | loads at 128K, stays up (both benchmark passes, `moe_ab.py`, one prompt of 30K tokens or more); fused speed |
| B | 3.18 | `$env:EXL3_MOE_FUSED='0'` before the start; `Remove-Item Env:EXL3_MOE_FUSED` after | fused gain in the same mode; the full greedy comparison A against B that did not finish in dynamic mode |
| C | 3.18 | `--draft-policy mix` | drafting gain; first load of the MTP layer on the K3/K7 kernel |
| D | 3.18 | `$env:QWSPEC_PLAIN_LOOKUP='2,7,1'` (drafting stays off); remove after | lookup without the drafter; add one request that repeats a long function with a small edit, `bench.py` has no such prompt |
| E | 3.18 | best of A, C, D with `--cache-bits 0` | 16-bit against 8-bit KV (about 1.5 GiB more at 128K **[I]**) |
| F | 4.05 | `--model C:\models\flash-next-4p05`, drafting off and `mix`, 8-bit KV, then the better one with `--cache-bits 0` | like-for-like against A, C and E |

For the headline comparison alternate the two packs once more (A, F, A, F): single runs on this machine have misled before ([journal](../../journal.md), 2026-11-25).

### 3. Kernel work (after the runs, no restart needed)

Order after the evening runs: item 2 first (it accounts for the whole gap to 4.05, measured above); item 1 has no measured need.

1. **Wide launches (5-8 rows) for K3/K7.** Add `XW(mf::QwenK3S7) XW(mf::SmallK3S7)` in `exl3_moe_fused9.cu`; let `_wide_ok()` in `exllamav3/modules/moe_fused.py` accept this shape (today it takes K up to 5, or the K6/K8 opt-in); add `k3s7` to `tests/moe_fused/moe8_synth.py` and require wide = split = single rows, bit for bit. Risk: register spills at 8 rows with K7 **[?]**. Then repeat C and D. Do this only if C or D shows drafting is worth it.
2. **K3.5 layers (0-3, 44-47).** Done 2026-12-07 (below).

## Done when

The Evidence table is filled for A to F, one daily setting is named (pack, GPU memory, drafting, KV width), the [3.18 report](../../../benchmarks/qwen38-flash-next-3.18bpw-20261204.md) and the [journal](../../journal.md) say so, and `flash-next-4p05` is kept or dropped by the user's decision.

## If it fails

| Symptom | Next |
|---|---|
| "Insufficient VRAM in split" | check the dedicated size and free commit; confirm the local runtime was preloaded |
| Out of memory with GPU memory still free | commit ran out: go to a 16 GB carve-out |
| Error 719 / lost GPU | the shared part is unstable: wait about a minute, check with `logs\k7-checks\gpu_health.py`, keep the log; if it repeats, the 32 GB split has failed and a page file or a smaller pack is the choice left |
| Wrong or garbled text with the fused path | repeat with `$env:EXL3_MOE_FUSED='0'`; if that is right, the K3/K7 kernel is the suspect |
| The extension itself misbehaves | `Copy-Item logs\pre-k7\exllamav3_ext.cp312-win_amd64.pyd .` (3.18 then runs unfused) |
| Need dynamic memory back | set the memory back to Auto and restart |

## Evidence

| Run | Decode prose / chat / code | Prefill | Start-up | Notes |
|---|---|---|---|---|
| A | 16.5 / 16.4 / 16.0; repeat 15.7 | 827; repeat 769 | 31 s | evening table above; no prompt of 30K or more in these runs |
| B | | | | not run |
| C | 20.9 / 23.5 / 30.2; repeat 20.6 / 23.3 / 29.5 | 747; repeat 742 | 129 s, repeat 39 s | MTP layer fused |
| D | 14.4 / 14.0 / 15.1 | 765 | 31 s | rewrite 43 tok/s |
| E | | | | not run |
| F | off 19.2 / 19.3 / 19.3; `mix` 27.0 / 30.7 / 38.7 | 852; `mix` 927 | 63 s; 128 s | one start each, not alternated twice; 16-bit KV not run |

## Links

- [3.18bpw report, 2026-12-04](../../../benchmarks/qwen38-flash-next-3.18bpw-20261204.md)
- [4.05bpw report, 2026-11-18](../../../benchmarks/qwen38-flash-next-4.05bpw-20261118.md)
- [Journal](../../journal.md), [deferred items](../../deferred.md)
- [ROG Flow Z13 memory guide](https://rog.asus.com/in/articles/guides/how-to-adjust-the-rog-flow-z13s-vram-allocation/) (sister platform; lists 0.5, 1, 2, 4, 8, 16, 32, 64, 96 GB; read 2026-12-04)
