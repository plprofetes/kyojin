# Flash-Next 3.18bpw after the memory change: speed, drafting, KV width, and a like-for-like run against 4.05bpw

- Status: active
- Depends: S1-04
- Risk: MEDIUM: serving without a page file relies on the experimental released-backing launcher; the next kernel work (K3.5) is new GPU code.

Sprint: [Sprint 6: ship it and scale](README.md) · ID S6-11 · priority order 11 (written 2026-12-04, next to run)

**Marking:** **[V]** measured, **[I]** inferred, **[?]** unknown.

## Current state (end of 2026-12-04)

3.18bpw serves at 128K on **96 GB with no page file** through the released-backing launcher (experimental); see "serves at 128K" and "host memory growth" below for the checks and the start command. The 32 GB split under "Before the restart" was **not run**. Later the same day drafting was assessed in this mode (runs A, C, D, F, see "drafting and the gap to 4.05bpw" below): drafting works on 3.18bpw, and the speed gap to 4.05bpw is explained by the 8 unfused K3.5 layers. B and E not run.

## Resume here (paused by the user after the evening runs of 2026-12-04)

**Where it stands.** 3.18bpw serves at 128K with `mix` drafting on 96 GB without a page file. It is slower than 4.05bpw because layers 0-3 and 44-47 (K3.5 routed, K7 shared) are not fused. No server was left running.

**Next piece of work: a fused path for the K3.5 layers.** Proposed to the user, not started. Entry points, read 2026-12-04 at `89d21f6`:

| What | Where |
|---|---|
| The refusal of fractional K | `exllamav3/modules/moe_fused.py`, `why_not()`, and the integer assert in `__init__` |
| How K is derived (`trellis.shape[-1] / 16`, half-integer stays a float, no `BC_LinearEXL3`) | `exllamav3/modules/quant/exl3.py`, about lines 412-440 |
| Shapes and word extraction (`QwenK3S7`, `k7_words`; `static_assert` limits routed K to 2..6) | `exllamav3/exllamav3_ext/quant/exl3_moe_fused_idx.h` |
| Tiles and instantiations | `exl3_moe_fused.cu`, `exl3_moe_fused9.cu`, `exl3_moe_fused7_mv.cuh`, same folder |
| The pattern to copy for a new width | commit `6caa3cc` (K7), which edited only `.cu`, `.cuh`, `.h` and `moe_fused.py` |
| Checks to repeat | `tests/moe_fused/` (CPU proofs and synthetic GPU tests); the check table in the [3.18 report](../../../benchmarks/qwen38-flash-next-3.18bpw-20261204.md) |

The K3.5 trellis layout and the kernel that decodes it on the unfused path were not read **[?]**. Order: CPU proof of the decoder, single tile on the GPU, real layers 0 and 44 fused against unfused, then the full model.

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
2. **K3.5 layers (0-3, 44-47).** Needs a mixed-width tile decoder and shape; expected about 13 ms per token without drafting and about 25 ms per `mix` round **[I from the layer timings above; replaces the earlier 3 ms]**. Check on single layers with `logs\k7-checks\layer_ab.py` before any full-model run.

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
