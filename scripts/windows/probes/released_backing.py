"""EXPERIMENTAL, Windows only: run GPU memory without its WDDM commit backing, so a fixed carve-out works with no page file.

Every GPU allocation takes system commit. For allocations of 4 GiB or more the backing shows up in the process as private write-combined
ranges that are never resident; this releases them with VirtualFree(MEM_DECOMMIT) (idea: mw00/project-maya#1121) and keeps the blocks in
torch's caching allocator for everything else to use. Risk: if Windows ever needs a released backing (eviction, sleep, hibernation, driver
reset) the result can be corrupted data, a driver reset or a system crash. Do not sleep or hibernate while a process using this runs.

A released block must never be handed back to the driver: each 4 GiB segment keeps a 2 MiB live tensor ("pin"), so torch cannot free it, and the
process always leaves through os._exit (no finalizers).

    python released_backing.py test  <blocks> <seconds>            allocate, release, fill the arena, write / verify, exit while released
    python released_backing.py serve <blocks> -- <serve.py args>   same arena, then tools/qwen/serve.py in this process (run from the repo root)
"""
import ctypes as C
import os
import runpy
import sys
import time
import traceback
from ctypes import wintypes as W

# Commit is the scarce resource here (no page file). torch's CPU allocator on Windows is mimalloc, which by default keeps freed blocks
# committed for a while; purge at once. Must be set before torch is imported.
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")

import torch

BLOCK = 4 << 30
PIN = 2 << 20
PRIVATE, WC_RW, COMMIT, DECOMMIT = 0x20000, 0x404, 0x1000, 0x4000

k32 = C.WinDLL("kernel32", use_last_error=True)
psapi = C.WinDLL("psapi", use_last_error=True)


class MBI(C.Structure):
    _fields_ = [("BaseAddress", C.c_void_p), ("AllocationBase", C.c_void_p), ("AllocationProtect", W.DWORD), ("PartitionId", W.WORD),
                ("RegionSize", C.c_size_t), ("State", W.DWORD), ("Protect", W.DWORD), ("Type", W.DWORD)]


class MS(C.Structure):
    _fields_ = [("dwLength", C.c_ulong), ("dwMemoryLoad", C.c_ulong)] + [(n, C.c_ulonglong) for n in ("totalPhys", "availPhys", "totalPage", "availPage", "totalVirt", "availVirt", "ext")]


class WSEX(C.Structure):
    _fields_ = [("va", C.c_void_p), ("attr", C.c_size_t)]


k32.VirtualQuery.restype = C.c_size_t
k32.VirtualQuery.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
k32.VirtualFree.restype = W.BOOL
k32.VirtualFree.argtypes = [C.c_void_p, C.c_size_t, W.DWORD]
k32.GetCurrentProcess.restype = C.c_void_p
psapi.QueryWorkingSetEx.argtypes = [C.c_void_p, C.c_void_p, W.DWORD]


def say(s):
    line = f"[backing] {time.strftime('%H:%M:%S')} {s}"
    print(line, flush=True)
    path = os.environ.get("BACKING_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())


def free_commit():
    s = MS()
    s.dwLength = C.sizeof(s)
    k32.GlobalMemoryStatusEx(C.byref(s))
    return s.availPage / 2**30


def committed():
    out, a, m = [], 0, MBI()
    while k32.VirtualQuery(C.c_void_p(a), C.byref(m), C.sizeof(m)):
        base = m.BaseAddress or 0
        if m.State == COMMIT:
            out.append((base, base + m.RegionSize, m.Protect, m.Type))
        a = base + m.RegionSize
        if a >= 0x7FFFFFFF0000:
            break
    return out


def new_wc_ranges(before, after):
    """byte ranges that are private read-write write-combined now and were not committed before"""
    old = sorted((s, e) for s, e, _, _ in before)
    out = []
    for s, e, prot, typ in after:
        if prot != WC_RW or typ != PRIVATE:
            continue
        cur = s
        for os_, oe in old:
            if oe <= cur or os_ >= e:
                continue
            if os_ > cur:
                out.append((cur, os_))
            cur = max(cur, oe)
        if cur < e:
            out.append((cur, e))
    return out


def resident_samples(s, e, stride=4 * 4096):
    total, per = 0, 32768
    for lo in range(s, e, per * stride):
        n = min(per, (e - lo + stride - 1) // stride)
        arr = (WSEX * n)()
        for i in range(n):
            arr[i].va = lo + i * stride
        if not psapi.QueryWorkingSetEx(k32.GetCurrentProcess(), C.byref(arr), C.sizeof(arr)):
            raise OSError(C.get_last_error(), "QueryWorkingSetEx")
        total += sum(arr[i].attr & 1 for i in range(n))
    return total


def build_arena(blocks):
    """-> the pins. Allocates `blocks` x 4 GiB one at a time, releasing each backing before the next is allocated."""
    pins, fillers, released_bytes = [], [], 0
    w = torch.zeros(1 << 22, device="cuda")      # the runtime's own helper buffers exist before the first snapshot
    _ = w[:1024].cpu()
    pins.append(w)                                # held: a free cached block would compete with the segments below
    torch.cuda.empty_cache()
    start = free_commit()
    say(f"arena: {blocks} blocks of 4 GiB, free commit {start:.2f} GiB")
    for i in range(blocks):
        before = committed()
        block = torch.empty(BLOCK, dtype=torch.uint8, device="cuda")
        block.fill_(0)
        torch.cuda.synchronize()
        found = new_wc_ranges(before, committed())
        # a range is a block's backing only if it is large and no page of it is in RAM; small runtime buffers that appear meanwhile are left alone
        ranges = []
        for s, e in found:
            res = resident_samples(s, e)
            if e - s >= (64 << 20) and res == 0:
                ranges.append((s, e))
            else:
                say(f"  block {i + 1:2d}: left alone: {(e - s) / 2**20:.2f} MiB, {res} resident samples")
        size = sum(e - s for s, e in ranges)
        if not 0.97 * BLOCK <= size <= 1.03 * BLOCK:
            raise RuntimeError(f"block {i}: releasable backing is {size / 2**30:.3f} GiB, not the block; nothing released for it")
        for s, e in ranges:
            if not k32.VirtualFree(C.c_void_p(s), e - s, DECOMMIT):
                raise OSError(C.get_last_error(), f"block {i}: VirtualFree at {s:#x}")
        released_bytes += size
        base = block.data_ptr()
        del block                                 # stays cached; everything below must come out of this segment
        filler = torch.empty(BLOCK - PIN, dtype=torch.uint8, device="cuda")     # first: only the new segment is big enough
        pin = torch.empty(PIN, dtype=torch.uint8, device="cuda")                # then the 2 MiB left over is the tightest fit
        for t in (pin, filler):
            if not base <= t.data_ptr() < base + BLOCK:
                raise RuntimeError(f"block {i}: the pin / filler did not come from the released segment")
        pins.append(pin)
        fillers.append(filler)
        say(f"  block {i + 1:2d}: {len(ranges)} ranges released, free commit {free_commit():.2f} GiB")
    del fillers, filler, pin
    say(f"arena ready: {released_bytes / 2**30:.1f} GiB released, torch reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB, free commit {free_commit():.2f} (was {start:.2f})")
    return pins


CH = 1 << 22    # int32 per 16 MiB


def test(blocks, seconds):
    pins = build_arena(blocks)
    reserved, commit0 = torch.cuda.memory_reserved(), free_commit()
    n = (BLOCK - 2 * PIN) // 4
    n -= n % CH
    data = []
    for i in range(blocks):
        t = torch.empty(n, dtype=torch.int32, device="cuda")
        for s in range(0, n, CH):
            t[s:s + CH] = torch.arange(s, s + CH, dtype=torch.int32, device="cuda") + 1000003 * i
        data.append(t)
    torch.cuda.synchronize()
    grown = (torch.cuda.memory_reserved() - reserved) / 2**30
    say(f"filled {blocks * n * 4 / 2**30:.1f} GiB from the arena: torch reserved grew {grown:.3f} GiB, free commit {commit0:.2f} -> {free_commit():.2f}")
    if grown > 0.2:
        raise RuntimeError("the data did not come out of the arena")

    def verify(add):
        for i, t in enumerate(data):
            for s in range(0, n, CH):
                if not torch.equal(t[s:s + CH], torch.arange(s, s + CH, dtype=torch.int32, device="cuda") + (1000003 * i + add)):
                    raise RuntimeError(f"DATA WRONG in block {i} at element {s}")
            host = t[::65536].cpu()
            if not torch.equal(host, torch.arange(0, n, 65536, dtype=torch.int32) + (1000003 * i + add)):
                raise RuntimeError(f"DATA WRONG in the host copy of block {i}")

    verify(0)
    say("first full verify ok")
    t0, add, rounds, checks = time.time(), 0, 0, 1
    while time.time() - t0 < seconds:
        for t in data:
            t += 1
        torch.cuda.synchronize()
        add += 1
        rounds += 1
        if rounds % 10 == 0:
            verify(add)
            checks += 1
    verify(add)
    say(f"{rounds} write rounds over every block in {time.time() - t0:.0f} s, {checks + 1} full verifies: ok")
    del data, t
    torch.cuda.empty_cache()                       # must not hand a pinned segment back
    torch.cuda.synchronize()
    say(f"after empty_cache: torch reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB (pinned arena {blocks * 4}), free commit {free_commit():.2f}")
    if torch.cuda.memory_reserved() < blocks * BLOCK:
        raise RuntimeError("empty_cache freed part of the arena")
    say("exiting while released (os._exit)")
    return pins


def fingerprint():
    """-> {address: [bytes, sum, position-weighted sum]} over every int16 CUDA storage of 1 MiB or more: the packed model weights, which never
    change while serving. Caches and states have other dtypes."""
    import gc
    seen, out = set(), {}
    gc.unfreeze()                                # serve.py freezes its objects after the load, which hides them from get_objects
    with torch.inference_mode():
        for o in gc.get_objects():
            try:
                if not (isinstance(o, torch.Tensor) and o.is_cuda and o.dtype == torch.int16):
                    continue
                st = o.untyped_storage()
                if st.data_ptr() in seen or st.nbytes() < (1 << 20):
                    continue
                seen.add(st.data_ptr())
                v = torch.empty(0, dtype=torch.int16, device=o.device).set_(st).view(-1)
                total = weighted = 0
                for i in range(0, v.numel(), 1 << 22):
                    c = v[i:i + (1 << 22)].to(torch.int64)
                    total += int(c.sum())
                    weighted = (weighted + int((c * torch.arange(i + 1, i + 1 + c.numel(), device=c.device)).sum())) % (1 << 61)
                out[str(st.data_ptr())] = [st.nbytes(), total, weighted]
            except ReferenceError:
                continue
    return out


def memory_report():
    """torch's own view: device and pinned-host allocator counters, and every CPU / CUDA tensor storage grouped by kind and shape"""
    import collections
    import gc
    out = {"cuda": {}, "host": {}, "tensors": {}}
    s = torch.cuda.memory_stats()
    for k in ("allocated_bytes.all.current", "reserved_bytes.all.current", "num_alloc_conf", "segment.all.current", "reserved_bytes.all.allocated"):
        if k in s:
            out["cuda"][k] = s[k]
    try:
        h = torch.cuda.host_memory_stats()
        out["host"] = {k: v for k, v in h.items() if "bytes" in k and k.endswith("current")}
    except Exception as e:
        out["host"] = {"unavailable": str(e)[:200]}
    gc.unfreeze()
    seen, agg = set(), collections.defaultdict(lambda: [0, 0])
    for o in gc.get_objects():
        try:
            if not isinstance(o, torch.Tensor):
                continue
            st = o.untyped_storage()
            p = (o.device.type, st.data_ptr())
            if p in seen or st.nbytes() == 0:
                continue
            seen.add(p)
            kind = o.device.type + (" pinned" if o.device.type == "cpu" and o.is_pinned() else "")
            a = agg[f"{kind}|{o.dtype}|{tuple(o.shape)}"]
            a[0] += 1
            a[1] += st.nbytes()
        except Exception:
            continue
    out["tensors"] = dict(agg)
    return out


def watch(directory):
    """A request file in `directory` (send it while the server is idle) produces the matching .json: `fp-<name>.request` a weight fingerprint,
    `mem-<name>.request` a memory report."""
    import glob
    import json
    while True:
        time.sleep(1)
        for req in glob.glob(os.path.join(directory, "mem-*.request")):
            try:
                os.remove(req)
                rep = memory_report()
                with open(req[:-len("request")] + "tmp", "w", encoding="utf-8") as f:
                    json.dump(rep, f)
                os.replace(req[:-len("request")] + "tmp", req[:-len("request")] + "json")
            except Exception:
                say("memory report FAILED:\n" + traceback.format_exc()[-1500:])
        for req in glob.glob(os.path.join(directory, "fp-*.request")):
            try:
                os.remove(req)
                t0 = time.time()
                fp = fingerprint()
                with open(req[:-len("request")] + "json", "w", encoding="utf-8") as f:
                    json.dump(fp, f)
                say(f"fingerprint {os.path.basename(req)}: {len(fp)} weight storages, {sum(v[0] for v in fp.values()) / 2**30:.2f} GiB, {time.time() - t0:.0f} s")
            except Exception:
                say("fingerprint FAILED:\n" + traceback.format_exc()[-1500:])


def main():
    mode, blocks = sys.argv[1], int(sys.argv[2])
    code = 0
    try:
        if mode == "test":
            test(blocks, float(sys.argv[3]))
        elif mode == "serve":
            args = sys.argv[sys.argv.index("--") + 1:]
            pins = build_arena(blocks)             # noqa: F841  (held for the life of the process)
            if os.environ.get("BACKING_FP_DIR"):
                import threading
                threading.Thread(target=watch, args=(os.environ["BACKING_FP_DIR"],), daemon=True).start()
            # host RAM cap of the recurrent checkpoint cache (server default 4 GiB): fewer saved prefixes, less commit. 1 GiB still
            # ran Windows out of commit on 2026-12-07 (doc/windows/sprints/s6-scale-and-speed/11-flash-next-318-fixed-memory.md)
            os.environ.setdefault("EXL3_RC_GB", "0.25")
            sys.argv = ["serve.py"] + args
            sys.path.insert(0, os.path.abspath("tools/qwen"))
            runpy.run_path("tools/qwen/serve.py", run_name="__main__")
        else:
            raise SystemExit("mode: test | serve")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        say(f"exit {e.code}")
    except BaseException:
        code = 1
        say("FAILED:\n" + traceback.format_exc()[-3000:])
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                 # never run finalizers over released blocks


if __name__ == "__main__":
    main()
