#!/usr/bin/env python3
"""Probe what XRT does when two processes program the NPU at once.

Compiles hello-vector-add once, then:
  A) two sequential loads in one process (baseline)
  B) two concurrent processes each running the kernel
  C) hold an NPUKernel object in process 1 while process 2 loads

Prints timings and exceptions. Findings feed the exclusive occupancy lock.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples" / "hello-vector-add"))


def _compile(work: Path) -> tuple[Path, Path]:
    # Import after PATH is set by the caller.
    from vector_add import compile_module, generate_mlir_module

    module = generate_mlir_module()
    return compile_module(module, work)


def _run_once(xclbin: str, insts: str, label: str) -> dict:
    t0 = time.perf_counter()
    try:
        from aie.utils import tensor as npu_tensor
        from aie.utils.npukernel import NPUKernel
        import numpy as np

        kernel = NPUKernel(xclbin, insts, kernel_name="MLIR_AIE")
        n = 1024
        a = npu_tensor(np.arange(n, dtype=np.int16), dtype=np.int16)
        b = npu_tensor(np.full(n, 10, dtype=np.int16), dtype=np.int16)
        c = npu_tensor(np.zeros(n, dtype=np.int16), dtype=np.int16)
        kernel(a, b, c)
        got = np.array(c, dtype=np.int16)
        ok = bool(np.array_equal(got, np.arange(n, dtype=np.int16) + 10))
        return {
            "label": label,
            "pid": os.getpid(),
            "ok": ok,
            "ms": (time.perf_counter() - t0) * 1000,
            "error": None,
        }
    except Exception as e:
        return {
            "label": label,
            "pid": os.getpid(),
            "ok": False,
            "ms": (time.perf_counter() - t0) * 1000,
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc()[-800:],
        }


def _hold_then_run(xclbin: str, insts: str, hold_s: float, label: str, q: mp.Queue):
    """Construct NPUKernel, sleep (holding Python object), then run."""
    t0 = time.perf_counter()
    try:
        from aie.utils.npukernel import NPUKernel

        kernel = NPUKernel(xclbin, insts, kernel_name="MLIR_AIE")  # noqa: F841
        q.put(("constructed", os.getpid(), time.perf_counter() - t0))
        time.sleep(hold_s)
        q.put(("after-hold", os.getpid(), _run_once(xclbin, insts, label)))
    except Exception as e:
        q.put(("fail", os.getpid(), f"{type(e).__name__}: {e}"))


def _worker_run(xclbin: str, insts: str, label: str, q: mp.Queue, delay: float = 0.0):
    if delay:
        time.sleep(delay)
    q.put(_run_once(xclbin, insts, label))


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="occupancy_"))
    print(f"work_dir={work}")
    print("compiling hello-vector-add…")
    xclbin, insts = _compile(work)
    print(f"xclbin={xclbin} ({xclbin.stat().st_size} bytes)")

    print("\n=== A: sequential runs, same process ===")
    a1 = _run_once(str(xclbin), str(insts), "seq-1")
    a2 = _run_once(str(xclbin), str(insts), "seq-2")
    print(a1)
    print(a2)

    print("\n=== B: two processes, overlapping kernel() ===")
    q: mp.Queue = mp.Queue()
    p1 = mp.Process(target=_worker_run, args=(str(xclbin), str(insts), "p1", q, 0.0))
    p2 = mp.Process(target=_worker_run, args=(str(xclbin), str(insts), "p2", q, 0.05))
    p1.start()
    p2.start()
    p1.join(timeout=60)
    p2.join(timeout=60)
    results = []
    while not q.empty():
        results.append(q.get())
    for r in results:
        print(r)
    print(f"p1.exit={p1.exitcode} p2.exit={p2.exitcode}")

    print("\n=== C: process holds NPUKernel object while another runs ===")
    q2: mp.Queue = mp.Queue()
    holder = mp.Process(
        target=_hold_then_run,
        args=(str(xclbin), str(insts), 2.0, "holder-run", q2),
    )
    holder.start()
    # Wait until holder constructed
    deadline = time.time() + 15
    constructed = False
    while time.time() < deadline:
        if not q2.empty():
            msg = q2.get()
            print("holder:", msg)
            if msg[0] == "constructed":
                constructed = True
                break
        time.sleep(0.05)
    if constructed:
        racer = _run_once(str(xclbin), str(insts), "racer-during-hold")
        print("racer:", racer)
    holder.join(timeout=30)
    while not q2.empty():
        print("holder-late:", q2.get())
    print(f"holder.exit={holder.exitcode}")

    print("\n=== D: two xrtDeviceOpen + LoadXclbinFile if ctypes can see them ===")
    try:
        import ctypes

        lib = ctypes.CDLL("libxrt_coreutil.so.2", mode=ctypes.RTLD_GLOBAL)
        lib.xrtDeviceOpen.restype = ctypes.c_void_p
        lib.xrtDeviceOpen.argtypes = [ctypes.c_uint]
        lib.xrtDeviceClose.argtypes = [ctypes.c_void_p]
        lib.xrtDeviceLoadXclbinFile.restype = ctypes.c_int
        lib.xrtDeviceLoadXclbinFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        h1 = lib.xrtDeviceOpen(0)
        h2 = lib.xrtDeviceOpen(0)
        print(f"xrtDeviceOpen #1={h1:#x} #2={h2:#x}")
        path = str(xclbin).encode()
        rc1 = lib.xrtDeviceLoadXclbinFile(h1, path) if h1 else -1
        rc2 = lib.xrtDeviceLoadXclbinFile(h2, path) if h2 else -1
        print(f"LoadXclbinFile on h1 rc={rc1} on h2 rc={rc2}")
        if h1:
            lib.xrtDeviceClose(h1)
        if h2:
            lib.xrtDeviceClose(h2)
    except Exception as e:
        print(f"ctypes XRT probe failed: {type(e).__name__}: {e}")

    print("\nDone. Interpreting: if B/C both succeed, XRT allows concurrent clients")
    print("and we still need an advisory lock to protect a loaded design from clobber.")
    print("If B/C error, record the errno/string for ironlab load.")
    return 0


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main())
