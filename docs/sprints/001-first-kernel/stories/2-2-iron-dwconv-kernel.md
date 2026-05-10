# Story 2.2: Depthwise Conv 1D IRON Kernel (single tile) -- Dev Agent Record

**Status:** done
**Started:** 2026-05-10
**Completed:** 2026-05-10
**Blocker Type:** none
**Blocker Detail:** n/a

## Execution mode

Executing directly against the AC list in `docs/sprints/001-first-kernel/epics.md`
(Story 2.2). We are NOT pre-enriching this story file before execution -- on
this sprint we've found the epics.md ACs detailed enough to drive
implementation, and the formal-story step adds friction without value at this
team size.

If the story turns out to be harder than expected (e.g. INT8 codegen blocked,
intrinsics misbehaving, multi-day debugging), pause execution and flesh this
file out properly before continuing -- the act of writing a real spec is
useful when the implementation isn't obvious.

Otherwise, this file fills up incrementally with: what was done, files
touched, design decisions, and learnings worth surfacing for future kernel
stories (2.3, 2.4, and the Phase-1+ kernels).

## Acceptance criteria (from epics.md)

- `kernels/conv/dwconv_1d.py` -- IRON script implementing:
  - 1 compute tile, weight-stationary
  - Weights (9 x 1024, INT8) loaded once into tile SRAM
  - Input (T x 1024, INT8) streamed in via ObjectFifo, depth=2
  - Output (T x 1024, INT8) streamed out via ObjectFifo, depth=2
  - Start with T=32, parameterize for T=375
- C++ tile kernel using `aie::vector<int8_t, 64>` intrinsics for the inner loop
- Compiles to xclbin via Peano (no xchessccc)
- Runs on NPU via XRT, result read back to host

## Open questions / pre-decisions

- **INT8 vs INT16**: spec says INT8. Readiness-report flagged a 2026-04-10
  AIE2P INT8 codegen issue (arith.muli/arith.maxsi). Plan: attempt INT8
  first; if compilation blows up, fall back to INT16 and note the gap.
- **Real ONNX weights**: Story 2.1 already extracted weights to
  `reference/fixtures/dwconv_weights.npz` -- shape (1024, 1, 9) uint8,
  zero_point=197, scale~=0.260. Reshape to (1024, 9) for the kernel.
- **Input zero_point** is dynamic at runtime in the ONNX model
  (DynamicQuantizeLinear). For 2.2 isolation we can hardcode a
  representative zero_point and revisit during 2.3 correctness.

## What was done

1. Read 1.3 + 2.1 records and the source-built mlir-aie examples to ground
   the IRON API: vector_scalar_mul (host-side parameterization shape) and
   getting_started/01_SAXPY (the `ExternalFunction` + `aie::vector<>`
   pattern). Skipped conv2dk1_i8 / conv2dk14 -- both use `aie::mmul` for
   non-depthwise reduction across input channels, which doesn't fit
   depthwise conv where each channel is independent.
2. Designed a single-tile, weight-stationary kernel with **per-output-step
   tiling**:
     * input ObjectFifo  -- tile = (K, C) int8 = 9 KB, depth=2 -> 18 KB
     * output ObjectFifo -- tile = (1, C) int8 = 1 KB, depth=2 -> 2 KB
     * weights ObjectFifo -- tile = (K, C) int8 = 9 KB, depth=1 (stationary)
     * Total tile DM ~ 30 KB, well inside the 64 KB AIE2P budget.
   Host pads input with K-1 leading zeros (causal "same-length" conv) and
   expands into T_out overlapping K-row windows before shipping. Triples
   DMA versus the naive "stream the whole tile" approach but keeps the
   tile design trivial. (See "Notes / learnings" for the dead-end where
   the naive layout blew the 64 KB budget at T=32.)
3. Wrote `kernels/conv/dwconv_1d_kernel.cc` with both a scalar reference
   path and a vectorized path using `aie::vector<int8_t, 64>` element-wise
   `mul` / `mac` -> `acc32` -> `to_vector<int8>(shift)`. Channels split
   into 16 lanes of 64; K=9 inner loop fully unrolled. Vector path is the
   default; `-DDWCONV_SCALAR` falls back to the triple loop.
4. Wrote `kernels/conv/dwconv_1d.py` with:
     * `load_weights_signed()` -- loads `dwconv_weights.npz`, subtracts
       weight_zp=197, clips to int8. Discovered exactly one outlier weight
       (-197) clips to -128; flagged as a known deviation for 2.3.
     * `build_program()` -- parameterized by T_out, generates MLIR.
     * `compile_program()` -- mirrors `@iron.jit` orchestration manually:
       calls `compile_external_kernel(...)` then `compile_mlir_module(...)`
       so the relative `link_with` reference resolves.
     * `run_on_npu()` -- three smoke checks: zero->zero, constant->NumPy,
       shape/dtype.
5. Verified end-to-end on hardware at T=32 and T=375. All three smoke
   checks pass. Also ran a separate one-shot random-input test (uniform
   int8 in [-32, 32], T=32) -- 0 / 32768 differences against the NumPy
   reference, with 7822 saturation hits, confirming the SRS path is
   bit-exact.

## Files created/modified

- `/home/dorje/work/AI/parakeet-aie/kernels/conv/dwconv_1d.py` (new)
- `/home/dorje/work/AI/parakeet-aie/kernels/conv/dwconv_1d_kernel.cc` (new)
- `/home/dorje/work/AI/parakeet-aie/docs/sprints/001-first-kernel/stories/2-2-iron-dwconv-kernel.md` (this file)

## Notes / learnings

### IRON API details that mattered

- `ExternalFunction` instances self-register in `ExternalFunction._instances`
  at construction time. `@iron.jit` walks that registry inside the JIT
  decorator (see `python/utils/jit.py:114-117`). When you call
  `compile_mlir_module` directly (as we do, inheriting from 1.3's
  hello-world structure), you have to call `compile_external_kernel(func,
  work_dir, target_arch)` yourself for each `ExternalFunction` *before*
  `compile_mlir_module` -- otherwise aiecc's link step can't find the
  `link_with` .o.
- `ExternalFunction` constructor needs `source_file=` or `source_string=`
  AND `arg_types=[...]`. `arg_types` lists are np.ndarray-typed for
  pointer args + numpy scalar dtypes for scalar args (e.g. `np.int32`).
  At call site inside `core_body`, scalars can be passed as plain Python
  ints -- they're emitted as `arith.constant` ops.
- `include_dirs=[cxx_header_path()]` exposes `<aie_api/aie.hpp>`. Without
  it Peano can't find the headers and you get a cryptic
  `'aie_api/aie.hpp' file not found` from clang.
- Target arch for NPU2 / Krackan is `"aie2p"` -- pass it explicitly to
  `compile_external_kernel`. The JIT decorator infers it from the device
  type; we hardcode it.

### Tile DM budget is tighter than it looks

Initial design tried to stream the whole `(T_in, C)` activation tile in
one go with depth=2. At T=32, T_in=40 -> 40 * 1024 = 40960 bytes per
buffer; doubled = ~80 KB. The compiler error was specific and useful:

```
error: 'aie.tile' op allocated buffers exceeded available memory
note: MemoryMap:
        (stack)              : 0x0-0x3FF       (1024 bytes)
        dwconv_in_cons_buff_0: 0x400-0xA3FF    (40960 bytes)
        dwconv_in_cons_buff_1: 0xA400-0x143FF  (40960 bytes)
        ...
```

Tile DM on AIE2P is 64 KB shared across stack + double-buffered tile
inputs + weights + outputs. For 1024-channel int8 data, every "tile"
larger than ~6 timesteps quickly eats the budget when doubled. Two
escape hatches:

1. **Stream finer.** Tile by output timestep (or a small block of them).
   Per-step tiling adds DMA overhead but keeps SRAM tiny. This is what
   2.2 does -- 30 KB total.
2. **Hold history in tile SRAM.** Could keep a K-deep ring buffer of
   past inputs in tile-local memory and stream one new row per step.
   Cleaner conceptually but the C++ ring buffer logic costs more code
   than just streaming overlapping windows. Defer to a perf-tuning pass
   if needed.

### Weights need pre-subtracted zero-points -- but range can clip

ONNX `ConvInteger` semantics are
`(act - act_zp) * (w - w_zp)` with INT32 accumulation. We pre-subtract
both zero-points on the host, which is a bog-standard quantization
trick. **However:** for the parakeet weights, `w_zp = 197` and one
weight value is 0, so `w - w_zp = -197`. That's outside int8 range.

For 2.2 (smoke), we clip that one weight to -128 and warn. 1 entry out
of 9216 (~0.01%) is unlikely to materially affect downstream behavior,
but it IS a deviation from ONNX semantics. Story 2.3 needs to handle
this properly. Two options:

* **INT16 weights**: trivial code change, bigger SRAM footprint
  (18 KB instead of 9 KB), plus the int8/int16 mac mismatch needs a
  cast inside the inner loop.
* **Bias-folded zero-points**: rearrange the math so
  `acc = sum_k act[k] * w_signed_clipped[k] + correction(zp_acts)`
  -- keeps weights in int8 but pushes the zp-related bias into the
  bias / requantization stage. This is the "right" answer for
  performance but adds a per-channel bias that depends on the
  *input* zero point, which is dynamic in this model
  (DynamicQuantizeLinear). 2.3 will have to grapple with that.

### What works on AIE2P INT8 codegen (anti-readiness-report data point)

The 2026-04-10 readiness-report flagged a Peano AIE2P INT8 codegen issue
on `arith.muli` / `arith.maxsi`. Our kernel uses int8 vectors and
saturating mac -> srs -> int8 store via `aie::vector<int8, 64>`,
`aie::mac`, `acc32`, `to_vector<int8>(shift)`. **Compiled cleanly the
first time** -- xclbin built, kernel ran on NPU, bit-exact against the
NumPy reference. So either the issue was specific to other op patterns
(e.g. raw `arith.muli` on memrefs vs `aie::mac` intrinsics) or it has
been fixed in the version of mlir-aie we built. Worth recording -- 2.3
and beyond do not need to budget INT8-fallback time unless they hit a
new pattern.

### Empirical numbers (T=32, T=375 on NPU)

* T=32   -> xclbin = 10730 bytes, insts.bin = 420 bytes
* T=375  -> xclbin = 10650 bytes, insts.bin = 420 bytes
  (same instruction count -- the `range_(T_out)` loop runs in compute,
  not host instructions)
* All three smoke checks pass at both sizes.
* Random-input test (uniform int8 in [-32, 32], T=32, 7822/32768
  saturation hits) -- 0 differences vs NumPy. Bit-exact pre-requantization.

### Gotchas for Story 2.3 (correctness)

* The clip-one-weight deviation noted above: bit-exact ONNX match
  requires either INT16 weights or a folded-bias approach.
* Dynamic input zero_point: ONNX uses `DynamicQuantizeLinear` upstream of
  the conv, so input_zp is a runtime tensor. 2.3 needs to thread that as
  an extra runtime arg -- either as a scalar passed into the kernel
  (cheap) or pre-subtracted on the host before fill (also cheap, but
  forces an extra host pass). I'd start with the host pre-subtraction.
* The shift+bias arguments are currently 0 -- the kernel saturates the
  raw int32 acc to int8 directly. Real requantization uses
  `(acc * scale_in * scale_w / scale_out) + out_zp` rounded to int8.
  2.3 will replace the `to_vector<int8>(shift)` call with a proper
  per-tensor requantization (one shift + one zero-point add).

### Gotchas for Story 2.4 (perf)

* Per-step DMA tiling triples activation traffic (each input row gets
  shipped K=9 times). For T=375, that's 375 * 9 * 1024 = ~3.4 MB of
  activation DMA per call -- could become a bottleneck on the streaming
  path. The fix is to keep a K-deep ring buffer in tile SRAM and stream
  only the new row per step (the "history-in-SRAM" approach). Worth
  measuring before optimizing.
* The K=9 inner loop is fully unrolled with `#pragma clang loop
  unroll(full)`. Peano's scheduler likes that for short K but we should
  inspect the resulting `.s` to confirm the macs are issued back-to-back
  with no spurious vector spills.
