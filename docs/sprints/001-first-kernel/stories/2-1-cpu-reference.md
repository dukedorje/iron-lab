# Story 2.1: CPU Reference Implementation — Dev Agent Record

**Status:** done
**Blocker Type:** none
**Blocker Detail:** n/a

## What was done
- Created `reference/extract_weights.py`: loads encoder ONNX model metadata-only (`load_external_data=False`), finds first ConvInteger node with `group=1024`, extracts weight/zero_point/scale initializers, saves to `reference/fixtures/dwconv_weights.npz`
- Created `reference/numpy_kernels/dwconv_1d.py`: pure-NumPy depthwise conv 1D matching ONNX ConvInteger semantics (INT8×INT8→INT32, valid convolution, per-channel depthwise), with self-test verifying against a naive triple-loop reference
- Created `reference/numpy_kernels/__init__.py`: exports `dwconv_1d_int8`
- Created `reference/fixtures/` directory for test data
- Ran both scripts successfully; all self-tests pass

## Weight extraction results
- Shape: (1024, 1, 9) — 1024 channels, 1 group, kernel_size=9
- Dtype: uint8
- Zero point: 197 (uint8 scalar)
- Scale: 0.25982677936553955 (float32 scalar)
- Value range: min=0, max=255, mean≈196.999

## ONNX graph notes
- The ConvInteger node is `/layers.0/conv/depthwise_conv/Conv_quant`
- Weight initializer name: `onnx::Conv_6310_quantized`
- Scale initializer name: `onnx::Conv_6310_scale` (derived by replacing `_quantized` suffix)
- Zero point initializer name: `onnx::Conv_6310_zero_point`
- Input activations are dynamically quantized at runtime by `DynamicQuantizeLinear` — so input zero_point is a runtime tensor, not a static initializer
- 77 total ConvInteger nodes in the encoder; depthwise nodes appear at indices 6, 9, 12, ... (every 3rd starting from index 6), one per conformer layer

## Files created/modified
- `reference/extract_weights.py` (new)
- `reference/numpy_kernels/__init__.py` (new)
- `reference/numpy_kernels/dwconv_1d.py` (new)
- `reference/fixtures/dwconv_weights.npz` (generated artifact)

## Notes
- For Story 2.2 (NPU kernel): the input zero_point will be dynamic (from DynamicQuantizeLinear output), not a static constant — the NPU kernel must accept it as a runtime argument
- Weight shape is (1024, 1, 9); for the NPU implementation it may be more natural to reshape to (1024, 9) since the middle dim is always 1 for depthwise
- The `dwconv_1d_int8` function signature uses (T, C) layout (time-major) to match the conformer's typical sequence-first layout; verify this matches the actual ONNX node's input layout before using as ground truth
- Scale is a single scalar (per-tensor quantization), not per-channel — simplifies requantization in Story 2.2
