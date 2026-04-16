"""
Extract depthwise conv weights from the Parakeet ONNX encoder model.

Finds the first ConvInteger node with group=1024 (depthwise conv, kernel_size=9)
and saves its weights, zero_point, and scale to reference/fixtures/dwconv_weights.npz.

Usage:
    python reference/extract_weights.py
"""

import os
import pathlib
import numpy as np
import onnx
from onnx import numpy_helper

MODEL_PATH = pathlib.Path.home() / ".local/share/ai.morphist.desktop/models/parakeet-tdt-0.6b-v2-int8/encoder-model.int8.onnx"
OUTPUT_PATH = pathlib.Path(__file__).parent / "fixtures" / "dwconv_weights.npz"


def find_first_depthwise_node(graph):
    """Return the first ConvInteger node with group=1024."""
    for node in graph.node:
        if node.op_type != "ConvInteger":
            continue
        for attr in node.attribute:
            if attr.name == "group" and attr.type == 2 and attr.i == 1024:
                return node
    return None


def get_initializer_map(graph):
    return {init.name: init for init in graph.initializer}


def extract_tensor(init):
    """Convert an ONNX initializer to a numpy array."""
    return numpy_helper.to_array(init)


def main():
    print(f"Loading model (metadata only): {MODEL_PATH}")
    model = onnx.load(str(MODEL_PATH), load_external_data=False)
    graph = model.graph

    dw_node = find_first_depthwise_node(graph)
    if dw_node is None:
        raise RuntimeError("No depthwise ConvInteger node (group=1024) found in model graph.")

    print(f"Found depthwise conv node: {dw_node.name}")
    print(f"  Inputs: {list(dw_node.input)}")

    init_map = get_initializer_map(graph)

    # ConvInteger inputs: [x, w, x_zero_point, w_zero_point]
    # x and x_zero_point are runtime tensors (from DynamicQuantizeLinear)
    weight_name = dw_node.input[1]         # 'onnx::Conv_6310_quantized'
    w_zp_name = dw_node.input[3]           # 'onnx::Conv_6310_zero_point'

    # Scale is stored as a separate initializer with the same prefix
    scale_name = weight_name.replace("_quantized", "_scale")

    missing = [n for n in [weight_name, w_zp_name, scale_name] if n not in init_map]
    if missing:
        raise RuntimeError(f"Initializers not found: {missing}")

    weights = extract_tensor(init_map[weight_name])      # uint8 (1024, 1, 9)
    zero_point = extract_tensor(init_map[w_zp_name])    # uint8 scalar
    scale = extract_tensor(init_map[scale_name])         # float32 scalar

    print(f"\nWeight tensor:")
    print(f"  Name:   {weight_name}")
    print(f"  Shape:  {weights.shape}")
    print(f"  Dtype:  {weights.dtype}")
    print(f"  Min:    {weights.min()}")
    print(f"  Max:    {weights.max()}")
    print(f"  Mean:   {weights.mean():.4f}")

    print(f"\nQuantization parameters:")
    print(f"  Zero point: {zero_point} (dtype={zero_point.dtype})")
    print(f"  Scale:      {scale} (dtype={scale.dtype})")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(OUTPUT_PATH),
        weights=weights,
        zero_point=zero_point,
        scale=scale,
    )
    print(f"\nSaved to: {OUTPUT_PATH}")
    print(f"  Keys: weights, zero_point, scale")

    # Verify reload
    loaded = np.load(str(OUTPUT_PATH))
    assert loaded["weights"].shape == weights.shape, "Shape mismatch on reload"
    print("Reload verification: OK")


if __name__ == "__main__":
    main()
