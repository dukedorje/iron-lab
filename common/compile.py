"""Shared Peano + aiecc compile for ExternalFunction + MLIR module."""

from __future__ import annotations

from pathlib import Path


def compile_external_and_module(module, external_kernel, work_dir: Path, stem: str, target_arch: str = "aie2p"):
    from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module

    xclbin_path = work_dir / f"{stem}.xclbin"
    insts_path = work_dir / f"{stem}_insts.bin"
    compile_external_kernel(external_kernel, str(work_dir), target_arch=target_arch)
    compile_mlir_module(
        mlir_module=module,
        insts_path=str(insts_path),
        xclbin_path=str(xclbin_path),
        work_dir=str(work_dir),
    )
    return xclbin_path, insts_path
