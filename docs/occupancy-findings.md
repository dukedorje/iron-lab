# Occupancy measurement (Krackan NPU6, XRT 2.21.75)

2026-08-31, `tools/occupancy_probe.py` + `ironlab load`.

## What XRT does

- Two sequential `NPUKernel()` runs in one process: both succeed (second ~0.4 ms, cached).
- Two **concurrent processes** each calling `NPUKernel()`: **both succeed**. No exclusive device.
- Constructing `NPUKernel` does not program the array; work happens on `__call__` / `load_and_run`.
- `xrtDeviceOpen(0)` twice succeeds (two handles). `xrtDeviceLoadXclbinFile` returns **rc=-1** with `[XRT] ERROR: load_axlf: Operation not supported`. XDNA is not an FPGA bitstream load.

## Implication

Hardware will not serialize clients. Two IRON programs can clobber the tile array. v1 protection is the **advisory flock** in `ironlab-device::occupancy`. `ironlab load` claims the lock and holds until Ctrl-C. A second `ironlab load` is refused with the holder pid.

`xrtDeviceLoadXclbinFile` is wrapped for completeness; on this NPU it is ENOTSUP. Real program/run remains IRON `NPUKernel` until a hw-context FFI exists.
