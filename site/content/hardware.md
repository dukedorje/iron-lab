---
title: Hardware
kicker: Target
summary: Krackan Point / NPU6 is the supported programming target. Other AMD NPUs may be detected; they are not a compile/load guarantee.
---

## Supported target

**Krackan Point / NPU6** — PCI `1022:17f0` revision `0x20`. IRON device `npu2`, architecture **aie2p**.

Proven on this lab: Framework Laptop 16, XRT 2.21.75, `/dev/accel/accel0`.

## Detected but not guaranteed

`ironlab doctor` will *see* other AMD NPUs (Phoenix `1502`, Strix rev `10`, Halo rev `11`). Detection is not a compile or load promise.

## Why Krackan first

The array is real, `amdxdna` is mainline, firmware exists, and IRON can emit aie2p. This tree was idle for months and still ran hello-vector-add and dwconv bit-exact. That is the support statement.

See [toolchain.md](toolchain.md) for the four-way version match (driver, XRT, plugin, firmware).
