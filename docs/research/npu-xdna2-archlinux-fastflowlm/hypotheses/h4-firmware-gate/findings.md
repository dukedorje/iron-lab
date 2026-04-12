# H4 — Firmware is the real gatekeeper; amdxdna requires signed blobs from linux-firmware, coverage is uneven across SKUs

## Summary

**Confirmed with nuance.** The amdxdna driver does gate on signed firmware blobs loaded from `/lib/firmware/amdnpu/` at probe time, and the failure mode is exactly the silent kind predicted: driver loads, firmware request fails with errno -2 (ENOENT), device never initializes, user sees nothing unless they check dmesg. On Arch Linux, Strix Point (NPU4, `17f0` rev 0x10), Strix Halo (NPU5, `17f0` rev 0x11), and Krackan Point (NPU6, `17f0` rev 0x20) firmware is all present in `linux-firmware-other` since at least the 20260309 package — **NPU6/Krackan shares the NPU4 directory** (`amdnpu/17f0_10/`) in the upstream kernel tree. The older **out-of-tree** xdna-driver uses a different filename (`npu.dev.sbin`) which is NOT in linux-firmware — users running `amdxdna-dkms` will get firmware-not-found even with `linux-firmware-other` installed.

## Evidence

### Firmware files present on this Arch system

Package `linux-firmware-other` version `20260309-1` ships three directories:

| Firmware directory | Files shipped |
|---|---|
| `amdnpu/1502_00/` | `npu.sbin.1.5.2.380.zst`, `npu.sbin.1.5.5.391.zst`, `npu.sbin.zst` → 1.5.2.380, `npu_7.sbin.zst` → 1.5.5.391 |
| `amdnpu/17f0_10/` | `npu.sbin.1.0.0.63.zst`, `npu.sbin.1.1.2.64.zst`, `npu.sbin.zst` → 1.0.0.63, `npu_7.sbin.zst` → 1.1.2.64 |
| `amdnpu/17f0_11/` | `npu.sbin.1.0.0.166.zst`, `npu.sbin.1.1.2.65.zst`, `npu.sbin.zst` → 1.0.0.166, `npu_7.sbin.zst` → 1.1.2.65 |

No `17f0_20/` or any other directory exists.

### SKU-to-PCI-ID-to-firmware table

Derived from `drivers/accel/amdxdna/npu*_regs.c` in the upstream kernel tree:

| Marketing Name | Driver Name | PCI ID | Rev | fw_path (upstream) | In linux-firmware? |
|---|---|---|---|---|---|
| Phoenix / Hawk Point | NPU1 | `1022:1502` | `0x00` | `amdnpu/1502_00/` | Yes (since ~Dec 2024) |
| Strix Point B0 | NPU4 | `1022:17f0` | `0x10` | `amdnpu/17f0_10/` | Yes |
| Strix Halo | NPU5 | `1022:17f0` | `0x11` | `amdnpu/17f0_11/` | Yes |
| Krackan Point | NPU6 | `1022:17f0` | `0x20` | `amdnpu/17f0_10/` (shared) | Yes (uses NPU4 blobs) |
| NPU3 | NPU3 | `1022:17f1/17f2/17f3`, `1B0A/1B0B/1B0C` | `0x10` | — | No |
| NPU7–NPU10 | NPU7–10 | `1022:17f1/17f2/17f3` | `0x11–0x14` | — | No |

Exact evidence from kernel source:
- `npu1_regs.c`: `.fw_path = "amdnpu/1502_00/"`
- `npu4_regs.c`: `.fw_path = "amdnpu/17f0_10/"` with `npu4_rev_vbnv_tbl` naming Krackan sub-revisions
- `npu5_regs.c`: `.fw_path = "amdnpu/17f0_11/"`
- `npu6_regs.c`: `.fw_path = "amdnpu/17f0_10/"`, `.default_vbnv = "RyzenAI-npu6"` — explicitly shares NPU4 directory

### The `npu.dev.sbin` complication

The **out-of-tree** `src/driver/amdxdna/` branch uses a DIFFERENT filename:

- `src/driver/amdxdna/npu5_regs.c`: `.fw_path = "amdnpu/17f0_11/npu.dev.sbin"` (full path with filename)

This filename does **not** exist in `linux-firmware-other`. `amdxdna-dkms` AUR users need firmware from the `drm-firmware` `amd-ipu-staging` branch at `gitlab.freedesktop.org/drm/firmware`. The upstream mainline kernel driver (6.14+) uses only `npu.sbin` via directory path, which is shipped.

### Firmware first upstreamed

AMD NPU firmware was submitted to linux-firmware.git in **December 2024**, coinciding with amdxdna targeting Linux 6.14. Ubuntu bug #2098979 (filed 2025-02-20, fixed 2025-03-10) showed a ~2–3 month lag for distros to catch up.

### Confirmed dmesg errors

Missing firmware (errno -2 = ENOENT):
```
Direct firmware load for amdnpu/17f0_10/npu.sbin failed with error -2
[drm] *ERROR* aie2_init: failed to request_firmware amdnpu/17f0_10/npu.sbin
amdxdna_probe: Hardware init failed, ret -2
```

Version mismatch (separate failure class):
```
Incompatible firmware protocol major 7 minor 2
```

Success:
```
amdxdna 0000:c4:00.1: [drm] Bind amdxdna driver
```

## Confidence

**Level: high**

Three independent source classes agree: (1) local package enumeration on this Arch machine, (2) upstream kernel driver source, (3) Arch forum + Ubuntu bug tracker error messages. Only low-confidence area: whether NPU6/Krackan actually negotiates successfully at runtime using NPU4 blobs.

## Sources

- [1] local `/lib/firmware/amdnpu/` enumerated via `pacman -Ql linux-firmware-other`
- [2] https://github.com/amd/xdna-driver/blob/main/drivers/accel/amdxdna/npu1_regs.c
- [3] https://github.com/amd/xdna-driver/blob/main/drivers/accel/amdxdna/npu4_regs.c
- [4] https://github.com/amd/xdna-driver/blob/main/drivers/accel/amdxdna/npu5_regs.c
- [5] https://github.com/amd/xdna-driver/blob/main/drivers/accel/amdxdna/npu6_regs.c
- [6] https://bbs.archlinux.org/viewtopic.php?id=307764 — dmesg error -2
- [7] https://bbs.archlinux.org/viewtopic.php?id=306447 — linux-firmware-other package
- [8] https://bugs.launchpad.net/ubuntu/+source/linux-firmware/+bug/2098979 — Ubuntu SRU
- [9] https://wiki.gentoo.org/wiki/User:Lockal/AMDXDNA — NPU1–6 mapping
- [10] https://github.com/amd/xdna-driver/blob/main/drivers/accel/amdxdna/amdxdna_pci_drv.c — full PCI ID table

## Diagnostic commands

```bash
# Is firmware package installed?
pacman -Qi linux-firmware-other

# Are firmware blobs present?
ls /lib/firmware/amdnpu/

# Which NPU does this machine have?
lspci -nn | grep -iE "1022:(1502|17f[0-3]|1B0[ABC])"

# Kernel probe status
sudo dmesg | grep -iE "amdxdna|amdnpu|npu.sbin|firmware"

# Full one-liner health check
echo "=== NPU PCI ==="; lspci -nn | grep -E "1022:(1502|17f[0-3])"; \
echo "=== Firmware dirs ==="; ls /lib/firmware/amdnpu/ 2>/dev/null || echo "MISSING"; \
echo "=== dmesg ==="; sudo dmesg | grep -iE "amdxdna|npu.sbin" | tail -8
```

## Open Questions

1. `npu_7.sbin.zst` vs `npu.sbin.zst` selection mechanism (firmware protocol major version 7?)
2. Krackan runtime compatibility with NPU4 blobs — does protocol negotiation succeed?
3. NPU3/NPU7–10 coverage — no firmware in linux-firmware; pre-production/server parts?
4. Exact AUR/source for `npu.dev.sbin` if required by DKMS driver path.
