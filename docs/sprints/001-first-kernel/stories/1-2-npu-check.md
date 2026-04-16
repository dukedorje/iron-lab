# Story 1.2: NPU Device Verification — Dev Agent Record

**Status:** done
**Blocker Type:** none
**Blocker Detail:** n/a

## What was done
- Created `tools/npu-check.sh`, a self-contained bash diagnostic script
- Script performs 6 checks and prints a PASS/FAIL/WARN summary
- Uses `command grep` throughout to bypass the `grep` → `rg` alias on this system
- Made the script executable (`chmod +x`)

## Files created/modified
- `tools/npu-check.sh` (new, executable)

## Test output

```
=== 1. PCI Device ===
  [PASS]  Found NPU6 / Krackan Point at PCI c3:00.1 (1022:17f0 rev 20)

=== 2. Device Node ===
  [PASS]  /dev/accel/accel0 exists  (crw-rw-rw- root:render)

=== 3. Firmware ===
         Firmware base: /lib/firmware/amdnpu
           1502_00/  (4 files)
           17f0_10/  (4 files)
           17f0_11/  (4 files)
  [PASS]  All expected firmware subdirectories present

=== 4. Driver (amdxdna) ===
  [PASS]  amdxdna module loaded (version unknown — dmesg may need sudo)

=== 5. MEMLOCK Limit (Required for XRT) ===
  [WARN]  DefaultLimitMEMLOCK is NOT set to infinity in /etc/systemd/system.conf
  [WARN]    XRT/amdxdna memory allocation will fail without this.
           To fix, add to /etc/systemd/system.conf:
             DefaultLimitMEMLOCK=infinity
           Then run: sudo systemctl daemon-reexec && sudo reboot
           Current setting: #DefaultLimitMEMLOCK=8M
           Current session MEMLOCK (ulimit -l): 8192 kB  (not unlimited)

=== 6. XRT (Xilinx/AMD Runtime) ===
  [WARN]  XRT not found (xbutil, xrt-smi, /opt/xilinx/xrt, python xrt module)
           XRT is needed to load xclbin kernels onto the NPU.
           Install options:
             - AUR: yay -S xrt-bin  (Arch Linux)
             - AMD: https://github.com/Xilinx/XRT/releases
             - ryzenai-sw bundle: https://github.com/amd/RyzenAI-SW

════════════════════════════════════════
  NPU CHECK SUMMARY
════════════════════════════════════════
  PASS:  4
  WARN:  2
  FAIL:  0

  OVERALL: WARN — NPU is accessible but some items need attention
```

Exit code: 0

## Notes
- The two WARNs are expected on this machine at this stage:
  - **MEMLOCK**: `/etc/systemd/system.conf` still has `#DefaultLimitMEMLOCK=8M` (commented out default). Needs to be set to `infinity` before XRT DMA buffer allocation will work.
  - **XRT**: Not yet installed. Will be addressed in a later story when xclbin kernel loading is needed.
- Driver version detection (`amdxdna_accel_driver 0.6.0`) requires `sudo dmesg` access. Without sudo the version shows as "unknown" but the module presence is still confirmed via `lsmod`. Running with sudo gives: `Initialized amdxdna_accel_driver 0.6.0 for 0000:c3:00.1 on minor 0`.
- Revision detection uses `grep -oP '(?<=rev )[0-9a-f]+'` on the `lspci -nn` output line, which correctly extracts `20` → NPU6 / Krackan Point.
- The `set -euo pipefail` guard required all `grep` calls that might return no matches to have `|| true` appended.
