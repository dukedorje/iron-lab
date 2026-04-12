# H1 — Kernel driver is in-tree on 6.19; the "patch" is almost entirely userspace (XRT + FastFlowLM build glue)

## Summary

The hypothesis is **partially confirmed but contains one significant factual error**: `amdxdna` landed in mainline at **Linux 6.14** (not 6.11 as stated in the context). On kernel 6.19, a user gets the driver for free. The "patch" referenced in the Framework forum guide is entirely userspace and build-system glue — specifically CMake fixes, `-Werror` suppression for GCC 15, kernel-header path forcing, and CPACK removal — applied to the `xrt-plugin-amdxdna` PKGBUILD. No kernel patch is involved.

## Evidence

### 1. When amdxdna landed in mainline

The hypothesis context claims "amdxdna landed in Linux mainline at 6.11." This is incorrect.

- Ubuntu 24.10 ships kernel 6.11, which supports running the **out-of-tree** AMD xdna-driver (minimum requirement: 6.10 + `CONFIG_DRM_ACCEL=y` + `CONFIG_AMD_IOMMU=y`). The in-tree driver is a different matter.
- The **in-tree amdxdna driver** landed in **Linux 6.14**, merged via the DRM/accel subsystem pull request. Ubuntu 25.04 (with kernel 6.14) is the first distro to ship the in-tree driver.
- Linux 6.11 does **not** contain the in-tree driver. This is confirmed by the Linux 6.11 release notes (kernelnewbies.org).
- Source: amd/xdna-driver README: "Ubuntu 25.04 includes Linux kernel 6.14 that incorporates the amdxdna driver for AMD NPUs. Ubuntu 24.10 includes Linux kernel 6.11 that meets the requirements for the xdna-driver" — the latter meaning the out-of-tree driver minimum requirement, not in-tree inclusion.

### 2. XDNA2 (Strix Point / Framework AI 300) support in the in-tree driver

- XDNA2 (NPU4/5/6: Strix Point, Strix Halo, Krackan) uses PCI ID `0x17f0` and was included in the initial 6.14 mainline merge.
- The Gentoo wiki confirms NPU4/5/6 hardware identifiers and notes the stock kernel firmware uses `npu.sbin` while newer dev versions require `npu.dev.sbin` — a potential firmware mismatch issue independent of kernel version.
- On kernel 6.19, the amdxdna driver is fully in-tree. No kernel patch, DKMS, or AUR kernel module package is needed in principle — **however** the lemonade-server docs recommend `amdxdna-dkms` specifically for 6.18/6.19, suggesting an in-tree gap on those versions that 7.0+ closes.

### 3. What the Framework forum guide actually does

The guide instructs:

**Kernel:** For kernels 6.18/6.19, the guide recommends `amdxdna-dkms` from AUR as an alternative to building `linux-git`. For kernel 7.0+, `sudo pacman -S linux` suffices. The guide also references switching the `linux-git` PKGBUILD source from `kernel.googlesource.com` to `gitlab.freedesktop.org/drm/misc/kernel/#branch=drm-misc-fixes`, a bleeding-edge DRM tree — suggesting the guide was written when 6.19 may not yet have had a stable amdxdna release for XDNA2.

**Userspace packages referenced:**
- `xrt` — now in `[extra]` (`1:2.21.75-2`) and `[extra-testing]` (`202610.2.21.21-1`)
- `xrt-plugin-amdxdna` — same repositories
- `fastflowlm` — in stable Arch repos at version 0.9.35; also `fastflowlm-git` AUR

**System config change:** `/etc/systemd/system.conf` — set `DefaultLimitMEMLOCK=infinity`

**Explicit warning:** Do not use `amd_iommu=off` boot parameter.

### 4. What the "patch" actually is (the official Arch PKGBUILD)

The official Arch Linux `xrt-plugin-amdxdna` PKGBUILD (maintained by Torsten Keßler) contains the following `prepare()` function — this is the entirety of the "patch":

```bash
prepare() {
  cd "${srcdir}/${pkgname}"
  git submodule init
  git config submodule."xrt".url "${srcdir}/${pkgname}"-XRT
  git -c protocol.file.allow=always submodule update --init --recursive

  # Remove CPACK and thus remove definition of XRT_PLUGIN_VERSION_STRING
  sed -i '/pkg\.cmake/d' CMake/native.cmake
  # Remove kernel module
  sed -i '/driver/d' src/CMakeLists.txt
  # New warnings in GCC 15 trigger compiler error
  find . -name "*.cmake" -exec sed -i 's/-Werror//' {} \;
  # Force kernel header location
  local kernelvar=$(</usr/src/linux/version)
  find . -name "*.cpp" -exec sed -i "s@#include <drm/@#include </usr/lib/modules/$kernelvar/build/include/uapi/drm/@" {} \;
}
```

Every modification is **userspace build-system glue**:
1. CPACK removal (Ubuntu-centric packaging)
2. Kernel module removal from the build (in-tree kernel handles it)
3. `-Werror` suppression (GCC 15 compiler error fixups)
4. DRM include path forcing (Arch vs Ubuntu file hierarchy)

None of these are kernel patches. They are CMake/build-system adaptations.

### 5. Firmware note

The Gentoo wiki flags that the stock kernel firmware (`npu.sbin`) is "incompatible with most of the AIE stack." The development firmware (`npu.dev.sbin`) from `linux-firmware` or the `xdna-driver` package is required. Non-obvious prerequisite, not a kernel patch, but often undocumented.

## Confidence

**Level: high**

Multiple independent sources agree: amd/xdna-driver README, Arch Linux official package repository (PKGBUILD retrieved verbatim), lemonade-server.ai Arch install docs, Arch BBS thread, and the Framework forum guide all describe the same picture.

## Sources

- [1] https://github.com/amd/xdna-driver (README)
- [2] https://community.frame.work/t/guide-use-npu-xdna2-with-arch-linux-and-fastflowlm/80879
- [3] https://archlinux.org/packages/extra/x86_64/xrt-plugin-amdxdna/ — `1:2.21.75-2`, build date 2026-02-27
- [4] https://archlinux.org/packages/extra-testing/x86_64/xrt-plugin-amdxdna/ — `202610.2.21.21-1`
- [5] https://gitlab.archlinux.org/archlinux/packaging/packages/xrt-plugin-amdxdna — official PKGBUILD
- [6] https://wiki.gentoo.org/wiki/User:Lockal/AMDXDNA — PCI ID matrix, `npu.sbin` vs `npu.dev.sbin`
- [7] https://lemonade-server.ai/flm_npu_linux.html — `pacman -S xrt xrt-plugin-amdxdna linux linux-firmware fastflowlm`
- [8] https://fastflowlm.com/docs/install_lin/ — "Kernel 7.0+ with amdxdna, or amdxdna-dkms"
- [9] https://bbs.archlinux.org/viewtopic.php?id=304979 — Arch BBS package request thread
- [10] https://kernelnewbies.org/Linux_6.11 — confirms driver NOT in 6.11
- [11] https://www.phoronix.com/news/Linux-6.14-DRM-Feature-Pull — "AMDXDNA Submitted For Linux 6.14"

## Open Questions

1. Exactly which commit added XDNA2 (npu4) support within the 6.14 merge vs later (6.15/6.16)?
2. Is `amdxdna-dkms` actually needed on 6.19, or is the recommendation to jump to 7.0+?
3. Does Arch's `linux-firmware` ship `npu.sbin` or `npu.dev.sbin` for AI 300?
4. The `linux-git` source swap to `drm-misc-fixes` — what specific XDNA2 DRM patches did the forum author need?

## Sub-Hypotheses flagged for synthesis

- **h1a-firmware-variant**: linux-firmware may ship the wrong blob variant, causing silent probe failures.
- **h1b-xdna2-kernel-subversion**: XDNA2 may have been added post-6.14, so "6.14+" is not sufficient for Framework AI 300.
- **h1c-dkms-necessity**: The `amdxdna-dkms` recommendation on 6.18/6.19 implies an in-tree gap closed in 7.0+.
