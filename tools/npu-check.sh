#!/usr/bin/env bash
# npu-check.sh — Verify XDNA2 NPU presence and readiness on this system
# Usage: ./tools/npu-check.sh
#
# NOTE: On systems where grep is aliased to ripgrep (rg), this script uses
# 'command grep' to invoke the real grep and avoid incompatible flag usage.

set -euo pipefail

# ─── color helpers ────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
RESET='\033[0m'

pass()  { echo -e "  ${GREEN}[PASS]${RESET}  $*"; }
fail()  { echo -e "  ${RED}[FAIL]${RESET}  $*"; }
warn()  { echo -e "  ${YELLOW}[WARN]${RESET}  $*"; }
info()  { echo -e "         $*"; }
header(){ echo -e "\n${BOLD}${CYAN}=== $* ===${RESET}"; }

# ─── result tracking ──────────────────────────────────────────────────────────
PASSES=0
FAILURES=0
WARNINGS=0

record_pass()  { PASSES=$((PASSES+1));   pass "$@"; }
record_fail()  { FAILURES=$((FAILURES+1)); fail "$@"; }
record_warn()  { WARNINGS=$((WARNINGS+1)); warn "$@"; }

# ─── 1. PCI device check ──────────────────────────────────────────────────────
header "1. PCI Device"

# AMD NPU device IDs: 1022:17f0 (Strix/Krackan family), 1022:1502 (Phoenix)
NPU_LINE=$(lspci -nn 2>/dev/null | command grep -E "1022:17f0|1022:1502" || true)

if [[ -z "$NPU_LINE" ]]; then
    record_fail "No AMD NPU PCI device found (expected 1022:17f0 or 1022:1502)"
else
    PCI_ADDR=$(echo "$NPU_LINE" | awk '{print $1}')
    DEVICE_ID=$(echo "$NPU_LINE" | command grep -oP '1022:(17f0|1502)')
    # Revision appears as "(rev XX)" in the lspci -nn one-liner
    REV=$(echo "$NPU_LINE" | command grep -oP '(?<=rev )[0-9a-f]+' || true)

    # Identify NPU variant from device ID + revision
    # 1022:1502           -> NPU1 / Phoenix Point
    # 1022:17f0 rev 10    -> NPU4 / Strix Point
    # 1022:17f0 rev 11    -> NPU5 / Strix Halo
    # 1022:17f0 rev 20    -> NPU6 / Krackan Point
    if [[ "$DEVICE_ID" == "1022:1502" ]]; then
        NPU_NAME="NPU1 / Phoenix Point"
    elif [[ "$DEVICE_ID" == "1022:17f0" ]]; then
        case "$REV" in
            10) NPU_NAME="NPU4 / Strix Point" ;;
            11) NPU_NAME="NPU5 / Strix Halo" ;;
            20) NPU_NAME="NPU6 / Krackan Point" ;;
            *)  NPU_NAME="Unknown Strix variant (rev $REV)" ;;
        esac
    else
        NPU_NAME="Unknown AMD NPU ($DEVICE_ID rev $REV)"
    fi

    record_pass "Found $NPU_NAME at PCI $PCI_ADDR ($DEVICE_ID rev $REV)"
fi

# ─── 2. Device node check ─────────────────────────────────────────────────────
header "2. Device Node"

ACCEL_DEV="/dev/accel/accel0"
if [[ -e "$ACCEL_DEV" ]]; then
    PERMS=$(stat -c "%A %U:%G" "$ACCEL_DEV" 2>/dev/null || stat -f "%Sp %Su:%Sg" "$ACCEL_DEV" 2>/dev/null || echo "unknown")
    record_pass "$ACCEL_DEV exists  ($PERMS)"
else
    record_fail "$ACCEL_DEV not found — driver may not be loaded or udev rules missing"
fi

# ─── 3. Firmware check ────────────────────────────────────────────────────────
header "3. Firmware"

FW_DIR="/lib/firmware/amdnpu"
EXPECTED_DIRS=(1502_00 17f0_10 17f0_11)

if [[ ! -d "$FW_DIR" ]]; then
    record_fail "$FW_DIR not found — install linux-firmware or amdnpu-firmware"
else
    info "Firmware base: $FW_DIR"
    ALL_FW_OK=true
    for sub in "${EXPECTED_DIRS[@]}"; do
        if [[ -d "$FW_DIR/$sub" ]]; then
            COUNT=$(ls "$FW_DIR/$sub" 2>/dev/null | wc -l)
            info "  $sub/  ($COUNT files)"
        else
            warn "  $FW_DIR/$sub not found"
            WARNINGS=$((WARNINGS+1))
            ALL_FW_OK=false
        fi
    done
    # Also list any extra subdirs present
    EXTRA=$(ls "$FW_DIR" 2>/dev/null | command grep -vE "^(1502_00|17f0_10|17f0_11)$" || true)
    [[ -n "$EXTRA" ]] && info "  Extra: $EXTRA"

    if $ALL_FW_OK; then
        record_pass "All expected firmware subdirectories present"
    else
        warn "Some expected firmware subdirectories missing (may not affect your NPU variant)"
        WARNINGS=$((WARNINGS+1))
    fi
fi

# ─── 4. Driver check ──────────────────────────────────────────────────────────
header "4. Driver (amdxdna)"

XDNA_LOADED=$(lsmod 2>/dev/null | command grep -c "^amdxdna" || true)
if [[ "${XDNA_LOADED}" -gt 0 ]]; then
    # Try to get the driver version from dmesg
    DMESG_LINE=$(dmesg 2>/dev/null | command grep -i "amdxdna_accel_driver" | tail -1 || true)
    if [[ -n "$DMESG_LINE" ]]; then
        DRV_VER=$(echo "$DMESG_LINE" | command grep -oP '\d+\.\d+\.\d+' | head -1 || echo "unknown")
        record_pass "amdxdna loaded, driver version $DRV_VER"
        info "  dmesg: $DMESG_LINE"
    else
        record_pass "amdxdna module loaded (version unknown — dmesg may need sudo)"
    fi

    # Additional dmesg init messages
    INIT_MSGS=$(dmesg 2>/dev/null | command grep -i "amdxdna" | head -10 || true)
    if [[ -n "$INIT_MSGS" ]]; then
        info "  Recent amdxdna dmesg entries:"
        while IFS= read -r line; do
            info "    $line"
        done <<< "$INIT_MSGS"
    fi
else
    record_fail "amdxdna module not loaded — run: modprobe amdxdna"
fi

# ─── 5. MEMLOCK check ─────────────────────────────────────────────────────────
header "5. MEMLOCK Limit (Required for XRT)"
# XRT requires RLIMIT_MEMLOCK=unlimited for DMA buffer allocation.
# Without this, xclbin loading fails with EPERM.

# Check the live limit first — if already unlimited, no config change needed.
SOFT_LOCK=$(ulimit -l 2>/dev/null || echo "unknown")
if [[ "$SOFT_LOCK" == "unlimited" ]]; then
    record_pass "MEMLOCK is unlimited (ulimit -l: unlimited)"
    info "  No systemd config change required."
else
    info "  Current session MEMLOCK (ulimit -l): ${SOFT_LOCK} kB  (not unlimited)"
    SYSTEMD_CONF="/etc/systemd/system.conf"
    if [[ -f "$SYSTEMD_CONF" ]]; then
        MEMLOCK_LINE=$(command grep -i "DefaultLimitMEMLOCK" "$SYSTEMD_CONF" 2>/dev/null || true)
        if echo "$MEMLOCK_LINE" | command grep -qi "infinity"; then
            record_warn "DefaultLimitMEMLOCK=infinity is set in $SYSTEMD_CONF but ulimit -l is not unlimited yet"
            info "  A reboot or daemon-reexec may be needed to apply the setting."
        else
            record_warn "MEMLOCK is not unlimited and DefaultLimitMEMLOCK is NOT set to infinity in $SYSTEMD_CONF"
            warn "  XRT/amdxdna memory allocation will fail without this."
            info "  To fix, add to $SYSTEMD_CONF:"
            info "    DefaultLimitMEMLOCK=infinity"
            info "  Then run: sudo systemctl daemon-reexec && sudo reboot"
            if [[ -n "$MEMLOCK_LINE" ]]; then
                info "  Current setting: $MEMLOCK_LINE"
            fi
        fi
    else
        record_warn "$SYSTEMD_CONF not found and ulimit -l is not unlimited"
        info "  DefaultLimitMEMLOCK=infinity is required for XRT DMA buffer allocation."
    fi
fi

# ─── 6. XRT check ─────────────────────────────────────────────────────────────
header "6. XRT (Xilinx/AMD Runtime)"

XRT_FOUND=false
XRT_TOOLS=()

for tool in xbutil xrt-smi xbmgmt; do
    if command -v "$tool" &>/dev/null; then
        VER=$("$tool" --version 2>/dev/null | head -1 || echo "version unknown")
        XRT_TOOLS+=("$tool: $VER")
        XRT_FOUND=true
    fi
done

# Check common install locations
for xrt_path in /opt/xilinx/xrt /usr/local/xrt /opt/xrt; do
    if [[ -d "$xrt_path" ]]; then
        XRT_FOUND=true
        XRT_TOOLS+=("XRT directory: $xrt_path")
    fi
done

# Check for Python XRT bindings (system xrt module)
if python3 -c "import xrt" 2>/dev/null; then
    XRT_FOUND=true
    PY_VER=$(python3 -c "import xrt; print(getattr(xrt, '__version__', 'installed'))" 2>/dev/null || echo "installed")
    XRT_TOOLS+=("Python xrt module: $PY_VER")
fi

# Check for source-built pyxrt (project .venv or active venv)
if python3 -c "import pyxrt" 2>/dev/null; then
    XRT_FOUND=true
    PYXRT_VER=$(python3 -c "import pyxrt; print(getattr(pyxrt, '__version__', 'installed'))" 2>/dev/null || echo "installed")
    XRT_TOOLS+=("Python pyxrt module (source-built): $PYXRT_VER")
fi

if $XRT_FOUND; then
    record_pass "XRT is installed"
    for t in "${XRT_TOOLS[@]}"; do
        info "  $t"
    done
else
    record_warn "XRT not found (xbutil, xrt-smi, /opt/xilinx/xrt, python xrt/pyxrt module)"
    info "  XRT is needed to load xclbin kernels onto the NPU."
    info "  Install options:"
    info "    - AUR: yay -S xrt-bin  (Arch Linux)"
    info "    - AMD: https://github.com/Xilinx/XRT/releases"
    info "    - ryzenai-sw bundle: https://github.com/amd/RyzenAI-SW"
    info "    - Source build: see scripts/build-pyxrt.sh (activates via .venv)"
fi

# ─── 7. Summary ───────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}════════════════════════════════════════${RESET}"
echo -e "${BOLD}  NPU CHECK SUMMARY${RESET}"
echo -e "${BOLD}════════════════════════════════════════${RESET}"
echo -e "  ${GREEN}PASS${RESET}:  $PASSES"
echo -e "  ${YELLOW}WARN${RESET}:  $WARNINGS"
echo -e "  ${RED}FAIL${RESET}:  $FAILURES"
echo ""

if [[ $FAILURES -gt 0 ]]; then
    echo -e "  ${RED}${BOLD}OVERALL: FAIL${RESET} — fix the issues above before proceeding"
    exit 1
elif [[ $WARNINGS -gt 0 ]]; then
    echo -e "  ${YELLOW}${BOLD}OVERALL: WARN${RESET} — NPU is accessible but some items need attention"
    exit 0
else
    echo -e "  ${GREEN}${BOLD}OVERALL: PASS${RESET} — NPU is present and ready"
    exit 0
fi
