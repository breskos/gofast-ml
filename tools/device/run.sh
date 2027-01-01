#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs main.c on this computer and on an emulated Cortex-M4F, and compares what
# they print. Needs arm-none-eabi-gcc with newlib and qemu-system-arm.
set -eu
cd "$(dirname "$0")/../.."; out=build/device; mkdir -p "$out"
warnings="-std=c99 -Wall -Wextra -Wpedantic -Werror"
hosted=" $(sed -n '/^HOSTED_SOURCES/,/[^\\]$/p' Makefile | tr '\\\n\t' '   ') "; sources=
for source in src/*.c; do case "$hosted" in *" $source "*) ;; *) sources="$sources $source";; esac; done
# shellcheck disable=SC2086
${CC:-cc} $warnings -O2 -ffp-contract=off -Iinclude tools/device/main.c $sources -lm -o "$out/host"
"$out/host" >"$out/host.txt"; [ "${1:-}" != host ] || { cat "$out/host.txt"; exit 0; }
# Enumerations are unsigned on Arm, where checks for negative values are always false.
# shellcheck disable=SC2086
arm-none-eabi-gcc $warnings -Os -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 -ffp-contract=off -ffunction-sections -fdata-sections -Wl,--gc-sections \
    -Wno-type-limits -nostartfiles --specs=rdimon.specs -T tools/device/mps2-an386.ld -Iinclude tools/device/startup.c tools/device/main.c $sources -lm -lc -lrdimon -lgcc -o "$out/device.elf"
arm-none-eabi-size "$out/device.elf"
timeout 600 qemu-system-arm -M mps2-an386 -nographic -semihosting-config enable=on,target=native -kernel "$out/device.elf" </dev/null >"$out/device.txt" || { cat "$out/device.txt"; echo "the program failed on the device" >&2; exit 1; }
paste -d ' ' "$out/host.txt" "$out/device.txt" | awk '
    NF == 2 { if ($1 != $2) bad = 1; next }
    { d = $2-$4; if (d < 0) d = -d; s = $2 < 0 ? -$2 : $2; if (s < 1) s = 1; d /= s; if (d > worst) worst = d; printf "%-20s %-20s %-20s\n", $1, $2, $4; if ($1 != $3 || d > ($1 ~ /32/ ? 1e-6 : 1e-9)) bad = 1; ++n }
    END { printf "%d results, largest difference %.1e\n", n, worst; exit bad || !n }'
