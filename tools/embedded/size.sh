#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Compiles the embedded profile for a microcontroller with clang and prints the
# code and constant data of every module, in bytes. Nothing is linked: the C
# library and unused functions are not counted.
set -eu
target=${1:-thumbv7em-none-eabihf}; cpu=${2:-cortex-m4}; cc=${CC:-clang}
out=build/size-$cpu; mkdir -p "$out"
hosted=" $(sed -n '/^HOSTED_SOURCES/,/[^\\]$/p' Makefile | tr '\\\n\t' '   ') "
printf '%-18s %8s %8s %8s   %s\n' module code constants ram "$cpu"
for source in src/*.c; do
    case "$hosted" in *" $source "*) continue;; esac
    name=$(basename "$source" .c)
    "$cc" -target "$target" -mcpu="$cpu" -std=c99 -Os -ffreestanding -ffunction-sections -ffp-contract=off \
        -Wall -Wextra -Werror -isystem tools/embedded -Iinclude -c "$source" -o "$out/$name.o"
    python3 - "$out/$name.o" "$name" <<'PY'
import struct, sys
data = open(sys.argv[1], 'rb').read()  # ELF32 little-endian section headers
offset, = struct.unpack_from('<I', data, 32); size, count = struct.unpack_from('<HH', data, 46)
code = constants = ram = 0
for i in range(count):
    _, kind, flags, _, _, length = struct.unpack_from('<IIIIII', data, offset + i * size)
    if not flags & 2: continue
    if flags & 4: code += length
    elif flags & 1: ram += length
    elif kind == 1: constants += length
print('%-18s %8d %8d %8d' % (sys.argv[2], code, constants, ram))
PY
done | tee "$out/modules.txt"
awk '{c+=$2; k+=$3; r+=$4} END {printf "%-18s %8d %8d %8d\n", "total", c, k, r}' "$out/modules.txt"
