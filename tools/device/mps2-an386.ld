/* SPDX-License-Identifier: Apache-2.0 */
/* The Cortex-M4 board mps2-an386 as QEMU emulates it: 4 MB for code, 4 MB of
 * memory. For a real board change the two lines below and the startup. */
MEMORY { CODE (rx) : ORIGIN = 0x00000000, LENGTH = 4M  RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 4M }
ENTRY(reset)
SECTIONS {
  .text : { KEEP(*(.vectors)) *(.text*) *(.rodata*) KEEP(*(.init)) KEEP(*(.fini)) . = ALIGN(8); } > CODE
  .ARM.extab : { *(.ARM.extab*) } > CODE
  .ARM.exidx : { __exidx_start = .; *(.ARM.exidx*) __exidx_end = .; . = ALIGN(8); } > CODE
  .init_array : { __preinit_array_start = .; KEEP(*(.preinit_array*)) __preinit_array_end = .; __init_array_start = .; KEEP(*(.init_array*)) __init_array_end = .; __fini_array_start = .; KEEP(*(.fini_array*)) __fini_array_end = .; . = ALIGN(8); } > CODE
  data_source = LOADADDR(.data);
  .data : { data_begin = .; *(.data*) . = ALIGN(8); data_end = .; } > RAM AT > CODE
  .bss (NOLOAD) : { bss_begin = .; *(.bss*) *(COMMON) . = ALIGN(8); bss_end = .; end = .; _end = .; } > RAM
  stack_top = ORIGIN(RAM) + LENGTH(RAM);
}
