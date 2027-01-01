/* SPDX-License-Identifier: Apache-2.0 */
/* Start of a Cortex-M4F program that talks to its debugger by semihosting. */
#include <stdint.h>
#include <stdlib.h>
extern uint32_t stack_top, data_begin, data_end, data_source, bss_begin, bss_end;
extern int main(void); extern void initialise_monitor_handles(void);
void reset(void);
/* The C library calls them at the start and the end; there is nothing to do. */
void _init(void);
void _fini(void);
void _init(void) {}
void _fini(void) {}
static void fault(void) { abort(); }
__attribute__((section(".vectors"), used)) static void (*const vectors[16])(void) = {(void (*)(void))(uintptr_t)&stack_top, reset, fault, fault, fault, fault, fault};
void reset(void) {
    uint32_t *from = &data_source, *to;
    *(volatile uint32_t *)0xE000ED88u |= 15u << 20; /* turn the floating-point unit on */
    __asm volatile ("dsb\n isb");
    for (to = &data_begin; to < &data_end;) *to++ = *from++;
    for (to = &bss_begin; to < &bss_end;) *to++ = 0;
    initialise_monitor_handles(); exit(main());
}
