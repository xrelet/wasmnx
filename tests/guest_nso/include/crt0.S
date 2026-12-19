// Switch NSO0 AArch64 crt0 startup with canonical MOD0 header,
// idempotent R_AARCH64_RELATIVE self-relocation, .bss zeroing, and freestanding memset/memcpy.

.section .text.crt0, "ax", %progbits
.align 2

.Ltext_base:
    b _start
    .word __mod0_start - .Ltext_base

.global __mod0_start
__mod0_start:
    .ascii "MOD0"
    .word __dynamic_start - __mod0_start
    .word __bss_start - __mod0_start
    .word __bss_end - __mod0_start
    .word __eh_frame_hdr_start - __mod0_start
    .word __eh_frame_hdr_end - __mod0_start
    .word __nx_module_runtime - __mod0_start

.balign 16
.global _start
.type _start, %function
_start:
    .cfi_startproc
    // Preserve incoming Horizon entry args: X0 = ctx/arg, X1 = main thread handle
    mov x19, x0
    mov x20, x1

    // Image load base VA (PC-relative)
    adr x21, .Ltext_base

    // 1. Walk .dynamic via MOD0 to locate DT_RELA (7) and DT_RELASZ (8)
    adr x0, __mod0_start
    ldrsw x1, [x0, #4]              // dynamic_offset relative to MOD0
    add x2, x0, x1                  // x2 = &_DYNAMIC

    mov x3, #0                      // rela_va
    mov x4, #0                      // rela_sz
.Ldyn_loop:
    ldr x5, [x2], #8                // d_tag
    ldr x6, [x2], #8                // d_val
    cbz x5, .Ldyn_done              // DT_NULL
    cmp x5, #7                      // DT_RELA
    b.ne .Ldyn_chk_relasz
    add x3, x21, x6                 // rela_va = base + d_val
    b .Ldyn_loop
.Ldyn_chk_relasz:
    cmp x5, #8                      // DT_RELASZ
    b.ne .Ldyn_loop
    mov x4, x6
    b .Ldyn_loop

.Ldyn_done:
    cbz x3, .Lreloc_done
    cbz x4, .Lreloc_done
    add x4, x3, x4                  // rela_end = rela_va + rela_sz
.Lreloc_loop:
    cmp x3, x4
    b.hs .Lreloc_done
    ldr x5, [x3, #0]                // r_offset
    ldr x6, [x3, #8]                // r_info
    ldr x7, [x3, #16]               // r_addend
    add x3, x3, #24
    and x6, x6, #0xFFFFFFFF         // r_type = ELF64_R_TYPE(r_info)
    cmp x6, #1027                   // R_AARCH64_RELATIVE
    b.ne .Lreloc_loop
    add x8, x21, x5                 // target = base + r_offset
    add x9, x21, x7                 // value  = base + r_addend (idempotent)
    str x9, [x8]
    b .Lreloc_loop

.Lreloc_done:
    // 2. Zero .bss [__bss_start, __bss_end) (16-byte aligned in switch_nso.ld)
    adr x0, __mod0_start
    ldrsw x1, [x0, #8]              // bss_start_offset
    ldrsw x2, [x0, #12]             // bss_end_offset
    add x3, x0, x1
    add x4, x0, x2
.Lbss_loop:
    cmp x3, x4
    b.hs .Lbss_done
    str xzr, [x3], #8
    b .Lbss_loop

.Lbss_done:
    // 3. Invoke main(x0=arg, x1=main_thread_handle)
    mov x0, x19
    mov x1, x20
    bl main

    // Preserve main's return value in callee-saved X19 AND keep it in X0 entering svcExitProcess
    mov x19, x0
    svc #0x07                       // svcExitProcess
.Lexit_hang:
    b .Lexit_hang
    .cfi_endproc
.size _start, . - _start

// =============================================================================
// Minimal freestanding memset / memcpy / memcmp (weak so interposition can hook)
// =============================================================================
.section .text, "ax", %progbits

.balign 16
.weak memset
.type memset, %function
memset:
    .cfi_startproc
    mov x3, x0
    cbz x2, .Lmemset_done
.Lmemset_loop:
    strb w1, [x3], #1
    subs x2, x2, #1
    b.ne .Lmemset_loop
.Lmemset_done:
    ret
    .cfi_endproc
.size memset, . - memset

.balign 16
.weak memcpy
.type memcpy, %function
memcpy:
    .cfi_startproc
    mov x3, x0
    cbz x2, .Lmemcpy_done
.Lmemcpy_loop:
    ldrb w4, [x1], #1
    strb w4, [x3], #1
    subs x2, x2, #1
    b.ne .Lmemcpy_loop
.Lmemcpy_done:
    ret
    .cfi_endproc
.size memcpy, . - memcpy

.balign 16
.weak memcmp
.type memcmp, %function
memcmp:
    .cfi_startproc
    cbz x2, .Lmemcmp_eq
.Lmemcmp_loop:
    ldrb w3, [x0], #1
    ldrb w4, [x1], #1
    subs w5, w3, w4
    b.ne .Lmemcmp_ne
    subs x2, x2, #1
    b.ne .Lmemcmp_loop
.Lmemcmp_eq:
    mov w0, #0
    ret
.Lmemcmp_ne:
    mov w0, w5
    ret
    .cfi_endproc
.size memcmp, . - memcmp
