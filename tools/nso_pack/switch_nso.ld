OUTPUT_FORMAT("elf64-littleaarch64")
OUTPUT_ARCH(aarch64)
ENTRY(_start)

PHDRS
{
    text    PT_LOAD    FLAGS(5); /* PF_R | PF_X */
    ro      PT_LOAD    FLAGS(4); /* PF_R */
    data    PT_LOAD    FLAGS(6); /* PF_R | PF_W */
    dynamic PT_DYNAMIC FLAGS(6); /* PF_R | PF_W */
    note    PT_NOTE    FLAGS(4); /* PF_R */
}

SECTIONS
{
    . = 0x0;

    /* ===================================================================== */
    /* Segment 0: .text (RX, starts at VA 0x0 with Switch entry + MOD0)      */
    /* ===================================================================== */
    .text 0x0 : {
        HIDDEN(__text_start = .);
        KEEP(*(.text.crt0))
        *(.text .text.*)
        *(.plt .plt.*)
        *(.init .fini)
        . = ALIGN(16);
        HIDDEN(__text_end = .);
    } :text

    /* ===================================================================== */
    /* Segment 1: .ro (R, page-aligned, holds .rodata/.dynsym/.dynstr/.rela) */
    /* ===================================================================== */
    . = ALIGN(0x1000);
    HIDDEN(__ro_start = .);

    .rodata : {
        *(.rodata .rodata.*)
    } :ro

    .hash : {
        *(.hash)
    } :ro

    .gnu.hash : {
        *(.gnu.hash)
    } :ro

    .dynsym : {
        *(.dynsym)
    } :ro

    .dynstr : {
        *(.dynstr)
    } :ro

    .rela.dyn : {
        *(.rela.dyn .rela.init .rela.text .rela.rodata .rela.data .rela.got .rela.bss)
    } :ro

    .rela.plt : {
        *(.rela.plt)
    } :ro

    .eh_frame_hdr : {
        HIDDEN(__eh_frame_hdr_start = .);
        *(.eh_frame_hdr)
        HIDDEN(__eh_frame_hdr_end = .);
    } :ro

    .eh_frame : {
        KEEP(*(.eh_frame))
    } :ro

    .note.gnu.build-id : {
        *(.note.gnu.build-id)
    } :ro :note

    . = ALIGN(16);
    HIDDEN(__ro_end = .);

    /* ===================================================================== */
    /* Segment 2: .data + .bss (RW, page-aligned)                            */
    /* ===================================================================== */
    . = ALIGN(0x1000);
    HIDDEN(__data_start = .);

    .init_array ALIGN(8) : {
        HIDDEN(__init_array_start = .);
        KEEP(*(.init_array .init_array.*))
        HIDDEN(__init_array_end = .);
    } :data

    .fini_array ALIGN(8) : {
        HIDDEN(__fini_array_start = .);
        KEEP(*(.fini_array .fini_array.*))
        HIDDEN(__fini_array_end = .);
    } :data

    .dynamic ALIGN(8) : {
        HIDDEN(__dynamic_start = .);
        *(.dynamic)
    } :data :dynamic

    .data.rel.ro ALIGN(8) : {
        *(.data.rel.ro .data.rel.ro.*)
    } :data

    .got ALIGN(8) : {
        *(.got .got.*)
    } :data

    .got.plt ALIGN(8) : {
        *(.got.plt)
    } :data

    .data ALIGN(8) : {
        *(.data .data.*)
    } :data

    . = ALIGN(16);
    HIDDEN(__data_end = .);

    .bss ALIGN(16) (NOLOAD) : {
        HIDDEN(__bss_start = .);
        *(.bss .bss.* COMMON)
        . = ALIGN(16);
        HIDDEN(__nx_module_runtime = .);
        . += 0xD0;
        . = ALIGN(16);
        HIDDEN(__bss_end = .);
    } :data

    /DISCARD/ : {
        *(.comment)
        *(.note.ABI-tag)
        *(.ARM.attributes)
        *(.aarch64.attributes)
    }
}
