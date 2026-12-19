SECTIONS {
    . = 0x0;
    .text : { *(.text*) }
    . = ALIGN(0x1000);
    .rodata : { *(.rodata*) }
    .eh_frame : { *(.eh_frame*) }
    . = ALIGN(0x1000);
    .data : { *(.data*) }
    .bss : { *(.bss*) *(COMMON) }
}
