// 02_memory_alias.c - Progressive AArch64 Guest NSO Test #2
// Exercises:
//   - svcGetInfo(AliasRegionAddress, AliasRegionSize, HeapRegionAddress, HeapRegionSize)
//   - svcSetHeapSize (2 MiB Horizon heap granularity)
//   - svcMapMemory (true physical page aliasing into AliasRegion)
//   - Cross-page read/write verification through both Alias VA and Heap VA
//   - svcQueryMemory verification of Alias, Locked Heap, and Free regions
//   - svcUnmapMemory cleanup & post-unmap data retention verification

#include "switch_min.h"

static uint64_t fail_step(uint64_t step, Result rc) {
    char msg[64] = "02_memory_alias: FAIL step=0x0000000000000000 rc=0x00000000\n";
    char hstep[17], hrc[17];
    fmt_hex64(hstep, step);
    fmt_hex64(hrc, (uint64_t)rc);
    for (int i = 0; i < 16; ++i) {
        msg[29 + i] = hstep[i];
    }
    for (int i = 0; i < 8; ++i) {
        msg[51 + i] = hrc[8 + i];
    }
    debug_puts(msg);
    return (step << 32) | (uint64_t)(rc ? rc : 1u);
}

uint64_t main(uint64_t arg0, uint64_t arg1) {
    (void)arg0;
    (void)arg1;

    uint64_t alias_base = 0, alias_size = 0;
    uint64_t heap_region = 0, heap_region_size = 0;
    Result rc;

    rc = svcGetInfo(&alias_base, InfoType_AliasRegionAddress, CUR_PROCESS_HANDLE, 0);
    if (R_FAILED(rc) || alias_base == 0) return fail_step(1, rc);

    rc = svcGetInfo(&alias_size, InfoType_AliasRegionSize, CUR_PROCESS_HANDLE, 0);
    if (R_FAILED(rc) || alias_size < 0x100000ULL) return fail_step(2, rc);

    rc = svcGetInfo(&heap_region, InfoType_HeapRegionAddress, CUR_PROCESS_HANDLE, 0);
    if (R_FAILED(rc) || heap_region == 0) return fail_step(3, rc);

    rc = svcGetInfo(&heap_region_size, InfoType_HeapRegionSize, CUR_PROCESS_HANDLE, 0);
    if (R_FAILED(rc) || heap_region_size < 0x200000ULL) return fail_step(4, rc);

    // Grow heap by 2 MiB (Horizon heap granularity = 0x200000)
    void* heap_ptr = NULL;
    rc = svcSetHeapSize(&heap_ptr, 0x200000ULL);
    if (R_FAILED(rc) || (uint64_t)heap_ptr != heap_region) return fail_step(5, rc);

    // Map 4 pages (16 KiB) of heap into AliasRegion
    const uint64_t map_size = 0x4000ULL;
    uint64_t src_va = heap_region + 0x10000ULL;
    uint64_t alias_va = alias_base + 0x20000ULL;

    volatile uint64_t* src_words = (volatile uint64_t*)src_va;
    volatile uint64_t* alias_words = (volatile uint64_t*)alias_va;

    // Seed initial pattern via Heap VA across all 4 pages
    for (uint64_t i = 0; i < map_size / 8ULL; ++i) {
        src_words[i] = 0x1122334400000000ULL | i;
    }

    rc = svcMapMemory((void*)alias_va, (void*)src_va, map_size);
    if (R_FAILED(rc)) return fail_step(6, rc);

    // Verify Alias VA sees the exact bytes written through Heap VA
    for (uint64_t i = 0; i < map_size / 8ULL; ++i) {
        if (alias_words[i] != (0x1122334400000000ULL | i)) {
            return fail_step(7, (Result)i);
        }
    }

    // Write NEW pattern through Alias VA (including page-straddling unaligned u64 at +0xFFC)
    for (uint64_t i = 0; i < map_size / 8ULL; ++i) {
        alias_words[i] = 0xAABBCCDD00000000ULL ^ (i * 0x9E37u);
    }
    volatile uint8_t* alias_bytes = (volatile uint8_t*)alias_va;
    volatile uint8_t* src_bytes = (volatile uint8_t*)src_va;
    const uint8_t cross_magic[8] = { 0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE };
    for (int k = 0; k < 8; ++k) {
        alias_bytes[0x0FFC + k] = cross_magic[k];
    }

    // Verify Heap VA observes IDENTICAL bytes written through Alias VA!
    for (int k = 0; k < 8; ++k) {
        if (src_bytes[0x0FFC + k] != cross_magic[k]) {
            return fail_step(8, (Result)k);
        }
    }
    if (src_words[0] != 0xAABBCCDD00000000ULL ||
        src_words[513] != (0xAABBCCDD00000000ULL ^ (513ULL * 0x9E37u))) {
        return fail_step(9, 0);
    }

    // svcQueryMemory on Alias VA
    MemoryInfo mi;
    uint32_t page_info = 0xFFFFFFFFu;
    rc = svcQueryMemory(&mi, &page_info, alias_va + 0x1500ULL);
    if (R_FAILED(rc)) return fail_step(10, rc);
    if (mi.addr != alias_va || mi.size != map_size ||
        mi.type != MemType_Alias || mi.perm != Perm_Rw) {
        return fail_step(11, mi.type);
    }

    // svcQueryMemory on Heap source VA (must be Normal + Locked while aliased)
    rc = svcQueryMemory(&mi, &page_info, src_va + 0x100ULL);
    if (R_FAILED(rc)) return fail_step(12, rc);
    if (mi.type != MemType_Normal || (mi.attr & MemAttr_Locked) == 0u) {
        return fail_step(13, mi.attr);
    }

    // Unmap alias cleanly
    rc = svcUnmapMemory((void*)alias_va, (void*)src_va, map_size);
    if (R_FAILED(rc)) return fail_step(14, rc);

    // Verify Alias VA is now Free
    rc = svcQueryMemory(&mi, &page_info, alias_va);
    if (R_FAILED(rc)) return fail_step(15, rc);
    if (mi.type != MemType_Free) {
        return fail_step(16, mi.type);
    }

    // Verify Heap source VA is unlocked and still holds the aliased writes
    rc = svcQueryMemory(&mi, &page_info, src_va);
    if (R_FAILED(rc)) return fail_step(17, rc);
    if (mi.type != MemType_Normal || (mi.attr & MemAttr_Locked) != 0u) {
        return fail_step(18, mi.attr);
    }
    for (int k = 0; k < 8; ++k) {
        if (src_bytes[0x0FFC + k] != cross_magic[k]) {
            return fail_step(19, (Result)k);
        }
    }

    debug_puts("02_memory_alias: PASS\n");
    return 0;
}
