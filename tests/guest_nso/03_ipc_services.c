// 03_ipc_services.c - Progressive AArch64 Guest NSO Test #3
// Exercises:
//   - svcConnectToNamedPort("sm:")
//   - CMIF RegisterClient (cmd 0)
//   - sm: GetService (cmd 1) for "set", "time:u", "hid", "fsp-srv"
//   - set::GetLanguageCode (cmd 0)
//   - time:u::GetSharedMemoryNativeHandle (cmd 20) & GetStandardUserSystemClock -> GetCurrentTime
//   - hid::CreateAppletResource (cmd 0) -> IAppletResource::GetSharedMemoryHandle (cmd 0)
//     + svcMapSharedMemory / verify HID ring header / svcUnmapSharedMemory
//   - fsp-srv::SetCurrentProcess (cmd 1), IsSdCardAccessible (cmd 631), GetFreeSpaceSizeForSaveData (cmd 612)

#include "switch_min.h"

static uint64_t fail_ipc(uint64_t step, Result rc) {
    char msg[64] = "03_ipc_services: FAIL step=0x0000000000000000 rc=0x00000000\n";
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

    Result rc;
    CmifResponse resp;

    // 1. Connect to sm: and RegisterClient
    Handle sm_h = INVALID_HANDLE;
    rc = svcConnectToNamedPort(&sm_h, "sm:");
    if (R_FAILED(rc) || sm_h == INVALID_HANDLE) return fail_ipc(1, rc);

    rc = sm_register_client(sm_h);
    if (R_FAILED(rc)) return fail_ipc(2, rc);

    // 2. Service "set" -> GetLanguageCode (cmd 0)
    Handle set_h = INVALID_HANDLE;
    rc = sm_get_service(sm_h, "set", &set_h);
    if (R_FAILED(rc) || set_h == INVALID_HANDLE) return fail_ipc(3, rc);

    rc = cmif_send_request(set_h, 0u, NULL, 0, 0, NULL, 0, &resp);
    if (R_FAILED(rc) || resp.payload_size < 8u) return fail_ipc(4, rc);
    uint64_t lang_code = cmif_read_u64(resp.payload, 0);
    if (lang_code == 0u) return fail_ipc(5, 0);

    // 3. Service "time:u" -> GetSharedMemoryNativeHandle (cmd 20) + UserSystemClock::GetCurrentTime
    Handle time_h = INVALID_HANDLE;
    rc = sm_get_service(sm_h, "time:u", &time_h);
    if (R_FAILED(rc) || time_h == INVALID_HANDLE) return fail_ipc(6, rc);

    rc = cmif_send_request(time_h, 20u, NULL, 0, 0, NULL, 0, &resp);
    if (R_FAILED(rc) || resp.copy_handle_count < 1u) return fail_ipc(7, rc);
    Handle time_shmem_h = resp.copy_handles[0];

    rc = cmif_send_request(time_h, 0u, NULL, 0, 0, NULL, 0, &resp);
    if (R_FAILED(rc) || resp.move_handle_count < 1u) return fail_ipc(8, rc);
    Handle sys_clk_h = resp.move_handles[0];

    rc = cmif_send_request(sys_clk_h, 0u, NULL, 0, 0, NULL, 0, &resp);
    if (R_FAILED(rc) || resp.payload_size < 8u) return fail_ipc(9, rc);
    int64_t posix_now = (int64_t)cmif_read_u64(resp.payload, 0);
    if (posix_now <= 0) return fail_ipc(10, 0);

    // 4. Service "hid" -> CreateAppletResource (cmd 0) -> GetSharedMemoryHandle (cmd 0)
    Handle hid_h = INVALID_HANDLE;
    rc = sm_get_service(sm_h, "hid", &hid_h);
    if (R_FAILED(rc) || hid_h == INVALID_HANDLE) return fail_ipc(11, rc);

    uint64_t aruid = 0x80ULL;
    rc = cmif_send_request(hid_h, 0u, &aruid, sizeof(aruid), 1, NULL, 0, &resp);
    if (R_FAILED(rc) || resp.move_handle_count < 1u) return fail_ipc(12, rc);
    Handle applet_res_h = resp.move_handles[0];

    rc = cmif_send_request(applet_res_h, 0u, NULL, 0, 0, NULL, 0, &resp);
    if (R_FAILED(rc) || resp.copy_handle_count < 1u) return fail_ipc(13, rc);
    Handle hid_shmem_h = resp.copy_handles[0];

    // Map HID SharedMemory (0x40000 bytes) into AliasRegion and verify Player 1 ring header
    uint64_t alias_base = 0;
    rc = svcGetInfo(&alias_base, InfoType_AliasRegionAddress, CUR_PROCESS_HANDLE, 0);
    if (R_FAILED(rc) || alias_base == 0) return fail_ipc(14, rc);

    void* hid_map_va = (void*)(alias_base + 0x100000ULL);
    rc = svcMapSharedMemory(hid_shmem_h, hid_map_va, 0x40000ULL, Perm_R);
    if (R_FAILED(rc)) return fail_ipc(15, rc);

    // Player 1 FullKey ring at +0x9A00 + 0x28: HidRingLifoHeader.buffer_count at +0x08 == 17
    const volatile uint64_t* hid_ring_hdr = (const volatile uint64_t*)((uint64_t)hid_map_va + 0x9A28ULL);
    if (hid_ring_hdr[1] != 17ULL) {
        svcUnmapSharedMemory(hid_shmem_h, hid_map_va, 0x40000ULL);
        return fail_ipc(16, (Result)hid_ring_hdr[1]);
    }
    rc = svcUnmapSharedMemory(hid_shmem_h, hid_map_va, 0x40000ULL);
    if (R_FAILED(rc)) return fail_ipc(17, rc);

    // 5. Service "fsp-srv" -> SetCurrentProcess (cmd 1), IsSdCardAccessible (cmd 631), FreeSpace (cmd 612)
    Handle fsp_h = INVALID_HANDLE;
    rc = sm_get_service(sm_h, "fsp-srv", &fsp_h);
    if (R_FAILED(rc) || fsp_h == INVALID_HANDLE) return fail_ipc(18, rc);

    uint64_t pid_pad = 0;
    rc = cmif_send_request(fsp_h, 1u, &pid_pad, sizeof(pid_pad), 1, NULL, 0, &resp);
    if (R_FAILED(rc)) return fail_ipc(19, rc);

    rc = cmif_send_request(fsp_h, 631u, NULL, 0, 0, NULL, 0, &resp);
    if (R_FAILED(rc) || resp.payload_size < 1u || resp.payload[0] == 0u) return fail_ipc(20, rc);

    rc = cmif_send_request(fsp_h, 612u, NULL, 0, 0, NULL, 0, &resp);
    if (R_FAILED(rc) || resp.payload_size < 8u) return fail_ipc(21, rc);
    int64_t free_space = (int64_t)cmif_read_u64(resp.payload, 0);
    if (free_space <= 0) return fail_ipc(22, 0);

    // Cleanly close all acquired handles
    svcCloseHandle(fsp_h);
    svcCloseHandle(hid_shmem_h);
    svcCloseHandle(applet_res_h);
    svcCloseHandle(hid_h);
    svcCloseHandle(sys_clk_h);
    svcCloseHandle(time_shmem_h);
    svcCloseHandle(time_h);
    svcCloseHandle(set_h);
    svcCloseHandle(sm_h);

    debug_puts("03_ipc_services: PASS\n");
    return 0;
}
