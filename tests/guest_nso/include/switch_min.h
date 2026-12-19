#ifndef WASMNX_SWITCH_MIN_H
#define WASMNX_SWITCH_MIN_H

#include <stddef.h>
#include <stdint.h>

typedef uint32_t Result;
typedef uint32_t Handle;

#define INVALID_HANDLE         ((Handle)0u)
#define CUR_THREAD_HANDLE      ((Handle)0xFFFF8000u)
#define CUR_PROCESS_HANDLE     ((Handle)0xFFFF8001u)
#define HANDLE_WAIT_MASK       (0x40000000u)

#define R_SUCCEEDED(res)       ((res) == 0u)
#define R_FAILED(res)          ((res) != 0u)

// =============================================================================
// Horizon Memory Types, Permissions, Attributes & MemoryInfo (0x28 bytes)
// Matches src/runtime/memory.hpp
// =============================================================================
typedef enum {
    MemType_Free             = 0x00,
    MemType_Io               = 0x01,
    MemType_Static           = 0x02,
    MemType_Code             = 0x03,
    MemType_CodeData         = 0x04,
    MemType_Normal           = 0x05,
    MemType_Shared           = 0x06,
    MemType_Alias            = 0x07,
    MemType_AliasCode        = 0x08,
    MemType_AliasCodeData    = 0x09,
    MemType_Ipc              = 0x0A,
    MemType_Stack            = 0x0B,
    MemType_ThreadLocal      = 0x0C,
    MemType_Transfered       = 0x0D,
    MemType_Inaccessible     = 0x10,
} MemoryType;

typedef enum {
    Perm_None = 0,
    Perm_R    = 1u << 0,
    Perm_W    = 1u << 1,
    Perm_X    = 1u << 2,
    Perm_Rw   = Perm_R | Perm_W,
    Perm_Rx   = Perm_R | Perm_X,
} MemoryPermission;

typedef enum {
    MemAttr_None     = 0,
    MemAttr_Locked   = 1u << 0,
    MemAttr_IpcLock  = 1u << 1,
    MemAttr_DevShare = 1u << 2,
    MemAttr_Uncached = 1u << 3,
} MemoryAttribute;

typedef struct {
    uint64_t addr;
    uint64_t size;
    uint32_t type;
    uint32_t attr;
    uint32_t perm;
    uint32_t ipc_refcount;
    uint32_t device_refcount;
    uint32_t pad;
} MemoryInfo;

_Static_assert(sizeof(MemoryInfo) == 0x28, "MemoryInfo must be 0x28 bytes");

// =============================================================================
// Horizon svcGetInfo InfoTypes (matches src/runtime/kernel/kernel.cpp)
// =============================================================================
typedef enum {
    InfoType_CoreMask            = 0,
    InfoType_PriorityMask        = 1,
    InfoType_AliasRegionAddress  = 2,
    InfoType_AliasRegionSize     = 3,
    InfoType_HeapRegionAddress   = 4,
    InfoType_HeapRegionSize      = 5,
    InfoType_TotalMemorySize     = 6,
    InfoType_UsedMemorySize      = 7,
    InfoType_DebuggerAttached    = 8,
    InfoType_RandomEntropy       = 11,
    InfoType_AslrRegionAddress   = 12,
    InfoType_AslrRegionSize      = 13,
    InfoType_StackRegionAddress  = 14,
    InfoType_StackRegionSize     = 15,
    InfoType_ProgramId           = 18,
    InfoType_IsApplication       = 23,
    InfoType_FreeThreadCount     = 24,
    InfoType_ThreadTickCount     = 25,
    InfoType_AddressSpaceSize    = 36,
} InfoType;

// =============================================================================
// TLS Access (Horizon ThreadLocalRegion at TPIDRRO_EL0)
// =============================================================================
static inline uint8_t* get_tls(void) {
    uint8_t* tls;
    __asm__ volatile("mrs %0, tpidrro_el0" : "=r"(tls));
    return tls;
}

// Horizon kernel stores each thread's self handle at TLS + 0x110 (kernel.cpp:188)
static inline Handle get_thread_handle(void) {
    return *(const volatile uint32_t*)(get_tls() + 0x110);
}

// =============================================================================
// Inline AArch64 Horizon Supervisor Call (SVC) Wrappers
// Every register convention verified against src/runtime/kernel/kernel.cpp
// =============================================================================

static inline Result svcSetHeapSize(void** out_address, uint64_t size) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = size;
    __asm__ volatile("svc #0x01"
                     : "+r"(x0), "+r"(x1)
                     :
                     : "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    if (out_address) {
        *out_address = (void*)x1;
    }
    return (Result)x0;
}

static inline Result svcMapMemory(void* dst_addr, void* src_addr, uint64_t size) {
    register uint64_t x0 __asm__("x0") = (uint64_t)dst_addr;
    register uint64_t x1 __asm__("x1") = (uint64_t)src_addr;
    register uint64_t x2 __asm__("x2") = size;
    __asm__ volatile("svc #0x04"
                     : "+r"(x0)
                     : "r"(x1), "r"(x2)
                     : "x3", "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline Result svcUnmapMemory(void* dst_addr, void* src_addr, uint64_t size) {
    register uint64_t x0 __asm__("x0") = (uint64_t)dst_addr;
    register uint64_t x1 __asm__("x1") = (uint64_t)src_addr;
    register uint64_t x2 __asm__("x2") = size;
    __asm__ volatile("svc #0x05"
                     : "+r"(x0)
                     : "r"(x1), "r"(x2)
                     : "x3", "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline Result svcQueryMemory(MemoryInfo* meminfo_ptr, uint32_t* pageinfo, uint64_t addr) {
    register uint64_t x0 __asm__("x0") = (uint64_t)meminfo_ptr;
    register uint64_t x1 __asm__("x1") = 0;
    register uint64_t x2 __asm__("x2") = addr;
    __asm__ volatile("svc #0x06"
                     : "+r"(x0), "+r"(x1)
                     : "r"(x2)
                     : "x3", "x4", "x5", "x6", "x7", "memory");
    if (pageinfo) {
        *pageinfo = (uint32_t)x1;
    }
    return (Result)x0;
}

static inline __attribute__((noreturn)) void svcExitProcess(void) {
    __asm__ volatile("svc #0x07" ::: "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    __builtin_unreachable();
}

// Note: stack_top is the highest address of the stack (16-byte aligned, grows downward).
static inline Result svcCreateThread(Handle* out_handle, void (*entry)(void*), void* arg,
                                     void* stack_top, int32_t prio, int32_t cpuid) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = (uint64_t)entry;
    register uint64_t x2 __asm__("x2") = (uint64_t)arg;
    register uint64_t x3 __asm__("x3") = (uint64_t)stack_top;
    register uint64_t x4 __asm__("x4") = (uint64_t)(uint32_t)prio;
    register uint64_t x5 __asm__("x5") = (uint64_t)(uint32_t)cpuid;
    __asm__ volatile("svc #0x08"
                     : "+r"(x0), "+r"(x1)
                     : "r"(x2), "r"(x3), "r"(x4), "r"(x5)
                     : "x6", "x7", "memory");
    if (out_handle) {
        *out_handle = (Handle)x1;
    }
    return (Result)x0;
}

static inline Result svcStartThread(Handle handle) {
    register uint64_t x0 __asm__("x0") = (uint64_t)handle;
    __asm__ volatile("svc #0x09"
                     : "+r"(x0)
                     :
                     : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline __attribute__((noreturn)) void svcExitThread(void) {
    __asm__ volatile("svc #0x0A" ::: "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    __builtin_unreachable();
}

static inline void svcSleepThread(int64_t nano) {
    register uint64_t x0 __asm__("x0") = (uint64_t)nano;
    __asm__ volatile("svc #0x0B"
                     : "+r"(x0)
                     :
                     : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "memory");
}

static inline Result svcMapSharedMemory(Handle handle, void* addr, uint64_t size, uint32_t perm) {
    register uint64_t x0 __asm__("x0") = (uint64_t)handle;
    register uint64_t x1 __asm__("x1") = (uint64_t)addr;
    register uint64_t x2 __asm__("x2") = size;
    register uint64_t x3 __asm__("x3") = (uint64_t)perm;
    __asm__ volatile("svc #0x13"
                     : "+r"(x0)
                     : "r"(x1), "r"(x2), "r"(x3)
                     : "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline Result svcUnmapSharedMemory(Handle handle, void* addr, uint64_t size) {
    register uint64_t x0 __asm__("x0") = (uint64_t)handle;
    register uint64_t x1 __asm__("x1") = (uint64_t)addr;
    register uint64_t x2 __asm__("x2") = size;
    __asm__ volatile("svc #0x14"
                     : "+r"(x0)
                     : "r"(x1), "r"(x2)
                     : "x3", "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline Result svcCloseHandle(Handle handle) {
    register uint64_t x0 __asm__("x0") = (uint64_t)handle;
    __asm__ volatile("svc #0x16"
                     : "+r"(x0)
                     :
                     : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline Result svcWaitSynchronization(int32_t* index, const Handle* handles,
                                            int32_t handle_count, int64_t timeout) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = (uint64_t)handles;
    register uint64_t x2 __asm__("x2") = (uint64_t)(uint32_t)handle_count;
    register uint64_t x3 __asm__("x3") = (uint64_t)timeout;
    __asm__ volatile("svc #0x18"
                     : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3)
                     :
                     : "x4", "x5", "x6", "x7", "memory");
    if (index) {
        *index = (int32_t)x1;
    }
    return (Result)x0;
}

static inline Result svcArbitrateLock(Handle owner_handle, volatile uint32_t* mutex_addr, uint32_t tag) {
    register uint64_t x0 __asm__("x0") = (uint64_t)owner_handle;
    register uint64_t x1 __asm__("x1") = (uint64_t)mutex_addr;
    register uint64_t x2 __asm__("x2") = (uint64_t)tag;
    __asm__ volatile("svc #0x1A"
                     : "+r"(x0), "+r"(x1), "+r"(x2)
                     :
                     : "x3", "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline Result svcArbitrateUnlock(volatile uint32_t* mutex_addr) {
    register uint64_t x0 __asm__("x0") = (uint64_t)mutex_addr;
    __asm__ volatile("svc #0x1B"
                     : "+r"(x0)
                     :
                     : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline uint64_t svcGetSystemTick(void) {
    register uint64_t x0 __asm__("x0");
    __asm__ volatile("svc #0x1E"
                     : "=r"(x0)
                     :
                     : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    return x0;
}

static inline Result svcConnectToNamedPort(Handle* session, const char* name) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = (uint64_t)name;
    __asm__ volatile("svc #0x1F"
                     : "+r"(x0), "+r"(x1)
                     :
                     : "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    if (session) {
        *session = (Handle)x1;
    }
    return (Result)x0;
}

static inline Result svcSendSyncRequest(Handle session) {
    register uint64_t x0 __asm__("x0") = (uint64_t)session;
    __asm__ volatile("svc #0x21"
                     : "+r"(x0)
                     :
                     : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline Result svcOutputDebugString(const char* str, uint64_t size) {
    register uint64_t x0 __asm__("x0") = (uint64_t)str;
    register uint64_t x1 __asm__("x1") = size;
    __asm__ volatile("svc #0x27"
                     : "+r"(x0)
                     : "r"(x1)
                     : "x2", "x3", "x4", "x5", "x6", "x7", "memory");
    return (Result)x0;
}

static inline Result svcGetInfo(uint64_t* out, uint32_t info_type, Handle handle, uint64_t sub_type) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = (uint64_t)info_type;
    register uint64_t x2 __asm__("x2") = (uint64_t)handle;
    register uint64_t x3 __asm__("x3") = sub_type;
    __asm__ volatile("svc #0x29"
                     : "+r"(x0), "+r"(x1)
                     : "r"(x2), "r"(x3)
                     : "x4", "x5", "x6", "x7", "memory");
    if (out) {
        *out = x1;
    }
    return (Result)x0;
}

// =============================================================================
// Tiny Freestanding Debug Formatting Helpers
// =============================================================================
static inline size_t min_strlen(const char* s) {
    size_t n = 0;
    while (s[n] != '\0') {
        n++;
    }
    return n;
}

static inline void debug_puts(const char* s) {
    svcOutputDebugString(s, (uint64_t)min_strlen(s));
}

static inline void fmt_hex64(char out[17], uint64_t val) {
    static const char kHex[16] = "0123456789abcdef";
    for (int i = 0; i < 16; ++i) {
        out[i] = kHex[(val >> (60 - i * 4)) & 0xFu];
    }
    out[16] = '\0';
}

// =============================================================================
// Compact Horizon CMIF Request / Response Helpers (matches ipc_message.hpp/.cpp)
// =============================================================================
#define CMIF_IN_MAGIC  0x49434653u  /* "SFCI" */
#define CMIF_OUT_MAGIC 0x4F434653u  /* "SFCO" */

typedef struct {
    Result   result;
    uint32_t copy_handle_count;
    uint32_t move_handle_count;
    Handle   copy_handles[4];
    Handle   move_handles[4];
    const uint8_t* payload;
    size_t   payload_size;
} CmifResponse;

static inline void cmif_write_u32(uint8_t* dst, size_t off, uint32_t v) {
    dst[off + 0] = (uint8_t)(v & 0xFFu);
    dst[off + 1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[off + 2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[off + 3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t cmif_read_u32(const uint8_t* src, size_t off) {
    return (uint32_t)src[off + 0] |
           ((uint32_t)src[off + 1] << 8) |
           ((uint32_t)src[off + 2] << 16) |
           ((uint32_t)src[off + 3] << 24);
}

static inline uint64_t cmif_read_u64(const uint8_t* src, size_t off) {
    return (uint64_t)cmif_read_u32(src, off) |
           ((uint64_t)cmif_read_u32(src, off + 4) << 32);
}

// Build a standard CMIF Request (type=4) directly into the caller's TLS IPC buffer (0x100 bytes),
// invoke svcSendSyncRequest, and parse the CMIF Response ("SFCO").
static inline Result cmif_send_request(Handle session,
                                       uint32_t cmd_id,
                                       const void* in_data,
                                       size_t in_size,
                                       int send_pid,
                                       const Handle* copy_handles,
                                       uint32_t copy_count,
                                       CmifResponse* out_resp) {
    uint8_t* tls = get_tls();
    for (size_t i = 0; i < 0x100; ++i) {
        tls[i] = 0;
    }

    int has_special = (send_pid != 0) || (copy_count > 0);
    size_t off = 8;
    if (has_special) {
        off += 4;
        if (send_pid) {
            off += 8;
        }
        off += (size_t)copy_count * 4;
    }

    size_t raw_start = off;
    size_t cmif_off = (raw_start + 15u) & ~((size_t)15u);
    size_t body_bytes = (cmif_off - raw_start) + 16u + in_size;
    size_t data_words = (body_bytes + 3u) / 4u;

    uint32_t word0 = 4u;  // IpcCommandType::Request
    uint32_t word1 = ((uint32_t)data_words & 0x3FFu) | (has_special ? (1u << 31) : 0u);
    cmif_write_u32(tls, 0, word0);
    cmif_write_u32(tls, 4, word1);

    size_t cur = 8;
    if (has_special) {
        uint32_t spec = (send_pid ? 1u : 0u) | ((copy_count & 0xFu) << 1);
        cmif_write_u32(tls, cur, spec);
        cur += 4;
        if (send_pid) {
            cur += 8;
        }
        for (uint32_t i = 0; i < copy_count; ++i) {
            cmif_write_u32(tls, cur, copy_handles[i]);
            cur += 4;
        }
    }

    cmif_write_u32(tls, cmif_off + 0, CMIF_IN_MAGIC);
    cmif_write_u32(tls, cmif_off + 4, 0u);
    cmif_write_u32(tls, cmif_off + 8, cmd_id);
    cmif_write_u32(tls, cmif_off + 12, 0u);

    if (in_data && in_size > 0) {
        const uint8_t* src = (const uint8_t*)in_data;
        for (size_t i = 0; i < in_size; ++i) {
            tls[cmif_off + 16u + i] = src[i];
        }
    }

    Result rc = svcSendSyncRequest(session);
    if (R_FAILED(rc)) {
        return rc;
    }

    // Parse CMIF response in-place from TLS
    if (out_resp) {
        out_resp->result = 0;
        out_resp->copy_handle_count = 0;
        out_resp->move_handle_count = 0;
        out_resp->payload = NULL;
        out_resp->payload_size = 0;

        uint32_t rw0 = cmif_read_u32(tls, 0);
        uint32_t rw1 = cmif_read_u32(tls, 4);
        uint32_t x_cnt = (rw0 >> 16) & 0xFu;
        uint32_t a_cnt = (rw0 >> 20) & 0xFu;
        uint32_t b_cnt = (rw0 >> 24) & 0xFu;
        uint32_t w_cnt = (rw0 >> 28) & 0xFu;
        uint32_t r_data_words = rw1 & 0x3FFu;
        int r_has_spec = (rw1 >> 31) & 1u;

        size_t roff = 8;
        if (r_has_spec) {
            uint32_t spec = cmif_read_u32(tls, roff);
            roff += 4;
            if (spec & 1u) {
                roff += 8;
            }
            uint32_t c_cnt = (spec >> 1) & 0xFu;
            uint32_t m_cnt = (spec >> 5) & 0xFu;
            for (uint32_t i = 0; i < c_cnt; ++i) {
                Handle h = cmif_read_u32(tls, roff);
                roff += 4;
                if (i < 4) {
                    out_resp->copy_handles[out_resp->copy_handle_count++] = h;
                }
            }
            for (uint32_t i = 0; i < m_cnt; ++i) {
                Handle h = cmif_read_u32(tls, roff);
                roff += 4;
                if (i < 4) {
                    out_resp->move_handles[out_resp->move_handle_count++] = h;
                }
            }
        }

        roff += (size_t)x_cnt * 8u + (size_t)(a_cnt + b_cnt + w_cnt) * 12u;
        size_t raw_end = roff + (size_t)r_data_words * 4u;
        size_t rcmif = (roff + 15u) & ~((size_t)15u);
        if (rcmif + 16u > 0x100u || cmif_read_u32(tls, rcmif) != CMIF_OUT_MAGIC) {
            return 0xF601u;
        }
        out_resp->result = cmif_read_u32(tls, rcmif + 8u);
        out_resp->payload = tls + rcmif + 16u;
        out_resp->payload_size = (raw_end > rcmif + 16u) ? (raw_end - (rcmif + 16u)) : 0u;
        return out_resp->result;
    }

    return 0u;
}

static inline uint64_t sm_encode_name(const char* name) {
    uint64_t packed = 0;
    for (int i = 0; i < 8 && name[i] != '\0'; ++i) {
        packed |= ((uint64_t)(uint8_t)name[i]) << (i * 8);
    }
    return packed;
}

static inline Result sm_register_client(Handle sm_session) {
    uint64_t zero = 0;
    CmifResponse resp;
    return cmif_send_request(sm_session, 0u, &zero, sizeof(zero), 1, NULL, 0, &resp);
}

static inline Result sm_get_service(Handle sm_session, const char* name, Handle* out_service) {
    uint64_t encoded = sm_encode_name(name);
    CmifResponse resp;
    Result rc = cmif_send_request(sm_session, 1u, &encoded, sizeof(encoded), 0, NULL, 0, &resp);
    if (R_FAILED(rc)) {
        return rc;
    }
    if (resp.move_handle_count < 1) {
        return 0xE801u;
    }
    *out_service = resp.move_handles[0];
    return 0u;
}

#endif  // WASMNX_SWITCH_MIN_H
