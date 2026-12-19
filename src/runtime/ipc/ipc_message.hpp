#pragma once

#include <cstring>
#include <vector>

#include "common/types.hpp"
#include "runtime/kernel/k_object.hpp"
#include "runtime/kernel/results.hpp"

namespace wasmnx::runtime {

inline constexpr u32 kCmifInMagic  = 0x49434653u;  // "SFCI"
inline constexpr u32 kCmifOutMagic = 0x4F434653u;  // "SFCO"

enum class IpcCommandType : u16 {
    Invalid            = 0,
    LegacyRequest      = 1,
    Close              = 2,
    LegacyControl      = 3,
    Request            = 4,
    Control            = 5,
    RequestWithContext = 6,
    ControlWithContext = 7,
    TipcCloseSession   = 15,
    TipcMethodIdOffset = 16,
};

enum class CmifDomainRequestType : u8 {
    Invalid     = 0,
    SendMessage = 1,
    Close       = 2,
};

struct IpcBufferDesc {
    VAddr address = 0;
    u64 size = 0;
    u32 flags_or_index = 0;
};

struct ParsedIpcRequest {
    IpcCommandType type = IpcCommandType::Invalid;
    bool is_tipc = false;
    bool is_control = false;
    bool is_close = false;
    bool is_domain = false;

    // Domain info (when is_domain && !is_control && !is_tipc)
    CmifDomainRequestType domain_type = CmifDomainRequestType::Invalid;
    u32 domain_object_id = 0;
    std::vector<u32> in_object_ids;

    // Command ID & optional token
    u32 command_id = 0;
    u32 version = 0;
    u32 token = 0;

    // Special header fields
    bool has_pid = false;
    u64 pid = 0;
    std::vector<Handle> copy_handles;
    std::vector<Handle> move_handles;

    // Buffer descriptors
    std::vector<IpcBufferDesc> send_statics;   // X (in pointer)
    std::vector<IpcBufferDesc> send_buffers;   // A (in map alias)
    std::vector<IpcBufferDesc> recv_buffers;   // B (out map alias)
    std::vector<IpcBufferDesc> exch_buffers;   // W (inout map alias)
    std::vector<IpcBufferDesc> recv_statics;   // C (out pointer / receive list)

    // Raw command input payload (after SFCI header for CMIF, or raw data for TIPC)
    std::vector<u8> raw_data;

    template <typename T>
    bool ReadArg(std::size_t byte_offset, T& out) const {
        if (byte_offset + sizeof(T) > raw_data.size()) return false;
        std::memcpy(&out, raw_data.data() + byte_offset, sizeof(T));
        return true;
    }

    template <typename T>
    T ReadArgOr(std::size_t byte_offset, T fallback = {}) const {
        T v = fallback;
        ReadArg(byte_offset, v);
        return v;
    }

    // Parse an incoming IPC message buffer (e.g., 0x100 bytes from TLS or user buffer)
    static Result Parse(const u8* buf, std::size_t buf_size, bool session_is_domain,
                        u64 caller_pid, ParsedIpcRequest& out);
};

struct BuiltIpcResponse {
    Result result = svc_result::kSuccess;
    std::vector<u8> raw_data;
    std::vector<Handle> copy_handles;
    std::vector<Handle> move_handles;
    std::vector<u32> out_object_ids;  // used when session is in Domain mode

    template <typename T>
    void Push(const T& val) {
        std::size_t old = raw_data.size();
        raw_data.resize(old + sizeof(T));
        std::memcpy(raw_data.data() + old, &val, sizeof(T));
    }

    void PushZero(std::size_t count) {
        raw_data.insert(raw_data.end(), count, 0);
    }

    void Align(std::size_t alignment) {
        while ((raw_data.size() % alignment) != 0) raw_data.push_back(0);
    }

    // Serialize response into guest IPC buffer
    Result Serialize(u8* buf, std::size_t buf_size, bool is_domain, bool is_tipc, bool is_control) const;
};

// Client-side helper to construct valid Horizon CMIF/Domain/TIPC requests (used by tests & internal callers)
class IpcRequestBuilder {
public:
    IpcRequestBuilder& SetCommand(u32 cmd_id) { cmd_id_ = cmd_id; return *this; }
    IpcRequestBuilder& SetControl(bool v = true) { is_control_ = v; return *this; }
    IpcRequestBuilder& SetTipc(bool v = true) { is_tipc_ = v; return *this; }
    IpcRequestBuilder& SetDomainObject(u32 obj_id) { is_domain_ = true; domain_obj_id_ = obj_id; return *this; }
    IpcRequestBuilder& SetDomainClose(u32 obj_id) {
        is_domain_ = true;
        domain_obj_id_ = obj_id;
        domain_close_ = true;
        return *this;
    }
    IpcRequestBuilder& SetSendPid(bool v = true) { send_pid_ = v; return *this; }
    IpcRequestBuilder& AddCopyHandle(Handle h) { copy_handles_.push_back(h); return *this; }
    IpcRequestBuilder& AddMoveHandle(Handle h) { move_handles_.push_back(h); return *this; }
    IpcRequestBuilder& AddSendStatic(VAddr addr, u16 size, u32 idx = 0) {
        send_statics_.push_back({addr, size, idx});
        return *this;
    }
    IpcRequestBuilder& AddSendBuffer(VAddr addr, u64 size, u32 mode = 0) {
        send_buffers_.push_back({addr, size, mode});
        return *this;
    }
    IpcRequestBuilder& AddRecvBuffer(VAddr addr, u64 size, u32 mode = 0) {
        recv_buffers_.push_back({addr, size, mode});
        return *this;
    }
    IpcRequestBuilder& AddRecvStatic(VAddr addr, u16 size) {
        recv_statics_.push_back({addr, size, 0});
        return *this;
    }
    IpcRequestBuilder& AddInDomainObject(u32 id) {
        in_domain_objs_.push_back(id);
        return *this;
    }

    template <typename T>
    IpcRequestBuilder& Push(const T& val) {
        std::size_t old = payload_.size();
        payload_.resize(old + sizeof(T));
        std::memcpy(payload_.data() + old, &val, sizeof(T));
        return *this;
    }

    bool Build(u8* dst, std::size_t dst_size) const;

private:
    u32 cmd_id_ = 0;
    bool is_control_ = false;
    bool is_tipc_ = false;
    bool is_domain_ = false;
    bool domain_close_ = false;
    u32 domain_obj_id_ = 0;
    bool send_pid_ = false;
    std::vector<Handle> copy_handles_;
    std::vector<Handle> move_handles_;
    std::vector<IpcBufferDesc> send_statics_;
    std::vector<IpcBufferDesc> send_buffers_;
    std::vector<IpcBufferDesc> recv_buffers_;
    std::vector<IpcBufferDesc> recv_statics_;
    std::vector<u32> in_domain_objs_;
    std::vector<u8> payload_;
};

// Client-side helper to parse a Horizon CMIF/Domain/TIPC response from guest TLS buffer
struct ParsedIpcResponse {
    Result result = svc_result::kSuccess;
    std::vector<Handle> copy_handles;
    std::vector<Handle> move_handles;
    std::vector<u32> out_object_ids;
    std::vector<u8> raw_data;

    template <typename T>
    bool ReadOut(std::size_t byte_offset, T& out) const {
        if (byte_offset + sizeof(T) > raw_data.size()) return false;
        std::memcpy(&out, raw_data.data() + byte_offset, sizeof(T));
        return true;
    }

    static bool Parse(const u8* buf, std::size_t buf_size, bool is_domain, bool is_tipc,
                      ParsedIpcResponse& out);
};

}  // namespace wasmnx::runtime
