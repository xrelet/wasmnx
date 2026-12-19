#include "runtime/ipc/ipc_message.hpp"

#include <algorithm>
#include <cstring>

namespace wasmnx::runtime {

namespace {

template <typename T>
T LoadLE(const u8* p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <typename T>
void StoreLE(u8* p, const T& v) {
    std::memcpy(p, &v, sizeof(T));
}

IpcBufferDesc DecodeStaticDescriptor(u64 raw) {
    // Matches HipcStaticDescriptor:
    // Address = ((((raw >> 2) & 0x70) | ((raw >> 12) & 0xf)) << 32) | (raw >> 32)
    u64 addr_lo = raw >> 32;
    u64 addr_hi = (((raw >> 2) & 0x70ULL) | ((raw >> 12) & 0xFULL)) << 32;
    u64 size = (raw >> 16) & 0xFFFFULL;
    u32 idx = static_cast<u32>(raw & 0x3Fu);
    return IpcBufferDesc{addr_hi | addr_lo, size, idx};
}

u64 EncodeStaticDescriptor(const IpcBufferDesc& d) {
    u64 raw = static_cast<u64>(d.flags_or_index & 0xFu) | ((d.size & 0xFFFFULL) << 16);
    raw |= (d.address & 0xFFFFFFFFULL) << 32;
    raw |= (d.address >> 20) & 0xF000ULL;
    raw |= (d.address >> 30) & 0x01C0ULL;  // bits 36..38 into bits 6..8
    return raw;
}

IpcBufferDesc DecodeBufferDescriptor(const u8* p) {
    u32 size_lo = LoadLE<u32>(p + 0);
    u32 addr_lo = LoadLE<u32>(p + 4);
    u32 word2   = LoadLE<u32>(p + 8);
    u64 addr = static_cast<u64>(addr_lo) |
               ((static_cast<u64>(word2) << 4) & 0xF00000000ULL) |
               ((static_cast<u64>(word2) << 34) & 0x7000000000ULL);
    u64 size = static_cast<u64>(size_lo) |
               ((static_cast<u64>(word2) << 8) & 0xF00000000ULL);
    u32 mode = word2 & 3u;
    return IpcBufferDesc{addr, size, mode};
}

void EncodeBufferDescriptor(u8* p, const IpcBufferDesc& d) {
    u32 size_lo = static_cast<u32>(d.size);
    u32 addr_lo = static_cast<u32>(d.address);
    u32 word2 = (d.flags_or_index & 3u) |
                (static_cast<u32>(d.address >> 34) & 0x1Cu) |
                (static_cast<u32>(d.size >> 32) << 24) |
                (static_cast<u32>(d.address >> 4) & 0xF0000000u);
    StoreLE(p + 0, size_lo);
    StoreLE(p + 4, addr_lo);
    StoreLE(p + 8, word2);
}

IpcBufferDesc DecodeReceiveListEntry(const u8* p) {
    u32 addr_lo = LoadLE<u32>(p + 0);
    u32 word1   = LoadLE<u32>(p + 4);
    u64 addr = static_cast<u64>(addr_lo) | (static_cast<u64>(word1 & 0xFFFFu) << 32);
    u64 size = static_cast<u64>(word1 >> 16);
    return IpcBufferDesc{addr, size, 0};
}

void EncodeReceiveListEntry(u8* p, const IpcBufferDesc& d) {
    u32 addr_lo = static_cast<u32>(d.address);
    u32 word1 = static_cast<u32>((d.address >> 32) & 0xFFFFu) |
                static_cast<u32>((d.size & 0xFFFFu) << 16);
    StoreLE(p + 0, addr_lo);
    StoreLE(p + 4, word1);
}

inline std::size_t AlignUp(std::size_t v, std::size_t a) {
    return (v + a - 1) & ~(a - 1);
}

}  // namespace

Result ParsedIpcRequest::Parse(const u8* buf, std::size_t buf_size, bool session_is_domain,
                               u64 caller_pid, ParsedIpcRequest& out) {
    out = {};
    if (!buf || buf_size < 8) return sf_result::kInvalidCmifInHeader;

    u32 word0 = LoadLE<u32>(buf + 0);
    u32 word1 = LoadLE<u32>(buf + 4);

    u16 raw_type = static_cast<u16>(word0 & 0xFFFFu);
    out.type = static_cast<IpcCommandType>(raw_type);
    u32 x_count = (word0 >> 16) & 0xFu;
    u32 a_count = (word0 >> 20) & 0xFu;
    u32 b_count = (word0 >> 24) & 0xFu;
    u32 w_count = (word0 >> 28) & 0xFu;

    u32 data_words = word1 & 0x3FFu;
    u32 c_mode = (word1 >> 10) & 0xFu;
    bool has_special = ((word1 >> 31) & 1u) != 0;

    u32 c_count = 0;
    if (c_mode == 2) c_count = 1;
    else if (c_mode > 2) c_count = c_mode - 2;

    std::size_t off = 8;

    if (has_special) {
        if (off + 4 > buf_size) return sf_result::kInvalidCmifInHeader;
        u32 spec = LoadLE<u32>(buf + off);
        off += 4;
        out.has_pid = (spec & 1u) != 0;
        u32 copy_cnt = (spec >> 1) & 0xFu;
        u32 move_cnt = (spec >> 5) & 0xFu;

        if (out.has_pid) {
            if (off + 8 > buf_size) return sf_result::kInvalidCmifInHeader;
            // Horizon kernel overwrites the PID field with the caller's real PID
            out.pid = caller_pid;
            off += 8;
        }
        if (off + (copy_cnt + move_cnt) * 4 > buf_size) return sf_result::kInvalidCmifInHeader;
        out.copy_handles.resize(copy_cnt);
        for (u32 i = 0; i < copy_cnt; ++i) {
            out.copy_handles[i] = LoadLE<Handle>(buf + off);
            off += 4;
        }
        out.move_handles.resize(move_cnt);
        for (u32 i = 0; i < move_cnt; ++i) {
            out.move_handles[i] = LoadLE<Handle>(buf + off);
            off += 4;
        }
    }

    if (off + x_count * 8 + (a_count + b_count + w_count) * 12 > buf_size) {
        return sf_result::kInvalidCmifInHeader;
    }

    out.send_statics.resize(x_count);
    for (u32 i = 0; i < x_count; ++i) {
        out.send_statics[i] = DecodeStaticDescriptor(LoadLE<u64>(buf + off));
        off += 8;
    }
    out.send_buffers.resize(a_count);
    for (u32 i = 0; i < a_count; ++i) {
        out.send_buffers[i] = DecodeBufferDescriptor(buf + off);
        off += 12;
    }
    out.recv_buffers.resize(b_count);
    for (u32 i = 0; i < b_count; ++i) {
        out.recv_buffers[i] = DecodeBufferDescriptor(buf + off);
        off += 12;
    }
    out.exch_buffers.resize(w_count);
    for (u32 i = 0; i < w_count; ++i) {
        out.exch_buffers[i] = DecodeBufferDescriptor(buf + off);
        off += 12;
    }

    std::size_t raw_start = off;
    std::size_t raw_bytes = static_cast<std::size_t>(data_words) * 4;
    if (raw_start + raw_bytes > buf_size) return sf_result::kInvalidCmifInHeader;
    std::size_t raw_end = raw_start + raw_bytes;

    // Parse C receive list immediately after data_words
    std::size_t c_off = raw_end;
    if (c_count > 0 && c_off + c_count * 8 <= buf_size) {
        out.recv_statics.resize(c_count);
        for (u32 i = 0; i < c_count; ++i) {
            out.recv_statics[i] = DecodeReceiveListEntry(buf + c_off);
            c_off += 8;
        }
    }

    // Close commands
    if (out.type == IpcCommandType::Close || out.type == IpcCommandType::TipcCloseSession) {
        out.is_close = true;
        out.is_tipc = (out.type == IpcCommandType::TipcCloseSession);
        return svc_result::kSuccess;
    }

    // TIPC commands (type >= 16)
    if (raw_type >= static_cast<u16>(IpcCommandType::TipcMethodIdOffset)) {
        out.is_tipc = true;
        out.command_id = raw_type - static_cast<u16>(IpcCommandType::TipcMethodIdOffset);
        out.raw_data.assign(buf + raw_start, buf + raw_end);
        return svc_result::kSuccess;
    }

    // CMIF Request / Control
    out.is_control = (out.type == IpcCommandType::Control ||
                      out.type == IpcCommandType::ControlWithContext ||
                      out.type == IpcCommandType::LegacyControl);
    out.is_domain = session_is_domain && !out.is_control;

    std::size_t cmif_off = AlignUp(raw_start, 16);
    if (cmif_off > raw_end) return sf_result::kInvalidCmifInHeader;

    std::size_t payload_limit = raw_end;
    if (out.is_domain) {
        if (cmif_off + 16 > raw_end) return sf_result::kInvalidCmifInHeader;
        out.domain_type = static_cast<CmifDomainRequestType>(buf[cmif_off + 0]);
        u8 in_obj_count = buf[cmif_off + 1];
        u16 domain_data_size = LoadLE<u16>(buf + cmif_off + 2);
        out.domain_object_id = LoadLE<u32>(buf + cmif_off + 4);
        out.token = LoadLE<u32>(buf + cmif_off + 12);
        cmif_off += 16;

        if (out.domain_type == CmifDomainRequestType::Close) {
            return svc_result::kSuccess;
        }
        if (out.domain_type != CmifDomainRequestType::SendMessage) {
            return sf_result::kInvalidCmifInHeader;
        }
        std::size_t obj_list_off = cmif_off + domain_data_size;
        if (obj_list_off <= raw_end) {
            payload_limit = obj_list_off;
            std::size_t aligned_obj = AlignUp(obj_list_off, 4);
            if (in_obj_count > 0 && aligned_obj + static_cast<std::size_t>(in_obj_count) * 4 <= raw_end) {
                out.in_object_ids.resize(in_obj_count);
                for (u8 i = 0; i < in_obj_count; ++i) {
                    out.in_object_ids[i] = LoadLE<u32>(buf + aligned_obj + i * 4);
                }
            }
        }
    }

    if (cmif_off + 16 > payload_limit) return sf_result::kInvalidCmifInHeader;
    u32 magic = LoadLE<u32>(buf + cmif_off + 0);
    if (magic != kCmifInMagic) return sf_result::kInvalidCmifInHeader;
    out.version = LoadLE<u32>(buf + cmif_off + 4);
    out.command_id = LoadLE<u32>(buf + cmif_off + 8);
    if (!out.is_domain) {
        out.token = LoadLE<u32>(buf + cmif_off + 12);
    }
    cmif_off += 16;

    out.raw_data.assign(buf + cmif_off, buf + payload_limit);
    return svc_result::kSuccess;
}

Result BuiltIpcResponse::Serialize(u8* buf, std::size_t buf_size, bool is_domain, bool is_tipc, bool is_control) const {
    if (!buf || buf_size < 0x20) return svc_result::kMessageTooLarge;
    std::memset(buf, 0, buf_size);

    const bool domain_out = is_domain && !is_control && !is_tipc;
    const bool has_special = !copy_handles.empty() || !move_handles.empty();

    std::size_t hdr_bytes = 8;
    if (has_special) {
        hdr_bytes += 4 + (copy_handles.size() + move_handles.size()) * 4;
    }

    if (is_tipc) {
        std::size_t body_bytes = 4 + raw_data.size();
        std::size_t data_words = (body_bytes + 3) / 4;
        if (hdr_bytes + data_words * 4 > buf_size) return svc_result::kMessageTooLarge;

        u32 word0 = 0;
        u32 word1 = static_cast<u32>(data_words & 0x3FFu) | (has_special ? (1u << 31) : 0u);
        StoreLE(buf + 0, word0);
        StoreLE(buf + 4, word1);

        std::size_t off = 8;
        if (has_special) {
            u32 spec = static_cast<u32>((copy_handles.size() & 0xFu) << 1) |
                       static_cast<u32>((move_handles.size() & 0xFu) << 5);
            StoreLE(buf + off, spec);
            off += 4;
            for (Handle h : copy_handles) { StoreLE(buf + off, h); off += 4; }
            for (Handle h : move_handles) { StoreLE(buf + off, h); off += 4; }
        }
        StoreLE(buf + off, result.raw);
        if (!raw_data.empty()) {
            std::memcpy(buf + off + 4, raw_data.data(), raw_data.size());
        }
        return svc_result::kSuccess;
    }

    // CMIF response
    std::size_t aligned_off = AlignUp(hdr_bytes, 16);
    std::size_t pad_before = aligned_off - hdr_bytes;
    std::size_t cmif_body_bytes = (domain_out ? 16 : 0) + 16 + raw_data.size();
    std::size_t obj_bytes = domain_out ? (out_object_ids.size() * 4) : 0;
    // Standard Horizon reserves 16 bytes of pre+post padding around aligned CMIF body
    std::size_t total_raw_bytes = AlignUp(pad_before + cmif_body_bytes + obj_bytes, 4);
    if (total_raw_bytes < 16 + cmif_body_bytes + obj_bytes) {
        total_raw_bytes = AlignUp(16 + cmif_body_bytes + obj_bytes, 4);
    }
    std::size_t data_words = total_raw_bytes / 4;
    if (hdr_bytes + data_words * 4 > buf_size) return svc_result::kMessageTooLarge;

    u32 word0 = 0;
    u32 word1 = static_cast<u32>(data_words & 0x3FFu) | (has_special ? (1u << 31) : 0u);
    StoreLE(buf + 0, word0);
    StoreLE(buf + 4, word1);

    std::size_t off = 8;
    if (has_special) {
        u32 spec = static_cast<u32>((copy_handles.size() & 0xFu) << 1) |
                   static_cast<u32>((move_handles.size() & 0xFu) << 5);
        StoreLE(buf + off, spec);
        off += 4;
        for (Handle h : copy_handles) { StoreLE(buf + off, h); off += 4; }
        for (Handle h : move_handles) { StoreLE(buf + off, h); off += 4; }
    }

    off = aligned_off;
    if (domain_out) {
        StoreLE(buf + off + 0, static_cast<u32>(out_object_ids.size()));
        StoreLE(buf + off + 4, 0u);
        StoreLE(buf + off + 8, 0u);
        StoreLE(buf + off + 12, 0u);
        off += 16;
    }

    StoreLE(buf + off + 0, kCmifOutMagic);
    StoreLE(buf + off + 4, 0u);
    StoreLE(buf + off + 8, result.raw);
    StoreLE(buf + off + 12, 0u);
    off += 16;

    if (!raw_data.empty()) {
        std::memcpy(buf + off, raw_data.data(), raw_data.size());
        off += raw_data.size();
    }

    if (domain_out && !out_object_ids.empty()) {
        for (u32 oid : out_object_ids) {
            StoreLE(buf + off, oid);
            off += 4;
        }
    }

    return svc_result::kSuccess;
}

bool IpcRequestBuilder::Build(u8* dst, std::size_t dst_size) const {
    if (!dst || dst_size < 0x20) return false;
    std::memset(dst, 0, dst_size);

    const bool has_special = send_pid_ || !copy_handles_.empty() || !move_handles_.empty();
    const bool domain_in = is_domain_ && !is_control_ && !is_tipc_;

    std::size_t off = 8;
    if (has_special) {
        off += 4;
        if (send_pid_) off += 8;
        off += (copy_handles_.size() + move_handles_.size()) * 4;
    }
    off += send_statics_.size() * 8;
    off += (send_buffers_.size() + recv_buffers_.size()) * 12;

    std::size_t raw_start = off;
    std::size_t data_words = 0;

    if (is_tipc_) {
        data_words = (payload_.size() + 3) / 4;
    } else if (domain_in && domain_close_) {
        std::size_t aligned = AlignUp(raw_start, 16);
        data_words = ((aligned - raw_start) + 16 + 3) / 4;
    } else {
        std::size_t aligned = AlignUp(raw_start, 16);
        std::size_t body_bytes = (domain_in ? 16 : 0) + 16 + payload_.size() +
                                 (domain_in ? in_domain_objs_.size() * 4 : 0);
        data_words = AlignUp((aligned - raw_start) + body_bytes, 4) / 4;
    }

    std::size_t total_end = raw_start + data_words * 4 + recv_statics_.size() * 8;
    if (total_end > dst_size) return false;

    u16 type = 0;
    if (is_tipc_) {
        type = static_cast<u16>(static_cast<u16>(IpcCommandType::TipcMethodIdOffset) + cmd_id_);
    } else if (is_control_) {
        type = static_cast<u16>(IpcCommandType::Control);
    } else {
        type = static_cast<u16>(IpcCommandType::Request);
    }

    u32 c_mode = 0;
    if (!recv_statics_.empty()) {
        c_mode = static_cast<u32>(recv_statics_.size() + 2);
    }

    u32 word0 = static_cast<u32>(type) |
                (static_cast<u32>(send_statics_.size() & 0xFu) << 16) |
                (static_cast<u32>(send_buffers_.size() & 0xFu) << 20) |
                (static_cast<u32>(recv_buffers_.size() & 0xFu) << 24);
    u32 word1 = static_cast<u32>(data_words & 0x3FFu) |
                ((c_mode & 0xFu) << 10) |
                (has_special ? (1u << 31) : 0u);

    StoreLE(dst + 0, word0);
    StoreLE(dst + 4, word1);

    std::size_t cur = 8;
    if (has_special) {
        u32 spec = (send_pid_ ? 1u : 0u) |
                   (static_cast<u32>(copy_handles_.size() & 0xFu) << 1) |
                   (static_cast<u32>(move_handles_.size() & 0xFu) << 5);
        StoreLE(dst + cur, spec);
        cur += 4;
        if (send_pid_) cur += 8;
        for (Handle h : copy_handles_) { StoreLE(dst + cur, h); cur += 4; }
        for (Handle h : move_handles_) { StoreLE(dst + cur, h); cur += 4; }
    }
    for (const auto& x : send_statics_) { StoreLE(dst + cur, EncodeStaticDescriptor(x)); cur += 8; }
    for (const auto& a : send_buffers_) { EncodeBufferDescriptor(dst + cur, a); cur += 12; }
    for (const auto& b : recv_buffers_) { EncodeBufferDescriptor(dst + cur, b); cur += 12; }

    if (is_tipc_) {
        if (!payload_.empty()) std::memcpy(dst + cur, payload_.data(), payload_.size());
    } else {
        std::size_t cmif = AlignUp(cur, 16);
        if (domain_in) {
            if (domain_close_) {
                dst[cmif + 0] = static_cast<u8>(CmifDomainRequestType::Close);
                dst[cmif + 1] = 0;
                StoreLE<u16>(dst + cmif + 2, 0);
                StoreLE<u32>(dst + cmif + 4, domain_obj_id_);
            } else {
                dst[cmif + 0] = static_cast<u8>(CmifDomainRequestType::SendMessage);
                dst[cmif + 1] = static_cast<u8>(in_domain_objs_.size());
                StoreLE<u16>(dst + cmif + 2, static_cast<u16>(16 + payload_.size()));
                StoreLE<u32>(dst + cmif + 4, domain_obj_id_);
                cmif += 16;
                StoreLE(dst + cmif + 0, kCmifInMagic);
                StoreLE(dst + cmif + 4, 0u);
                StoreLE(dst + cmif + 8, cmd_id_);
                StoreLE(dst + cmif + 12, 0u);
                cmif += 16;
                if (!payload_.empty()) {
                    std::memcpy(dst + cmif, payload_.data(), payload_.size());
                    cmif += payload_.size();
                }
                cmif = AlignUp(cmif, 4);
                for (u32 oid : in_domain_objs_) { StoreLE(dst + cmif, oid); cmif += 4; }
            }
        } else {
            StoreLE(dst + cmif + 0, kCmifInMagic);
            StoreLE(dst + cmif + 4, 0u);
            StoreLE(dst + cmif + 8, cmd_id_);
            StoreLE(dst + cmif + 12, 0u);
            cmif += 16;
            if (!payload_.empty()) {
                std::memcpy(dst + cmif, payload_.data(), payload_.size());
            }
        }
    }

    std::size_t c_off = raw_start + data_words * 4;
    for (const auto& c : recv_statics_) {
        EncodeReceiveListEntry(dst + c_off, c);
        c_off += 8;
    }
    return true;
}

bool ParsedIpcResponse::Parse(const u8* buf, std::size_t buf_size, bool is_domain, bool is_tipc,
                              ParsedIpcResponse& out) {
    out = {};
    if (!buf || buf_size < 8) return false;

    u32 word0 = LoadLE<u32>(buf + 0);
    u32 word1 = LoadLE<u32>(buf + 4);
    u32 x_count = (word0 >> 16) & 0xFu;
    u32 a_count = (word0 >> 20) & 0xFu;
    u32 b_count = (word0 >> 24) & 0xFu;
    u32 w_count = (word0 >> 28) & 0xFu;
    u32 data_words = word1 & 0x3FFu;
    bool has_special = ((word1 >> 31) & 1u) != 0;

    std::size_t off = 8;
    if (has_special) {
        if (off + 4 > buf_size) return false;
        u32 spec = LoadLE<u32>(buf + off);
        off += 4;
        if (spec & 1u) off += 8;
        u32 copy_cnt = (spec >> 1) & 0xFu;
        u32 move_cnt = (spec >> 5) & 0xFu;
        if (off + (copy_cnt + move_cnt) * 4 > buf_size) return false;
        out.copy_handles.resize(copy_cnt);
        for (u32 i = 0; i < copy_cnt; ++i) { out.copy_handles[i] = LoadLE<Handle>(buf + off); off += 4; }
        out.move_handles.resize(move_cnt);
        for (u32 i = 0; i < move_cnt; ++i) { out.move_handles[i] = LoadLE<Handle>(buf + off); off += 4; }
    }
    off += x_count * 8 + (a_count + b_count + w_count) * 12;
    std::size_t raw_end = off + static_cast<std::size_t>(data_words) * 4;
    if (raw_end > buf_size) return false;

    if (is_tipc) {
        if (off + 4 > raw_end) return false;
        out.result = Result{LoadLE<u32>(buf + off)};
        out.raw_data.assign(buf + off + 4, buf + raw_end);
        return true;
    }

    std::size_t cmif = AlignUp(off, 16);
    u32 out_obj_cnt = 0;
    if (is_domain) {
        if (cmif + 16 > raw_end) return false;
        out_obj_cnt = LoadLE<u32>(buf + cmif);
        cmif += 16;
    }
    if (cmif + 16 > raw_end) return false;
    u32 magic = LoadLE<u32>(buf + cmif);
    if (magic != kCmifOutMagic) return false;
    out.result = Result{LoadLE<u32>(buf + cmif + 8)};
    cmif += 16;

    out.raw_data.assign(buf + cmif, buf + raw_end);
    // Note: in domain mode, caller knows exact payload size, or if payload is empty out_object_ids start at cmif
    if (is_domain && out_obj_cnt > 0 && cmif + out_obj_cnt * 4 <= raw_end) {
        // Also populate out_object_ids from the beginning of raw_data when no scalar payload precedes them,
        // or callers can read at payload_size offset. Store trailing/exact count helper:
        out.out_object_ids.resize(out_obj_cnt);
        for (u32 i = 0; i < out_obj_cnt; ++i) {
            out.out_object_ids[i] = LoadLE<u32>(buf + cmif + i * 4);
        }
    }
    return true;
}

}  // namespace wasmnx::runtime
