#include "runtime/services/services.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "common/abi.hpp"
#include "runtime/fs/crypto.hpp"
#include "runtime/fs/nsp.hpp"

namespace wasmnx::runtime {

namespace {

constexpr u32 kNroMagic = 0x304F524Eu;  // "NRO0"
constexpr u32 kNraMagic = 0x3041524Eu;  // "NRA0"
constexpr u32 kNrrMagic = 0x3052524Eu;  // "NRR0"
constexpr u32 kLz4FrameMagic = 0x184D2204u;

constexpr u32 kNroFlagAlignedHeader = 1u << 0;
constexpr u32 kNroFlagCompress      = 1u << 1;

constexpr u64 kRoGuardPagesBytes = 4ULL * abi::kPageSize;  // 0x4000 guard on each side
constexpr std::size_t kMaxNroInfos = 0x100;
constexpr std::size_t kMaxNrrInfos = 0x100;

struct NroHeader {
    u32 entrypoint_insn;
    u32 mod0_offset;
    u8 rocrt_reserved[8];
    u32 magic;
    u32 version;
    u32 size;
    u32 flags;
    u32 text_offset;
    u32 text_size;
    u32 ro_offset;
    u32 ro_size;
    u32 data_offset;
    u32 data_size;
    u32 bss_size;
    u32 additional_header_offset;
    u8 module_id[0x20];
    u32 dso_handle_offset;
    u32 reserved_64;
    u32 embedded_offset;
    u32 embedded_size;
    u32 dynstr_offset;
    u32 dynstr_size;
    u32 dynsym_offset;
    u32 dynsym_size;
};
static_assert(sizeof(NroHeader) == 0x80);

struct AdditionalNroHeader {
    u32 magic;
    u32 reserved_04[3];
    u32 compressed_size;
    u32 reserved_14;
    u32 hash_size;
    u32 hash_offset;
    u8 reserved_20[0x40];
    u8 hash[0x20];
};
static_assert(sizeof(AdditionalNroHeader) == 0x80);

struct NrrHeader {
    u32 magic;
    u8 reserved_04[0x334];
    u32 size;
    u8 nrr_kind;
    u8 reserved_33d[3];
    u32 hashes_offset;
    u32 num_hashes;
    u8 reserved_348[8];
};
static_assert(sizeof(NrrHeader) == 0x350);

bool IsPageAligned(u64 v) {
    return (v & abi::kPageMask) == 0;
}

u64 AlignUpPage(u64 v) {
    return (v + abi::kPageMask) & ~abi::kPageMask;
}

bool DecompressLz4Frame(std::span<const u8> src, std::span<u8> dst) {
    if (src.size() < 7) return false;
    u32 magic = 0;
    std::memcpy(&magic, src.data(), 4);
    if (magic != kLz4FrameMagic) return false;

    const u8 flg = src[4];
    if ((flg >> 6) != 0x01u) return false;  // Version bits must be 01
    const bool has_block_checksum   = (flg & 0x10u) != 0;
    const bool has_content_size     = (flg & 0x08u) != 0;
    const bool has_content_checksum = (flg & 0x04u) != 0;
    const bool has_dict_id          = (flg & 0x01u) != 0;
    (void)has_content_checksum;

    std::size_t pos = 6;  // Skip magic(4) + FLG(1) + BD(1)
    if (has_content_size) pos += 8;
    if (has_dict_id) pos += 4;
    pos += 1;  // Header checksum (HC)
    if (pos > src.size()) return false;

    std::size_t out_pos = 0;
    while (pos + 4 <= src.size()) {
        u32 blk_hdr = 0;
        std::memcpy(&blk_hdr, src.data() + pos, 4);
        pos += 4;
        if (blk_hdr == 0) {
            return out_pos == dst.size();
        }
        const bool uncompressed = (blk_hdr & 0x80000000u) != 0;
        const std::size_t blk_sz = static_cast<std::size_t>(blk_hdr & 0x7FFFFFFFu);
        if (pos + blk_sz > src.size()) return false;

        if (uncompressed) {
            if (out_pos + blk_sz > dst.size()) return false;
            if (blk_sz > 0) {
                std::memcpy(dst.data() + out_pos, src.data() + pos, blk_sz);
            }
            out_pos += blk_sz;
        } else {
            std::size_t written = 0;
            if (!fs::DecompressLz4BlockPartial(src.data() + pos, blk_sz,
                                               dst.data() + out_pos, dst.size() - out_pos,
                                               written)) {
                return false;
            }
            out_pos += written;
        }
        pos += blk_sz;
        if (has_block_checksum) {
            if (pos + 4 > src.size()) return false;
            pos += 4;
        }
    }
    return false;
}

struct RegisteredNrr {
    VAddr address = 0;
    u64 size = 0;
    u8 nrr_kind = 0;
    std::vector<fs::Sha256Digest> hashes;
};

struct LoadedNroRecord {
    VAddr base_va = 0;
    VAddr nro_heap_address = 0;
    u64 nro_heap_size = 0;
    VAddr bss_heap_address = 0;
    u64 bss_heap_size = 0;
    u64 code_size = 0;
    u64 rw_size = 0;
    bool is_compress = false;
    std::array<u8, 0x20> module_id{};
};

struct RoSharedState {
    std::mutex mutex;
    std::vector<RegisteredNrr> nrrs;
    std::vector<LoadedNroRecord> nros;
};

class RoService final : public IService {
public:
    RoService(const char* name, u8 nrr_kind, HorizonServices& services,
              std::shared_ptr<RoSharedState> state)
        : name_(name), nrr_kind_(nrr_kind), services_(services), state_(std::move(state)) {}

    ~RoService() override {
        // Horizon RO semantics: closing a session unregisters NRRs registered by this session,
        // while leaving loaded NROs mapped until explicitly unloaded.
        if (!state_ || session_nrr_addrs_.empty()) return;
        std::lock_guard lock(state_->mutex);
        for (VAddr addr : session_nrr_addrs_) {
            auto it = std::find_if(state_->nrrs.begin(), state_->nrrs.end(),
                                   [addr](const RegisteredNrr& r) { return r.address == addr; });
            if (it != state_->nrrs.end()) {
                state_->nrrs.erase(it);
            }
        }
    }

    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // MapManualLoadModuleMemory (LoadNro)
                return HandleMapManualLoadModuleMemory(ctx);
            case 1:  // UnmapManualLoadModuleMemory (UnloadNro)
                return HandleUnmapManualLoadModuleMemory(ctx);
            case 2:  // RegisterModuleInfo (LoadNrr)
                return HandleRegisterModuleInfo(ctx, false);
            case 3:  // UnregisterModuleInfo (UnloadNrr)
                return HandleUnregisterModuleInfo(ctx);
            case 4:  // RegisterProcessHandle (Initialize)
                return HandleRegisterProcessHandle(ctx);
            case 10:  // RegisterModuleInfoWithUserProcessHandle (LoadNrrEx, 7.0.0+)
                return HandleRegisterModuleInfo(ctx, true);
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    Result HandleRegisterProcessHandle(IpcContext& ctx) {
        if (ctx.req.copy_handles.empty()) {
            return ro_result::kInvalidProcess;
        }
        const Handle proc_handle = ctx.req.copy_handles[0];
        auto obj = ctx.kernel.ResolveHandle(nullptr, proc_handle);
        if (!obj || obj->Type() != KObjectType::Process) {
            return ro_result::kInvalidProcess;
        }
        initialized_ = true;
        return svc_result::kSuccess;
    }

    Result HandleRegisterModuleInfo(IpcContext& ctx, bool with_process_handle) {
        if (!initialized_) return ro_result::kInvalidProcess;
        if (with_process_handle) {
            if (ctx.req.copy_handles.empty()) return ro_result::kInvalidProcess;
            auto obj = ctx.kernel.ResolveHandle(nullptr, ctx.req.copy_handles[0]);
            if (!obj || obj->Type() != KObjectType::Process) {
                return ro_result::kInvalidProcess;
            }
        }
        // CMIF ClientProcessId occupies raw_data[0x00..0x07]
        const VAddr nrr_address = ctx.req.ReadArgOr<u64>(0x08, 0);
        const u64 nrr_size = ctx.req.ReadArgOr<u64>(0x10, 0);
        if (!IsPageAligned(nrr_address)) return ro_result::kInvalidAddress;
        if (nrr_size == 0 || !IsPageAligned(nrr_size) || nrr_size < sizeof(NrrHeader)) {
            return ro_result::kInvalidSize;
        }

        NrrHeader hdr{};
        if (!ctx.kernel.Memory().ReadBytes(nrr_address, &hdr, sizeof(hdr))) {
            return ro_result::kInvalidAddress;
        }
        if (hdr.magic != kNrrMagic) {
            return ro_result::kInvalidNrr;
        }
        if (hdr.size > nrr_size || hdr.hashes_offset < sizeof(NrrHeader) ||
            static_cast<u64>(hdr.hashes_offset) + static_cast<u64>(hdr.num_hashes) * 32ULL > nrr_size) {
            return ro_result::kInvalidNrr;
        }

        std::vector<fs::Sha256Digest> hashes;
        if (hdr.num_hashes > 0 && hdr.num_hashes <= 0x4000) {
            hashes.resize(hdr.num_hashes);
            if (!ctx.kernel.Memory().ReadBytes(nrr_address + hdr.hashes_offset,
                                               hashes.data(), hashes.size() * 32ULL)) {
                return ro_result::kInvalidAddress;
            }
        }

        std::lock_guard lock(state_->mutex);
        if (state_->nrrs.size() >= kMaxNrrInfos) {
            return ro_result::kTooManyNrr;
        }
        state_->nrrs.push_back(RegisteredNrr{nrr_address, nrr_size, nrr_kind_, std::move(hashes)});
        session_nrr_addrs_.push_back(nrr_address);
        if (ctx.kernel.TraceIpcEnabled()) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "[%s] RegisterModuleInfo addr=0x%llx size=0x%llx hashes=%u",
                          name_, static_cast<unsigned long long>(nrr_address),
                          static_cast<unsigned long long>(nrr_size), hdr.num_hashes);
            ctx.kernel.AppendLog(buf);
        }
        return svc_result::kSuccess;
    }

    Result HandleUnregisterModuleInfo(IpcContext& ctx) {
        if (!initialized_) return ro_result::kInvalidProcess;
        const VAddr nrr_address = ctx.req.ReadArgOr<u64>(0x08, 0);
        if (!IsPageAligned(nrr_address)) return ro_result::kInvalidAddress;

        std::lock_guard lock(state_->mutex);
        auto it = std::find_if(state_->nrrs.begin(), state_->nrrs.end(),
                               [nrr_address](const RegisteredNrr& r) { return r.address == nrr_address; });
        if (it == state_->nrrs.end()) {
            return ro_result::kNotRegistered;
        }
        state_->nrrs.erase(it);
        auto sit = std::find(session_nrr_addrs_.begin(), session_nrr_addrs_.end(), nrr_address);
        if (sit != session_nrr_addrs_.end()) session_nrr_addrs_.erase(sit);
        return svc_result::kSuccess;
    }

    Result HandleMapManualLoadModuleMemory(IpcContext& ctx) {
        if (!initialized_) return ro_result::kInvalidProcess;
        // CMIF ClientProcessId occupies raw_data[0x00..0x07]
        const VAddr nro_address = ctx.req.ReadArgOr<u64>(0x08, 0);
        const u64 nro_size = ctx.req.ReadArgOr<u64>(0x10, 0);
        const VAddr bss_address = ctx.req.ReadArgOr<u64>(0x18, 0);
        const u64 bss_size = ctx.req.ReadArgOr<u64>(0x20, 0);

        if (!IsPageAligned(nro_address) || (bss_size != 0 && !IsPageAligned(bss_address))) {
            return ro_result::kInvalidAddress;
        }
        if (nro_size == 0 || !IsPageAligned(nro_size) || !IsPageAligned(bss_size)) {
            return ro_result::kInvalidSize;
        }
        if (nro_size + bss_size < nro_size || nro_size + bss_size > abi::kCodeRegionSize) {
            return ro_result::kInvalidSize;
        }
        const u64 total_size = nro_size + bss_size;

        std::lock_guard lock(state_->mutex);
        if (state_->nros.size() >= kMaxNroInfos) {
            return ro_result::kTooManyNro;
        }

        GuestMemory& mem = ctx.kernel.Memory();

        // Deterministic first-fit VA allocation with guard pages on both sides so AOT caches
        // keyed by (module_id, base_va) hit 100% across relaunches.
        VAddr alloc_va = 0;
        const u64 guarded_size = total_size + 2ULL * kRoGuardPagesBytes;
        Result fr = mem.FindFreeRange(abi::kCodeRegionBase, abi::kCodeRegionSize,
                                      guarded_size, abi::kPageSize, alloc_va);
        if (fr.IsFailure()) {
            return ro_result::kOutOfAddressSpace;
        }
        const VAddr base_va = alloc_va + kRoGuardPagesBytes;

        Result mr = mem.MapCodeMemory(base_va, nro_address, nro_size);
        if (mr.IsFailure()) {
            return ro_result::kInvalidAddress;
        }
        bool mapped_bss = false;
        if (bss_size > 0) {
            mr = mem.MapCodeMemory(base_va + nro_size, bss_address, bss_size);
            if (mr.IsFailure()) {
                mem.UnmapCodeMemory(base_va, nro_address, nro_size);
                return ro_result::kInvalidAddress;
            }
            mapped_bss = true;
        }

        auto rollback = [&]() {
            if (mapped_bss) {
                mem.UnmapCodeMemory(base_va + nro_size, bss_address, bss_size);
            }
            mem.UnmapCodeMemory(base_va, nro_address, nro_size);
        };

        NroHeader hdr{};
        if (!mem.ReadBytes(base_va, &hdr, sizeof(hdr)) || hdr.magic != kNroMagic) {
            rollback();
            return ro_result::kInvalidNro;
        }

        const bool aligned_header = (hdr.flags & kNroFlagAlignedHeader) != 0;
        const bool is_compress = (hdr.flags & kNroFlagCompress) != 0;

        if (hdr.size != nro_size ||
            hdr.text_offset != 0 ||
            !IsPageAligned(hdr.text_size) ||
            !IsPageAligned(hdr.ro_size) ||
            !IsPageAligned(hdr.data_size) ||
            !IsPageAligned(hdr.bss_size) ||
            hdr.text_size == 0 ||
            hdr.ro_offset != hdr.text_size ||
            hdr.data_offset != hdr.ro_offset + hdr.ro_size) {
            rollback();
            return ro_result::kInvalidNro;
        }
        if (aligned_header && hdr.text_size <= abi::kPageSize) {
            rollback();
            return ro_result::kInvalidNro;
        }

        const u64 image_end = static_cast<u64>(hdr.data_offset) + hdr.data_size;
        if (is_compress) {
            if (!aligned_header || hdr.additional_header_offset != sizeof(NroHeader)) {
                rollback();
                return ro_result::kInvalidNro;
            }
            if (image_end < nro_size) {
                rollback();
                return ro_result::kInvalidNro;
            }
            const u64 expected_bss = static_cast<u64>(hdr.bss_size) + (image_end - nro_size);
            if (bss_size != expected_bss) {
                rollback();
                return ro_result::kInvalidBssSize;
            }
        } else {
            if (image_end != nro_size || hdr.bss_size != bss_size) {
                rollback();
                return ro_result::kInvalidNro;
            }
        }

        std::array<u8, 0x20> module_id{};
        std::memcpy(module_id.data(), hdr.module_id, module_id.size());
        for (const auto& existing : state_->nros) {
            if (existing.module_id == module_id) {
                rollback();
                return ro_result::kAlreadyLoaded;
            }
        }

        if (is_compress) {
            AdditionalNroHeader add_hdr{};
            if (!mem.ReadBytes(base_va + hdr.additional_header_offset, &add_hdr, sizeof(add_hdr)) ||
                add_hdr.magic != kNraMagic ||
                add_hdr.compressed_size <= abi::kPageSize ||
                AlignUpPage(add_hdr.compressed_size) != nro_size ||
                add_hdr.hash_size != 0x20u ||
                add_hdr.hash_offset != 0xE0u) {
                rollback();
                return ro_result::kInvalidNro;
            }
            const std::size_t comp_len = add_hdr.compressed_size - abi::kPageSize;
            const std::size_t decomp_len = static_cast<std::size_t>(image_end - abi::kPageSize);
            std::vector<u8> comp_buf(comp_len);
            if (!mem.ReadBytes(base_va + abi::kPageSize, comp_buf.data(), comp_len)) {
                rollback();
                return ro_result::kInvalidNro;
            }
            std::vector<u8> decomp_buf(decomp_len);
            if (!DecompressLz4Frame(comp_buf, decomp_buf)) {
                rollback();
                return ro_result::kInvalidNro;
            }
            const fs::Sha256Digest actual_hash = fs::Sha256::Hash(decomp_buf.data(), decomp_buf.size());
            if (std::memcmp(actual_hash.data(), add_hdr.hash, 0x20) != 0) {
                rollback();
                return ro_result::kInvalidNro;
            }
            if (!mem.WriteBytes(base_va + abi::kPageSize, decomp_buf.data(), decomp_buf.size())) {
                rollback();
                return ro_result::kInternalError;
            }
            if (total_size > image_end) {
                mem.ZeroBytes(base_va + image_end, total_size - image_end);
            }
        } else if (bss_size > 0) {
            mem.ZeroBytes(base_va + nro_size, bss_size);
        }

        // Snapshot contiguous uncompressed NRO0 [0 .. data_offset + data_size) for the recompiler.
        HorizonServices::DynamicNroModuleInfo mod_info{};
        mod_info.base_va = base_va;
        mod_info.total_size = total_size;
        mod_info.text_offset = aligned_header ? abi::kPageSize : 0;
        mod_info.text_size = hdr.text_size - mod_info.text_offset;
        mod_info.ro_offset = hdr.ro_offset;
        mod_info.ro_size = hdr.ro_size;
        mod_info.data_offset = hdr.data_offset;
        mod_info.data_size = hdr.data_size;
        mod_info.bss_size = hdr.bss_size;
        mod_info.aligned_header = aligned_header;
        mod_info.module_id = module_id;
        mod_info.raw_nro_bytes.resize(static_cast<std::size_t>(image_end));
        if (!mem.ReadBytes(base_va, mod_info.raw_nro_bytes.data(), image_end)) {
            rollback();
            return ro_result::kInternalError;
        }
        if (is_compress && mod_info.raw_nro_bytes.size() >= sizeof(NroHeader)) {
            // Normalize header in snapshot so downstream ParseNro sees clean uncompressed NRO0.
            const u32 flat_size = static_cast<u32>(image_end);
            const u32 flat_flags = hdr.flags & ~kNroFlagCompress;
            std::memcpy(mod_info.raw_nro_bytes.data() + 0x18, &flat_size, sizeof(flat_size));
            std::memcpy(mod_info.raw_nro_bytes.data() + 0x1C, &flat_flags, sizeof(flat_flags));
        }

        // Apply final Horizon AliasCode / AliasCodeData segment permissions.
        if (aligned_header) {
            mem.SetCodeMemoryPermission(base_va, abi::kPageSize, MemoryPermission::Read);
            mem.SetCodeMemoryPermission(base_va + abi::kPageSize, hdr.text_size - abi::kPageSize,
                                        MemoryPermission::ReadExecute);
        } else {
            mem.SetCodeMemoryPermission(base_va, hdr.text_size, MemoryPermission::ReadExecute);
        }
        if (hdr.ro_size > 0) {
            mem.SetCodeMemoryPermission(base_va + hdr.ro_offset, hdr.ro_size, MemoryPermission::Read);
        }
        if (total_size > hdr.data_offset) {
            mem.SetCodeMemoryPermission(base_va + hdr.data_offset, total_size - hdr.data_offset,
                                        MemoryPermission::ReadWrite);
        }

        state_->nros.push_back(LoadedNroRecord{
            base_va,
            nro_address,
            nro_size,
            bss_address,
            bss_size,
            hdr.ro_offset + hdr.ro_size,
            total_size - hdr.data_offset,
            is_compress,
            module_id,
        });

        if (ctx.kernel.TraceIpcEnabled()) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "[%s] MapManualLoadModuleMemory -> base=0x%llx text=0x%x ro=0x%x data=0x%x bss=0x%x flags=0x%x",
                          name_, static_cast<unsigned long long>(base_va),
                          hdr.text_size, hdr.ro_size, hdr.data_size, hdr.bss_size, hdr.flags);
            ctx.kernel.AppendLog(buf);
        }

        services_.NotifyRoModuleLoaded(std::move(mod_info));
        ctx.resp.Push<u64>(base_va);
        return svc_result::kSuccess;
    }

    Result HandleUnmapManualLoadModuleMemory(IpcContext& ctx) {
        if (!initialized_) return ro_result::kInvalidProcess;
        const VAddr base_va = ctx.req.ReadArgOr<u64>(0x08, 0);
        if (!IsPageAligned(base_va)) return ro_result::kInvalidAddress;

        LoadedNroRecord rec{};
        {
            std::lock_guard lock(state_->mutex);
            auto it = std::find_if(state_->nros.begin(), state_->nros.end(),
                                   [base_va](const LoadedNroRecord& r) { return r.base_va == base_va; });
            if (it == state_->nros.end()) {
                return ro_result::kNotLoaded;
            }
            rec = *it;
            state_->nros.erase(it);
        }

        const u64 total_size = rec.nro_heap_size + rec.bss_heap_size;
        services_.NotifyRoModuleUnloaded(rec.base_va, total_size);

        GuestMemory& mem = ctx.kernel.Memory();
        if (rec.is_compress && rec.code_size > abi::kPageSize) {
            mem.SetCodeMemoryPermission(rec.base_va + abi::kPageSize,
                                        rec.code_size - abi::kPageSize,
                                        MemoryPermission::ReadWrite);
            mem.ZeroBytes(rec.base_va + abi::kPageSize, rec.code_size - abi::kPageSize);
        }

        if (rec.bss_heap_size > 0) {
            mem.UnmapCodeMemory(rec.base_va + rec.nro_heap_size,
                                rec.bss_heap_address, rec.bss_heap_size);
        }
        mem.UnmapCodeMemory(rec.base_va, rec.nro_heap_address, rec.nro_heap_size);

        if (ctx.kernel.TraceIpcEnabled()) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "[%s] UnmapManualLoadModuleMemory base=0x%llx size=0x%llx",
                          name_, static_cast<unsigned long long>(rec.base_va),
                          static_cast<unsigned long long>(total_size));
            ctx.kernel.AppendLog(buf);
        }
        return svc_result::kSuccess;
    }

    const char* name_;
    u8 nrr_kind_ = 0;
    HorizonServices& services_;
    std::shared_ptr<RoSharedState> state_;
    bool initialized_ = false;
    std::vector<VAddr> session_nrr_addrs_;
};

class RoDmntService final : public IService {
public:
    explicit RoDmntService(std::shared_ptr<RoSharedState> state) : state_(std::move(state)) {}
    const char* Name() const override { return "ro:dmnt"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetProcessModuleInfo(u64 pid) -> (u32 count, OutBuffer<ModuleInfo>)
                struct ModuleInfo {
                    u64 base_va;
                    u64 size;
                };
                std::lock_guard lock(state_->mutex);
                const u64 cap = ctx.OutBufferSize(0) / sizeof(ModuleInfo);
                const std::size_t count = static_cast<std::size_t>(
                    std::min<u64>(cap, state_->nros.size()));
                std::vector<ModuleInfo> out(count);
                for (std::size_t i = 0; i < count; ++i) {
                    out[i].base_va = state_->nros[i].base_va;
                    out[i].size = state_->nros[i].nro_heap_size + state_->nros[i].bss_heap_size;
                }
                if (!out.empty()) {
                    ctx.WriteOutBuffer(out.data(), out.size() * sizeof(ModuleInfo), 0);
                }
                ctx.resp.Push<u32>(static_cast<u32>(count));
                return svc_result::kSuccess;
            }
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    std::shared_ptr<RoSharedState> state_;
};

}  // namespace

void RegisterRoServices(HorizonKernel& kernel, HorizonServices& services) {
    auto shared = std::make_shared<RoSharedState>();
    kernel.RegisterService("ldr:ro", [&services, shared]() {
        return std::make_shared<RoService>("ldr:ro", 0u, services, shared);
    });
    kernel.RegisterService("ro:1", [&services, shared]() {
        return std::make_shared<RoService>("ro:1", 1u, services, shared);
    });
    if (services.AllowSystemAppletServices()) {
        kernel.RegisterService("ro:dmnt", [shared]() {
            return std::make_shared<RoDmntService>(shared);
        });
    }
}

}  // namespace wasmnx::runtime
