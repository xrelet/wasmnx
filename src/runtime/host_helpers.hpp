#pragma once

#include "common/abi.hpp"
#include "common/types.hpp"

namespace wasmnx::runtime {

class GuestMemory;

// HostImport::FpHelper implementation backed by Dynarmic::FP & Dynarmic::Common::Crypto::CRC32
u64 FpHelper(abi::CpuContext* ctx, u32 op, u64 a, u64 b, u64 c);

// HostImport::VecHelper implementation. op is an abi::VecHelperOp.
void VecHelper(abi::CpuContext* ctx, u32 op, u32 rd, u32 rn, u32 rm, u32 imm);

// HostImport::GetCntpct (19.2 MHz Switch CNTPCT_EL0 counter)
u64 GetCntpct();

// HostImport::DataCacheOp (DC ZVA zeroes 64-byte cache line; other DC ops are no-ops)
void DataCacheOp(GuestMemory& mem, abi::CpuContext* ctx, VAddr va, u32 op);

}  // namespace wasmnx::runtime
