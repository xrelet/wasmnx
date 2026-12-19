#pragma once

#include "common/abi.hpp"
#include "common/types.hpp"

namespace wasmnx::runtime {

class GuestMemory;

// Vector / Crypto helper sub-opcodes for HostImport::VecHelper
enum class VecHelperOp : u32 {
    AesEncryptRound   = 1,  // AESE: Vd = EncryptSingleRound(Vd ^ Vn)
    AesDecryptRound   = 2,  // AESD: Vd = DecryptSingleRound(Vd ^ Vn)
    AesMixColumns     = 3,  // AESMC: Vd = MixColumns(Vn)
    AesInvMixColumns  = 4,  // AESIMC: Vd = InverseMixColumns(Vn)
    Pmul64            = 5,  // PMULL (64x64 -> 128)
    Sha256H           = 6,  // SHA256H
    Sha256H2          = 7,  // SHA256H2
    Sha256Su0         = 8,  // SHA256SU0
    Sha256Su1         = 9,  // SHA256SU1
    Sha1C             = 10, // SHA1C
    Sha1P             = 11, // SHA1P
    Sha1M             = 12, // SHA1M
    Sha1H             = 13, // SHA1H
    Sha1Su0           = 14, // SHA1SU0
    Sha1Su1           = 15, // SHA1SU1
};

// HostImport::FpHelper implementation backed by Dynarmic::FP & Dynarmic::Common::Crypto::CRC32
u64 FpHelper(abi::CpuContext* ctx, u32 op, u64 a, u64 b, u64 c);

// HostImport::VecHelper implementation backed by Dynarmic::Common::Crypto::AES & SHA
void VecHelper(abi::CpuContext* ctx, u32 op, u32 rd, u32 rn, u32 rm, u32 imm);

// HostImport::GetCntpct (19.2 MHz Switch CNTPCT_EL0 counter)
u64 GetCntpct();

// HostImport::DataCacheOp (DC ZVA zeroes 64-byte cache line; other DC ops are no-ops)
void DataCacheOp(GuestMemory& mem, abi::CpuContext* ctx, VAddr va, u32 op);

}  // namespace wasmnx::runtime
