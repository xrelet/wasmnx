#include <cstdio>

#include "runtime/fs/crypto.hpp"
#include "runtime/fs/nsp.hpp"
#include "runtime/host_helpers.hpp"
#include "runtime/kernel/kernel.hpp"
#include "runtime/memory.hpp"
#include "runtime/process_loader.hpp"
#include "runtime/services/services.hpp"

int main() {
    wasmnx::runtime::GuestMemory mem(16ULL * 1024 * 1024);
    wasmnx::runtime::HorizonKernel kernel(mem, 0x01009AA000FAA000ULL);
    wasmnx::runtime::HorizonServices services(kernel);

    wasmnx::runtime::Handle h = wasmnx::runtime::kInvalidHandle;
    auto r = kernel.CreateThread(wasmnx::abi::kCodeRegionBase, 0, wasmnx::abi::kStackRegionBase + 0x10000, 44, 0, h);
    if (r.IsFailure()) {
        std::printf("CreateThread failed\n");
        return 1;
    }

    auto* ctx = mem.GetCpuContext(0);
    auto crc = wasmnx::runtime::FpHelper(ctx, static_cast<wasmnx::u32>(wasmnx::abi::FpHelperOp::Crc32W), 0, 0x12345678, 0);
    auto digest = wasmnx::runtime::fs::Sha256::Hash("abc", 3);
    if (digest[0] != 0xBA || crc == 0) {
        std::printf("Crypto/FP check failed\n");
        return 2;
    }

    std::printf("WasmNX runtime WASM64 link & smoke check PASSED\n");
    return 0;
}
