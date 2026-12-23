#include "runtime/ldn/ldn_service.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <vector>

#include "runtime/kernel/kernel.hpp"
#include "runtime/kernel/results.hpp"
#include "runtime/ldn/virtual_network.hpp"

namespace wasmnx::runtime::ldn {

namespace {

constexpr i64 kScanWindowNs = 250'000'000;      // time hosts get to answer a scan
constexpr i64 kConnectTimeoutNs = 5'000'000'000;  // matches the real ldn connect timeout

template <typename T>
T ReadRaw(const IpcContext& ctx, std::size_t offset) {
    T value{};
    const auto& raw = ctx.req.raw_data;
    if (offset + sizeof(T) <= raw.size()) std::memcpy(&value, raw.data() + offset, sizeof(T));
    return value;
}

void WriteClamped(const IpcContext& ctx, const void* data, std::size_t size, std::size_t idx) {
    const u64 cap = ctx.OutAutoBufferSize(idx);
    if (cap == 0) return;
    ctx.WriteOutAutoBuffer(data, static_cast<std::size_t>(std::min<u64>(cap, size)), idx);
}

Result GetSecurityParameter(const VirtualNetwork& net, IpcContext& ctx) {
    NetworkInfo info{};
    const Result r = net.LdnGetNetworkInfo(info);
    if (r.IsFailure()) return r;
    SecurityParameter param{};
    std::memcpy(param.data, info.ldn.security_parameter, sizeof(param.data));
    param.session_id = info.network_id.session_id;
    ctx.resp.Push(param);
    return svc_result::kSuccess;
}

Result GetNetworkConfig(const VirtualNetwork& net, IpcContext& ctx) {
    NetworkInfo info{};
    const Result r = net.LdnGetNetworkInfo(info);
    if (r.IsFailure()) return r;
    NetworkConfig config{};
    config.intent_id = info.network_id.intent_id;
    config.channel = info.common.channel;
    config.node_count_max = info.ldn.node_count_max;
    config.local_communication_version = static_cast<u16>(info.ldn.nodes[0].local_communication_version);
    ctx.resp.Push(config);
    return svc_result::kSuccess;
}

// Shared read-only commands (0..5) of the user, system and monitor interfaces.
bool HandleCommonQuery(VirtualNetwork& net, IpcContext& ctx, Result& out) {
    switch (ctx.req.command_id) {
        case 0:  // GetState
            ctx.resp.Push<u32>(static_cast<u32>(net.LdnState()));
            out = svc_result::kSuccess;
            return true;
        case 1: {  // GetNetworkInfo
            NetworkInfo info{};
            out = net.LdnGetNetworkInfo(info);
            if (out.IsSuccess()) WriteClamped(ctx, &info, sizeof(info), 0);
            return true;
        }
        case 2:  // GetIpv4Address
            ctx.resp.Push<u32>(net.LocalIp());
            ctx.resp.Push<u32>(net.Netmask());
            out = svc_result::kSuccess;
            return true;
        case 3:  // GetDisconnectReason
            ctx.resp.Push<i16>(static_cast<i16>(net.LdnDisconnectReason()));
            ctx.resp.PushZero(2);
            out = svc_result::kSuccess;
            return true;
        case 4:  // GetSecurityParameter
            out = GetSecurityParameter(net, ctx);
            return true;
        case 5:  // GetNetworkConfig
            out = GetNetworkConfig(net, ctx);
            return true;
        default:
            return false;
    }
}

// Queries are polled every frame; only commands that change something are logged.
void LogCommand(IpcContext& ctx, const VirtualNetwork& net, Result r) {
    const u32 cmd = ctx.req.command_id;
    // The lobby rescans by cycling OpenStation/CloseStation/Scan, so those are skipped as well.
    if (cmd <= 5 || cmd == 100 || cmd == 101 || cmd == 102 || cmd == 300 || cmd == 301) return;
    if (ctx.deferral && ctx.deferral->requested) return;
    char buf[128];
    std::snprintf(buf, sizeof(buf), "[ldn] cmd %u -> 0x%X (state %u)", cmd, r.raw,
                  static_cast<unsigned>(net.LdnState()));
    ctx.kernel.AppendLog(buf);
}

class LocalCommunicationService final : public IService {
public:
    explicit LocalCommunicationService(const char* name)
        : name_(name),
          is_system_(std::string_view(name) == "ISystemLocalCommunicationService"),
          state_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        VirtualNetwork& net = NetworkFor(ctx.kernel);
        const Result r = Dispatch(ctx, net);
        LogCommand(ctx, net, r);
        return r;
    }

private:
    Result Dispatch(IpcContext& ctx, VirtualNetwork& net) {
        if (!listening_) {
            net.AddStateListener(state_event_.writable);
            listening_ = true;
        }
        Result common{};
        if (HandleCommonQuery(net, ctx, common)) return common;

        switch (ctx.req.command_id) {
            case 100:  // AttachStateChangeEvent
                return ctx.PushCopyHandle(state_event_.readable);
            case 101: {  // GetNetworkInfoLatestUpdate
                NetworkInfo info{};
                NodeLatestUpdate updates[kNodeCountMax]{};
                const std::size_t want = std::min<std::size_t>(
                    kNodeCountMax, static_cast<std::size_t>(ctx.OutAutoBufferSize(1) / sizeof(NodeLatestUpdate)));
                const Result r = net.LdnGetNetworkInfoLatestUpdate(info, std::span(updates, want));
                if (r.IsFailure()) return r;
                WriteClamped(ctx, &info, sizeof(info), 0);
                if (want > 0) WriteClamped(ctx, updates, want * sizeof(NodeLatestUpdate), 1);
                return svc_result::kSuccess;
            }
            case 102:  // Scan
            case 103:  // ScanPrivate
                return Scan(net, ctx);
            case 104:  // SetWirelessControllerRestriction
            case 106:  // SetProtocol
                return svc_result::kSuccess;
            case 200:
                return net.LdnOpenAccessPoint();
            case 201:
                return net.LdnCloseAccessPoint();
            case 202: {  // CreateNetwork
                const auto security = ReadRaw<SecurityConfig>(ctx, 0);
                const auto user = ReadRaw<UserConfig>(ctx, kCreateNetworkUserConfigOffset);
                const auto config = ReadRaw<NetworkConfig>(ctx, kCreateNetworkNetworkConfigOffset);
                return net.LdnCreateNetwork(security, nullptr, user, config);
            }
            case 203: {  // CreateNetworkPrivate (the address list buffer is ignored)
                const auto security = ReadRaw<SecurityConfig>(ctx, 0);
                const auto param = ReadRaw<SecurityParameter>(ctx, kCreateNetworkPrivateSecurityParamOffset);
                const auto user = ReadRaw<UserConfig>(ctx, kCreateNetworkPrivateUserConfigOffset);
                const auto config = ReadRaw<NetworkConfig>(ctx, kCreateNetworkPrivateNetworkConfigOffset);
                return net.LdnCreateNetwork(security, &param, user, config);
            }
            case 204:
                return net.LdnDestroyNetwork();
            case 205:  // Reject
                return net.LdnReject(ReadRaw<u32>(ctx, 0));
            case 206: {  // SetAdvertiseData
                const auto data = ctx.ReadInAutoBuffer(0);
                return net.LdnSetAdvertiseData(data);
            }
            case 207:  // SetStationAcceptPolicy
                return net.LdnSetStationAcceptPolicy(ReadRaw<u8>(ctx, 0));
            case 208:  // AddAcceptFilterEntry
            case 209:  // ClearAcceptFilter
                return svc_result::kSuccess;
            case 300:
                return net.LdnOpenStation();
            case 301:
                return net.LdnCloseStation();
            case 302:  // Connect
            case 303:  // ConnectPrivate
                return Connect(net, ctx);
            case 304:
                return net.LdnDisconnect();
            case 400:  // Initialize / InitializeSystem
                return net.LdnInitialize();
            case 401:
                return net.LdnFinalize();
            case 402:  // User: Initialize2. System: SetOperationMode
                return is_system_ ? svc_result::kSuccess : net.LdnInitialize();
            case 403:  // User: SetProtocol. System: InitializeSystem2
                return is_system_ ? net.LdnInitialize() : svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

    Result Scan(VirtualNetwork& net, IpcContext& ctx) {
        const State st = net.LdnState();
        if (st != State::AccessPointCreated && st != State::StationOpened && st != State::StationConnected) {
            return ldn_result::kInvalidState;
        }
        // First pass: ask every host in the room, then park the caller for the answer window.
        // Nothing signals the wait object, so the retry runs when the window closes.
        if (!ctx.IsRetry() && net.Online() && ctx.CanDefer()) {
            net.LdnSendScanRequest();
            if (ctx.Defer(std::make_shared<NetSignal>(), kScanWindowNs)) return svc_result::kSuccess;
        }
        const auto filter = ReadRaw<ScanFilter>(ctx, kScanFilterOffset);
        const std::size_t cap = static_cast<std::size_t>(ctx.OutAutoBufferSize(0) / sizeof(NetworkInfo));
        std::vector<NetworkInfo> results(std::min<std::size_t>(cap, 64));
        const u16 count = net.LdnCollectScanResults(results, filter);
        if (count > 0) WriteClamped(ctx, results.data(), count * sizeof(NetworkInfo), 0);
        ctx.resp.Push<i16>(static_cast<i16>(count));
        ctx.resp.PushZero(2);
        return svc_result::kSuccess;
    }

    Result Connect(VirtualNetwork& net, IpcContext& ctx) {
        if (ctx.IsRetry()) {
            const Result r = net.LdnConnectStatus(ctx.RetryTimedOut());
            if (r == VirtualNetwork::kConnectPending) {
                if (ctx.Defer(net.ConnectSignal(), kConnectTimeoutNs)) return svc_result::kSuccess;
                return ldn_result::kConnectTimeout;
            }
            return r;
        }
        const bool is_private = ctx.req.command_id == 303;
        const auto user = ReadRaw<UserConfig>(ctx, is_private ? kConnectPrivateUserConfigOffset
                                                              : kConnectUserConfigOffset);
        const auto version = ReadRaw<u32>(ctx, is_private ? kConnectPrivateVersionOffset : kConnectVersionOffset);
        NetworkInfo target{};
        if (is_private) {
            const auto param = ReadRaw<SecurityParameter>(ctx, kConnectPrivateSecurityParamOffset);
            if (!net.LdnFindScanned(param.session_id, target)) return ldn_result::kConnectNotFound;
        } else {
            const auto buf = ctx.ReadInAutoBuffer(0);
            if (buf.size() < sizeof(NetworkInfo)) return ldn_result::kInvalidArgument;
            std::memcpy(&target, buf.data(), sizeof(NetworkInfo));
        }
        const Result begun = net.LdnBeginConnect(target, user, static_cast<u16>(version));
        if (begun.IsFailure()) return begun;
        if (!ctx.Defer(net.ConnectSignal(), kConnectTimeoutNs)) {
            // Caller cannot be parked (no current thread); report the immediate outcome.
            const Result r = net.LdnConnectStatus(false);
            return r == VirtualNetwork::kConnectPending ? ldn_result::kConnectTimeout : r;
        }
        return svc_result::kSuccess;
    }

    const char* name_;
    const bool is_system_;
    KEventPair state_event_;
    bool listening_ = false;
};

class MonitorService final : public IService {
public:
    MonitorService() : state_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IMonitorService"; }

    Result HandleCommand(IpcContext& ctx) override {
        VirtualNetwork& net = NetworkFor(ctx.kernel);
        if (!listening_) {
            net.AddStateListener(state_event_.writable);
            listening_ = true;
        }
        Result common{};
        if (HandleCommonQuery(net, ctx, common)) return common;
        switch (ctx.req.command_id) {
            case 102:  // AttachStateChangeEvent
                return ctx.PushCopyHandle(state_event_.readable);
            default:  // InitializeMonitor / FinalizeMonitor
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair state_event_;
    bool listening_ = false;
};

}  // namespace

std::shared_ptr<IService> CreateLocalCommunicationService(const char* name) {
    return std::make_shared<LocalCommunicationService>(name);
}

std::shared_ptr<IService> CreateMonitorService() {
    return std::make_shared<MonitorService>();
}

}  // namespace wasmnx::runtime::ldn
