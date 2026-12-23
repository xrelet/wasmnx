#include "runtime/ldn/virtual_network.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <utility>

#include "runtime/kernel/kernel.hpp"

namespace wasmnx::runtime::ldn {

namespace {

constexpr std::size_t kMaxOutboundFrames = 4096;
constexpr std::size_t kMaxOutboundBytes = 16u * 1024u * 1024u;
constexpr std::size_t kMaxSocketRxBytes = 1u * 1024u * 1024u;
constexpr std::size_t kMaxUdpPayload = 65507;
constexpr std::size_t kStreamChunk = 16u * 1024u;
constexpr std::size_t kStreamWindow = 256u * 1024u;
constexpr std::size_t kMaxStreamSend = 1u * 1024u * 1024u;
constexpr std::size_t kMaxStreamRxBytes = kStreamWindow + kMaxStreamSend;
constexpr std::size_t kMaxSockets = 512;
constexpr u32 kSockNonBlock = 0x20000000u;
constexpr u64 kScanResultTtlMs = 3000;
constexpr u32 kSockTypeStream = 1;
constexpr u32 kSockTypeDgram = 2;
constexpr u32 kLoopbackIp = 0x7F000001u;

u64 NowMs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

template <typename T>
bool ReadStruct(std::span<const u8> bytes, T& out) {
    if (bytes.size() < sizeof(T)) return false;
    std::memcpy(&out, bytes.data(), sizeof(T));
    return true;
}

template <typename T>
std::span<const u8> AsBytes(const T& value) {
    return {reinterpret_cast<const u8*>(&value), sizeof(T)};
}

bool SameMac(const MacAddress& a, const MacAddress& b) {
    return std::memcmp(a.raw, b.raw, sizeof(a.raw)) == 0;
}

bool SameSsid(const Ssid& a, const Ssid& b) {
    return a.length == b.length && std::memcmp(a.raw, b.raw, std::min<std::size_t>(a.length, kSsidLengthMax)) == 0;
}

struct RejectPayload {
    u32 result;
    i16 reason;
    u16 reserved;
};

}  // namespace

struct VirtualNetwork::Socket {
    i32 id = 0;
    u32 type = kSockTypeDgram;
    u32 protocol = 0;
    bool bound = false;
    SockAddr local{};
    bool connected = false;
    SockAddr peer{};
    bool nonblocking = false;
    bool reuse = false;
    bool broadcast = false;
    bool shut_rd = false;
    bool shut_wr = false;
    i64 recv_timeout_ns = -1;
    std::deque<Datagram> rx;
    std::size_t rx_bytes = 0;
    std::shared_ptr<NetSignal> readable = std::make_shared<NetSignal>();
    std::vector<std::weak_ptr<NetSignal>> waiters;
    std::vector<std::weak_ptr<NetSignal>> write_waiters;

    // streams
    bool listening = false;
    bool connecting = false;
    bool accepted = false;  // created by a listening socket, shares its port
    i32 error = 0;
    std::size_t backlog = 0;
    std::deque<i32> accept_queue;
    std::size_t rx_offset = 0;     // bytes already read from rx.front()
    std::size_t tx_in_flight = 0;  // sent and not yet read by the peer
    std::size_t rx_unacked = 0;    // read and not yet reported to the peer

    bool IsStream() const { return type == kSockTypeStream; }
    bool Readable() const { return !rx.empty() || !accept_queue.empty() || shut_rd || error != 0; }
    bool Writable() const {
        if (!IsStream() || error != 0 || shut_wr) return true;
        return !connecting && !listening && tx_in_flight < kStreamWindow;
    }
};

VirtualNetwork::VirtualNetwork()
    : connect_signal_(std::make_shared<NetSignal>()), scan_signal_(std::make_shared<NetSignal>()) {
    rng_state_ = static_cast<u64>(std::chrono::high_resolution_clock::now().time_since_epoch().count()) ^
                 reinterpret_cast<u64>(this) ^ 0x9E3779B97F4A7C15ULL;
}

VirtualNetwork::~VirtualNetwork() = default;

u64 VirtualNetwork::NextRandom() {
    rng_state_ += 0x9E3779B97F4A7C15ULL;
    u64 z = rng_state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

void VirtualNetwork::Configure(u32 local_ip, u32 netmask, bool online) {
    std::lock_guard lock(mutex_);
    local_ip_ = local_ip != 0 ? local_ip : kDefaultLocalIp;
    netmask_ = netmask != 0 ? netmask : kDefaultNetmask;
    online_ = online;
    if (!online_) {
        outbound_.clear();
        outbound_bytes_ = 0;
    }
}

bool VirtualNetwork::Online() const {
    std::lock_guard lock(mutex_);
    return online_;
}

void VirtualNetwork::SetEnabled(bool enabled) {
    std::lock_guard lock(mutex_);
    enabled_ = enabled;
}

bool VirtualNetwork::Enabled() const {
    std::lock_guard lock(mutex_);
    return enabled_;
}

u32 VirtualNetwork::LocalIp() const {
    std::lock_guard lock(mutex_);
    return local_ip_;
}

u32 VirtualNetwork::Netmask() const {
    std::lock_guard lock(mutex_);
    return netmask_;
}

std::size_t VirtualNetwork::OutboundCount() const {
    std::lock_guard lock(mutex_);
    return outbound_.size();
}

std::size_t VirtualNetwork::PopOutbound(u8* dst, std::size_t cap) {
    std::lock_guard lock(mutex_);
    if (outbound_.empty()) return 0;
    const std::size_t size = outbound_.front().size();
    if (!dst || cap < size) return size;
    std::memcpy(dst, outbound_.front().data(), size);
    outbound_bytes_ -= size;
    outbound_.pop_front();
    return size;
}

void VirtualNetwork::QueueFrameLocked(FrameType type, u32 dst_ip, std::span<const u8> payload) {
    if (!online_ || payload.size() > kMaxFramePayload) return;
    FrameHeader h{};
    h.type = type;
    h.flags = dst_ip == kBroadcastIp ? kFrameFlagBroadcast : 0;
    h.src_ip = local_ip_;
    h.dst_ip = dst_ip;
    h.payload_len = static_cast<u32>(payload.size());
    std::vector<u8> frame(kFrameHeaderSize + payload.size());
    std::memcpy(frame.data(), &h, kFrameHeaderSize);
    if (!payload.empty()) std::memcpy(frame.data() + kFrameHeaderSize, payload.data(), payload.size());
    while (!outbound_.empty() &&
           (outbound_.size() >= kMaxOutboundFrames || outbound_bytes_ + frame.size() > kMaxOutboundBytes)) {
        outbound_bytes_ -= outbound_.front().size();
        outbound_.pop_front();
    }
    outbound_bytes_ += frame.size();
    outbound_.push_back(std::move(frame));
}

void VirtualNetwork::PushInbound(const u8* data, std::size_t size) {
    if (!data || size < kFrameHeaderSize) return;
    FrameHeader h{};
    std::memcpy(&h, data, kFrameHeaderSize);
    if (h.magic != kFrameMagic || h.version != kFrameVersion) return;
    if (h.payload_len > size - kFrameHeaderSize) return;
    std::span<const u8> payload(data + kFrameHeaderSize, h.payload_len);

    std::lock_guard lock(mutex_);
    if (h.src_ip == local_ip_) return;
    const bool broadcast = (h.flags & kFrameFlagBroadcast) != 0 || h.dst_ip == kBroadcastIp;
    if (!broadcast && h.dst_ip != local_ip_) return;
    if (h.type == FrameType::UdpData) {
        HandleUdpFrameLocked(h, payload);
    } else if (h.type >= FrameType::StreamOpen && h.type <= FrameType::StreamReset) {
        u16 ports[2]{};
        if (broadcast || payload.size() < sizeof(ports)) return;
        std::memcpy(ports, payload.data(), sizeof(ports));
        HandleStreamFrameLocked(h.type, {h.src_ip, ports[0]}, ports[1], payload.subspan(sizeof(ports)));
    } else {
        HandleLdnFrameLocked(h, payload);
    }
}

void VirtualNetwork::OnPeerLost(u32 ip) {
    std::lock_guard lock(mutex_);
    for (auto& [id, sock] : sockets_) {
        if (sock->IsStream() && (sock->connected || sock->connecting) && sock->peer.ip == ip) {
            FailStreamLocked(*sock, sock->connecting ? bsd_errno::kTimedOut : bsd_errno::kConnReset);
        }
    }
    scan_results_.erase(std::remove_if(scan_results_.begin(), scan_results_.end(),
                                       [&](const ScanEntry& e) {
                                           return e.info.ldn.nodes[0].ipv4_address == ip;
                                       }),
                        scan_results_.end());
    if (state_ == State::AccessPointCreated) {
        bool changed = false;
        for (int i = 0; i < kStationCountMax; ++i) {
            if (stations_[i].connected && stations_[i].ip == ip) {
                stations_[i] = {};
                NodeInfo& node = network_info_.ldn.nodes[i + 1];
                node = {};
                node.node_id = static_cast<i8>(i + 1);
                changed = true;
            }
        }
        if (changed) UpdateNodesLocked();
        return;
    }
    if (host_ip_ == ip) {
        host_ip_ = 0;
        if (connect_pending_) {
            connect_pending_ = false;
            connect_result_ = ldn_result::kConnectNotFound;
            connect_signal_->Signal();
        }
        if (state_ == State::StationConnected) {
            disconnect_reason_ = DisconnectReason::SignalLost;
            network_info_ = {};
            TrackNodeChangesLocked();
            SetStateLocked(State::StationOpened);
        }
    }
}

void VirtualNetwork::Reset() {
    std::lock_guard lock(mutex_);
    outbound_.clear();
    outbound_bytes_ = 0;
    state_ = State::None;
    disconnect_reason_ = DisconnectReason::None;
    network_info_ = {};
    ResetStationsLocked();
    std::fill(std::begin(node_last_connected_), std::end(node_last_connected_), u8{0});
    std::fill(std::begin(node_changes_), std::end(node_changes_), u8{0});
    accept_policy_ = kAcceptPolicyAcceptAll;
    host_ip_ = 0;
    own_node_ = {};
    connect_pending_ = false;
    connect_result_ = {};
    scan_results_.clear();
    state_listeners_.clear();
    pending_advertise_size_ = 0;
    connect_signal_->Clear();
    scan_signal_->Clear();
    for (auto& [id, sock] : sockets_) {
        sock->readable->Signal();  // release any parked reader; it will see EBADF
    }
    sockets_.clear();
    next_ephemeral_port_ = 49152;
}

// ---------------------------------------------------------------------------
// LDN state machine
// ---------------------------------------------------------------------------

void VirtualNetwork::AddStateListener(const std::shared_ptr<KWritableEvent>& event) {
    std::lock_guard lock(mutex_);
    state_listeners_.erase(std::remove_if(state_listeners_.begin(), state_listeners_.end(),
                                          [](const auto& w) { return w.expired(); }),
                           state_listeners_.end());
    state_listeners_.push_back(event);
}

void VirtualNetwork::NotifyStateChangeLocked() {
    for (auto& weak : state_listeners_) {
        if (auto ev = weak.lock()) ev->Signal();
    }
}

void VirtualNetwork::SetStateLocked(State s) {
    if (state_ == s) return;
    state_ = s;
    NotifyStateChangeLocked();
}

State VirtualNetwork::LdnState() const {
    std::lock_guard lock(mutex_);
    return state_;
}

DisconnectReason VirtualNetwork::LdnDisconnectReason() const {
    std::lock_guard lock(mutex_);
    return disconnect_reason_;
}

MacAddress VirtualNetwork::MacForIp(u32 ip) const {
    MacAddress mac{};
    mac.raw[0] = 0x02;
    mac.raw[1] = 0x00;
    mac.raw[2] = static_cast<u8>(ip >> 24);
    mac.raw[3] = static_cast<u8>(ip >> 16);
    mac.raw[4] = static_cast<u8>(ip >> 8);
    mac.raw[5] = static_cast<u8>(ip);
    return mac;
}

void VirtualNetwork::FillOwnNodeLocked(NodeInfo& node, const UserConfig& user, u16 version) const {
    node = {};
    node.ipv4_address = local_ip_;
    node.mac_address = MacForIp(local_ip_);
    node.node_id = 0;
    node.is_connected = 1;
    std::memcpy(node.user_name, user.user_name, sizeof(node.user_name));
    node.user_name[kUserNameBytesMax] = 0;
    node.local_communication_version = static_cast<i16>(version);
}

void VirtualNetwork::ResetStationsLocked() {
    for (auto& s : stations_) s = {};
}

void VirtualNetwork::TrackNodeChangesLocked() {
    bool changed = false;
    for (int i = 0; i < kNodeCountMax; ++i) {
        const u8 connected = network_info_.ldn.nodes[i].is_connected ? 1 : 0;
        if (connected != node_last_connected_[i]) {
            node_changes_[i] |= connected ? node_state_change::kConnect : node_state_change::kDisconnect;
            node_last_connected_[i] = connected;
            changed = true;
        }
    }
    if (changed) NotifyStateChangeLocked();
}

void VirtualNetwork::UpdateNodesLocked() {
    u8 count = network_info_.ldn.nodes[0].is_connected ? 1 : 0;
    for (int i = 0; i < kStationCountMax; ++i) {
        NodeInfo& node = network_info_.ldn.nodes[i + 1];
        node.node_id = static_cast<i8>(i + 1);
        node.is_connected = stations_[i].connected ? 1 : 0;
        if (stations_[i].connected) ++count;
    }
    network_info_.ldn.node_count = count;
    TrackNodeChangesLocked();
    for (const auto& s : stations_) {
        if (s.connected) QueueFrameLocked(FrameType::SyncNetwork, s.ip, AsBytes(network_info_));
    }
}

Result VirtualNetwork::LdnInitialize() {
    std::lock_guard lock(mutex_);
    if (state_ == State::None) {
        disconnect_reason_ = DisconnectReason::None;
        SetStateLocked(State::Initialized);
    }
    return ResultSuccess;
}

Result VirtualNetwork::LdnFinalize() {
    std::lock_guard lock(mutex_);
    if (state_ == State::AccessPointCreated) LdnDestroyNetwork();
    if (state_ == State::StationConnected) LdnDisconnect();
    ResetStationsLocked();
    host_ip_ = 0;
    connect_pending_ = false;
    network_info_ = {};
    pending_advertise_size_ = 0;
    SetStateLocked(State::None);
    return ResultSuccess;
}

Result VirtualNetwork::LdnOpenAccessPoint() {
    std::lock_guard lock(mutex_);
    if (state_ == State::None || state_ == State::Error) return ldn_result::kInvalidState;
    if (state_ == State::StationConnected) LdnDisconnect();
    if (state_ == State::AccessPointCreated) LdnDestroyNetwork();
    ResetStationsLocked();
    disconnect_reason_ = DisconnectReason::None;
    pending_advertise_size_ = 0;
    accept_policy_ = kAcceptPolicyAcceptAll;
    SetStateLocked(State::AccessPointOpened);
    return ResultSuccess;
}

Result VirtualNetwork::LdnCloseAccessPoint() {
    std::lock_guard lock(mutex_);
    if (state_ != State::AccessPointOpened && state_ != State::AccessPointCreated) {
        return ldn_result::kInvalidState;
    }
    if (state_ == State::AccessPointCreated) LdnDestroyNetwork();
    ResetStationsLocked();
    SetStateLocked(State::Initialized);
    return ResultSuccess;
}

Result VirtualNetwork::LdnCreateNetwork(const SecurityConfig& security, const SecurityParameter* security_param,
                                        const UserConfig& user, const NetworkConfig& config) {
    std::lock_guard lock(mutex_);
    if (state_ != State::AccessPointOpened) return ldn_result::kInvalidState;
    if (config.node_count_max > kNodeCountMax) return ldn_result::kInvalidArgument;
    if (security.passphrase_size > kPassphraseLengthMax) return ldn_result::kInvalidArgument;

    network_info_ = {};
    ResetStationsLocked();
    std::fill(std::begin(node_last_connected_), std::end(node_last_connected_), u8{0});
    std::fill(std::begin(node_changes_), std::end(node_changes_), u8{0});

    NetworkInfo& info = network_info_;
    info.network_id.intent_id = config.intent_id;
    if (security_param) {
        info.network_id.session_id = security_param->session_id;
        std::memcpy(info.ldn.security_parameter, security_param->data, sizeof(info.ldn.security_parameter));
    } else {
        info.network_id.session_id.high = NextRandom();
        info.network_id.session_id.low = NextRandom();
        const u64 a = NextRandom();
        const u64 b = NextRandom();
        std::memcpy(info.ldn.security_parameter, &a, 8);
        std::memcpy(info.ldn.security_parameter + 8, &b, 8);
    }
    info.common.bssid = MacForIp(local_ip_);
    static constexpr char kHex[] = "0123456789abcdef";
    info.common.ssid.length = static_cast<u8>(kSsidLengthMax);
    for (std::size_t i = 0; i < kSsidLengthMax; i += 16) {
        const u64 r = NextRandom();
        for (std::size_t j = 0; j < 16 && i + j < kSsidLengthMax; ++j) {
            info.common.ssid.raw[i + j] = kHex[(r >> (j * 4)) & 0xF];
        }
    }
    info.common.ssid.raw[kSsidLengthMax] = 0;
    info.common.channel = config.channel == kWifiChannelDefault ? kWifiChannel24_6 : config.channel;
    info.common.link_level = 3;
    info.common.network_type = kPackedNetworkTypeLdn;
    info.ldn.security_mode = security.security_mode;
    info.ldn.station_accept_policy = accept_policy_;
    info.ldn.node_count_max = config.node_count_max == 0 ? static_cast<u8>(kNodeCountMax) : config.node_count_max;
    info.ldn.advertise_data_size = pending_advertise_size_;
    std::memcpy(info.ldn.advertise_data, pending_advertise_, pending_advertise_size_);
    info.ldn.random_authentication_id = NextRandom();
    for (int i = 0; i < kNodeCountMax; ++i) info.ldn.nodes[i].node_id = static_cast<i8>(i);
    FillOwnNodeLocked(info.ldn.nodes[0], user, config.local_communication_version);
    own_node_ = info.ldn.nodes[0];

    SetStateLocked(State::AccessPointCreated);
    UpdateNodesLocked();
    return ResultSuccess;
}

Result VirtualNetwork::LdnDestroyNetwork() {
    std::lock_guard lock(mutex_);
    if (state_ != State::AccessPointCreated) return ldn_result::kInvalidState;
    for (const auto& s : stations_) {
        if (s.connected) QueueFrameLocked(FrameType::DestroyNetwork, s.ip, {});
    }
    ResetStationsLocked();
    network_info_ = {};
    TrackNodeChangesLocked();
    SetStateLocked(State::AccessPointOpened);
    return ResultSuccess;
}

Result VirtualNetwork::LdnSetAdvertiseData(std::span<const u8> data) {
    std::lock_guard lock(mutex_);
    if (data.size() > kAdvertiseDataSizeMax) return ldn_result::kInvalidArgument;
    if (state_ != State::AccessPointOpened && state_ != State::AccessPointCreated) {
        return ldn_result::kInvalidState;
    }
    pending_advertise_size_ = static_cast<u16>(data.size());
    std::memset(pending_advertise_, 0, sizeof(pending_advertise_));
    if (!data.empty()) std::memcpy(pending_advertise_, data.data(), data.size());
    if (state_ == State::AccessPointCreated) {
        network_info_.ldn.advertise_data_size = pending_advertise_size_;
        std::memcpy(network_info_.ldn.advertise_data, pending_advertise_, sizeof(pending_advertise_));
        UpdateNodesLocked();
    }
    return ResultSuccess;
}

Result VirtualNetwork::LdnSetStationAcceptPolicy(u8 policy) {
    std::lock_guard lock(mutex_);
    if (policy > 3) return ldn_result::kInvalidArgument;
    if (state_ != State::AccessPointOpened && state_ != State::AccessPointCreated) {
        return ldn_result::kInvalidState;
    }
    accept_policy_ = policy;
    network_info_.ldn.station_accept_policy = policy;
    return ResultSuccess;
}

Result VirtualNetwork::LdnReject(u32 node_id) {
    std::lock_guard lock(mutex_);
    if (state_ != State::AccessPointCreated) return ldn_result::kInvalidState;
    if (node_id == 0 || node_id >= static_cast<u32>(kNodeCountMax)) return ldn_result::kNodeNotFound;
    Station& s = stations_[node_id - 1];
    if (!s.connected) return ldn_result::kNodeNotFound;
    RejectPayload p{ldn_result::kConnectRejected.raw, static_cast<i16>(DisconnectReason::Rejected), 0};
    QueueFrameLocked(FrameType::Reject, s.ip, AsBytes(p));
    s = {};
    NodeInfo& node = network_info_.ldn.nodes[node_id];
    node = {};
    node.node_id = static_cast<i8>(node_id);
    UpdateNodesLocked();
    return ResultSuccess;
}

Result VirtualNetwork::LdnOpenStation() {
    std::lock_guard lock(mutex_);
    if (state_ == State::None || state_ == State::Error) return ldn_result::kInvalidState;
    if (state_ == State::AccessPointCreated) LdnDestroyNetwork();
    if (state_ == State::StationConnected) LdnDisconnect();
    ResetStationsLocked();
    host_ip_ = 0;
    connect_pending_ = false;
    network_info_ = {};
    disconnect_reason_ = DisconnectReason::None;
    SetStateLocked(State::StationOpened);
    return ResultSuccess;
}

Result VirtualNetwork::LdnCloseStation() {
    std::lock_guard lock(mutex_);
    if (state_ != State::StationOpened && state_ != State::StationConnected) return ldn_result::kInvalidState;
    if (state_ == State::StationConnected) LdnDisconnect();
    host_ip_ = 0;
    connect_pending_ = false;
    SetStateLocked(State::Initialized);
    return ResultSuccess;
}

Result VirtualNetwork::LdnBeginConnect(const NetworkInfo& target, const UserConfig& user, u16 version) {
    std::lock_guard lock(mutex_);
    if (state_ != State::StationOpened) return ldn_result::kInvalidState;
    if (target.ldn.node_count == 0 || target.ldn.nodes[0].ipv4_address == 0) return ldn_result::kConnectNotFound;
    host_ip_ = target.ldn.nodes[0].ipv4_address;
    connect_session_ = target.network_id.session_id;
    FillOwnNodeLocked(own_node_, user, version);
    connect_pending_ = true;
    connect_result_ = kConnectPending;
    connect_signal_->Clear();
    std::fill(std::begin(node_last_connected_), std::end(node_last_connected_), u8{0});
    std::fill(std::begin(node_changes_), std::end(node_changes_), u8{0});
    QueueFrameLocked(FrameType::Connect, host_ip_, AsBytes(own_node_));
    return ResultSuccess;
}

Result VirtualNetwork::LdnConnectStatus(bool timed_out) {
    std::lock_guard lock(mutex_);
    if (state_ == State::StationConnected) return ResultSuccess;
    if (!connect_pending_) return connect_result_ == kConnectPending ? ldn_result::kConnectFailure : connect_result_;
    if (timed_out) {
        connect_pending_ = false;
        connect_result_ = ldn_result::kConnectTimeout;
        if (host_ip_ != 0) QueueFrameLocked(FrameType::Disconnect, host_ip_, AsBytes(own_node_));
        host_ip_ = 0;
        return ldn_result::kConnectTimeout;
    }
    return kConnectPending;
}

Result VirtualNetwork::LdnDisconnect() {
    std::lock_guard lock(mutex_);
    if (state_ != State::StationConnected && state_ != State::StationOpened) return ldn_result::kInvalidState;
    if (host_ip_ != 0) QueueFrameLocked(FrameType::Disconnect, host_ip_, AsBytes(own_node_));
    host_ip_ = 0;
    connect_pending_ = false;
    if (state_ == State::StationConnected) {
        disconnect_reason_ = DisconnectReason::DisconnectedByUser;
        network_info_ = {};
        TrackNodeChangesLocked();
        SetStateLocked(State::StationOpened);
    }
    return ResultSuccess;
}

Result VirtualNetwork::LdnGetNetworkInfo(NetworkInfo& out) const {
    std::lock_guard lock(mutex_);
    if (state_ != State::AccessPointCreated && state_ != State::StationConnected) {
        out = {};
        return ldn_result::kInvalidState;
    }
    out = network_info_;
    return ResultSuccess;
}

Result VirtualNetwork::LdnGetNetworkInfoLatestUpdate(NetworkInfo& out, std::span<NodeLatestUpdate> updates) {
    std::lock_guard lock(mutex_);
    for (auto& u : updates) u = {};
    if (state_ != State::AccessPointCreated && state_ != State::StationConnected) {
        out = {};
        return ldn_result::kInvalidState;
    }
    out = network_info_;
    const std::size_t n = std::min<std::size_t>(updates.size(), kNodeCountMax);
    for (std::size_t i = 0; i < n; ++i) {
        updates[i].state_change = node_changes_[i];
        node_changes_[i] = node_state_change::kNone;
    }
    return ResultSuccess;
}

void VirtualNetwork::LdnSendScanRequest() {
    std::lock_guard lock(mutex_);
    scan_signal_->Clear();
    QueueFrameLocked(FrameType::ScanRequest, kBroadcastIp, {});
}

u16 VirtualNetwork::LdnCollectScanResults(std::span<NetworkInfo> out, const ScanFilter& filter) const {
    std::lock_guard lock(mutex_);
    const u64 now = NowMs();
    const u32 flag = filter.flag;
    u16 count = 0;
    for (const auto& entry : scan_results_) {
        if (count >= out.size()) break;
        if (now - entry.seen_ms > kScanResultTtlMs) continue;
        const NetworkInfo& info = entry.info;
        if (info.ldn.nodes[0].ipv4_address == local_ip_) continue;
        const u64 want_lcid = filter.network_id.intent_id.local_communication_id;
        const u64 have_lcid = info.network_id.intent_id.local_communication_id;
        if ((flag & scan_filter_flag::kLocalCommunicationId) && want_lcid != ~0ULL && have_lcid != ~0ULL &&
            want_lcid != have_lcid) {
            continue;
        }
        if ((flag & scan_filter_flag::kSessionId) &&
            (filter.network_id.session_id.high != info.network_id.session_id.high ||
             filter.network_id.session_id.low != info.network_id.session_id.low)) {
            continue;
        }
        if ((flag & scan_filter_flag::kNetworkType) && filter.network_type != 3 &&
            filter.network_type != info.common.network_type) {
            continue;
        }
        if ((flag & scan_filter_flag::kMacAddress) && !SameMac(filter.mac_address, info.common.bssid)) continue;
        if ((flag & scan_filter_flag::kSsid) && !SameSsid(filter.ssid, info.common.ssid)) continue;
        if ((flag & scan_filter_flag::kSceneId) &&
            filter.network_id.intent_id.scene_id != info.network_id.intent_id.scene_id) {
            continue;
        }
        out[count++] = info;
    }
    return count;
}

bool VirtualNetwork::LdnFindScanned(const SessionId& session, NetworkInfo& out) const {
    std::lock_guard lock(mutex_);
    const u64 now = NowMs();
    for (const auto& entry : scan_results_) {
        if (now - entry.seen_ms > kScanResultTtlMs) continue;
        if (entry.info.network_id.session_id.high == session.high &&
            entry.info.network_id.session_id.low == session.low) {
            out = entry.info;
            return true;
        }
    }
    return false;
}

void VirtualNetwork::HandleLdnFrameLocked(const FrameHeader& h, std::span<const u8> payload) {
    switch (h.type) {
        case FrameType::ScanRequest:
            if (state_ == State::AccessPointCreated) {
                QueueFrameLocked(FrameType::ScanResponse, h.src_ip, AsBytes(network_info_));
            }
            break;
        case FrameType::ScanResponse: {
            NetworkInfo info{};
            if (!ReadStruct(payload, info)) break;
            const u64 now = NowMs();
            auto it = std::find_if(scan_results_.begin(), scan_results_.end(), [&](const ScanEntry& e) {
                return SameMac(e.info.common.bssid, info.common.bssid);
            });
            if (it != scan_results_.end()) {
                it->info = info;
                it->seen_ms = now;
            } else {
                scan_results_.push_back({info, now});
            }
            scan_signal_->Signal();
            break;
        }
        case FrameType::Connect: {
            NodeInfo node{};
            if (!ReadStruct(payload, node)) break;
            auto reject = [&](Result r) {
                RejectPayload p{r.raw, static_cast<i16>(DisconnectReason::Rejected), 0};
                QueueFrameLocked(FrameType::Reject, h.src_ip, AsBytes(p));
            };
            if (state_ != State::AccessPointCreated) {
                reject(ldn_result::kConnectNotFound);
                break;
            }
            int slot = -1;
            for (int i = 0; i < kStationCountMax; ++i) {
                if (stations_[i].connected && stations_[i].ip == h.src_ip) slot = i;
            }
            if (slot < 0) {
                if (accept_policy_ == kAcceptPolicyRejectAll) {
                    reject(ldn_result::kConnectRejected);
                    break;
                }
                const i16 host_version = network_info_.ldn.nodes[0].local_communication_version;
                if (node.local_communication_version < host_version) {
                    reject(ldn_result::kVersionTooLow);
                    break;
                }
                if (node.local_communication_version > host_version) {
                    reject(ldn_result::kVersionTooHigh);
                    break;
                }
                if (network_info_.ldn.node_count >= network_info_.ldn.node_count_max) {
                    reject(ldn_result::kTooManyPlayers);
                    break;
                }
                for (int i = 0; i < kStationCountMax && i + 1 < network_info_.ldn.node_count_max; ++i) {
                    if (!stations_[i].connected) {
                        slot = i;
                        break;
                    }
                }
                if (slot < 0) {
                    reject(ldn_result::kTooManyPlayers);
                    break;
                }
            }
            NodeInfo& dst = network_info_.ldn.nodes[slot + 1];
            dst = node;
            dst.ipv4_address = h.src_ip;
            dst.mac_address = MacForIp(h.src_ip);
            dst.node_id = static_cast<i8>(slot + 1);
            dst.is_connected = 1;
            dst.user_name[kUserNameBytesMax] = 0;
            stations_[slot] = {true, h.src_ip};
            UpdateNodesLocked();
            break;
        }
        case FrameType::SyncNetwork: {
            NetworkInfo info{};
            if (!ReadStruct(payload, info)) break;
            if (state_ != State::StationOpened && state_ != State::StationConnected) break;
            if (h.src_ip != host_ip_) break;
            bool present = false;
            for (const auto& node : info.ldn.nodes) {
                if (node.is_connected && node.ipv4_address == local_ip_) present = true;
            }
            if (state_ == State::StationOpened) {
                if (!connect_pending_ || !present) break;
                network_info_ = info;
                connect_pending_ = false;
                connect_result_ = ResultSuccess;
                disconnect_reason_ = DisconnectReason::None;
                SetStateLocked(State::StationConnected);
                TrackNodeChangesLocked();
                connect_signal_->Signal();
                break;
            }
            if (!present) {
                network_info_ = {};
                host_ip_ = 0;
                disconnect_reason_ = DisconnectReason::Rejected;
                TrackNodeChangesLocked();
                SetStateLocked(State::StationOpened);
                break;
            }
            network_info_ = info;
            TrackNodeChangesLocked();
            break;
        }
        case FrameType::Disconnect: {
            if (state_ != State::AccessPointCreated) break;
            for (int i = 0; i < kStationCountMax; ++i) {
                if (stations_[i].connected && stations_[i].ip == h.src_ip) {
                    stations_[i] = {};
                    NodeInfo& node = network_info_.ldn.nodes[i + 1];
                    node = {};
                    node.node_id = static_cast<i8>(i + 1);
                    UpdateNodesLocked();
                    break;
                }
            }
            break;
        }
        case FrameType::DestroyNetwork:
            if (h.src_ip != host_ip_) break;
            host_ip_ = 0;
            if (connect_pending_) {
                connect_pending_ = false;
                connect_result_ = ldn_result::kConnectNotFound;
                connect_signal_->Signal();
            }
            if (state_ == State::StationConnected) {
                disconnect_reason_ = DisconnectReason::DestroyedByUser;
                network_info_ = {};
                TrackNodeChangesLocked();
                SetStateLocked(State::StationOpened);
            }
            break;
        case FrameType::Reject: {
            RejectPayload p{};
            if (!ReadStruct(payload, p)) break;
            if (h.src_ip != host_ip_) break;
            if (connect_pending_) {
                connect_pending_ = false;
                connect_result_ = Result{p.result};
                host_ip_ = 0;
                connect_signal_->Signal();
            } else if (state_ == State::StationConnected) {
                host_ip_ = 0;
                disconnect_reason_ = static_cast<DisconnectReason>(p.reason);
                network_info_ = {};
                TrackNodeChangesLocked();
                SetStateLocked(State::StationOpened);
            }
            break;
        }
        default:
            break;
    }
}

// ---------------------------------------------------------------------------
// Sockets
// ---------------------------------------------------------------------------

bool VirtualNetwork::SocketsAvailable() const {
    std::lock_guard lock(mutex_);
    return online_ || state_ == State::AccessPointCreated || state_ == State::StationConnected;
}

VirtualNetwork::Socket* VirtualNetwork::FindSocketLocked(i32 id) {
    auto it = sockets_.find(id);
    return it == sockets_.end() ? nullptr : it->second.get();
}

const VirtualNetwork::Socket* VirtualNetwork::FindSocketLocked(i32 id) const {
    auto it = sockets_.find(id);
    return it == sockets_.end() ? nullptr : it->second.get();
}

bool VirtualNetwork::IsLdnDestinationLocked(u32 ip) const {
    return (ip & netmask_) == (local_ip_ & netmask_);
}

u16 VirtualNetwork::AllocEphemeralPortLocked() {
    for (int attempt = 0; attempt < 16384; ++attempt) {
        const u16 port = next_ephemeral_port_;
        next_ephemeral_port_ = next_ephemeral_port_ >= 65535 ? 49152 : static_cast<u16>(next_ephemeral_port_ + 1);
        bool used = false;
        for (const auto& [id, s] : sockets_) {
            if (s->bound && s->local.port == port) {
                used = true;
                break;
            }
        }
        if (!used) return port;
    }
    return 0;
}

void VirtualNetwork::RefreshSocketSignalLocked(Socket& s) {
    auto fire = [](std::vector<std::weak_ptr<NetSignal>>& waiters) {
        for (auto& w : waiters) {
            if (auto sig = w.lock()) sig->Signal();
        }
        waiters.clear();
    };
    if (s.Writable()) fire(s.write_waiters);
    if (s.Readable()) {
        s.readable->Signal();
        fire(s.waiters);
    } else {
        s.readable->Clear();
    }
}

i32 VirtualNetwork::SocketCreate(u32 type, u32 protocol) {
    std::lock_guard lock(mutex_);
    const u32 base_type = type & 0xFFu;
    if (base_type != kSockTypeDgram && base_type != kSockTypeStream) return -bsd_errno::kInval;
    if (sockets_.size() >= kMaxSockets) return -bsd_errno::kMfile;
    auto s = std::make_unique<Socket>();
    s->id = next_socket_id_++;
    s->type = base_type;
    s->protocol = protocol;
    s->nonblocking = (type & kSockNonBlock) != 0;
    const i32 id = s->id;
    sockets_[id] = std::move(s);
    return id;
}

void VirtualNetwork::SocketClose(i32 id) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return;
    if (s->connecting) {
        SendStreamLocked(FrameType::StreamReset, s->local.port, s->peer);
    } else if (s->IsStream() && s->connected && !s->shut_wr) {
        SendStreamLocked(FrameType::StreamClose, s->local.port, s->peer);
    }
    for (i32 child : s->accept_queue) {
        if (Socket* c = FindSocketLocked(child)) {
            SendStreamLocked(FrameType::StreamReset, c->local.port, c->peer);
            EraseSocketLocked(child);
        }
    }
    EraseSocketLocked(id);
}

void VirtualNetwork::EraseSocketLocked(i32 id) {
    auto it = sockets_.find(id);
    if (it == sockets_.end()) return;
    it->second->shut_rd = true;
    it->second->shut_wr = true;
    RefreshSocketSignalLocked(*it->second);
    sockets_.erase(it);
}

bool VirtualNetwork::SocketExists(i32 id) const {
    std::lock_guard lock(mutex_);
    return FindSocketLocked(id) != nullptr;
}

u32 VirtualNetwork::SocketType(i32 id) const {
    std::lock_guard lock(mutex_);
    const Socket* s = FindSocketLocked(id);
    return s ? s->type : 0;
}

i32 VirtualNetwork::SocketBind(i32 id, SockAddr addr) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return -bsd_errno::kBadf;
    if (s->bound) return -bsd_errno::kInval;
    const u32 subnet_bcast = (local_ip_ & netmask_) | ~netmask_;
    if (addr.ip != 0 && addr.ip != local_ip_ && addr.ip != kBroadcastIp && addr.ip != subnet_bcast &&
        addr.ip != kLoopbackIp) {
        return -bsd_errno::kAddrNotAvail;
    }
    if (addr.port == 0) {
        addr.port = AllocEphemeralPortLocked();
        if (addr.port == 0) return -bsd_errno::kAddrInUse;
    } else {
        for (const auto& [oid, other] : sockets_) {
            if (other.get() == s || !other->bound || other->local.port != addr.port) continue;
            if (other->type != s->type || other->accepted) continue;
            if (!(other->reuse && s->reuse)) return -bsd_errno::kAddrInUse;
        }
    }
    s->bound = true;
    s->local = addr;
    return 0;
}

i32 VirtualNetwork::SocketConnect(i32 id, SockAddr addr) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return -bsd_errno::kBadf;
    if (s->IsStream()) {
        if (s->listening) return -bsd_errno::kInval;
        if (s->connecting) return -bsd_errno::kAlready;
        if (s->connected) return -bsd_errno::kIsConn;
        if (addr.ip == kLoopbackIp) addr.ip = local_ip_;
        if (!IsLdnDestinationLocked(addr.ip)) return -bsd_errno::kNetUnreach;
        if (!s->bound) {
            s->local = {0, AllocEphemeralPortLocked()};
            if (s->local.port == 0) return -bsd_errno::kAddrInUse;
            s->bound = true;
        }
        s->error = 0;
        s->shut_rd = false;
        s->shut_wr = false;
        s->connecting = true;
        s->peer = addr;
        SendStreamLocked(FrameType::StreamOpen, s->local.port, addr);
        return -bsd_errno::kInProgress;
    }
    if (addr.ip == 0 && addr.port == 0) {
        s->connected = false;
        s->peer = {};
        return 0;
    }
    if (!s->bound) {
        s->local = {0, AllocEphemeralPortLocked()};
        s->bound = s->local.port != 0;
    }
    s->connected = true;
    s->peer = addr;
    return 0;
}

i32 VirtualNetwork::SocketSendTo(i32 id, const SockAddr* to, std::span<const u8> data) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return -bsd_errno::kBadf;
    if (s->IsStream()) return SendStreamDataLocked(*s, data);
    if (s->shut_wr) return -bsd_errno::kNotConn;
    SockAddr dst{};
    if (to) {
        dst = *to;
    } else if (s->connected) {
        dst = s->peer;
    } else {
        return -bsd_errno::kNotConn;
    }
    if (data.size() > kMaxUdpPayload) return -bsd_errno::kMsgSize;
    if (!s->bound) {
        s->local = {0, AllocEphemeralPortLocked()};
        if (s->local.port == 0) return -bsd_errno::kAddrInUse;
        s->bound = true;
    }
    const SockAddr from{local_ip_, s->local.port};
    if (dst.ip == local_ip_ || dst.ip == kLoopbackIp) {
        DeliverDatagramLocked(local_ip_, dst.port, from, data, false);
        return static_cast<i32>(data.size());
    }
    const u32 subnet_bcast = (local_ip_ & netmask_) | ~netmask_;
    const bool broadcast = dst.ip == kBroadcastIp || dst.ip == subnet_bcast;
    if (!broadcast && !IsLdnDestinationLocked(dst.ip)) return -bsd_errno::kNetUnreach;
    std::vector<u8> payload(4 + data.size());
    const u16 ports[2] = {s->local.port, dst.port};
    std::memcpy(payload.data(), ports, 4);
    if (!data.empty()) std::memcpy(payload.data() + 4, data.data(), data.size());
    QueueFrameLocked(FrameType::UdpData, broadcast ? kBroadcastIp : dst.ip, payload);
    return static_cast<i32>(data.size());
}

void VirtualNetwork::HandleUdpFrameLocked(const FrameHeader& h, std::span<const u8> payload) {
    if (payload.size() < 4) return;
    u16 ports[2]{};
    std::memcpy(ports, payload.data(), 4);
    const bool broadcast = (h.flags & kFrameFlagBroadcast) != 0 || h.dst_ip == kBroadcastIp;
    DeliverDatagramLocked(broadcast ? kBroadcastIp : h.dst_ip, ports[1], SockAddr{h.src_ip, ports[0]},
                          payload.subspan(4), broadcast);
}

void VirtualNetwork::DeliverDatagramLocked(u32 dst_ip, u16 dst_port, SockAddr from, std::span<const u8> data,
                                           bool broadcast) {
    (void)dst_ip;
    for (auto& [id, sp] : sockets_) {
        Socket& s = *sp;
        if (s.type != kSockTypeDgram || !s.bound || s.shut_rd || s.local.port != dst_port) continue;
        if (s.connected && (s.peer.ip != from.ip || s.peer.port != from.port)) continue;
        if (s.rx_bytes + data.size() > kMaxSocketRxBytes) continue;
        Datagram d;
        d.from = from;
        d.data.assign(data.begin(), data.end());
        s.rx_bytes += d.data.size();
        s.rx.push_back(std::move(d));
        RefreshSocketSignalLocked(s);
        if (!broadcast) break;
    }
}

i32 VirtualNetwork::SocketRecvFrom(i32 id, std::span<u8> out, SockAddr* from, bool peek) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return -bsd_errno::kBadf;
    if (s->IsStream()) {
        if (from) *from = s->peer;
        return ReadStreamLocked(*s, out, peek);
    }
    if (s->rx.empty()) return s->shut_rd ? 0 : -bsd_errno::kAgain;
    Datagram& d = s->rx.front();
    const std::size_t n = std::min(out.size(), d.data.size());
    if (n > 0) std::memcpy(out.data(), d.data.data(), n);
    if (from) *from = d.from;
    if (!peek) {
        s->rx_bytes -= d.data.size();
        s->rx.pop_front();
        RefreshSocketSignalLocked(*s);
    }
    return static_cast<i32>(n);
}

bool VirtualNetwork::SocketReadable(i32 id) const {
    std::lock_guard lock(mutex_);
    const Socket* s = FindSocketLocked(id);
    return !s || s->Readable();
}

bool VirtualNetwork::SocketWritable(i32 id) const {
    std::lock_guard lock(mutex_);
    const Socket* s = FindSocketLocked(id);
    return !s || s->Writable();
}

i32 VirtualNetwork::SocketError(i32 id, bool consume) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return 0;
    const i32 error = s->error;
    if (consume) s->error = 0;
    return error;
}

std::size_t VirtualNetwork::SocketPendingBytes(i32 id) const {
    std::lock_guard lock(mutex_);
    const Socket* s = FindSocketLocked(id);
    if (!s || s->rx.empty()) return 0;
    return s->IsStream() ? s->rx_bytes : s->rx.front().data.size();
}

i32 VirtualNetwork::SocketGetName(i32 id, SockAddr& out) const {
    std::lock_guard lock(mutex_);
    const Socket* s = FindSocketLocked(id);
    if (!s) return -bsd_errno::kBadf;
    out = s->bound ? s->local : SockAddr{};
    return 0;
}

i32 VirtualNetwork::SocketGetPeer(i32 id, SockAddr& out) const {
    std::lock_guard lock(mutex_);
    const Socket* s = FindSocketLocked(id);
    if (!s) return -bsd_errno::kBadf;
    if (!s->connected) return -bsd_errno::kNotConn;
    out = s->peer;
    return 0;
}

void VirtualNetwork::SocketSetNonBlocking(i32 id, bool nonblocking) {
    std::lock_guard lock(mutex_);
    if (Socket* s = FindSocketLocked(id)) s->nonblocking = nonblocking;
}

bool VirtualNetwork::SocketNonBlocking(i32 id) const {
    std::lock_guard lock(mutex_);
    const Socket* s = FindSocketLocked(id);
    return s && s->nonblocking;
}

void VirtualNetwork::SocketSetReuseAddr(i32 id, bool reuse) {
    std::lock_guard lock(mutex_);
    if (Socket* s = FindSocketLocked(id)) s->reuse = reuse;
}

void VirtualNetwork::SocketSetBroadcast(i32 id, bool enabled) {
    std::lock_guard lock(mutex_);
    if (Socket* s = FindSocketLocked(id)) s->broadcast = enabled;
}

void VirtualNetwork::SocketSetRecvTimeoutNs(i32 id, i64 timeout_ns) {
    std::lock_guard lock(mutex_);
    if (Socket* s = FindSocketLocked(id)) s->recv_timeout_ns = timeout_ns;
}

i64 VirtualNetwork::SocketRecvTimeoutNs(i32 id) const {
    std::lock_guard lock(mutex_);
    const Socket* s = FindSocketLocked(id);
    return s ? s->recv_timeout_ns : -1;
}

void VirtualNetwork::SocketShutdown(i32 id, i32 how) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return;
    if (how == 0 || how == 2) s->shut_rd = true;
    if (how == 1 || how == 2) {
        if (s->IsStream() && s->connected && !s->shut_wr) {
            SendStreamLocked(FrameType::StreamClose, s->local.port, s->peer);
        }
        s->shut_wr = true;
    }
    RefreshSocketSignalLocked(*s);
}

std::shared_ptr<NetSignal> VirtualNetwork::SocketWaiter(std::span<const i32> read_ids,
                                                        std::span<const i32> write_ids) {
    std::lock_guard lock(mutex_);
    auto sig = std::make_shared<NetSignal>();
    const bool ready =
        std::any_of(read_ids.begin(), read_ids.end(), [&](i32 id) { return SocketReadable(id); }) ||
        std::any_of(write_ids.begin(), write_ids.end(), [&](i32 id) { return SocketWritable(id); });
    if (ready) {
        sig->Signal();
        return sig;
    }
    for (i32 id : read_ids) FindSocketLocked(id)->waiters.push_back(sig);
    for (i32 id : write_ids) FindSocketLocked(id)->write_waiters.push_back(sig);
    return sig;
}

// ---------------------------------------------------------------------------
// Streams. The page carries these frames reliably and in order, so a stream only needs a
// handshake, a window that keeps a slow reader from being flooded, and close or reset.
// ---------------------------------------------------------------------------

i32 VirtualNetwork::SocketConnectStatus(i32 id) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return -bsd_errno::kBadf;
    if (s->connecting) return -bsd_errno::kInProgress;
    if (s->error != 0) return -std::exchange(s->error, 0);
    return s->connected ? 0 : -bsd_errno::kNotConn;
}

i32 VirtualNetwork::SocketListen(i32 id, i32 backlog) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return -bsd_errno::kBadf;
    if (!s->IsStream()) return -bsd_errno::kOpNotSupp;
    if (s->connected || s->connecting) return -bsd_errno::kInval;
    if (!s->bound) {
        s->local = {0, AllocEphemeralPortLocked()};
        if (s->local.port == 0) return -bsd_errno::kAddrInUse;
        s->bound = true;
    }
    s->listening = true;
    s->backlog = static_cast<std::size_t>(std::clamp(backlog, 1, 128));
    return 0;
}

i32 VirtualNetwork::SocketAccept(i32 id, SockAddr* peer) {
    std::lock_guard lock(mutex_);
    Socket* s = FindSocketLocked(id);
    if (!s) return -bsd_errno::kBadf;
    if (!s->IsStream()) return -bsd_errno::kOpNotSupp;
    if (!s->listening || s->shut_rd) return -bsd_errno::kInval;
    if (s->accept_queue.empty()) return -bsd_errno::kAgain;
    const i32 child = s->accept_queue.front();
    s->accept_queue.pop_front();
    RefreshSocketSignalLocked(*s);
    if (peer) *peer = FindSocketLocked(child)->peer;
    return child;
}

VirtualNetwork::Socket* VirtualNetwork::FindStreamLocked(SockAddr peer, u16 local_port) {
    for (auto& [id, s] : sockets_) {
        if (s->IsStream() && (s->connected || s->connecting) && s->local.port == local_port &&
            s->peer.ip == peer.ip && s->peer.port == peer.port) {
            return s.get();
        }
    }
    return nullptr;
}

void VirtualNetwork::SendStreamLocked(FrameType type, u16 local_port, SockAddr to, std::span<const u8> body) {
    if (to.ip == local_ip_) {
        HandleStreamFrameLocked(type, {local_ip_, local_port}, to.port, body);
        return;
    }
    const u16 ports[2] = {local_port, to.port};
    std::vector<u8> payload(sizeof(ports) + body.size());
    std::memcpy(payload.data(), ports, sizeof(ports));
    if (!body.empty()) std::memcpy(payload.data() + sizeof(ports), body.data(), body.size());
    QueueFrameLocked(type, to.ip, payload);
}

i32 VirtualNetwork::SendStreamDataLocked(Socket& s, std::span<const u8> data) {
    if (s.error != 0) return -std::exchange(s.error, 0);
    if (s.connecting) return -bsd_errno::kAgain;
    if (s.shut_wr) return -bsd_errno::kPipe;
    if (!s.connected) return -bsd_errno::kNotConn;
    // One send may run past the window, so callers never see a short write below kMaxStreamSend.
    if (s.tx_in_flight >= kStreamWindow) return -bsd_errno::kAgain;
    data = data.first(std::min(data.size(), kMaxStreamSend));
    s.tx_in_flight += data.size();
    for (std::size_t off = 0; off < data.size(); off += kStreamChunk) {
        SendStreamLocked(FrameType::StreamData, s.local.port, s.peer,
                         data.subspan(off, std::min(kStreamChunk, data.size() - off)));
    }
    return static_cast<i32>(data.size());
}

i32 VirtualNetwork::ReadStreamLocked(Socket& s, std::span<u8> out, bool peek) {
    if (s.rx.empty()) {
        if (s.error != 0) return -std::exchange(s.error, 0);
        if (s.shut_rd) return 0;
        return s.connected || s.connecting ? -bsd_errno::kAgain : -bsd_errno::kNotConn;
    }
    std::size_t copied = 0;
    std::size_t offset = s.rx_offset;
    for (std::size_t i = 0; i < s.rx.size() && copied < out.size(); ++i, offset = 0) {
        const auto& chunk = s.rx[i].data;
        const std::size_t n = std::min(out.size() - copied, chunk.size() - offset);
        std::memcpy(out.data() + copied, chunk.data() + offset, n);
        copied += n;
    }
    if (peek) return static_cast<i32>(copied);

    s.rx_bytes -= copied;
    s.rx_offset += copied;
    while (!s.rx.empty() && s.rx_offset >= s.rx.front().data.size()) {
        s.rx_offset -= s.rx.front().data.size();
        s.rx.pop_front();
    }
    s.rx_unacked += copied;
    if (s.connected && (s.rx.empty() || s.rx_unacked >= kStreamWindow / 4)) {
        const u32 consumed = static_cast<u32>(std::exchange(s.rx_unacked, 0));
        SendStreamLocked(FrameType::StreamAck, s.local.port, s.peer, AsBytes(consumed));
    }
    RefreshSocketSignalLocked(s);
    return static_cast<i32>(copied);
}

void VirtualNetwork::FailStreamLocked(Socket& s, i32 error) {
    s.error = error;
    s.connecting = false;
    s.connected = false;
    s.shut_rd = true;
    s.shut_wr = true;
    RefreshSocketSignalLocked(s);
}

void VirtualNetwork::HandleStreamFrameLocked(FrameType type, SockAddr from, u16 local_port,
                                             std::span<const u8> body) {
    if (type == FrameType::StreamOpen) {
        Socket* listener = nullptr;
        for (auto& [id, s] : sockets_) {
            if (s->listening && !s->shut_rd && s->local.port == local_port) listener = s.get();
        }
        if (!listener || listener->accept_queue.size() >= listener->backlog || sockets_.size() >= kMaxSockets ||
            FindStreamLocked(from, local_port)) {
            SendStreamLocked(FrameType::StreamReset, local_port, from);
            return;
        }
        auto child = std::make_unique<Socket>();
        child->id = next_socket_id_++;
        child->type = kSockTypeStream;
        child->protocol = listener->protocol;
        child->bound = true;
        child->accepted = true;
        child->connected = true;
        child->local = {local_ip_, local_port};
        child->peer = from;
        listener->accept_queue.push_back(child->id);
        sockets_[child->id] = std::move(child);
        SendStreamLocked(FrameType::StreamAccept, local_port, from);
        RefreshSocketSignalLocked(*listener);
        return;
    }

    Socket* s = FindStreamLocked(from, local_port);
    if (!s) {
        if (type == FrameType::StreamAccept || type == FrameType::StreamData) {
            SendStreamLocked(FrameType::StreamReset, local_port, from);
        }
        return;
    }
    switch (type) {
        case FrameType::StreamAccept:
            s->connecting = false;
            s->connected = true;
            break;
        case FrameType::StreamData: {
            if (s->shut_rd || body.empty()) break;
            if (s->rx_bytes + body.size() > kMaxStreamRxBytes) {
                SendStreamLocked(FrameType::StreamReset, local_port, from);
                FailStreamLocked(*s, bsd_errno::kConnReset);
                break;
            }
            s->rx_bytes += body.size();
            s->rx.push_back({from, {body.begin(), body.end()}});
            break;
        }
        case FrameType::StreamAck: {
            u32 consumed = 0;
            if (ReadStruct(body, consumed)) s->tx_in_flight -= std::min<std::size_t>(s->tx_in_flight, consumed);
            break;
        }
        case FrameType::StreamClose:
            s->shut_rd = true;
            break;
        case FrameType::StreamReset:
            FailStreamLocked(*s, s->connecting ? bsd_errno::kConnRefused : bsd_errno::kConnReset);
            break;
        default:
            break;
    }
    RefreshSocketSignalLocked(*s);
}

// ---------------------------------------------------------------------------
// Network registry
// ---------------------------------------------------------------------------

namespace {
std::mutex g_registry_mutex;
std::unordered_map<const HorizonKernel*, VirtualNetwork*>& Registry() {
    static std::unordered_map<const HorizonKernel*, VirtualNetwork*> map;
    return map;
}
}  // namespace

VirtualNetwork& DefaultNetwork() {
    static VirtualNetwork network;
    return network;
}

VirtualNetwork& NetworkFor(const HorizonKernel& kernel) {
    std::lock_guard lock(g_registry_mutex);
    auto& reg = Registry();
    auto it = reg.find(&kernel);
    return it != reg.end() ? *it->second : DefaultNetwork();
}

void AttachNetwork(const HorizonKernel& kernel, VirtualNetwork* network) {
    std::lock_guard lock(g_registry_mutex);
    if (network) {
        Registry()[&kernel] = network;
    } else {
        Registry().erase(&kernel);
    }
}

}  // namespace wasmnx::runtime::ldn
