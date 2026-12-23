#pragma once

// Virtual local-wireless network shared by the ldn services and the bsd socket layer.
//
// Each emulator instance owns one VirtualNetwork. Guest-visible LDN control traffic and UDP
// datagrams on the LDN subnet are encoded as frames and queued for the host page, which carries
// them to the other room members (WebRTC data channels or a BroadcastChannel) and pushes the
// frames it receives back with PushInbound. Nothing here blocks: callers that need to wait park
// the guest thread through IpcContext::Defer on one of the NetSignal objects.

#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include "common/types.hpp"
#include "runtime/kernel/k_object.hpp"
#include "runtime/ldn/ldn_types.hpp"

namespace wasmnx::runtime {
class HorizonKernel;
}

namespace wasmnx::runtime::ldn {

// Frame layout (little endian): u32 magic, u8 version, u8 type, u16 flags, u32 src_ip,
// u32 dst_ip, u32 payload_len, payload. IPs are host-order u32 (10.114.0.1 = 0x0A720001).
inline constexpr u32 kFrameMagic = 0x4C584E57u;  // "WNXL"
inline constexpr u8 kFrameVersion = 1;
inline constexpr std::size_t kFrameHeaderSize = 20;
inline constexpr std::size_t kMaxFramePayload = 0xFFFF;
inline constexpr u16 kFrameFlagBroadcast = 1u << 0;
inline constexpr u32 kBroadcastIp = 0xFFFFFFFFu;

enum class FrameType : u8 {
    ScanRequest = 1,
    ScanResponse = 2,
    Connect = 3,
    SyncNetwork = 4,
    Disconnect = 5,
    DestroyNetwork = 6,
    Reject = 7,
    // TCP between two members. Every payload starts with u16 source port, u16 destination port.
    StreamOpen = 8,
    StreamAccept = 9,
    StreamData = 10,
    StreamAck = 11,    // u32 bytes the reader consumed
    StreamClose = 12,  // the sender will write no more
    StreamReset = 13,
    UdpData = 16,
};

struct FrameHeader {
    u32 magic = kFrameMagic;
    u8 version = kFrameVersion;
    FrameType type = FrameType::ScanRequest;
    u16 flags = 0;
    u32 src_ip = 0;
    u32 dst_ip = 0;
    u32 payload_len = 0;
};
static_assert(sizeof(FrameHeader) == kFrameHeaderSize);

inline constexpr u32 kDefaultSubnet = 0x0A720000u;   // 10.114.0.0
inline constexpr u32 kDefaultNetmask = 0xFFFF0000u;  // /16
inline constexpr u32 kDefaultLocalIp = 0x0A720001u;

// Synchronization object whose signaled flag is driven by the network (readable data, connect
// completion). Waiting guest threads are re-checked by the kernel scheduler.
class NetSignal final : public KSynchronizationObject {
public:
    NetSignal() : KSynchronizationObject(KObjectType::ReadableEvent) {}
};

// Linux-style errno values, as returned by the Horizon bsd service.
namespace bsd_errno {
inline constexpr i32 kBadf = 9;
inline constexpr i32 kAgain = 11;
inline constexpr i32 kAccess = 13;
inline constexpr i32 kInval = 22;
inline constexpr i32 kMfile = 24;
inline constexpr i32 kPipe = 32;
inline constexpr i32 kMsgSize = 90;
inline constexpr i32 kOpNotSupp = 95;
inline constexpr i32 kAddrInUse = 98;
inline constexpr i32 kAddrNotAvail = 99;
inline constexpr i32 kNetUnreach = 101;
inline constexpr i32 kConnReset = 104;
inline constexpr i32 kIsConn = 106;
inline constexpr i32 kNotConn = 107;
inline constexpr i32 kTimedOut = 110;
inline constexpr i32 kConnRefused = 111;
inline constexpr i32 kAlready = 114;
inline constexpr i32 kInProgress = 115;
}  // namespace bsd_errno

struct SockAddr {
    u32 ip = 0;    // host order
    u16 port = 0;  // host order
};

struct Datagram {
    SockAddr from;
    std::vector<u8> data;
};

class VirtualNetwork {
public:
    VirtualNetwork();
    ~VirtualNetwork();
    VirtualNetwork(const VirtualNetwork&) = delete;
    VirtualNetwork& operator=(const VirtualNetwork&) = delete;

    // ---- host side (exports used by the page) ----
    // online: the page is in a room and forwards frames. While offline, outbound frames are dropped.
    void Configure(u32 local_ip, u32 netmask, bool online);
    bool Online() const;
    // Feature switch, set by the page before a title starts. While disabled, ldn:* sessions get
    // the inert services and never touch this network.
    void SetEnabled(bool enabled);
    bool Enabled() const;
    u32 LocalIp() const;
    u32 Netmask() const;
    std::size_t OutboundCount() const;
    // Copies the oldest outbound frame into dst. Returns its size, 0 when the queue is empty, or
    // the required size (without dequeuing) when cap is too small.
    std::size_t PopOutbound(u8* dst, std::size_t cap);
    void PushInbound(const u8* data, std::size_t size);
    // A room member left: hosts drop that station, stations lose their host.
    void OnPeerLost(u32 ip);
    // Drops every LDN and socket state (emulator teardown or title switch).
    void Reset();

    // ---- ldn ----
    State LdnState() const;
    DisconnectReason LdnDisconnectReason() const;
    Result LdnInitialize();
    Result LdnFinalize();
    Result LdnOpenAccessPoint();
    Result LdnCloseAccessPoint();
    Result LdnCreateNetwork(const SecurityConfig& security, const SecurityParameter* security_param,
                            const UserConfig& user, const NetworkConfig& config);
    Result LdnDestroyNetwork();
    Result LdnSetAdvertiseData(std::span<const u8> data);
    Result LdnSetStationAcceptPolicy(u8 policy);
    Result LdnReject(u32 node_id);
    Result LdnOpenStation();
    Result LdnCloseStation();
    // Sends the connect request. The station becomes connected when the host's SyncNetwork
    // arrives; ConnectSignal() fires on success or rejection.
    Result LdnBeginConnect(const NetworkInfo& target, const UserConfig& user, u16 version);
    // Result of the last connect attempt: success once connected, kConnectPending while waiting.
    Result LdnConnectStatus(bool timed_out);
    Result LdnDisconnect();
    Result LdnGetNetworkInfo(NetworkInfo& out) const;
    Result LdnGetNetworkInfoLatestUpdate(NetworkInfo& out, std::span<NodeLatestUpdate> updates);
    void LdnSendScanRequest();
    u16 LdnCollectScanResults(std::span<NetworkInfo> out, const ScanFilter& filter) const;
    // Looks up a recently scanned network by session id (ConnectPrivate).
    bool LdnFindScanned(const SessionId& session, NetworkInfo& out) const;
    std::shared_ptr<NetSignal> ConnectSignal() const { return connect_signal_; }
    std::shared_ptr<NetSignal> ScanSignal() const { return scan_signal_; }
    // Signaled whenever the ldn state or node list changes (one entry per attached service).
    void AddStateListener(const std::shared_ptr<KWritableEvent>& event);

    // ---- sockets (bsd layer) ----
    // A virtual socket is only handed out while the network is usable (in a room, or an LDN
    // network exists), so titles keep the old unreachable behaviour otherwise.
    bool SocketsAvailable() const;
    i32 SocketCreate(u32 type, u32 protocol);  // returns socket id (> 0) or -errno
    void SocketClose(i32 id);
    i32 SocketBind(i32 id, SockAddr addr);
    // Streams answer -kInProgress; SocketConnectStatus tells how the attempt went.
    i32 SocketConnect(i32 id, SockAddr addr);
    i32 SocketConnectStatus(i32 id);
    i32 SocketListen(i32 id, i32 backlog);
    // Takes one established connection. Returns its socket id, or -errno (-kAgain when none waits).
    i32 SocketAccept(i32 id, SockAddr* peer);
    i32 SocketSendTo(i32 id, const SockAddr* to, std::span<const u8> data);
    // Pops one datagram, or the next bytes of a stream (0 once the peer closed it). Returns bytes
    // copied, or -errno (-kAgain when empty).
    i32 SocketRecvFrom(i32 id, std::span<u8> out, SockAddr* from, bool peek);
    bool SocketReadable(i32 id) const;
    bool SocketWritable(i32 id) const;
    // Pending error (SO_ERROR), 0 when there is none.
    i32 SocketError(i32 id, bool consume);
    std::size_t SocketPendingBytes(i32 id) const;
    i32 SocketGetName(i32 id, SockAddr& out) const;
    i32 SocketGetPeer(i32 id, SockAddr& out) const;
    bool SocketExists(i32 id) const;
    u32 SocketType(i32 id) const;
    void SocketSetNonBlocking(i32 id, bool nonblocking);
    bool SocketNonBlocking(i32 id) const;
    void SocketSetReuseAddr(i32 id, bool reuse);
    void SocketSetBroadcast(i32 id, bool enabled);
    void SocketSetRecvTimeoutNs(i32 id, i64 timeout_ns);
    i64 SocketRecvTimeoutNs(i32 id) const;
    void SocketShutdown(i32 id, i32 how);
    // A signal fired as soon as one of read_ids is readable or one of write_ids is writable
    // (immediately if one already is).
    std::shared_ptr<NetSignal> SocketWaiter(std::span<const i32> read_ids, std::span<const i32> write_ids = {});

    static constexpr Result kConnectPending{203, 0x1FFF};

private:
    struct Socket;
    struct Station {
        bool connected = false;
        u32 ip = 0;
    };

    void QueueFrameLocked(FrameType type, u32 dst_ip, std::span<const u8> payload);
    void HandleLdnFrameLocked(const FrameHeader& h, std::span<const u8> payload);
    void HandleUdpFrameLocked(const FrameHeader& h, std::span<const u8> payload);
    void DeliverDatagramLocked(u32 dst_ip, u16 dst_port, SockAddr from, std::span<const u8> data,
                               bool broadcast);
    void HandleStreamFrameLocked(FrameType type, SockAddr from, u16 local_port, std::span<const u8> body);
    void SendStreamLocked(FrameType type, u16 local_port, SockAddr to, std::span<const u8> body = {});
    i32 SendStreamDataLocked(Socket& s, std::span<const u8> data);
    i32 ReadStreamLocked(Socket& s, std::span<u8> out, bool peek);
    void FailStreamLocked(Socket& s, i32 error);
    void EraseSocketLocked(i32 id);
    Socket* FindStreamLocked(SockAddr peer, u16 local_port);
    void ResetStationsLocked();
    void UpdateNodesLocked();
    void TrackNodeChangesLocked();
    void SetStateLocked(State s);
    void NotifyStateChangeLocked();
    void FillOwnNodeLocked(NodeInfo& node, const UserConfig& user, u16 version) const;
    MacAddress MacForIp(u32 ip) const;
    bool IsLdnDestinationLocked(u32 ip) const;
    u16 AllocEphemeralPortLocked();
    Socket* FindSocketLocked(i32 id);
    const Socket* FindSocketLocked(i32 id) const;
    void RefreshSocketSignalLocked(Socket& s);
    u64 NextRandom();

    mutable std::recursive_mutex mutex_;
    u32 local_ip_ = kDefaultLocalIp;
    u32 netmask_ = kDefaultNetmask;
    bool online_ = false;
    bool enabled_ = false;
    std::deque<std::vector<u8>> outbound_;
    std::size_t outbound_bytes_ = 0;

    // ldn state
    State state_ = State::None;
    DisconnectReason disconnect_reason_ = DisconnectReason::None;
    NetworkInfo network_info_{};
    Station stations_[kStationCountMax]{};
    u8 node_last_connected_[kNodeCountMax]{};
    u8 node_changes_[kNodeCountMax]{};
    u8 accept_policy_ = kAcceptPolicyAcceptAll;
    u32 host_ip_ = 0;
    NodeInfo own_node_{};
    Result connect_result_{};
    bool connect_pending_ = false;
    struct ScanEntry {
        NetworkInfo info;
        u64 seen_ms;
    };
    std::vector<ScanEntry> scan_results_;
    std::vector<std::weak_ptr<KWritableEvent>> state_listeners_;
    u8 pending_advertise_[kAdvertiseDataSizeMax]{};
    u16 pending_advertise_size_ = 0;
    SessionId connect_session_{};
    std::shared_ptr<NetSignal> connect_signal_;
    std::shared_ptr<NetSignal> scan_signal_;
    u64 rng_state_ = 0;

    // sockets
    std::unordered_map<i32, std::unique_ptr<Socket>> sockets_;
    i32 next_socket_id_ = 1;
    u16 next_ephemeral_port_ = 49152;
};

// Network used by services running under the given kernel. Defaults to one process-wide
// instance; tests can attach separate networks to separate kernels.
VirtualNetwork& NetworkFor(const HorizonKernel& kernel);
void AttachNetwork(const HorizonKernel& kernel, VirtualNetwork* network);
VirtualNetwork& DefaultNetwork();

namespace ldn_result {
inline constexpr u32 kModule = 203;
inline constexpr Result kDeviceDisabled{kModule, 22};
inline constexpr Result kInvalidState{kModule, 32};
inline constexpr Result kNodeNotFound{kModule, 48};
inline constexpr Result kConnectFailure{kModule, 64};
inline constexpr Result kConnectNotFound{kModule, 65};
inline constexpr Result kConnectTimeout{kModule, 66};
inline constexpr Result kConnectRejected{kModule, 67};
inline constexpr Result kInvalidArgument{kModule, 96};
inline constexpr Result kInvalidObject{kModule, 97};
inline constexpr Result kVersionTooLow{kModule, 113};
inline constexpr Result kVersionTooHigh{kModule, 114};
inline constexpr Result kTooManyPlayers{kModule, 144};
}  // namespace ldn_result

}  // namespace wasmnx::runtime::ldn
