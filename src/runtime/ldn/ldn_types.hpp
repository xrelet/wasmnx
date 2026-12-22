#pragma once

// Horizon local wireless (ldn) wire structures. Layouts follow the nn::ldn ABI used by
// IUserLocalCommunicationService; sizes are pinned with static_asserts.

#include <array>
#include <cstddef>
#include <cstring>

#include "common/types.hpp"

namespace wasmnx::runtime::ldn {

inline constexpr std::size_t kSsidLengthMax = 32;
inline constexpr std::size_t kAdvertiseDataSizeMax = 384;
inline constexpr std::size_t kUserNameBytesMax = 32;
inline constexpr std::size_t kPassphraseLengthMax = 64;
inline constexpr int kNodeCountMax = 8;
inline constexpr int kStationCountMax = kNodeCountMax - 1;

enum class State : u32 {
    None = 0,
    Initialized = 1,
    AccessPointOpened = 2,
    AccessPointCreated = 3,
    StationOpened = 4,
    StationConnected = 5,
    Error = 6,
};

enum class DisconnectReason : i16 {
    Unknown = -1,
    None = 0,
    DisconnectedByUser = 1,
    DisconnectedBySystem = 2,
    DestroyedByUser = 3,
    DestroyedBySystem = 4,
    Rejected = 5,
    SignalLost = 6,
};

namespace node_state_change {
inline constexpr u8 kNone = 0;
inline constexpr u8 kConnect = 1;
inline constexpr u8 kDisconnect = 2;
}  // namespace node_state_change

namespace scan_filter_flag {
inline constexpr u32 kLocalCommunicationId = 1u << 0;
inline constexpr u32 kSessionId = 1u << 1;
inline constexpr u32 kNetworkType = 1u << 2;
inline constexpr u32 kMacAddress = 1u << 3;
inline constexpr u32 kSsid = 1u << 4;
inline constexpr u32 kSceneId = 1u << 5;
}  // namespace scan_filter_flag

inline constexpr u8 kPackedNetworkTypeLdn = 2;
inline constexpr i16 kWifiChannelDefault = 0;
inline constexpr i16 kWifiChannel24_6 = 6;
inline constexpr u8 kAcceptPolicyAcceptAll = 0;
inline constexpr u8 kAcceptPolicyRejectAll = 1;

struct SessionId {
    u64 high;
    u64 low;
};
static_assert(sizeof(SessionId) == 0x10);

struct IntentId {
    u64 local_communication_id;
    u8 reserved1[2];
    u16 scene_id;
    u8 reserved2[4];
};
static_assert(sizeof(IntentId) == 0x10);

struct NetworkId {
    IntentId intent_id;
    SessionId session_id;
};
static_assert(sizeof(NetworkId) == 0x20);

struct Ssid {
    u8 length;
    char raw[kSsidLengthMax + 1];
};
static_assert(sizeof(Ssid) == 0x22);

struct MacAddress {
    u8 raw[6];
};
static_assert(sizeof(MacAddress) == 6);

struct CommonNetworkInfo {
    MacAddress bssid;
    Ssid ssid;
    i16 channel;
    i8 link_level;
    u8 network_type;
    u8 reserved[4];
};
static_assert(sizeof(CommonNetworkInfo) == 0x30);

// ipv4_address is stored host-order (0x0A720001 for 10.114.0.1), as nn::ldn exposes it.
struct NodeInfo {
    u32 ipv4_address;
    MacAddress mac_address;
    i8 node_id;
    u8 is_connected;
    u8 user_name[kUserNameBytesMax + 1];
    u8 reserved1;
    i16 local_communication_version;
    u8 reserved2[0x10];
};
static_assert(sizeof(NodeInfo) == 0x40);

struct LdnNetworkInfo {
    u8 security_parameter[0x10];
    u16 security_mode;
    u8 station_accept_policy;
    u8 has_action_frame;
    u8 padding[2];
    u8 node_count_max;
    u8 node_count;
    NodeInfo nodes[kNodeCountMax];
    u8 reserved1[2];
    u16 advertise_data_size;
    u8 advertise_data[kAdvertiseDataSizeMax];
    u8 reserved2[0x8C];
    u64 random_authentication_id;
};
static_assert(sizeof(LdnNetworkInfo) == 0x430);
static_assert(offsetof(LdnNetworkInfo, nodes) == 0x18);
static_assert(offsetof(LdnNetworkInfo, advertise_data_size) == 0x21A);
static_assert(offsetof(LdnNetworkInfo, random_authentication_id) == 0x428);

struct NetworkInfo {
    NetworkId network_id;
    CommonNetworkInfo common;
    LdnNetworkInfo ldn;
};
static_assert(sizeof(NetworkInfo) == 0x480);
static_assert(offsetof(NetworkInfo, ldn) == 0x50);

struct SecurityConfig {
    u16 security_mode;
    u16 passphrase_size;
    u8 passphrase[kPassphraseLengthMax];
};
static_assert(sizeof(SecurityConfig) == 0x44);

struct SecurityParameter {
    u8 data[0x10];
    SessionId session_id;
};
static_assert(sizeof(SecurityParameter) == 0x20);

struct UserConfig {
    u8 user_name[kUserNameBytesMax + 1];
    u8 reserved[0xF];
};
static_assert(sizeof(UserConfig) == 0x30);

struct NetworkConfig {
    IntentId intent_id;
    i16 channel;
    u8 node_count_max;
    u8 reserved1;
    u16 local_communication_version;
    u8 reserved2[0xA];
};
static_assert(sizeof(NetworkConfig) == 0x20);

struct ScanFilter {
    NetworkId network_id;
    u32 network_type;
    MacAddress mac_address;
    Ssid ssid;
    u8 reserved[0x10];
    u32 flag;
};
static_assert(sizeof(ScanFilter) == 0x60);
static_assert(offsetof(ScanFilter, flag) == 0x5C);

struct AddressEntry {
    u32 ipv4_address;
    MacAddress mac_address;
    u8 reserved[2];
};
static_assert(sizeof(AddressEntry) == 0xC);

struct NodeLatestUpdate {
    u8 state_change;
    u8 reserved[7];
};
static_assert(sizeof(NodeLatestUpdate) == 8);

// CMIF raw argument layouts for the commands that take structs.
inline constexpr std::size_t kCreateNetworkUserConfigOffset = 0x44;
inline constexpr std::size_t kCreateNetworkNetworkConfigOffset = 0x78;
inline constexpr std::size_t kCreateNetworkPrivateSecurityParamOffset = 0x44;
inline constexpr std::size_t kCreateNetworkPrivateUserConfigOffset = 0x64;
inline constexpr std::size_t kCreateNetworkPrivateNetworkConfigOffset = 0x98;
inline constexpr std::size_t kConnectUserConfigOffset = 0x44;
inline constexpr std::size_t kConnectVersionOffset = 0x74;
inline constexpr std::size_t kConnectOptionOffset = 0x78;
inline constexpr std::size_t kConnectPrivateSecurityParamOffset = 0x44;
inline constexpr std::size_t kConnectPrivateUserConfigOffset = 0x64;
inline constexpr std::size_t kConnectPrivateVersionOffset = 0x94;
inline constexpr std::size_t kConnectPrivateNetworkConfigOffset = 0xA0;
inline constexpr std::size_t kScanFilterOffset = 0x8;

}  // namespace wasmnx::runtime::ldn
