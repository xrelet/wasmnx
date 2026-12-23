#include "runtime/services/friend_service.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <ctime>
#include <optional>
#include <span>

#include "runtime/services/default_avatar_jpeg.hpp"
#include "runtime/services/services.hpp"

namespace wasmnx::runtime {

void FriendList::Set(std::vector<FriendEntry> friends) {
    std::vector<std::weak_ptr<KWritableEvent>> listeners;
    {
        std::lock_guard lock(mutex_);
        friends_ = std::move(friends);
        std::erase_if(listeners_, [](const auto& e) { return e.expired(); });
        listeners = listeners_;
    }
    for (const auto& weak : listeners) {
        if (auto event = weak.lock()) event->Signal();
    }
}

std::vector<FriendEntry> FriendList::Snapshot() const {
    std::lock_guard lock(mutex_);
    return friends_;
}

bool FriendList::Empty() const {
    std::lock_guard lock(mutex_);
    return friends_.empty();
}

std::shared_ptr<const InstalledTitleEntry> FriendList::FindTitle(u64 title_id) const {
    std::lock_guard lock(mutex_);
    for (const auto& f : friends_) {
        if (f.title && f.application_id == title_id) return f.title;
    }
    return nullptr;
}

void FriendList::AddListener(std::weak_ptr<KWritableEvent> event) {
    std::lock_guard lock(mutex_);
    listeners_.push_back(std::move(event));
}

FriendList& DefaultFriendList() {
    static FriendList list;
    return list;
}

namespace {

using Uid = std::array<u8, 16>;

constexpr std::size_t kNicknameSize = 0x21;
constexpr u16 kDetailedInfoSize = 0x800;
constexpr u32 kPresenceOnline = 1;
constexpr u32 kPresenceOnlinePlay = 2;
constexpr u32 kNotificationFriendListUpdate = 1;

struct FriendFilter {
    u32 presence = 0;  // 0 any, 1 online, 2 online play, 3 either
    u8 favorite_only = 0;
    u8 same_app_presence_only = 0;
    u8 same_app_played_only = 0;
    u8 any_app_played_only = 0;
    u64 presence_group_id = 0;
};
static_assert(sizeof(FriendFilter) == 0x10);

template <std::size_t N>
void Put(std::array<u8, N>& record, std::size_t offset, const void* data, std::size_t size) {
    std::memcpy(record.data() + offset, data, size);
}

template <std::size_t N>
void PutIdentity(std::array<u8, N>& record, const Uid& user, const FriendEntry& f) {
    Put(record, 0x00, user.data(), user.size());
    Put(record, 0x10, &f.id, sizeof(f.id));
    Put(record, 0x18, f.name.data(), std::min(f.name.size(), kNicknameSize - 1));
}

u32 PresenceOf(const FriendEntry& f) {
    return f.playing ? kPresenceOnlinePlay : kPresenceOnline;
}

// FriendImpl
std::array<u8, 0x200> MakeRecord(const Uid& user, const FriendEntry& f) {
    std::array<u8, 0x200> r{};
    PutIdentity(r, user, f);
    const i64 now = static_cast<i64>(std::time(nullptr));
    const u32 status = PresenceOf(f);
    Put(r, 0x40, user.data(), user.size());
    Put(r, 0x50, &now, sizeof(now));
    Put(r, 0x58, &status, sizeof(status));
    r[0x128] = 1;  // valid
    return r;
}

// Record used by the friend list commands of system version 20 and later
std::array<u8, 0x220> MakeRecordV2(const Uid& user, const FriendEntry& f) {
    std::array<u8, 0x220> r{};
    PutIdentity(r, user, f);
    const i64 now = static_cast<i64>(std::time(nullptr));
    Put(r, 0xE0, &f.application_id, sizeof(u64));
    Put(r, 0xF0, &f.application_id, sizeof(u64));  // presence group
    Put(r, 0xF8, &now, sizeof(now));
    r[0x100] = static_cast<u8>(PresenceOf(f));
    r[0x21F] = 1;  // valid
    return r;
}

std::vector<FriendEntry> FilteredFriends(const FriendFilter& filter) {
    auto friends = DefaultFriendList().Snapshot();
    std::erase_if(friends, [&](const FriendEntry& f) {
        if (filter.favorite_only != 0) return true;
        if (filter.presence == 2 && !f.playing) return true;
        const bool same_app = filter.same_app_presence_only != 0 || filter.same_app_played_only != 0;
        return same_app && f.application_id != filter.presence_group_id;
    });
    return friends;
}

std::optional<FriendEntry> FindFriend(u64 id) {
    for (auto& f : DefaultFriendList().Snapshot()) {
        if (f.id == id) return f;
    }
    return std::nullopt;
}

class FriendSessionService final : public IService {
public:
    FriendSessionService() : event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IFriendService"; }
    u16 PointerBufferSize() const override { return kDetailedInfoSize; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetCompletionEvent
                if (event_.writable) event_.writable->Signal();
                return ctx.PushCopyHandle(event_.readable);
            case 10100: {  // GetFriendListIds(i32 offset, Uid, FriendFilter) -> i32 count, C ids
                std::vector<u64> ids;
                for (const auto& f : Page(ctx)) ids.push_back(f.id);
                const std::size_t count = std::min<std::size_t>(ids.size(), ctx.OutPointerSize(0) / sizeof(u64));
                if (count > 0) ctx.WriteOutPointer(ids.data(), count * sizeof(u64), 0);
                ctx.resp.Push<i32>(static_cast<i32>(count));
                return svc_result::kSuccess;
            }
            case 10101:  // GetFriendList(i32 offset, Uid, FriendFilter) -> i32 count, B FriendImpl[]
                return WriteList(ctx, MakeRecord);
            case 20108:  // GetFriendList of system version 20 and later
                return WriteList(ctx, MakeRecordV2);
            case 10102:  // UpdateFriendInfo(Uid, X ids) -> B FriendImpl[]
                return WriteRecordsById(ctx, MakeRecord);
            case 20109:  // UpdateFriendInfo of system version 20 and later
                return WriteRecordsById(ctx, MakeRecordV2);
            case 20102:    // GetFriendDetailedInfo(Uid, id) -> C 0x800
            case 20107: {  // The same, system version 20 and later
                Uid user{};
                u64 id = 0;
                ctx.req.ReadArg(0, user);
                ctx.req.ReadArg(0x10, id);
                std::array<u8, kDetailedInfoSize> info{};
                if (const auto f = FindFriend(id)) {
                    PutIdentity(info, user, *f);
                    info[0x520] = 1;  // valid
                    const i64 now = static_cast<i64>(std::time(nullptr));
                    Put(info, 0x5D0, &now, sizeof(now));  // friends since
                }
                const u64 size = std::min<u64>(ctx.OutPointerSize(0), info.size());
                if (size > 0) ctx.WriteOutPointer(info.data(), static_cast<std::size_t>(size), 0);
                return svc_result::kSuccess;
            }
            case 20110:    // LoadFriendSetting(Uid, id) -> C 0x40
            case 20111: {  // The same with a note, system version 20 and later -> C 0x80
                std::array<u8, 0x18> key{};
                ctx.req.ReadArg(0, key);
                std::array<u8, 0x80> setting{};
                Put(setting, 0, key.data(), key.size());
                const u64 size = std::min<u64>(ctx.OutPointerSize(0), ctx.req.command_id == 20110 ? 0x40 : 0x80);
                if (size > 0) ctx.WriteOutPointer(setting.data(), static_cast<std::size_t>(size), 0);
                return svc_result::kSuccess;
            }
            case 20100: {  // GetFriendCount(Uid, FriendFilter) -> i32
                FriendFilter filter{};
                ctx.req.ReadArg(0x10, filter);
                ctx.resp.Push<i32>(static_cast<i32>(FilteredFriends(filter).size()));
                return svc_result::kSuccess;
            }
            case 10120:  // CheckFriendListAvailability -> bool
            case 10420:  // CheckBlockedUserListAvailability -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 10110: {  // GetFriendProfileImage(Uid, id) -> i32 size, B jpeg
                // The overlay applet drops its notification without a picture
                const auto f = FindFriend(ctx.req.ReadArgOr<u64>(0x10, 0));
                std::span<const u8> image{kDefaultAvatarJpeg};
                if (f && !f->image_jpeg.empty()) image = f->image_jpeg;
                const u64 capacity = ctx.OutAutoBufferSize(0);
                if (capacity >= image.size()) ctx.WriteOutAutoBuffer(image.data(), image.size(), 0);
                ctx.resp.Push<i32>(static_cast<i32>(capacity >= image.size() ? image.size() : 0));
                return svc_result::kSuccess;
            }
            case 10400:  // GetBlockedUserListIds -> i32
            case 20101:  // GetNewlyFriendCount -> i32
            case 22010:  // GetReceivedFriendInvitationCount -> i32
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 20200:  // GetReceivedFriendRequestCount -> i32 unread, i32 read
                ctx.resp.PushZero(2 * sizeof(i32));
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    static std::vector<FriendEntry> Page(IpcContext& ctx) {
        FriendFilter filter{};
        ctx.req.ReadArg(0x18, filter);
        auto friends = FilteredFriends(filter);
        const i32 offset = std::max(0, ctx.req.ReadArgOr<i32>(0, 0));
        friends.erase(friends.begin(), friends.begin() + std::min<std::size_t>(friends.size(), offset));
        return friends;
    }

    template <typename Make>
    static Result WriteList(IpcContext& ctx, Make make) {
        Uid user{};
        ctx.req.ReadArg(8, user);
        const auto friends = Page(ctx);
        constexpr std::size_t kSize = sizeof(make(user, FriendEntry{}));
        const std::size_t count = std::min<std::size_t>(friends.size(), ctx.OutAutoBufferSize(0) / kSize);
        std::vector<u8> out;
        for (std::size_t i = 0; i < count; ++i) {
            const auto record = make(user, friends[i]);
            out.insert(out.end(), record.begin(), record.end());
        }
        if (!out.empty()) ctx.WriteOutAutoBuffer(out.data(), out.size(), 0);
        ctx.resp.Push<i32>(static_cast<i32>(count));
        return svc_result::kSuccess;
    }

    template <typename Make>
    static Result WriteRecordsById(IpcContext& ctx, Make make) {
        Uid user{};
        ctx.req.ReadArg(0, user);
        const auto ids = ctx.ReadInAutoBuffer(0);
        std::vector<u8> out;
        for (std::size_t off = 0; off + sizeof(u64) <= ids.size(); off += sizeof(u64)) {
            u64 id = 0;
            std::memcpy(&id, ids.data() + off, sizeof(id));
            const auto f = FindFriend(id);
            const auto record = f ? make(user, *f) : decltype(make(user, *f)){};
            out.insert(out.end(), record.begin(), record.end());
        }
        const u64 size = std::min<u64>(out.size(), ctx.OutAutoBufferSize(0));
        if (size > 0) ctx.WriteOutAutoBuffer(out.data(), static_cast<std::size_t>(size), 0);
        return svc_result::kSuccess;
    }

    KEventPair event_;
};

class FriendNotificationService final : public IService {
public:
    FriendNotificationService() : event_(KEventPair::Create(false)) {
        DefaultFriendList().AddListener(event_.writable);
    }
    const char* Name() const override { return "INotificationService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            case 1:  // Clear
                event_.readable->Clear();
                return svc_result::kSuccess;
            case 2: {  // Pop -> {u32 type, u32 pad, u64 id}; type 0 when nothing happened
                const bool changed = event_.readable->IsSignaled();
                event_.readable->Clear();
                ctx.resp.Push<u32>(changed ? kNotificationFriendListUpdate : 0);
                ctx.resp.PushZero(0xC);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
};

class FriendFactoryService final : public IService {
public:
    explicit FriendFactoryService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }
    u16 PointerBufferSize() const override { return kDetailedInfoSize; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateFriendService
            case 2:  // CreateDaemonSuspendSessionService
                return ctx.PushInterface(std::make_shared<FriendSessionService>());
            case 1:  // CreateNotificationService
                return ctx.PushInterface(std::make_shared<FriendNotificationService>());
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

}  // namespace

std::shared_ptr<IService> CreateFriendService(const char* name) {
    return std::make_shared<FriendFactoryService>(name);
}

}  // namespace wasmnx::runtime
