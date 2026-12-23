#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/types.hpp"
#include "runtime/kernel/k_object.hpp"
#include "runtime/services/services.hpp"

namespace wasmnx::runtime {

struct FriendEntry {
    u64 id = 0;
    u64 application_id = 0;  // 0 when no title is running
    std::string name;        // UTF-8, at most 32 bytes
    bool playing = false;
    std::vector<u8> image_jpeg;  // empty for the default picture
    // What the friend's side says about its title, for titles that are not installed here
    std::shared_ptr<const InstalledTitleEntry> title;
};

// Players of the current local wireless room, shown to guest code as online friends.
class FriendList {
public:
    void Set(std::vector<FriendEntry> friends);
    std::vector<FriendEntry> Snapshot() const;
    bool Empty() const;
    std::shared_ptr<const InstalledTitleEntry> FindTitle(u64 title_id) const;
    // Signaled whenever the list changes.
    void AddListener(std::weak_ptr<KWritableEvent> event);

private:
    mutable std::mutex mutex_;
    std::vector<FriendEntry> friends_;
    std::vector<std::weak_ptr<KWritableEvent>> listeners_;
};

FriendList& DefaultFriendList();

}  // namespace wasmnx::runtime
