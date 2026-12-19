#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.hpp"
#include "runtime/fs/storage.hpp"

namespace wasmnx::runtime::fs {

struct Pfs0Entry {
    std::string name;
    u64 offset = 0;  // relative to data section start
    u64 size = 0;
};

class Pfs0 {
public:
    bool Open(std::shared_ptr<IStorage> storage);

    bool IsOpen() const { return open_; }
    const std::vector<Pfs0Entry>& Entries() const { return entries_; }

    const Pfs0Entry* FindEntry(std::string_view name) const;
    std::shared_ptr<IStorage> OpenFile(std::string_view name) const;
    std::shared_ptr<IStorage> OpenFile(const Pfs0Entry& entry) const;

private:
    bool open_ = false;
    std::shared_ptr<IStorage> storage_;
    u64 data_offset_ = 0;
    std::vector<Pfs0Entry> entries_;
};

}  // namespace wasmnx::runtime::fs
