#pragma once

#include <array>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::runtime::mii {

inline constexpr std::size_t kMaxMiis = 100;
inline constexpr std::size_t kDefaultMiiCount = 6;

using CreateId = std::array<u8, 16>;

// Every trait of a Mii, in the order CharInfo stores them (one byte each).
enum Field : u8 {
    kFontRegion, kFavoriteColor, kGender, kHeight, kBuild, kType, kRegionMove,
    kFacelineType, kFacelineColor, kFacelineWrinkle, kFacelineMake,
    kHairType, kHairColor, kHairFlip,
    kEyeType, kEyeColor, kEyeScale, kEyeAspect, kEyeRotate, kEyeX, kEyeY,
    kEyebrowType, kEyebrowColor, kEyebrowScale, kEyebrowAspect, kEyebrowRotate, kEyebrowX, kEyebrowY,
    kNoseType, kNoseScale, kNoseY,
    kMouthType, kMouthColor, kMouthScale, kMouthAspect, kMouthY,
    kBeardColor, kBeardType, kMustacheType, kMustacheScale, kMustacheY,
    kGlassType, kGlassColor, kGlassScale, kGlassY,
    kMoleType, kMoleScale, kMoleX, kMoleY,
    kFieldCount,
};

// Unpacked form that games use.
struct CharInfo {
    CreateId create_id{};
    std::array<u16, 11> nickname{};  // 10 UTF-16 characters and a terminator
    std::array<u8, kFieldCount> fields{};
    u8 reserved = 0;

    bool operator==(const CharInfo&) const = default;
};
static_assert(sizeof(CharInfo) == 0x58);

// Bit-packed traits and nickname.
struct CoreData {
    std::array<u8, 0x30> bytes{};
};

// What the console saves and sends over local wireless. Both checksums are big-endian.
struct StoreData {
    CoreData core{};
    CreateId create_id{};
    std::array<u8, 2> data_crc{};
    std::array<u8, 2> device_crc{};

    std::span<const u8> Bytes() const { return {reinterpret_cast<const u8*>(this), sizeof(StoreData)}; }
    bool operator==(const StoreData& other) const;
};
static_assert(sizeof(StoreData) == 0x44);

// Identifies the console in the device checksum.
inline constexpr CreateId kAuthorId = {0x57, 0x41, 0x53, 0x4D, 0x4D, 0x49, 0x49, 0x00,
                                       0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01};

bool IsValidCreateId(const CreateId& id);
bool IsValid(const CoreData& core);
bool IsValid(const CharInfo& info);
bool HasValidDataCrc(const StoreData& store);

CoreData ToCoreData(const CharInfo& info);
CharInfo ToCharInfo(const CoreData& core, const CreateId& id);
inline CharInfo ToCharInfo(const StoreData& store) { return ToCharInfo(store.core, store.create_id); }
StoreData MakeStoreData(const CoreData& core, const CreateId& id);

// One of the six guest Miis. The same index always has the same id.
StoreData DefaultMii(std::size_t index);

class Generator {
public:
    CreateId MakeCreateId();
    // Out-of-range traits mean "any".
    CoreData BuildRandom(u32 age, u32 gender, u32 race);

private:
    u32 Below(u32 end) { return static_cast<u32>(rng_() % end); }

    std::mt19937_64 rng_{std::random_device{}()};
};

// Saved Miis, back to back. Entries that fail their checks are dropped.
std::vector<StoreData> ParseStore(std::span<const u8> bytes);

}  // namespace wasmnx::runtime::mii
