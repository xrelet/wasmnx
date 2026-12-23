#include "runtime/services/mii_database.hpp"

#include <algorithm>
#include <cstring>

#include "runtime/services/mii_random_tables.hpp"

namespace wasmnx::runtime::mii {

namespace {

struct FieldLayout {
    u8 byte;
    u8 shift;
    u8 width;
    u8 min;
    u8 max;
};

// Where CoreData packs each field, and the values it accepts.
constexpr std::array<FieldLayout, kFieldCount> kLayout = {{
    {10, 6, 2, 0, 3},  // font_region
    {21, 0, 4, 0, 11},  // favorite_color
    {4, 7, 1, 0, 1},  // gender
    {1, 0, 7, 0, 127},  // height
    {2, 0, 7, 0, 127},  // build
    {3, 7, 1, 0, 1},  // type
    {9, 6, 2, 0, 3},  // region_move
    {21, 4, 4, 0, 11},  // faceline_type
    {22, 0, 4, 0, 9},  // faceline_color
    {22, 4, 4, 0, 11},  // faceline_wrinkle
    {23, 0, 4, 0, 11},  // faceline_make
    {0, 0, 8, 0, 131},  // hair_type
    {3, 0, 7, 0, 99},  // hair_color
    {2, 7, 1, 0, 1},  // hair_flip
    {9, 0, 6, 0, 59},  // eye_type
    {4, 0, 7, 0, 99},  // eye_color
    {18, 5, 3, 0, 7},  // eye_scale
    {17, 5, 3, 0, 6},  // eye_aspect
    {16, 5, 3, 0, 7},  // eye_rotate
    {23, 4, 4, 0, 12},  // eye_x
    {11, 0, 5, 0, 18},  // eye_y
    {12, 0, 5, 0, 23},  // eyebrow_type
    {5, 0, 7, 0, 99},  // eyebrow_color
    {24, 0, 4, 0, 8},  // eyebrow_scale
    {15, 5, 3, 0, 6},  // eyebrow_aspect
    {24, 4, 4, 0, 11},  // eyebrow_rotate
    {25, 0, 4, 0, 12},  // eyebrow_x
    {25, 4, 4, 3, 18},  // eyebrow_y
    {13, 0, 5, 0, 17},  // nose_type
    {26, 0, 4, 0, 8},  // nose_scale
    {14, 0, 5, 0, 18},  // nose_y
    {10, 0, 6, 0, 35},  // mouth_type
    {6, 0, 7, 0, 99},  // mouth_color
    {26, 4, 4, 0, 8},  // mouth_scale
    {14, 5, 3, 0, 6},  // mouth_aspect
    {15, 0, 5, 0, 18},  // mouth_y
    {7, 0, 7, 0, 99},  // beard_color
    {13, 5, 3, 0, 5},  // beard_type
    {12, 5, 3, 0, 5},  // mustache_type
    {27, 0, 4, 0, 8},  // mustache_scale
    {16, 0, 5, 0, 16},  // mustache_y
    {20, 0, 5, 0, 19},  // glass_type
    {8, 0, 7, 0, 99},  // glass_color
    {11, 5, 3, 0, 7},  // glass_scale
    {17, 0, 5, 0, 20},  // glass_y
    {1, 7, 1, 0, 1},  // mole_type
    {27, 4, 4, 0, 8},  // mole_scale
    {18, 0, 5, 0, 16},  // mole_x
    {19, 0, 5, 0, 30},  // mole_y
}};

constexpr std::size_t kNicknameOffset = 0x1C;
constexpr std::size_t kNicknameBytes = 20;

constexpr std::array<std::array<u8, kFieldCount>, kDefaultMiiCount> kDefaultMiis = {{
    {0, 0, 0, 64, 64, 0, 0, 0, 1, 0, 0, 33, 1, 0, 2, 8, 4, 3, 4, 2, 12, 6, 1, 4, 3,
     6, 2, 10, 1, 4, 9, 23, 19, 4, 3, 13, 8, 0, 0, 4, 10, 0, 8, 4, 10, 0, 4, 2, 20},
    {0, 2, 1, 64, 64, 0, 0, 0, 2, 0, 0, 24, 8, 0, 4, 8, 4, 3, 3, 2, 12, 0, 8, 4, 3,
     6, 2, 10, 1, 4, 9, 23, 19, 4, 3, 13, 8, 0, 0, 4, 10, 0, 8, 4, 10, 0, 4, 2, 20},
    {0, 6, 1, 64, 64, 0, 0, 0, 0, 0, 0, 14, 7, 0, 4, 13, 4, 3, 3, 2, 12, 0, 7, 4, 3,
     6, 2, 10, 1, 4, 9, 23, 19, 4, 3, 13, 8, 0, 0, 4, 10, 0, 8, 4, 10, 0, 4, 2, 20},
    {0, 7, 1, 64, 64, 0, 0, 0, 0, 0, 0, 12, 1, 0, 4, 8, 4, 3, 3, 2, 12, 0, 1, 4, 3,
     6, 2, 10, 1, 4, 9, 23, 19, 4, 3, 13, 8, 0, 0, 4, 10, 0, 8, 4, 10, 0, 4, 2, 20},
}};

// Older colour numbers used by the random tables.
constexpr std::array<u8, 8> kHairColors = {8, 1, 2, 3, 4, 5, 6, 7};
constexpr std::array<u8, 6> kEyeColors = {8, 9, 10, 11, 12, 13};
constexpr std::array<u8, 5> kMouthColors = {19, 20, 21, 22, 23};

constexpr u32 kMale = 0;
constexpr u32 kFemale = 1;
constexpr u32 kYoung = 0;
constexpr u32 kAdult = 1;
constexpr u32 kOld = 2;
constexpr u32 kBlack = 0;
constexpr u32 kWhite = 1;
constexpr u32 kAsian = 2;

u16 Crc16(std::span<const u8> data, u16 seed) {
    u32 crc = seed;
    for (const u8 byte : data) {
        crc ^= static_cast<u32>(byte) << 8;
        for (int bit = 0; bit < 8; ++bit) {
            crc <<= 1;
            if ((crc & 0x10000u) != 0) crc = (crc ^ 0x1021u) & 0xFFFFu;
        }
    }
    return static_cast<u16>(crc);
}

std::array<u8, 2> BigEndian(u16 value) {
    return {static_cast<u8>(value >> 8), static_cast<u8>(value)};
}

u8 GetField(const CoreData& core, std::size_t index) {
    const FieldLayout& f = kLayout[index];
    return static_cast<u8>(((core.bytes[f.byte] >> f.shift) & ((1u << f.width) - 1u)) + f.min);
}

void SetField(CoreData& core, std::size_t index, u8 value) {
    const FieldLayout& f = kLayout[index];
    const u32 mask = (1u << f.width) - 1u;
    const u32 packed = (static_cast<u32>(value - f.min) & mask) << f.shift;
    core.bytes[f.byte] = static_cast<u8>((core.bytes[f.byte] & ~(mask << f.shift)) | packed);
}

void SetDefaultNickname(CoreData& core) {
    constexpr std::u16string_view kName = u"no name";
    std::memcpy(core.bytes.data() + kNicknameOffset, kName.data(), kName.size() * sizeof(char16_t));
}

u32 PickAge(u32 roll) {
    if (roll >= 8) return kOld;
    if (roll >= 4) return kAdult;
    return kYoung;
}

u32 PickRace(u32 roll) {
    if (roll >= 8) return kBlack;
    if (roll >= 4) return kWhite;
    return kAsian;
}

}  // namespace

bool StoreData::operator==(const StoreData& other) const {
    return std::ranges::equal(Bytes(), other.Bytes());
}

bool IsValidCreateId(const CreateId& id) {
    return (id[8] & 0xC0u) == 0x80u;
}

bool IsValid(const CoreData& core) {
    if (core.bytes[kNicknameOffset] == 0 && core.bytes[kNicknameOffset + 1] == 0) return false;
    for (std::size_t i = 0; i < kFieldCount; ++i) {
        if (GetField(core, i) > kLayout[i].max) return false;
    }
    return true;
}

bool IsValid(const CharInfo& info) {
    if (!IsValidCreateId(info.create_id) || info.nickname[0] == 0) return false;
    for (std::size_t i = 0; i < kFieldCount; ++i) {
        if (info.fields[i] < kLayout[i].min || info.fields[i] > kLayout[i].max) return false;
    }
    return true;
}

bool HasValidDataCrc(const StoreData& store) {
    return Crc16(store.Bytes().first(sizeof(StoreData) - 2), 0) == 0;
}

CoreData ToCoreData(const CharInfo& info) {
    CoreData core;
    for (std::size_t i = 0; i < kFieldCount; ++i) SetField(core, i, info.fields[i]);
    std::memcpy(core.bytes.data() + kNicknameOffset, info.nickname.data(), kNicknameBytes);
    return core;
}

CharInfo ToCharInfo(const CoreData& core, const CreateId& id) {
    CharInfo info;
    info.create_id = id;
    std::memcpy(info.nickname.data(), core.bytes.data() + kNicknameOffset, kNicknameBytes);
    for (std::size_t i = 0; i < kFieldCount; ++i) info.fields[i] = GetField(core, i);
    return info;
}

StoreData MakeStoreData(const CoreData& core, const CreateId& id) {
    StoreData store;
    store.core = core;
    store.create_id = id;
    store.data_crc = BigEndian(Crc16(store.Bytes().first(sizeof(StoreData) - 4), 0));
    store.device_crc = BigEndian(Crc16(store.Bytes().first(sizeof(StoreData) - 2), Crc16(kAuthorId, 0)));
    return store;
}

StoreData DefaultMii(std::size_t index) {
    index %= kDefaultMiiCount;
    CoreData core;
    for (std::size_t i = 0; i < kFieldCount; ++i) SetField(core, i, kDefaultMiis[index][i]);
    SetDefaultNickname(core);
    CreateId id = kAuthorId;
    id[6] = 0x49;
    id[12] = static_cast<u8>(index);
    id[13] = 0x01;
    return MakeStoreData(core, id);
}

CreateId Generator::MakeCreateId() {
    CreateId id{};
    const std::array<u64, 2> words = {rng_(), rng_()};
    std::memcpy(id.data(), words.data(), id.size());
    id[6] = static_cast<u8>((id[6] & 0x0Fu) | 0x40u);
    id[8] = static_cast<u8>((id[8] & 0x3Fu) | 0x80u);
    return id;
}

CoreData Generator::BuildRandom(u32 age, u32 gender, u32 race) {
    if (gender > kFemale) gender = Below(2);
    if (age > kOld) age = PickAge(Below(10));
    if (race > kAsian) race = PickRace(Below(10));

    const auto pick = [this](std::string_view row) { return static_cast<u8>(row[Below(static_cast<u32>(row.size()))]); };
    const std::size_t row = 3 * age + 9 * gender + race;
    const u8 lift = gender == kFemale && age == kYoung ? static_cast<u8>(Below(3)) : u8{0};

    CoreData core;
    SetDefaultNickname(core);
    SetField(core, kGender, static_cast<u8>(gender));
    SetField(core, kFavoriteColor, static_cast<u8>(Below(12)));
    SetField(core, kHeight, 64);
    SetField(core, kBuild, 64);

    SetField(core, kFacelineType, pick(kRandomFaceline[row]));
    SetField(core, kFacelineColor, pick(kRandomFacelineColor[3 * gender + race]));
    SetField(core, kFacelineWrinkle, pick(kRandomFacelineWrinkle[row]));
    SetField(core, kFacelineMake, pick(kRandomFacelineMake[row]));

    const u8 hair_color = kHairColors[pick(kRandomHairColor[3 * race + age])];
    SetField(core, kHairType, pick(kRandomHairType[row]));
    SetField(core, kHairColor, hair_color);
    SetField(core, kHairFlip, static_cast<u8>(Below(2)));

    const u8 eye_type = pick(kRandomEyeType[row]);
    const int eye_base = gender == kMale ? 4 - kEyeRotateTable[2] : 3 - kEyeRotateTable[4];
    SetField(core, kEyeType, eye_type);
    SetField(core, kEyeColor, kEyeColors[pick(kRandomEyeColor[race])]);
    SetField(core, kEyeScale, 4);
    SetField(core, kEyeAspect, 3);
    SetField(core, kEyeRotate, static_cast<u8>(eye_base + kEyeRotateTable[eye_type]));
    SetField(core, kEyeX, 2);
    SetField(core, kEyeY, static_cast<u8>(12 + lift));

    const u8 eyebrow_type = pick(kRandomEyebrowType[row]);
    const int eyebrow_base = 6 - kEyebrowRotateTable[race == kAsian ? 6 : 0];
    SetField(core, kEyebrowType, eyebrow_type);
    SetField(core, kEyebrowColor, hair_color);
    SetField(core, kEyebrowScale, 4);
    SetField(core, kEyebrowAspect, 3);
    SetField(core, kEyebrowRotate, static_cast<u8>(eyebrow_base + kEyebrowRotateTable[eyebrow_type]));
    SetField(core, kEyebrowX, 2);
    SetField(core, kEyebrowY, static_cast<u8>((race == kAsian ? 9 : 10) + lift));

    SetField(core, kNoseType, pick(kRandomNoseType[row]));
    SetField(core, kNoseScale, gender == kFemale ? 3 : 4);
    SetField(core, kNoseY, static_cast<u8>(9 + lift));

    SetField(core, kMouthType, pick(kRandomMouthType[row]));
    SetField(core, kMouthColor, kMouthColors[gender == kFemale ? Below(5) : 0]);
    SetField(core, kMouthScale, 4);
    SetField(core, kMouthAspect, 3);
    SetField(core, kMouthY, static_cast<u8>(13 + lift));

    SetField(core, kBeardColor, hair_color);
    SetField(core, kMustacheScale, 4);
    SetField(core, kMustacheY, static_cast<u8>(10 + lift));
    if (gender == kMale && age != kYoung && Below(10) < 2) {
        const u32 facial_hair = Below(3);
        if ((facial_hair & 1u) != 0) SetField(core, kBeardType, static_cast<u8>(1 + Below(5)));
        if ((facial_hair & 2u) != 0) SetField(core, kMustacheType, static_cast<u8>(1 + Below(5)));
    }

    const std::string_view glasses = kRandomGlassType[age];
    const u8 glass_roll = static_cast<u8>(Below(100));
    const auto glass = std::ranges::find_if(glasses, [&](char limit) { return glass_roll < static_cast<u8>(limit); });
    SetField(core, kGlassType, static_cast<u8>(glass - glasses.begin()));
    SetField(core, kGlassColor, 8);
    SetField(core, kGlassScale, 4);
    SetField(core, kGlassY, static_cast<u8>(10 + lift));

    SetField(core, kMoleScale, 4);
    SetField(core, kMoleX, 2);
    SetField(core, kMoleY, 20);
    return core;
}

std::vector<StoreData> ParseStore(std::span<const u8> bytes) {
    std::vector<StoreData> miis;
    for (; bytes.size() >= sizeof(StoreData) && miis.size() < kMaxMiis; bytes = bytes.subspan(sizeof(StoreData))) {
        StoreData store;
        std::memcpy(&store, bytes.data(), sizeof(StoreData));
        if (!IsValidCreateId(store.create_id) || !IsValid(store.core) || !HasValidDataCrc(store)) continue;
        miis.push_back(store);
    }
    return miis;
}

}  // namespace wasmnx::runtime::mii
