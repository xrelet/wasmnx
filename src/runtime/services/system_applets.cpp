#include "runtime/services/services.hpp"
#include "runtime/services/friend_service.hpp"
#include "runtime/services/icon_resize.hpp"
#include "runtime/ldn/ldn_service.hpp"
#include "runtime/ldn/virtual_network.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace wasmnx::runtime {

namespace {

// ============================================================================
// Reusable minimal Horizon sub-service helpers
// ============================================================================
class StubSubService final : public IService {
public:
    explicit StubSubService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }
    Result HandleCommand(IpcContext&) override { return svc_result::kSuccess; }

private:
    const char* name_;
};

class EventHolderSubService final : public IService {
public:
    explicit EventHolderSubService(const char* name, bool initially_signaled = false)
        : name_(name), event_(KEventPair::Create(initially_signaled)) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // Get / GetSystemEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
    KEventPair event_;
};

// ============================================================================
// ns:am2 & ns:su (Application Manager, Control Data, Content Management, Update)
// ============================================================================
constexpr u64 PackLangCode(const char* s) {
    u64 v = 0;
    for (int i = 0; i < 8 && s[i] != '\0'; ++i) {
        v |= static_cast<u64>(static_cast<u8>(s[i])) << (i * 8);
    }
    return v;
}

constexpr std::array<u64, 16> kNacpLanguageCodes = {
    PackLangCode("en-US"),   // 0: AmericanEnglish
    PackLangCode("en-GB"),   // 1: BritishEnglish
    PackLangCode("ja"),      // 2: Japanese
    PackLangCode("fr"),      // 3: French
    PackLangCode("de"),      // 4: German
    PackLangCode("es-419"),  // 5: LatinAmericanSpanish
    PackLangCode("es"),      // 6: Spanish
    PackLangCode("it"),      // 7: Italian
    PackLangCode("nl"),      // 8: Dutch
    PackLangCode("fr-CA"),   // 9: CanadianFrench
    PackLangCode("pt"),      // 10: Portuguese
    PackLangCode("ru"),      // 11: Russian
    PackLangCode("ko"),      // 12: Korean
    PackLangCode("zh-TW"),   // 13: TraditionalChinese
    PackLangCode("zh-CN"),   // 14: SimplifiedChinese
    PackLangCode("pt-BR"),   // 15: BrazilianPortuguese
};

struct NsApplicationRecord {
    u64 application_id = 0;  // 0x00
    u8 last_event = 3;       // 0x08 (3 = Installed, 5 = GameCardNotInserted, 16 = GameCard)
    u8 attributes = 0;       // 0x09
    u8 pad[6]{};             // 0x0A
    i64 last_updated = 0;    // 0x10
};
static_assert(sizeof(NsApplicationRecord) == 0x18);

// FW 20.0+ ApplicationView.flags (+0x0C) bits verified from qlaunch 23.6.0:
//   bit 25 (0x02000000): IsVirtualGameCardInserted -> solid blue VGC badge (frame 0)
//   bits 26..27 (0x0C000000): VirtualGameCardMode=1 (VGC-managed) -> hollow VGC badge (frame 1) when bit 25=0, bit 22=0, bit 21=0, bit 4=1
constexpr u32 kAppViewFlagsVgcInserted = 0x0E401F17u;
constexpr u32 kAppViewFlagsVgcEjected  = 0x0C001F17u;

struct NsApplicationViewV19 {
    u64 application_id = 0;         // 0x00
    u32 version = 0x70000;          // 0x08
    u32 flags = kAppViewFlagsVgcInserted;  // 0x0C
    u8 download_state[0x20]{};      // 0x10
    u8 download_progress[0x20]{};   // 0x30
};
static_assert(sizeof(NsApplicationViewV19) == 0x50);

struct NsApplicationViewWithPromotionInfoV19 {
    NsApplicationViewV19 view{};    // 0x00..0x4F
    u8 promotion_info[0x20]{};      // 0x50..0x6F
};
static_assert(sizeof(NsApplicationViewWithPromotionInfoV19) == 0x70);

struct NsApplicationViewV20 {
    u64 application_id = 0;         // 0x00
    u32 version = 0x70000;          // 0x08
    u32 flags = kAppViewFlagsVgcInserted;  // 0x0C
    u8 download_state[0x20]{};      // 0x10..0x2F
    u8 download_progress[0x20]{};   // 0x30..0x4F
    u8 control_data_revision = 0;   // 0x50 (FW 20.0+ icon/control revision byte)
    u8 tail_pad[7]{};               // 0x51..0x57
};
static_assert(sizeof(NsApplicationViewV20) == 0x58);

struct NsApplicationViewWithPromotionInfoV20 {
    NsApplicationViewV20 view{};    // 0x00..0x57
    u8 promotion_info[0x20]{};      // 0x58..0x77
};
static_assert(sizeof(NsApplicationViewWithPromotionInfoV20) == 0x78);

struct NsApplicationRightsOnClient {
    u64 application_id = 0;         // 0x00
    std::array<u8, 16> uid{};       // 0x08
    u8 flags = 0;                   // 0x18
    u8 flags2 = 0;                  // 0x19
    u8 pad[6]{};                    // 0x1A
};
static_assert(sizeof(NsApplicationRightsOnClient) == 0x20);

class NsAsyncResultService final : public IService {
public:
    const char* Name() const override { return "ns::IAsyncResult"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetResult
            case 1:  // Cancel
                return svc_result::kSuccess;
            case 2:  // IsAvailable -> bool(true)
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 3: {  // GetErrorContext
                u64 cap = ctx.OutAutoBufferSize(0);
                if (cap > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(std::min<u64>(cap, 0x400)), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
                }
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

class NsAsyncValueService final : public IService {
public:
    explicit NsAsyncValueService(std::vector<u8> value_bytes)
        : value_bytes_(std::move(value_bytes)) {}
    const char* Name() const override { return "ns::IAsyncValue"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetSize -> u64
                ctx.resp.Push<u64>(static_cast<u64>(value_bytes_.size()));
                return svc_result::kSuccess;
            }
            case 1: {  // Get -> OutAutoBuffer (or raw_data fallback)
                if (ctx.OutAutoBufferSize(0) > 0) {
                    if (!value_bytes_.empty()) {
                        ctx.WriteOutAutoBuffer(value_bytes_.data(), value_bytes_.size(), 0);
                    }
                } else if (!value_bytes_.empty()) {
                    ctx.resp.raw_data.insert(ctx.resp.raw_data.end(),
                                             value_bytes_.begin(), value_bytes_.end());
                }
                return svc_result::kSuccess;
            }
            case 2:  // Cancel
                return svc_result::kSuccess;
            case 3: {  // GetErrorContext
                u64 cap = ctx.OutAutoBufferSize(0);
                if (cap > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(std::min<u64>(cap, 0x400)), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
                }
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    std::vector<u8> value_bytes_;
};

enum class ControlDataMode {
    Legacy,        // cmd 0 / 400: out u32 actual_size
    WithIconSize,  // cmd 3 / 4 / 407: out u32 actual_size, u32 icon_size
    V2,            // cmd 5 / 408: out u64 ((u64(actual_size) << 32) | flag1)
    V3,            // cmd 19 / 23 (FW 23.0+): out u32(0x10001), u32(flag1==1 ? 0x10001 : 0), u32(actual_size)
};

// Installed titles come first. Titles that only a friend plays are described by the friend.
const InstalledTitleEntry* FindTitleOrFriends(const HorizonServices& services, u64 title_id,
                                              std::shared_ptr<const InstalledTitleEntry>& keep_alive) {
    if (const auto* installed = services.FindTitle(title_id)) return installed;
    keep_alive = DefaultFriendList().FindTitle(title_id);
    return keep_alive.get();
}

Result WriteApplicationControlData(HorizonServices& services, IpcContext& ctx, u64 title_id,
                                   ControlDataMode mode, u8 flag1 = 0) {
    std::shared_ptr<const InstalledTitleEntry> friend_title;
    const InstalledTitleEntry* entry = FindTitleOrFriends(services, title_id, friend_title);
    InstalledTitleEntry logo_fallback{};
    if (!entry) {
        if (title_id != 0 && title_id == services.LogoApplicationId()) {
            logo_fallback.title_id = title_id;
            logo_fallback.name = "Application";
            logo_fallback.author = "Nintendo";
            logo_fallback.display_version = "1.0.0";
            logo_fallback.vgc_inserted = true;
            entry = &logo_fallback;
        } else {
            return ns_result::kControlDataNotFound;
        }
    }

    const std::vector<u8>* icon_to_write = &entry->icon_jpeg;
    if (flag1 == 1 && !entry->icon_jpeg.empty()) {
        if (entry->icon_jpeg_174.empty()) {
            entry->icon_jpeg_174 = ResizeIconJpegTo174(entry->icon_jpeg);
        }
        if (!entry->icon_jpeg_174.empty()) {
            icon_to_write = &entry->icon_jpeg_174;
        }
    }

    const u64 out_cap = ctx.OutAutoBufferSize(0);
    std::vector<u8> payload;
    payload.reserve(0x4000 + icon_to_write->size());

    if (entry->nacp_raw.size() == 0x4000) {
        payload.insert(payload.end(), entry->nacp_raw.begin(), entry->nacp_raw.end());
    } else {
        auto nacp = HorizonServices::BuildDefaultNacp(entry->name, entry->author, entry->display_version, entry->title_id);
        payload.insert(payload.end(), nacp.begin(), nacp.end());
    }
    if (!icon_to_write->empty()) {
        payload.insert(payload.end(), icon_to_write->begin(), icon_to_write->end());
    }

    const std::size_t to_write = static_cast<std::size_t>(std::min<u64>(out_cap, payload.size()));
    if (to_write > 0) {
        ctx.WriteOutAutoBuffer(payload.data(), to_write, 0);
    }

    const u32 actual_size = static_cast<u32>(to_write);
    const u32 icon_size = (to_write > 0x4000) ? static_cast<u32>(to_write - 0x4000) : 0u;
    if (ctx.kernel.TraceIpcEnabled()) {
        char logbuf[160];
        std::snprintf(logbuf, sizeof(logbuf),
                      "[ns:am2] ControlData(tid=0x%016llx, mode=%d, flag1=%u, inserted=%d) -> %u B (icon=%u B)",
                      static_cast<unsigned long long>(title_id), static_cast<int>(mode),
                      static_cast<unsigned>(flag1), entry->vgc_inserted ? 1 : 0,
                      actual_size, icon_size);
        ctx.kernel.AppendLog(logbuf);
    }
    switch (mode) {
        case ControlDataMode::Legacy:
            ctx.resp.Push<u32>(actual_size);
            break;
        case ControlDataMode::WithIconSize:
            ctx.resp.Push<u32>(actual_size);
            ctx.resp.Push<u32>(icon_size);
            break;
        case ControlDataMode::V2: {
            const u64 packed = (static_cast<u64>(actual_size) << 32) | static_cast<u64>(flag1);
            ctx.resp.Push<u64>(packed);
            break;
        }
        case ControlDataMode::V3: {
            ctx.resp.Push<u32>(0x10001u);
            ctx.resp.Push<u32>(flag1 == 1 ? 0x10001u : 0u);
            ctx.resp.Push<u32>(actual_size);
            break;
        }
    }
    return svc_result::kSuccess;
}

u8 PickDesiredLanguage(u32 bitmask) {
    if (bitmask == 0 || (bitmask & 1u) != 0) return 0;  // AmericanEnglish
    for (u8 i = 0; i < 16; ++i) {
        if ((bitmask & (1u << i)) != 0) return i;
    }
    return 0;
}

class NsReadOnlyControlDataService final : public IService {
public:
    explicit NsReadOnlyControlDataService(HorizonServices& services)
        : services_(services),
          async_done_event_(KEventPair::Create(true)) {}
    const char* Name() const override { return "IReadOnlyApplicationControlDataInterface"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetApplicationControlData(u8 source, u64 application_id) -> (u32 size, OutBuf)
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, ControlDataMode::Legacy);
            }
            case 1: {  // GetApplicationDesiredLanguage(u32 bitmask) -> u8
                u32 mask = ctx.req.ReadArgOr<u32>(0, 1);
                ctx.resp.Push<u8>(PickDesiredLanguage(mask));
                return svc_result::kSuccess;
            }
            case 2: {  // ConvertApplicationLanguageToLanguageCode(u8 lang) -> u64
                u8 lang = ctx.req.ReadArgOr<u8>(0, 0);
                u64 code = (lang < kNacpLanguageCodes.size()) ? kNacpLanguageCodes[lang] : services_.LanguageCode();
                ctx.resp.Push<u64>(code);
                return svc_result::kSuccess;
            }
            case 3:    // GetApplicationControlDataWithIconSize (17.0.0+)
            case 4: {  // GetApplicationControlDataWithIconSizeEx (19.0.0+)
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, ControlDataMode::WithIconSize);
            }
            case 5: {  // GetApplicationControlData2(u8 source, u8 flag1, u8 flag2, ..., u64 app_id)
                u8 flag1 = ctx.req.ReadArgOr<u8>(1, 0);
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, ControlDataMode::V2, flag1);
            }
            case 10: {  // ListApplicationIcon(InBuf u64[] app_ids, CopyHandle KTransferMemory) -> (Event, IAsyncValue)
                auto in_bytes = ctx.ReadInAutoBuffer(0);
                const std::size_t count = in_bytes.size() / sizeof(u64);
                std::shared_ptr<KTransferMemory> tmem;
                if (!ctx.req.copy_handles.empty()) {
                    tmem = ctx.kernel.Process().Handles().Get<KTransferMemory>(ctx.req.copy_handles[0]);
                }

                if (tmem && tmem->Size() >= sizeof(u64)) {
                    const u64 tmem_sz = tmem->Size();
                    const u64 header_bytes = (1ULL + count) * sizeof(u64);
                    std::vector<u64> sizes(count, 0);
                    u64 data_cursor = header_bytes;

                    for (std::size_t i = 0; i < count; ++i) {
                        u64 tid = 0;
                        std::memcpy(&tid, in_bytes.data() + i * sizeof(u64), sizeof(u64));
                        std::shared_ptr<const InstalledTitleEntry> friend_title;
                        const InstalledTitleEntry* entry = FindTitleOrFriends(services_, tid, friend_title);
                        if (entry && !entry->icon_jpeg.empty() &&
                            data_cursor + entry->icon_jpeg.size() <= tmem_sz) {
                            tmem->WriteHost(data_cursor, entry->icon_jpeg.data(), entry->icon_jpeg.size());
                            sizes[i] = static_cast<u64>(entry->icon_jpeg.size());
                            data_cursor += entry->icon_jpeg.size();
                        }
                    }

                    u64 count_u64 = static_cast<u64>(count);
                    tmem->WriteHost(0, &count_u64, sizeof(u64));
                    if (count > 0 && header_bytes <= tmem_sz) {
                        tmem->WriteHost(sizeof(u64), sizes.data(), count * sizeof(u64));
                    }
                }

                std::vector<u8> val(sizeof(u64), 0);
                u64 count_u64 = static_cast<u64>(count);
                std::memcpy(val.data(), &count_u64, sizeof(u64));
                Result r = ctx.PushCopyHandle(async_done_event_.readable);
                if (r.IsFailure()) return r;
                return ctx.PushInterface(std::make_shared<NsAsyncValueService>(std::move(val)));
            }
            case 13: {  // ListApplicationTitle(InBuf u64[] app_ids, CopyHandle KTransferMemory) -> (Event, IAsyncValue)
                auto in_bytes = ctx.ReadInAutoBuffer(0);
                const std::size_t count = in_bytes.size() / sizeof(u64);
                std::shared_ptr<KTransferMemory> tmem;
                if (!ctx.req.copy_handles.empty()) {
                    tmem = ctx.kernel.Process().Handles().Get<KTransferMemory>(ctx.req.copy_handles[0]);
                }

                std::size_t written_count = 0;
                if (tmem) {
                    const u64 tmem_sz = tmem->Size();
                    std::array<u8, 0x300> blank{};
                    for (std::size_t i = 0; i < count; ++i) {
                        const u64 off = static_cast<u64>(i) * 0x300ULL;
                        if (off + 0x300ULL > tmem_sz) break;
                        u64 tid = 0;
                        std::memcpy(&tid, in_bytes.data() + i * sizeof(u64), sizeof(u64));
                        std::shared_ptr<const InstalledTitleEntry> friend_title;
                        const InstalledTitleEntry* entry = FindTitleOrFriends(services_, tid, friend_title);
                        if (entry && entry->nacp_raw.size() >= 0x4000 && entry->nacp_raw[0x3215] == 1u) {
                            std::array<u8, 0x300> title_entry{};
                            const std::size_t nlen = std::min<std::size_t>(entry->name.size(), 0x1FFu);
                            const std::size_t alen = std::min<std::size_t>(entry->author.size(), 0xFFu);
                            if (nlen > 0) std::memcpy(title_entry.data(), entry->name.data(), nlen);
                            if (alen > 0) std::memcpy(title_entry.data() + 0x200u, entry->author.data(), alen);
                            tmem->WriteHost(off, title_entry.data(), title_entry.size());
                        } else if (entry && entry->nacp_raw.size() >= 0x300) {
                            tmem->WriteHost(off, entry->nacp_raw.data(), 0x300);
                        } else {
                            tmem->WriteHost(off, blank.data(), blank.size());
                        }
                        ++written_count;
                    }
                }

                std::vector<u8> val(sizeof(u64), 0);
                u64 count_u64 = static_cast<u64>(written_count);
                std::memcpy(val.data(), &count_u64, sizeof(u64));
                Result r = ctx.PushCopyHandle(async_done_event_.readable);
                if (r.IsFailure()) return r;
                return ctx.PushInterface(std::make_shared<NsAsyncValueService>(std::move(val)));
            }
            case 19:    // GetApplicationControlData3 (FW 23.0.0+)
            case 20:    // The same, used by My Page for a friend's game
            case 23: {  // GetApplicationControlData3Ex (FW 23.0.0+)
                u8 flag1 = ctx.req.ReadArgOr<u8>(1, 0);
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, ControlDataMode::V3, flag1);
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    KEventPair async_done_event_;
};

class NsContentManagementService final : public IService {
public:
    explicit NsContentManagementService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IContentManagementInterface"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 11: {  // CalculateApplicationOccupiedSize -> 0x20 bytes
                ctx.resp.PushZero(0x20);
                return svc_result::kSuccess;
            }
            case 47: {  // GetTotalSpaceSize(u8 storage_id) -> i64
                ctx.resp.Push<i64>(32LL * 1024 * 1024 * 1024);
                return svc_result::kSuccess;
            }
            case 48: {  // GetFreeSpaceSize(u8 storage_id) -> i64
                ctx.resp.Push<i64>(24LL * 1024 * 1024 * 1024);
                return svc_result::kSuccess;
            }
            case 600: {  // CountApplicationContentMeta(u64 app_id) -> i32
                u64 app_id = ctx.req.ReadArgOr<u64>(0, 0);
                ctx.resp.Push<i32>(services_.FindTitle(app_id) ? 1 : 0);
                return svc_result::kSuccess;
            }
            case 605: {  // ListApplicationContentMetaStatus -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

Result WriteApplicationRecordList(HorizonServices& services, IpcContext& ctx) {
    i32 offset = ctx.req.ReadArgOr<i32>(0, 0);
    if (offset < 0) offset = 0;
    const auto& titles = services.Titles();
    std::vector<std::size_t> order(titles.size());
    for (std::size_t i = 0; i < titles.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return titles[a].last_updated > titles[b].last_updated;
    });

    const u64 out_cap = ctx.OutAutoBufferSize(0);
    const std::size_t max_entries = static_cast<std::size_t>(out_cap / sizeof(NsApplicationRecord));

    std::vector<NsApplicationRecord> recs;
    if (static_cast<std::size_t>(offset) < order.size() && max_entries > 0) {
        const std::size_t count = std::min(max_entries, order.size() - static_cast<std::size_t>(offset));
        recs.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& entry = titles[order[static_cast<std::size_t>(offset) + i]];
            NsApplicationRecord r{};
            r.application_id = entry.title_id;
            r.last_event = entry.vgc_inserted ? 3 : 5;  // 3=Installed (VGC inserted), 5=GameCardNotInserted (VGC ejected)
            r.attributes = 0;
            r.last_updated = entry.last_updated;
            recs.push_back(r);
        }
        ctx.WriteOutAutoBuffer(recs.data(), recs.size() * sizeof(NsApplicationRecord), 0);
    }
    if (ctx.kernel.TraceIpcEnabled()) {
        char logbuf[128];
        std::snprintf(logbuf, sizeof(logbuf),
                      "[ns:am2] ListApplicationRecord(offset=%d) -> %zu/%zu records",
                      offset, recs.size(), titles.size());
        ctx.kernel.AppendLog(logbuf);
    }
    ctx.resp.Push<i32>(static_cast<i32>(recs.size()));
    return svc_result::kSuccess;
}

class NsReadOnlyApplicationRecordService final : public IService {
public:
    explicit NsReadOnlyApplicationRecordService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IReadOnlyApplicationRecordInterface"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // HasApplicationRecord(u64 app_id) -> bool
                u64 app_id = ctx.req.ReadArgOr<u64>(0, 0);
                ctx.resp.Push<u8>(services_.FindTitle(app_id) ? 1 : 0);
                return svc_result::kSuccess;
            }
            case 1:  // NotifyApplicationFailure
                return svc_result::kSuccess;
            case 2: {  // IsDataCorruptedResult -> bool(false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 3:  // ListApplicationRecord (FW 20.0.0+) -> (i32 count, OutBuf NsApplicationRecord[0x18])
                return WriteApplicationRecordList(services_, ctx);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class NsApplicationManagerService final : public IService {
public:
    explicit NsApplicationManagerService(HorizonServices& services)
        : services_(services),
          record_update_event_(KEventPair::Create(true)),
          sd_mount_event_(KEventPair::Create(false)),
          gamecard_event_(KEventPair::Create(false)),
          vgc_event_4022_(KEventPair::Create(true)),
          vgc_event_4088_(KEventPair::Create(true)),
          vgc_event_4042_(KEventPair::Create(true)),
          fw235_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IApplicationManagerInterface"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // ListApplicationRecord(i32 entry_offset) -> (i32 count, OutBuf ApplicationRecord[0x18])
                return WriteApplicationRecordList(services_, ctx);
            }
            case 1: {  // GenerateApplicationRecordCount -> i32
                ctx.resp.Push<i32>(static_cast<i32>(services_.Titles().size()));
                return svc_result::kSuccess;
            }
            case 2: {  // GetApplicationRecordUpdateSystemEvent -> CopyHandle (pre-signalled!)
                return ctx.PushCopyHandle(record_update_event_.readable);
            }
            case 3:      // GetApplicationViewDeprecated
            case 1700:   // GetApplicationViewDeprecated
            case 1701: { // GetApplicationViewDeprecated(InBuf u64[] app_ids) -> OutBuf NsApplicationViewV19[0x50]
                return HandleGetApplicationViewV19(ctx, false);
            }
            case 11: {  // GetApplicationControlData (legacy alias) OR CalculateApplicationOccupiedSize
                if (ctx.OutAutoBufferSize(0) >= 0x4000 && ctx.req.raw_data.size() >= 16) {
                    u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                    return WriteApplicationControlData(services_, ctx, app_id, ControlDataMode::Legacy);
                }
                ctx.resp.PushZero(0x20);
                return svc_result::kSuccess;
            }
            case 16:   // PushApplicationRecord
            case 38:   // CheckApplicationLaunchVersion
            case 43:   // CheckSdCardMountStatus
            case 904:  // CheckApplicationLaunchRights
            case 2100: // FW 20+ result check
            case 3255: // FW 23.5
            case 3256:
            case 3257:
            case 3259:
            case 3260:
            case 4053: // FW 20-23 VGC
            case 4105:
                return svc_result::kSuccess;
            case 19:    // GetApplicationDesiredLanguage
            case 55: {  // GetApplicationDesiredLanguage(u32 bitmask) -> u8
                u32 mask = ctx.req.ReadArgOr<u32>(0, 1);
                ctx.resp.Push<u8>(PickDesiredLanguage(mask));
                return svc_result::kSuccess;
            }
            case 20:    // ConvertApplicationLanguageToLanguageCode
            case 56: {  // ConvertApplicationLanguageToLanguageCode(u8 lang) -> u64
                u8 lang = ctx.req.ReadArgOr<u8>(0, 0);
                u64 code = (lang < kNacpLanguageCodes.size()) ? kNacpLanguageCodes[lang] : services_.LanguageCode();
                ctx.resp.Push<u64>(code);
                return svc_result::kSuccess;
            }
            case 29:     // GetApplicationRightsOnClient (alias)
            case 2050: { // GetApplicationRightsOnClient -> (u32 count, OutBuf ApplicationRightsOnClient[0x20])
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                if (app_id == 0) app_id = ctx.req.ReadArgOr<u64>(0, 0);
                if (ctx.OutAutoBufferSize(0) >= sizeof(NsApplicationRightsOnClient)) {
                    NsApplicationRightsOnClient rights{};
                    rights.application_id = app_id;
                    auto active_uid = services_.ActiveUserId();
                    rights.uid = HorizonServices::IsZeroUid(active_uid) ? services_.DefaultUserId() : active_uid;
                    ctx.WriteOutAutoBuffer(&rights, sizeof(rights), 0);
                    ctx.resp.Push<u32>(1);
                } else {
                    ctx.resp.Push<u32>(0);
                }
                return svc_result::kSuccess;
            }
            case 3104: {  // GetApplicationNintendoLogo(u64 app_id) -> (s64 size, OutBuffer data)
                const auto data = services_.CopyLogoNintendoPng();
                const u64 cap = ctx.OutBufferSize(0) > 0 ? ctx.OutBufferSize(0) : ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(data.size(), static_cast<std::size_t>(cap));
                if (n > 0) {
                    if (ctx.OutBufferSize(0) > 0) {
                        ctx.WriteOutBuffer(data.data(), n, 0);
                    } else {
                        ctx.WriteOutAutoBuffer(data.data(), n, 0);
                    }
                }
                ctx.resp.Push<i64>(static_cast<i64>(n));
                return svc_result::kSuccess;
            }
            case 3105: {  // GetApplicationStartupMovie(u64 app_id) -> (s64 size, OutBuffer data)
                const auto data = services_.CopyLogoStartupGif();
                const u64 cap = ctx.OutBufferSize(0) > 0 ? ctx.OutBufferSize(0) : ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(data.size(), static_cast<std::size_t>(cap));
                if (n > 0) {
                    if (ctx.OutBufferSize(0) > 0) {
                        ctx.WriteOutBuffer(data.data(), n, 0);
                    } else {
                        ctx.WriteOutAutoBuffer(data.data(), n, 0);
                    }
                }
                ctx.resp.Push<i64>(static_cast<i64>(n));
                return svc_result::kSuccess;
            }
            case 40: {  // GetApplicationLogoData(u64 app_id, InBuffer path) -> (s64 size, OutBuffer data)
                const auto path_bytes = ctx.ReadInBuffer(0);
                std::string path(reinterpret_cast<const char*>(path_bytes.data()), path_bytes.size());
                while (!path.empty() && path.back() == '\0') path.pop_back();
                const bool want_gif = path.find("StartupMovie") != std::string::npos ||
                                      path.find(".gif") != std::string::npos;
                const auto data = want_gif ? services_.CopyLogoStartupGif()
                                           : services_.CopyLogoNintendoPng();
                const u64 cap = ctx.OutBufferSize(0) > 0 ? ctx.OutBufferSize(0) : ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(data.size(), static_cast<std::size_t>(cap));
                if (n > 0) {
                    if (ctx.OutBufferSize(0) > 0) {
                        ctx.WriteOutBuffer(data.data(), n, 0);
                    } else {
                        ctx.WriteOutAutoBuffer(data.data(), n, 0);
                    }
                }
                ctx.resp.Push<i64>(static_cast<i64>(n));
                return svc_result::kSuccess;
            }
            case 41:     // IsAnyApplicationEntityInstalled (alias)
            case 1300:   // IsAnyApplicationEntityInstalled -> bool(true)
            case 2520: { // FW 20+ -> bool(true)
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 44: {  // GetSdCardMountStatusChangedEvent -> CopyHandle
                return ctx.PushCopyHandle(sd_mount_event_.readable);
            }
            case 47: {  // GetTotalSpaceSize(u8 storage_id) -> i64
                ctx.resp.Push<i64>(32LL * 1024 * 1024 * 1024);
                return svc_result::kSuccess;
            }
            case 48: {  // GetFreeSpaceSize(u8 storage_id) -> i64
                ctx.resp.Push<i64>(24LL * 1024 * 1024 * 1024);
                return svc_result::kSuccess;
            }
            case 52:   // GetGameCardUpdateDetectionEvent
            case 505:  // GetGameCardMountFailureEvent
            case 511:  // GetGameCardWakenReadyEvent
                return ctx.PushCopyHandle(gamecard_event_.readable);
            case 71: {  // GetStorageSize -> (i64 total, i64 free)
                ctx.resp.Push<i64>(32LL * 1024 * 1024 * 1024);
                ctx.resp.Push<i64>(24LL * 1024 * 1024 * 1024);
                return svc_result::kSuccess;
            }
            case 302: {  // LaunchLibraryApplet(u64 program_id) -> u64 pid
                ctx.resp.Push<u64>(ctx.kernel.Process().Pid());
                return svc_result::kSuccess;
            }
            case 400: {  // GetApplicationControlData OR GetApplicationView if InBuf provided
                if (!ctx.req.send_buffers.empty() || !ctx.req.send_statics.empty()) {
                    return HandleGetApplicationViewV19(ctx, false);
                }
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, ControlDataMode::Legacy);
            }
            case 407: {  // GetApplicationControlDataWithIconSize
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, ControlDataMode::WithIconSize);
            }
            case 408: {  // GetApplicationControlData2
                u8 flag1 = ctx.req.ReadArgOr<u8>(1, 0);
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, ControlDataMode::V2, flag1);
            }
            case 417:  // InvalidateAllApplicationControlCacheOfTheStage
            case 419: {
                if (ctx.OutAutoBufferSize(0) >= 0x4000 && ctx.req.raw_data.size() >= 16) {
                    u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                    return WriteApplicationControlData(services_, ctx, app_id, ControlDataMode::Legacy);
                }
                return svc_result::kSuccess;
            }
            case 512:   // IsGameCardApplicationRunning -> bool(false)
            case 3261: { // FW 23.5 -> bool(false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 600: {  // CountApplicationContentMeta(u64 app_id) -> i32
                u64 app_id = ctx.req.ReadArgOr<u64>(0, 0);
                ctx.resp.Push<i32>(services_.FindTitle(app_id) ? 1 : 0);
                return svc_result::kSuccess;
            }
            case 601:  // ListApplicationContentMetaStatus
            case 607: {  // ListApplicationContentMetaStatusWithRightsCheck
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            }
            case 906: {  // IsApplicationUpdateRequested -> (bool false, u32 0)
                ctx.resp.Push<u8>(0);
                ctx.resp.PushZero(3);
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 936:   // -> u64(0)
            case 4023: { // FW 20-23 VGC -> u64(0)
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 1703: {  // GetApplicationViewWithPromotionInfoDeprecated (0x70B)
                return HandleGetApplicationViewV19(ctx, true);
            }
            case 1704: {  // GetApplicationViewWithPromotionInfo (FW 20.0.0+: 0x78B)
                return HandleGetApplicationViewV20(ctx, true);
            }
            case 1706: {  // GetApplicationView (FW 20.0.0+: 0x58B)
                return HandleGetApplicationViewV20(ctx, false);
            }
            case 3250: {  // FW 23.5 event -> CopyHandle
                return ctx.PushCopyHandle(fw235_event_.readable);
            }
            case 3251:
            case 3253:
            case 3254:
            case 3258:
            case 3262: {  // FW 23.5 -> s64(0)
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            }
            case 4022: { // FW 20-23 VGC pre-signalled event
                return ctx.PushCopyHandle(vgc_event_4022_.readable);
            }
            case 4088: { // FW 20-23 VGC pre-signalled event
                return ctx.PushCopyHandle(vgc_event_4088_.readable);
            }
            case 4042: {  // FW 20-23 VGC -> (CopyHandle pre-signalled event, IAsyncResult)
                Result r = ctx.PushCopyHandle(vgc_event_4042_.readable);
                if (r.IsFailure()) return r;
                return ctx.PushInterface(std::make_shared<NsAsyncResultService>());
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    u32 ViewFlagsForTitle(const InstalledTitleEntry* entry) const {
        if (!entry) return 0u;
        return entry->vgc_inserted ? kAppViewFlagsVgcInserted : kAppViewFlagsVgcEjected;
    }

    u32 ViewVersionForTitle(const InstalledTitleEntry* entry) const {
        if (!entry) return 0u;
        return entry->version ? entry->version : 0x70000u;
    }

    Result HandleGetApplicationViewV19(IpcContext& ctx, bool with_promotion) {
        auto in_bytes = ctx.ReadInAutoBuffer(0);
        const std::size_t in_count = in_bytes.size() / sizeof(u64);
        const u64 out_cap = ctx.OutAutoBufferSize(0);

        if (!with_promotion) {
            const std::size_t max_out = static_cast<std::size_t>(out_cap / sizeof(NsApplicationViewV19));
            const std::size_t n = std::min(in_count, max_out);
            std::vector<NsApplicationViewV19> views(n);
            for (std::size_t i = 0; i < n; ++i) {
                u64 tid = 0;
                std::memcpy(&tid, in_bytes.data() + i * sizeof(u64), sizeof(u64));
                const InstalledTitleEntry* entry = services_.FindTitle(tid);
                views[i].application_id = tid;
                views[i].version = ViewVersionForTitle(entry);
                views[i].flags = ViewFlagsForTitle(entry);
            }
            if (!views.empty()) {
                ctx.WriteOutAutoBuffer(views.data(), views.size() * sizeof(NsApplicationViewV19), 0);
            }
        } else {
            const std::size_t max_out = static_cast<std::size_t>(out_cap / sizeof(NsApplicationViewWithPromotionInfoV19));
            const std::size_t n = std::min(in_count, max_out);
            std::vector<NsApplicationViewWithPromotionInfoV19> views(n);
            for (std::size_t i = 0; i < n; ++i) {
                u64 tid = 0;
                std::memcpy(&tid, in_bytes.data() + i * sizeof(u64), sizeof(u64));
                const InstalledTitleEntry* entry = services_.FindTitle(tid);
                views[i].view.application_id = tid;
                views[i].view.version = ViewVersionForTitle(entry);
                views[i].view.flags = ViewFlagsForTitle(entry);
            }
            if (!views.empty()) {
                ctx.WriteOutAutoBuffer(views.data(), views.size() * sizeof(NsApplicationViewWithPromotionInfoV19), 0);
            }
        }
        return svc_result::kSuccess;
    }

    Result HandleGetApplicationViewV20(IpcContext& ctx, bool with_promotion) {
        auto in_bytes = ctx.ReadInAutoBuffer(0);
        const std::size_t in_count = in_bytes.size() / sizeof(u64);
        const u64 out_cap = ctx.OutAutoBufferSize(0);

        if (!with_promotion) {
            const std::size_t max_out = static_cast<std::size_t>(out_cap / sizeof(NsApplicationViewV20));
            const std::size_t n = std::min(in_count, max_out);
            std::vector<NsApplicationViewV20> views(n);
            for (std::size_t i = 0; i < n; ++i) {
                u64 tid = 0;
                std::memcpy(&tid, in_bytes.data() + i * sizeof(u64), sizeof(u64));
                const InstalledTitleEntry* entry = services_.FindTitle(tid);
                views[i].application_id = tid;
                views[i].version = ViewVersionForTitle(entry);
                views[i].flags = ViewFlagsForTitle(entry);
                if (ctx.kernel.TraceIpcEnabled()) {
                    char logbuf[128];
                    std::snprintf(logbuf, sizeof(logbuf),
                                  "[ns:am2] GetApplicationViewV20[%zu]: tid=0x%016llx flags=0x%x",
                                  i, static_cast<unsigned long long>(tid), views[i].flags);
                    ctx.kernel.AppendLog(logbuf);
                }
            }
            if (!views.empty()) {
                ctx.WriteOutAutoBuffer(views.data(), views.size() * sizeof(NsApplicationViewV20), 0);
            }
        } else {
            const std::size_t max_out = static_cast<std::size_t>(out_cap / sizeof(NsApplicationViewWithPromotionInfoV20));
            const std::size_t n = std::min(in_count, max_out);
            std::vector<NsApplicationViewWithPromotionInfoV20> views(n);
            for (std::size_t i = 0; i < n; ++i) {
                u64 tid = 0;
                std::memcpy(&tid, in_bytes.data() + i * sizeof(u64), sizeof(u64));
                const InstalledTitleEntry* entry = services_.FindTitle(tid);
                views[i].view.application_id = tid;
                views[i].view.version = ViewVersionForTitle(entry);
                views[i].view.flags = ViewFlagsForTitle(entry);
                if (ctx.kernel.TraceIpcEnabled()) {
                    char logbuf[144];
                    std::snprintf(logbuf, sizeof(logbuf),
                                  "[ns:am2] GetApplicationViewWithPromoV20[%zu]: tid=0x%016llx flags=0x%x",
                                  i, static_cast<unsigned long long>(tid), views[i].view.flags);
                    ctx.kernel.AppendLog(logbuf);
                }
            }
            if (!views.empty()) {
                ctx.WriteOutAutoBuffer(views.data(), views.size() * sizeof(NsApplicationViewWithPromotionInfoV20), 0);
            }
            ctx.resp.Push<u32>(static_cast<u32>(n));
        }
        return svc_result::kSuccess;
    }

    HorizonServices& services_;
    KEventPair record_update_event_;
    KEventPair sd_mount_event_;
    KEventPair gamecard_event_;
    KEventPair vgc_event_4022_;
    KEventPair vgc_event_4088_;
    KEventPair vgc_event_4042_;
    KEventPair fw235_event_;
};

class NsServiceGetterService final : public IService {
public:
    explicit NsServiceGetterService(HorizonServices& services)
        : services_(services),
          direct_am_(std::make_shared<NsApplicationManagerService>(services)) {}
    const char* Name() const override { return "ns:am2"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 7988:  // GetDynamicRightsInterface
                return ctx.PushInterface(std::make_shared<StubSubService>("IDynamicRightsInterface"));
            case 7989:  // GetReadOnlyApplicationControlDataInterface
                return ctx.PushInterface(std::make_shared<NsReadOnlyControlDataService>(services_));
            case 7991:  // GetReadOnlyApplicationRecordInterface
                return ctx.PushInterface(std::make_shared<NsReadOnlyApplicationRecordService>(services_));
            case 7992:  // GetECommerceInterface
                return ctx.PushInterface(std::make_shared<StubSubService>("IECommerceInterface"));
            case 7993:  // GetApplicationVersionInterface
                return ctx.PushInterface(std::make_shared<StubSubService>("IApplicationVersionInterface"));
            case 7994:  // GetFactoryResetInterface
                return ctx.PushInterface(std::make_shared<StubSubService>("IFactoryResetInterface"));
            case 7995:  // GetAccountProxyInterface
                return ctx.PushInterface(std::make_shared<StubSubService>("IAccountProxyInterface"));
            case 7996:  // GetApplicationManagerInterface
                return ctx.PushInterface(std::make_shared<NsApplicationManagerService>(services_));
            case 7997:  // GetDownloadTaskInterface
                return ctx.PushInterface(std::make_shared<StubSubService>("IDownloadTaskInterface"));
            case 7998:  // GetContentManagementInterface
                return ctx.PushInterface(std::make_shared<NsContentManagementService>(services_));
            case 7999:  // GetDocumentInterface
                return ctx.PushInterface(std::make_shared<StubSubService>("IDocumentInterface"));
            default:
                // Also allow direct IApplicationManagerInterface calls on ns:am2
                return direct_am_->HandleCommand(ctx);
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<NsApplicationManagerService> direct_am_;
};

class NsVulnerabilityManagerService final : public IService {
public:
    const char* Name() const override { return "ns:vm"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1200:  // NeedsUpdateVulnerability -> bool(false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 1202:  // GetSafeSystemVersion -> u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class NsSystemUpdateService final : public IService {
public:
    NsSystemUpdateService() : content_delivery_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "ns:su"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // GetBackgroundNetworkUpdateState -> u8 (0 = None)
            case 20:  // GetSystemUpdateExFatRequired -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 1:   // OpenSystemUpdateControl -> ISystemUpdateControl
                return ctx.PushInterface(std::make_shared<StubSubService>("ISystemUpdateControl"));
            case 9:   // GetSystemUpdateNotificationEventForContentDelivery -> CopyHandle
                return ctx.PushCopyHandle(content_delivery_event_.readable);
            case 18:  // GetSendSystemUpdateProgress -> 24 zero bytes
                ctx.resp.PushZero(24);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair content_delivery_event_;
};

// ============================================================================
// mii:e & miiimg (Mii Database + Image Database)
// ============================================================================
#pragma pack(push, 1)
struct MiiCharInfo {
    std::array<u8, 16> create_id{};
    std::array<u16, 11> nickname{};  // 10 UTF-16LE chars + NUL
    u8 font_region = 0;
    u8 favorite_color = 0;
    u8 gender = 0;
    u8 height = 64;
    u8 build = 64;
    u8 type = 0;
    u8 region_move = 0;
    u8 faceline_type = 0;
    u8 faceline_color = 0;
    u8 faceline_wrinkle = 0;
    u8 faceline_make = 0;
    u8 hair_type = 33;
    u8 hair_color = 1;
    u8 hair_flip = 0;
    u8 eye_type = 2;
    u8 eye_color = 0;
    u8 eye_scale = 4;
    u8 eye_aspect = 3;
    u8 eye_rotate = 4;
    u8 eye_x = 2;
    u8 eye_y = 12;
    u8 eyebrow_type = 6;
    u8 eyebrow_color = 1;
    u8 eyebrow_scale = 4;
    u8 eyebrow_aspect = 3;
    u8 eyebrow_rotate = 6;
    u8 eyebrow_x = 2;
    u8 eyebrow_y = 10;  // Must be in [3..18] for Horizon CharInfo::Verify()
    u8 nose_type = 1;
    u8 nose_scale = 4;
    u8 nose_y = 9;
    u8 mouth_type = 23;
    u8 mouth_color = 0;
    u8 mouth_scale = 4;
    u8 mouth_aspect = 3;
    u8 mouth_y = 13;
    u8 beard_color = 0;
    u8 beard_type = 0;
    u8 mustache_type = 0;
    u8 mustache_scale = 4;
    u8 mustache_y = 10;
    u8 glass_type = 0;
    u8 glass_color = 0;
    u8 glass_scale = 4;
    u8 glass_y = 10;
    u8 mole_type = 0;
    u8 mole_scale = 4;
    u8 mole_x = 2;
    u8 mole_y = 20;
    u8 reserved = 0;
};
#pragma pack(pop)
static_assert(sizeof(MiiCharInfo) == 0x58);

struct MiiCharInfoElement {
    MiiCharInfo info{};
    u32 source = 0;  // 0 = Database
};
static_assert(sizeof(MiiCharInfoElement) == 0x5C);

MiiCharInfo MakeDefaultMii(u32 seed, const char* ascii_name) {
    MiiCharInfo m{};
    // RFC 4122 UUID v4: byte 6 high nibble = 0x4 (0x49 = 'I'), byte 8 top two bits = 0b10 (0x80).
    // nn::mii::CreateId::IsValid() checks (create_id[8] & 0xC0) == 0x80.
    m.create_id = {
        0x57, 0x41, 0x53, 0x4D, 0x4D, 0x49, 0x49, 0x00,
        0x80, 0x00, 0x00, 0x00,
        static_cast<u8>(seed & 0xFFu),
        static_cast<u8>((seed >> 8) & 0xFFu),
        static_cast<u8>((seed >> 16) & 0xFFu),
        static_cast<u8>((seed >> 24) | 0x01u)
    };
    for (std::size_t i = 0; i < 10 && ascii_name[i] != '\0'; ++i) {
        m.nickname[i] = static_cast<u16>(static_cast<u8>(ascii_name[i]));
    }
    m.favorite_color = static_cast<u8>(seed % 12u);
    return m;
}

class MiiDatabaseService final : public IService {
public:
    MiiDatabaseService() {
        miis_.push_back(MakeDefaultMii(1, "WasmNX"));
        static constexpr const char* kGuestNames[6] = {
            "Guest A", "Guest B", "Guest C", "Guest D", "Guest E", "Guest F"
        };
        for (u32 i = 0; i < 6; ++i) {
            MiiCharInfo g = MakeDefaultMii(0x100u + i, kGuestNames[i]);
            g.gender = static_cast<u8>(i & 1u);
            g.favorite_color = static_cast<u8>((i * 2u) % 12u);
            g.hair_type = static_cast<u8>((10u + i * 19u) % 132u);
            g.eye_type = static_cast<u8>((4u + i * 9u) % 60u);
            g.mouth_type = static_cast<u8>((2u + i * 5u) % 36u);
            default_miis_[i] = g;
        }
    }
    const char* Name() const override { return "mii::IDatabaseService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // IsUpdated(SourceFlag) -> bool
                ctx.resp.Push<u8>(updated_ ? 1 : 0);
                updated_ = false;
                return svc_result::kSuccess;
            }
            case 1: {  // IsFullDatabase -> bool
                ctx.resp.Push<u8>(miis_.size() >= 100 ? 1 : 0);
                return svc_result::kSuccess;
            }
            case 2: {  // GetCount(SourceFlag) -> u32
                const u32 source_flag = ctx.req.ReadArgOr<u32>(0, 3);
                u32 count = 0;
                if ((source_flag & 1u) != 0) count += static_cast<u32>(miis_.size());
                if ((source_flag & 2u) != 0) count += static_cast<u32>(default_miis_.size());
                ctx.resp.Push<u32>(count);
                return svc_result::kSuccess;
            }
            case 3: {  // Get(SourceFlag) -> (i32 count, OutBuf CharInfoElement[0x5C])
                const u32 source_flag = ctx.req.ReadArgOr<u32>(0, 3);
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t max_n = static_cast<std::size_t>(cap / sizeof(MiiCharInfoElement));
                std::vector<MiiCharInfoElement> elems;
                elems.reserve(max_n);
                if ((source_flag & 1u) != 0) {
                    for (const auto& m : miis_) {
                        if (elems.size() >= max_n) break;
                        elems.push_back(MiiCharInfoElement{m, 0u});
                    }
                }
                if ((source_flag & 2u) != 0) {
                    for (const auto& m : default_miis_) {
                        if (elems.size() >= max_n) break;
                        elems.push_back(MiiCharInfoElement{m, 1u});
                    }
                }
                if (!elems.empty()) {
                    ctx.WriteOutAutoBuffer(elems.data(), elems.size() * sizeof(MiiCharInfoElement), 0);
                }
                ctx.resp.Push<i32>(static_cast<i32>(elems.size()));
                return svc_result::kSuccess;
            }
            case 4: {  // Get1(SourceFlag) -> (i32 count, OutBuf CharInfo[0x58])
                const u32 source_flag = ctx.req.ReadArgOr<u32>(0, 3);
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t max_n = static_cast<std::size_t>(cap / sizeof(MiiCharInfo));
                std::vector<MiiCharInfo> out;
                out.reserve(max_n);
                if ((source_flag & 1u) != 0) {
                    for (const auto& m : miis_) {
                        if (out.size() >= max_n) break;
                        out.push_back(m);
                    }
                }
                if ((source_flag & 2u) != 0) {
                    for (const auto& m : default_miis_) {
                        if (out.size() >= max_n) break;
                        out.push_back(m);
                    }
                }
                if (!out.empty()) {
                    ctx.WriteOutAutoBuffer(out.data(), out.size() * sizeof(MiiCharInfo), 0);
                }
                ctx.resp.Push<i32>(static_cast<i32>(out.size()));
                return svc_result::kSuccess;
            }
            case 5: {  // UpdateLatest(CharInfo old, SourceFlag) -> CharInfo
                MiiCharInfo old_info{};
                if (ctx.req.ReadArg(0, old_info)) {
                    for (const auto& m : miis_) {
                        if (m.create_id == old_info.create_id) {
                            ctx.resp.Push(m);
                            return svc_result::kSuccess;
                        }
                    }
                    for (const auto& m : default_miis_) {
                        if (m.create_id == old_info.create_id) {
                            ctx.resp.Push(m);
                            return svc_result::kSuccess;
                        }
                    }
                    ctx.resp.Push(old_info);
                } else {
                    ctx.resp.Push(miis_.empty() ? default_miis_[0] : miis_.front());
                }
                return svc_result::kSuccess;
            }
            case 6: {  // BuildRandom(Age, Gender, Race) -> CharInfo
                u32 gender = ctx.req.ReadArgOr<u32>(4, 0);
                MiiCharInfo m = MakeDefaultMii(++random_counter_, "Mii");
                m.gender = static_cast<u8>(gender > 1 ? (random_counter_ & 1u) : gender);
                m.hair_type = static_cast<u8>((random_counter_ * 17u) % 132u);
                m.eye_type = static_cast<u8>((random_counter_ * 7u) % 60u);
                m.mouth_type = static_cast<u8>((random_counter_ * 5u) % 36u);
                ctx.resp.Push(m);
                return svc_result::kSuccess;
            }
            case 7: {  // BuildDefault(u32 index) -> CharInfo
                u32 idx = ctx.req.ReadArgOr<u32>(0, 0);
                ctx.resp.Push(default_miis_[idx % default_miis_.size()]);
                return svc_result::kSuccess;
            }
            case 8:    // Get2 (StoreDataElement)
            case 9: {  // Get3 (StoreData)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 10: {  // UpdateLatest1(StoreData) -> StoreData (0x44 bytes)
                if (ctx.req.raw_data.size() >= 0x44) {
                    ctx.resp.raw_data.insert(ctx.resp.raw_data.end(),
                                             ctx.req.raw_data.begin(),
                                             ctx.req.raw_data.begin() + 0x44);
                } else {
                    ctx.resp.PushZero(0x44);
                }
                return svc_result::kSuccess;
            }
            case 11: {  // FindIndex(CreateId, bool) -> i32
                std::array<u8, 16> cid{};
                ctx.req.ReadArg(0, cid);
                for (std::size_t i = 0; i < miis_.size(); ++i) {
                    if (miis_[i].create_id == cid) {
                        ctx.resp.Push<i32>(static_cast<i32>(i));
                        return svc_result::kSuccess;
                    }
                }
                return mii_result::kNotFound;
            }
            case 12:  // Move
            case 13:  // AddOrReplace
            case 15:  // DestroyFile
            case 16:  // DeleteFile
            case 18:  // Import
            case 19:  // Export
                return svc_result::kSuccess;
            case 14: {  // Delete(CreateId)
                std::array<u8, 16> cid{};
                ctx.req.ReadArg(0, cid);
                miis_.erase(std::remove_if(miis_.begin(), miis_.end(),
                                           [&](const MiiCharInfo& m) { return m.create_id == cid; }),
                            miis_.end());
                updated_ = true;
                return svc_result::kSuccess;
            }
            case 17: {  // Format
                miis_.clear();
                miis_.push_back(MakeDefaultMii(1, "WasmNX"));
                updated_ = true;
                return svc_result::kSuccess;
            }
            case 20: {  // IsBrokenDatabaseWithClearFlag -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 21: {  // GetIndex(CharInfo) -> i32
                MiiCharInfo q{};
                ctx.req.ReadArg(0, q);
                for (std::size_t i = 0; i < miis_.size(); ++i) {
                    if (miis_[i].create_id == q.create_id) {
                        ctx.resp.Push<i32>(static_cast<i32>(i));
                        return svc_result::kSuccess;
                    }
                }
                return mii_result::kNotFound;
            }
            case 22: {  // SetInterfaceVersion(u32) / GetInterfaceVersion -> u32
                if (ctx.req.raw_data.size() >= 4) {
                    interface_version_ = ctx.req.ReadArgOr<u32>(0, 1);
                } else {
                    ctx.resp.Push<u32>(interface_version_);
                }
                return svc_result::kSuccess;
            }
            case 23:    // Convert(Ver3StoreData) -> CharInfo
            case 24: {  // ConvertCoreDataToCharInfo -> CharInfo
                ctx.resp.Push(MakeDefaultMii(++random_counter_, "Mii"));
                return svc_result::kSuccess;
            }
            case 25: {  // ConvertCharInfoToCoreData -> CoreData (0x30 bytes)
                ctx.resp.PushZero(0x30);
                return svc_result::kSuccess;
            }
            case 26: {  // Append(CharInfo)
                MiiCharInfo m{};
                if (ctx.req.ReadArg(0, m)) {
                    if (miis_.size() >= 100) return mii_result::kDatabaseFull;
                    miis_.push_back(m);
                    updated_ = true;
                }
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    std::vector<MiiCharInfo> miis_;
    std::array<MiiCharInfo, 6> default_miis_{};
    u32 interface_version_ = 1;
    u32 random_counter_ = 1;
    bool updated_ = false;
};

class MiiStaticService final : public IService {
public:
    const char* Name() const override { return "mii:e"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetDatabaseService(u32 key_code) -> IDatabaseService
                return ctx.PushInterface(std::make_shared<MiiDatabaseService>());
            default:
                return sf_result::kUnknownCommandId;
        }
    }
};

class MiiImageDatabaseService final : public IService {
public:
    const char* Name() const override { return "miiimg"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // Initialize(bool) -> bool is_dirty
            case 10:  // Reload -> bool
            case 13:  // IsFull -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 11:  // GetCount -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 12:  // IsEmpty -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

// ============================================================================
// hid:sys (IHidSystemServer)
// ============================================================================
class HidSystemServerService final : public IService {
public:
    explicit HidSystemServerService(HorizonServices& services)
        : services_(services),
          home_btn_event_(KEventPair::Create(false)),
          sleep_btn_event_(KEventPair::Create(false)),
          capture_btn_event_(KEventPair::Create(false)),
          play_report_event_(KEventPair::Create(false)),
          reg_dev_event_(KEventPair::Create(false)),
          conn_trigger_timeout_event_(KEventPair::Create(false)),
          dev_reg_ctrl_support_event_(KEventPair::Create(false)),
          unique_pad_conn_event_(KEventPair::Create(false)),
          joy_detach_event_(KEventPair::Create(false)),
          footer_event_(KEventPair::Create(false)) {
        services_.RegisterHidFooterUpdateEvent(footer_event_.writable);
        services_.RegisterHidHomeButtonEvent(home_btn_event_.writable);
    }

    const char* Name() const override { return "hid:sys"; }

    Result HandleCommand(IpcContext& ctx) override {
        auto footer_ui_for_npad = [&](u32 npad_id) -> u8 {
            return services_.NpadFooterUiType(npad_id == 0x20u ? 8u : npad_id);
        };

        switch (ctx.req.command_id) {
            case 31:   // SendKeyboardLockKeyEvent
            case 111:  // ActivateHomeButton
            case 131:  // ActivateSleepButton
            case 151:  // ActivateCaptureButton
            case 301:  // ActivateNpadSystem
            case 303:  // ApplyNpadSystemCommonPolicy
            case 308:  // ApplyNpadSystemCommonPolicyFull
            case 311:  // SetNpadPlayerLedBlinkingDevice
            case 312:  // SetSupportedNpadStyleSetAll
            case 322:  // SetNpadSystemExtStateEnabled
            case 333:  // FW20+ Splay / HID system cmd
            case 334:  // FW20+ Splay / HID system cmd
            case 500:  // SetAppletResourceUserId
            case 501:  // RegisterAppletResourceUserId
            case 502:  // UnregisterAppletResourceUserId
            case 503:  // EnableAppletToGetInput
            case 504:  // SetAruidValidForVibration
            case 505:  // EnableAppletToGetSixAxisSensor
            case 506:  // EnableAppletToGetPadInput
            case 507:  // EnableAppletToGetTouchScreen
            case 512:  // BeginPermitVibrationSession
            case 513:  // EndPermitVibrationSession
            case 520:  // EnableHandheldHids
            case 521:  // DisableHandheldHids
            case 700:  // ActivateUniquePad
            case 711:  // FW20+ Splay / HID system cmd
            case 712:  // FW20+ Splay / HID system cmd
            case 851:  // EnableUsbFullKeyController
            case 1158: // FW20+ Splay / HID system cmd
            case 1159: // FW20+ Splay / HID system cmd
                return svc_result::kSuccess;

            case 101:  // AcquireHomeButtonEventHandle
                return ctx.PushCopyHandle(home_btn_event_.readable);
            case 121:  // AcquireSleepButtonEventHandle
                return ctx.PushCopyHandle(sleep_btn_event_.readable);
            case 141:  // AcquireCaptureButtonEventHandle
                return ctx.PushCopyHandle(capture_btn_event_.readable);
            case 210:  // GetPlatformConfig -> u64
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            case 304:  // EnableAssigningSingleOnSlSrPress
                services_.SetAssignSingleSlSr(true);
                return svc_result::kSuccess;
            case 305:  // DisableAssigningSingleOnSlSrPress
                services_.SetAssignSingleSlSr(false);
                return svc_result::kSuccess;
            case 306: {  // GetLastActiveNpad -> u32
                u32 active = 0u;
                if (!services_.IsNpadConnected(0u) && services_.IsNpadConnected(8u)) {
                    active = 0x20u;
                }
                ctx.resp.Push<u32>(active);
                return svc_result::kSuccess;
            }
            case 307: {  // GetNpadSystemExtStyle(u32 npad_id) -> u64
                const u32 npad_id = ctx.req.ReadArgOr<u32>(0, 0);
                ctx.resp.Push<u64>(services_.ConnectedNpadStyle(npad_id == 0x20u ? 8u : npad_id));
                return svc_result::kSuccess;
            }
            case 309:  // GetNpadFullKeyGripColor -> u32 left, u32 right
                ctx.resp.Push<u32>(0xFF2D2D2Du);
                ctx.resp.Push<u32>(0xFF2D2D2Du);
                return svc_result::kSuccess;
            case 310:  // GetMaskedSupportedNpadStyleSet -> u32
                ctx.resp.Push<u32>(0x3Fu);
                return svc_result::kSuccess;
            case 313:  // GetNpadCaptureButtonAssignment -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 314: {  // GetAppletFooterUiType(u32 npad_id) -> u8
                const u32 npad_id = ctx.req.ReadArgOr<u32>(0, 0);
                ctx.resp.Push<u8>(footer_ui_for_npad(npad_id));
                return svc_result::kSuccess;
            }
            case 315: {  // GetAppletDetailedUiType(u32 npad_id) -> {u8 ui_variant=0, u8 pad[2], u8 footer} (4B)
                const u32 npad_id = ctx.req.ReadArgOr<u32>(0, 0);
                ctx.resp.Push<u8>(0u);
                ctx.resp.PushZero(2);
                ctx.resp.Push<u8>(footer_ui_for_npad(npad_id));
                return svc_result::kSuccess;
            }
            case 316: {  // GetNpadInterfaceType(u32 npad_id) -> u8 (1=Bluetooth, 3=Rail)
                const u32 npad_id = ctx.req.ReadArgOr<u32>(0, 0);
                const u8 iface = (npad_id == 0x20u) ? 3u : (npad_id < 8u ? 1u : 0u);
                ctx.resp.Push<u8>(iface);
                return svc_result::kSuccess;
            }
            case 317: {  // GetNpadLeftRightInterfaceType(u32 npad_id) -> {u8 left, u8 right}
                const u32 npad_id = ctx.req.ReadArgOr<u32>(0, 0);
                const u8 iface = (npad_id == 0x20u) ? 3u : 1u;
                ctx.resp.Push<u8>(iface);
                ctx.resp.Push<u8>(iface);
                return svc_result::kSuccess;
            }
            case 318:  // HasBattery -> bool(1)
                ctx.resp.Push<u8>(1u);
                return svc_result::kSuccess;
            case 319:  // HasLeftRightBattery -> {u8(1), u8(1)}
                ctx.resp.Push<u8>(1u);
                ctx.resp.Push<u8>(1u);
                return svc_result::kSuccess;
            case 321:  // GetUniquePadsFromNpad -> u64(0)
            case 703:  // GetUniquePadIds -> u64(0)
            case 1004: // GetUniquePads -> u64(0)
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            case 323:  // GetXcdHandleForNpadWithIrSensor -> u64
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            case 510:  // SetVibrationMasterVolume
                vib_vol_ = ctx.req.ReadArgOr<f32>(0, 1.0f);
                return svc_result::kSuccess;
            case 511:  // GetVibrationMasterVolume -> f32
                ctx.resp.Push<f32>(vib_vol_);
                return svc_result::kSuccess;
            case 523:  // IsJoyConRailEnabled -> bool(1)
            case 524:  // IsHandheldHidsEnabled -> bool(1)
                ctx.resp.Push<u8>(1u);
                return svc_result::kSuccess;
            case 525:  // IsJoyConAttachedOnAllRail -> bool(OperationMode == 0)
                ctx.resp.Push<u8>(services_.OperationMode() == 0 ? 1u : 0u);
                return svc_result::kSuccess;
            case 540:  // AcquirePlayReportControllerUsageUpdateEvent
                return ctx.PushCopyHandle(play_report_event_.readable);
            case 542:  // AcquirePlayReportRegisteredDeviceUpdateEvent
                return ctx.PushCopyHandle(reg_dev_event_.readable);
            case 544:  // AcquireConnectionTriggerTimeoutEvent
                return ctx.PushCopyHandle(conn_trigger_timeout_event_.readable);
            case 546:  // AcquireDeviceRegisteredEventForControllerSupport
                return ctx.PushCopyHandle(dev_reg_ctrl_support_event_.readable);
            case 548:  // GetRegisteredDevicesOld -> u64(0)
            case 551:  // GetRegisteredDevices -> u64(0)
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            case 702:  // AcquireUniquePadConnectionEventHandle
                return ctx.PushCopyHandle(unique_pad_conn_event_.readable);
            case 751:  // AcquireJoyDetachOnBluetoothOffEventHandle
                return ctx.PushCopyHandle(joy_detach_event_.readable);
            case 800:  // ListSixAxisSensorHandles -> i64 count = 0
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            case 801:  // IsSixAxisSensorUserCalibrationSupported -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 850:  // IsUsbFullKeyControllerEnabled -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 870:  // IsHandheldButtonPressedOnConsoleMode -> u8(0)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 1150: // AcquireNpadAppletFooterUiTypeUpdateEventHandle
                return ctx.PushCopyHandle(footer_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    KEventPair home_btn_event_;
    KEventPair sleep_btn_event_;
    KEventPair capture_btn_event_;
    KEventPair play_report_event_;
    KEventPair reg_dev_event_;
    KEventPair conn_trigger_timeout_event_;
    KEventPair dev_reg_ctrl_support_event_;
    KEventPair unique_pad_conn_event_;
    KEventPair joy_detach_event_;
    KEventPair footer_event_;
    f32 vib_vol_ = 1.0f;
};

// ============================================================================
// psm (IPsmServer + IPsmSession)
// ============================================================================
class PsmSessionService final : public IService {
public:
    PsmSessionService() : state_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IPsmSession"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // BindStateChangeEvent -> CopyHandle
                return ctx.PushCopyHandle(state_event_.readable);
            case 1:  // UnbindStateChangeEvent
            case 2:  // SetChargerTypeChangeEventEnabled
            case 3:  // SetPowerSupplyChangeEventEnabled
            case 4:  // SetBatteryVoltageStateChangeEventEnabled
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair state_event_;
};

class PsmServerService final : public IService {
public:
    PsmServerService() : charge_info_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "psm"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetBatteryChargePercentage -> u32 (100%)
                ctx.resp.Push<u32>(100);
                return svc_result::kSuccess;
            }
            case 1: {  // GetChargerType -> u32 (1 = ChargerOrDock / AC)
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            }
            case 4:    // IsBatteryChargingEnabled -> bool
            case 14: { // IsEnoughPowerSupplied -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 7: {  // OpenSession -> IPsmSession
                return ctx.PushInterface(std::make_shared<PsmSessionService>());
            }
            case 12: {  // GetBatteryVoltageState -> u32 (3 = Normal)
                ctx.resp.Push<u32>(3);
                return svc_result::kSuccess;
            }
            case 13:    // GetRawBatteryChargePercentage -> f64
            case 15: {  // GetBatteryAgePercentage -> f64
                ctx.resp.Push<f64>(100.0);
                return svc_result::kSuccess;
            }
            case 16: {  // GetBatteryChargeInfoEvent -> CopyHandle
                return ctx.PushCopyHandle(charge_info_event_.readable);
            }
            case 17: {  // GetBatteryChargeInfoFields -> 0x40 bytes
                ctx.resp.PushZero(0x40);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair charge_info_event_;
};

// ============================================================================
// lbl (ILblController)
// ============================================================================
class LblControllerService final : public IService {
public:
    const char* Name() const override { return "lbl"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 2:  // SetCurrentBrightnessSetting(f32)
                brightness_ = ctx.req.ReadArgOr<f32>(0, 1.0f);
                return svc_result::kSuccess;
            case 3:  // GetCurrentBrightnessSetting -> f32
            case 5:  // GetBrightnessSettingAppliedToBacklight -> f32
                ctx.resp.Push<f32>(brightness_);
                return svc_result::kSuccess;
            case 8:  // GetBacklightSwitchStatus -> u32 (1 = On)
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            case 11:  // IsDimmingEnabled -> bool
            case 14:  // IsAutoBrightnessControlEnabled -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 16:  // GetAmbientLightSensorValue -> f32
                ctx.resp.Push<f32>(500.0f);
                return svc_result::kSuccess;
            case 18:  // GetBrightnessReflectionDelayLevel -> f32
                ctx.resp.Push<f32>(0.0f);
                return svc_result::kSuccess;
            case 20:  // GetCurrentBrightnessMapping -> f32, f32, f32
            case 22:  // GetCurrentAmbientLightSensorMapping -> f32, f32, f32
                ctx.resp.Push<f32>(0.0f);
                ctx.resp.Push<f32>(0.0f);
                ctx.resp.Push<f32>(0.0f);
                return svc_result::kSuccess;
            case 23:  // IsAmbientLightSensorAvailable -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 24:  // SetCurrentBrightnessSettingForVrMode
                vr_brightness_ = ctx.req.ReadArgOr<f32>(0, 0.0f);
                return svc_result::kSuccess;
            case 25:  // GetCurrentBrightnessSettingForVrMode -> f32
                ctx.resp.Push<f32>(vr_brightness_);
                return svc_result::kSuccess;
            case 26:  // EnableVrMode
                vr_mode_ = true;
                return svc_result::kSuccess;
            case 27:  // DisableVrMode
                vr_mode_ = false;
                return svc_result::kSuccess;
            case 28:  // IsVrModeEnabled -> bool
                ctx.resp.Push<u8>(vr_mode_ ? 1 : 0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    f32 brightness_ = 1.0f;
    f32 vr_brightness_ = 0.0f;
    bool vr_mode_ = false;
};

// ============================================================================
// Remaining qlaunch / swkbd / miiEdit SAC services (Horizon-compliant stubs)
// ============================================================================
class PdmQueryService final : public IService {
public:
    const char* Name() const override { return "pdm:qry"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 4:  // QueryPlayStatisticsByApplicationId -> PlayStatistics (0x28 bytes)
            case 5:  // QueryPlayStatisticsByApplicationIdAndUserAccountId -> 0x28 bytes
                ctx.resp.PushZero(0x28);
                return svc_result::kSuccess;
            case 6:   // QueryLastPlayTime -> i32 count = 0
            case 7:   // QueryPlayEvent -> i32 count = 0
            case 8:   // GetAvailablePlayEventRange -> i32, i32
            case 17:  // QueryApplicationPlayStatisticsForSystemV0 (FW 20+) -> i32 count = 0
            case 18:  // QueryLastPlayTimeV0 (FW 20+) -> i32 count = 0
            case 19:  // QueryApplicationPlayStatisticsByUserAccountIdForSystemV0 (FW 20+) -> i32 count = 0
                ctx.resp.Push<i32>(0);
                if (ctx.req.command_id == 8) ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            default:
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
        }
    }
};

class NewsDatabaseService final : public IService {
public:
    const char* Name() const override { return "INewsDatabaseService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetListV1 -> i32 count = 0
            case 1:  // Count -> i32 count = 0
            case 2:  // CountWithKey -> i32 count = 0
            case 1000: // GetList -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class NewsServiceCreator final : public IService {
public:
    explicit NewsServiceCreator(const char* name = "news:m") : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateNewsService
                return ctx.PushInterface(std::make_shared<StubSubService>("INewsService"));
            case 1:  // CreateNewlyArrivedEventHolder
                return ctx.PushInterface(std::make_shared<EventHolderSubService>("INewlyArrivedEventHolder"));
            case 2:  // CreateNewsDataService
                return ctx.PushInterface(std::make_shared<StubSubService>("INewsDataService"));
            case 3:  // CreateNewsDatabaseService
                return ctx.PushInterface(std::make_shared<NewsDatabaseService>());
            case 4:  // CreateOverwriteEventHolder
                return ctx.PushInterface(std::make_shared<EventHolderSubService>("IOverwriteEventHolder"));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

class CapsAlbumAccessorService final : public IService {
public:
    const char* Name() const override { return "caps:a"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // GetAlbumFileCount -> u64(0)
            case 1:   // GetAlbumFileList -> u64(0)
            case 10:  // GetAlbumFileListEx0 -> u64(0)
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            case 501: // IsAlbumMounted -> bool(true)
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class NotifSystemService final : public IService {
public:
    const char* Name() const override { return "notif:s"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1000:  // OpenNotificationSystemEventAccessor -> INotificationSystemEventAccessor
            case 1040:  // OpenNotificationSystemEventAccessor (FW 18+/20+) -> INotificationSystemEventAccessor
                return ctx.PushInterface(std::make_shared<EventHolderSubService>("INotificationSystemEventAccessor"));
            case 1010: {  // TryPopNotifiedApplicationId -> (u8 found, pad[7], u64 app_id)
                ctx.resp.Push<u64>(0);
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 1500:  // ListAlarms -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class BcatDeliveryCacheProgressService final : public IService {
public:
    BcatDeliveryCacheProgressService() : event_(KEventPair::Create(true)) {}
    const char* Name() const override { return "IDeliveryCacheProgressService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            case 1: {  // GetImpl -> OutLargeData<DeliveryCacheProgressImpl> (0x200 bytes)
                std::array<u8, 0x200> impl{};
                const i32 status_done = 9;  // DeliveryCacheProgressStatus::Done
                std::memcpy(impl.data(), &status_done, sizeof(status_done));
                ctx.WriteOutAutoBuffer(impl.data(), impl.size(), 0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
};

class BcatManagerSubService final : public IService {
public:
    explicit BcatManagerSubService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        if (std::string_view(name_) == "IDeliveryCacheStorageService") {
            switch (ctx.req.command_id) {
                case 0:  // CreateFileService
                    return ctx.PushInterface(std::make_shared<StubSubService>("IDeliveryCacheFileService"));
                case 1:  // CreateDirectoryService
                    return ctx.PushInterface(std::make_shared<StubSubService>("IDeliveryCacheDirectoryService"));
                case 10:  // EnumerateDeliveryCacheDirectory -> i32 count = 0
                    ctx.resp.Push<i32>(0);
                    return svc_result::kSuccess;
                default:
                    return svc_result::kSuccess;
            }
        }
        // IBcatService
        switch (ctx.req.command_id) {
            case 10100:  // RequestSyncDeliveryCache
            case 10101:  // RequestSyncDeliveryCacheWithDirectoryName
            case 20100:  // RequestSyncDeliveryCacheWithApplicationId
            case 20101:  // RequestSyncDeliveryCacheWithApplicationIdAndDirectoryName
            case 20300:  // GetDeliveryCacheStorageUpdateNotifier
            case 20301:  // RequestSuspendDeliveryTask -> IDeliveryCacheProgressService
                return ctx.PushInterface(std::make_shared<BcatDeliveryCacheProgressService>());
            case 90100:  // GetDeliveryTaskList
            case 90101:  // GetDeliveryTaskListForSystem
            case 90200:  // GetDeliveryList
            case 90300:  // GetPushNotificationLog
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 90301:  // GetDeliveryCacheStorageUsage -> (u64, u64)
                ctx.resp.Push<u64>(0);
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

class BcatServiceCreator final : public IService {
public:
    const char* Name() const override { return "bcat:m"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateBcatService
                return ctx.PushInterface(std::make_shared<BcatManagerSubService>("IBcatService"));
            case 1:  // CreateDeliveryCacheStorageService
            case 2:  // CreateDeliveryCacheStorageServiceWithApplicationId
                return ctx.PushInterface(std::make_shared<BcatManagerSubService>("IDeliveryCacheStorageService"));
            default:
                return svc_result::kSuccess;
        }
    }
};

class NimShopService final : public IService {
public:
    const char* Name() const override { return "nim:shp"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateServerInterface
            case 5:  // CreateServerInterface2 (17.0.0+)
                return ctx.PushInterface(std::make_shared<StubSubService>("IShopServiceAccessServer"));
            case 4:  // IsLargeResourceAvailable -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class OlscTransferTaskListController final : public IService {
public:
    OlscTransferTaskListController() : event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "ITransferTaskListController"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // GetTransferTaskCount -> u32(0)
            case 1:   // GetTransferTaskList -> u32(0)
            case 10:  // ListTransferTask -> i32(0)
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 2:   // GetTransferTaskEvent -> CopyHandle
            case 14:  // GetEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            case 5:   // GetNativeHandleHolder / GetCurrentTransferTaskEventHolder -> INativeHandleHolder
            case 9:   // GetNativeHandleHolder -> INativeHandleHolder (cmd 0 -> CopyHandle)
                return ctx.PushInterface(std::make_shared<EventHolderSubService>("olsc::INativeHandleHolder", true));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
};

class OlscSystemService final : public IService {
public:
    explicit OlscSystemService(const char* name = "olsc:s") : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // OpenTransferTaskListController
                return ctx.PushInterface(std::make_shared<OlscTransferTaskListController>());
            case 1:   // OpenRemoteStorageController
                return ctx.PushInterface(std::make_shared<StubSubService>("IRemoteStorageController"));
            case 2:   // OpenDaemonController
                return ctx.PushInterface(std::make_shared<StubSubService>("IDaemonController"));
            case 10:  // OpenDataTransferPolicyInfoListController
                return ctx.PushInterface(std::make_shared<StubSubService>("IDataTransferPolicyInfoListController"));
            case 27:  // FW 20.0+ olsc query -> bool(false) / u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 100: // ListLastTransferTaskErrorInfo -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 10000: // OpenServiceObject / GetServiceInterface (FW 10.0+ olsc:s)
                return ctx.PushInterface(std::make_shared<OlscSystemService>("olsc::IService"));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

class OvlnSenderSubService final : public IService {
public:
    explicit OvlnSenderSubService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ovln::ISender"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // Send(RawMessage 0x80, SendOption 0x08)
                if (ctx.req.raw_data.size() >= 8) {
                    u32 tag = 0;
                    u32 data_sz = 0;
                    std::memcpy(&tag, ctx.req.raw_data.data() + 0, 4);
                    std::memcpy(&data_sz, ctx.req.raw_data.data() + 4, 4);
                    const std::size_t avail =
                        ctx.req.raw_data.size() > 8 ? ctx.req.raw_data.size() - 8 : 0;
                    const std::size_t n = std::min<std::size_t>({data_sz, avail, 120u});
                    services_.PushOvlnMessage(
                        tag, std::span<const u8>(ctx.req.raw_data.data() + 8, n));
                }
                return svc_result::kSuccess;
            }
            case 1:  // GetUnreceivedMessageCount -> u64
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class OvlnSenderService final : public IService {
public:
    explicit OvlnSenderService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ovln:snd"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenSender(SourceName 0x10, QueueAttribute 0x08) -> ISender
                return ctx.PushInterface(std::make_shared<OvlnSenderSubService>(services_));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class NpnsSystemService final : public IService {
public:
    NpnsSystemService() : recv_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "npns:s"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 3:  // Receive -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 5:  // GetReceiveEvent -> CopyHandle
                return ctx.PushCopyHandle(recv_event_.readable);
            case 11:   // CreateToken -> 0x40 bytes
            case 21:   // CreateTokenWithApplicationId -> 0x40 bytes
            case 101:  // GetJid -> 0x40 bytes
                ctx.resp.PushZero(0x40);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair recv_event_;
};

class BtmSystemCoreService final : public IService {
public:
    BtmSystemCoreService()
        : radio_event_(KEventPair::Create(false)),
          pairing_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IBtmSystemCore"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // StartGamepadPairing
            case 1:   // CancelGamepadPairing
            case 2:   // ClearGamepadPairingDatabase
                return svc_result::kSuccess;
            case 4:   // EnableRadio
                radio_enabled_ = true;
                return svc_result::kSuccess;
            case 5:   // DisableRadio
                radio_enabled_ = false;
                return svc_result::kSuccess;
            case 6:   // IsRadioEnabled -> bool (true = Bluetooth ON, Airplane Mode OFF)
                ctx.resp.Push<u8>(radio_enabled_ ? 1u : 0u);
                return svc_result::kSuccess;
            case 3:   // GetPairedGamepadCount -> u8(0)
            case 9:   // IsGamepadPairingStarted -> bool(false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 7: { // AcquireRadioEvent -> (bool ok=true, CopyHandle)
                ctx.resp.Push<u8>(1);
                return ctx.PushCopyHandle(radio_event_.readable);
            }
            case 8: { // AcquireGamepadPairingEvent -> (bool ok=true, CopyHandle)
                ctx.resp.Push<u8>(1);
                return ctx.PushCopyHandle(pairing_event_.readable);
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair radio_event_;
    KEventPair pairing_event_;
    bool radio_enabled_ = true;
};

class BtmSystemService final : public IService {
public:
    const char* Name() const override { return "btm:sys"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetCore -> IBtmSystemCore
                return ctx.PushInterface(std::make_shared<BtmSystemCoreService>());
            default:
                return svc_result::kSuccess;
        }
    }
};

class ErptReportSessionService final : public IService {
public:
    const char* Name() const override { return "erpt:r"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenReport -> IReport
                return ctx.PushInterface(std::make_shared<StubSubService>("erpt::IReport"));
            case 1:  // OpenManager -> IManager
                return ctx.PushInterface(std::make_shared<StubSubService>("erpt::IManager"));
            case 2:  // OpenAttachment -> IAttachment
                return ctx.PushInterface(std::make_shared<StubSubService>("erpt::IAttachment"));
            default:
                return svc_result::kSuccess;
        }
    }
};

class FatalUserService final : public IService {
public:
    explicit FatalUserService(HorizonServices& services, const char* name = "fatal:u")
        : services_(services), name_(name) {}

    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        const u32 err = ctx.req.ReadArgOr<u32>(0, 0);
        // FatalPolicy: 0 = ErrorReportAndErrorScreen, 1 = ErrorReport (non-halting), 2 = ErrorScreen.
        u32 policy = 0;
        if (ctx.req.command_id == 1 || ctx.req.command_id == 2) {
            if (ctx.req.raw_data.size() >= 20) {
                policy = ctx.req.ReadArgOr<u32>(16, 0);
            } else if (ctx.req.raw_data.size() >= 8) {
                policy = ctx.req.ReadArgOr<u32>(4, 0);
            }
        }
        if (err != 0) ctx.kernel.SetLastTerminateResult(err);

        const u32 module = err & 0x1FFu;
        const u32 desc = (err >> 9) & 0x1FFFu;
        const u64 prog_id = ctx.kernel.Process().ProgramId();

        FatalErrorReport report{};
        report.active = true;
        report.error_code = err;
        report.policy = policy;
        report.program_id = prog_id;

        // Command 2 (ThrowFatalWithCpuContext) passes a 0x248-byte AArch64 FatalCpuContext in buffer 0.
        if (ctx.req.command_id == 2) {
            std::vector<u8> cpu_buf = ctx.ReadInBuffer(0);
            if (cpu_buf.empty()) {
                cpu_buf = ctx.ReadInAutoBuffer(0);
            }
            if (cpu_buf.size() >= 0x244) {
                auto rd64 = [&](std::size_t off) -> u64 {
                    u64 v = 0;
                    std::memcpy(&v, cpu_buf.data() + off, sizeof(v));
                    return v;
                };
                u32 bt_cnt = 0;
                std::memcpy(&bt_cnt, cpu_buf.data() + 0x240, sizeof(bt_cnt));
                report.lr = rd64(0x0F0);
                report.sp = rd64(0x0F8);
                report.pc = rd64(0x100);
                report.start_address = rd64(0x230);
                const u32 n = std::min<u32>(bt_cnt, 32u);
                for (u32 i = 0; i < n; ++i) {
                    const u64 addr = rd64(0x130 + static_cast<std::size_t>(i) * 8u);
                    if (addr != 0) report.backtrace.push_back(addr);
                }
            }
        }

        if (ctx.cpu) {
            if (report.pc == 0) report.pc = ctx.cpu->pc;
            if (report.lr == 0) report.lr = ctx.cpu->x[30];
            if (report.sp == 0) report.sp = ctx.cpu->sp;
            if (report.backtrace.empty()) {
                u64 fp = ctx.cpu->x[29];
                for (int depth = 0; depth < 12 && fp >= 0x10000ULL && (fp & 7ULL) == 0ULL; ++depth) {
                    u64 next_fp = 0;
                    u64 ret_lr = 0;
                    if (!ctx.memory.ReadBytes(fp, &next_fp, 8) ||
                        !ctx.memory.ReadBytes(fp + 8, &ret_lr, 8) ||
                        ret_lr == 0) {
                        break;
                    }
                    report.backtrace.push_back(ret_lr);
                    if (next_fp <= fp) break;
                    fp = next_fp;
                }
            }
        }

        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "[%s] cmd=%u code=%u-%04u (0x%08x) policy=%u prog=%016llx pc=0x%llx",
                      name_, ctx.req.command_id, 2000u + module, desc, err, policy,
                      static_cast<unsigned long long>(prog_id),
                      static_cast<unsigned long long>(report.pc));
        ctx.kernel.AppendLog(buf);

        // FatalPolicy::ErrorReport (1) logs an error report without halting the console.
        if (policy != 1u) {
            services_.RecordFatalError(std::move(report));
        }
        return svc_result::kSuccess;
    }

private:
    HorizonServices& services_;
    const char* name_;
};

class NgcService final : public IService {
public:
    const char* Name() const override { return "ngc:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetContentVersion -> u32
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            case 1:  // Check -> u32 flags = 0 (clean)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 2: {  // Mask -> (u32 masked_count = 0, OutBuf = copy of InBuf)
                auto in = ctx.ReadInAutoBuffer(0);
                if (!in.empty()) ctx.WriteOutAutoBuffer(in.data(), in.size(), 0);
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

class NgctService final : public IService {
public:
    explicit NgctService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // Match -> bool (false = no profanity)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 1: {  // Filter -> OutBuf = copy of InBuf
                auto in = ctx.ReadInAutoBuffer(0);
                if (!in.empty()) ctx.WriteOutAutoBuffer(in.data(), in.size(), 0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

// Inert ldn services, used while local play is disabled (see VirtualNetwork::Enabled).
class LdnMonitorService final : public IService {
public:
    LdnMonitorService() : state_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IMonitorService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetState -> u32 (0 = None)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 1: {  // GetNetworkInfo -> OutPointer(0x480)
                if (u64 cap = ctx.OutAutoBufferSize(0); cap > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(std::min<u64>(cap, 0x480)), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
                }
                return svc_result::kSuccess;
            }
            case 2:  // GetIpv4Address -> (u32 ip, u32 mask)
                ctx.resp.Push<u32>(0);
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 3:  // GetDisconnectReason -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 4:  // GetSecurityParameter -> 0x20B
            case 5:  // GetNetworkConfig -> 0x20B
                ctx.resp.PushZero(0x20);
                return svc_result::kSuccess;
            case 100:  // InitializeMonitor
            case 101:  // FinalizeMonitor
                return svc_result::kSuccess;
            case 102:  // AttachStateChangeEvent
                return ctx.PushCopyHandle(state_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair state_event_;
};

class LdnLocalCommunicationService final : public IService {
public:
    explicit LdnLocalCommunicationService(const char* name)
        : name_(name), state_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetState -> u32
                ctx.resp.Push<u32>(state_);
                return svc_result::kSuccess;
            case 1:    // GetNetworkInfo -> OutPointer(0x480)
            case 101: {  // GetNetworkInfoLatestUpdate
                if (u64 cap = ctx.OutAutoBufferSize(0); cap > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(std::min<u64>(cap, 0x480)), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
                }
                if (u64 cap1 = ctx.OutAutoBufferSize(1); cap1 > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(std::min<u64>(cap1, 0x100)), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 1);
                }
                return svc_result::kSuccess;
            }
            case 2:  // GetIpv4Address -> (u32 ip, u32 mask)
                ctx.resp.Push<u32>(0);
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 3:  // GetDisconnectReason -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 4:  // GetSecurityParameter -> 0x20B
            case 5:  // GetNetworkConfig -> 0x20B
                ctx.resp.PushZero(0x20);
                return svc_result::kSuccess;
            case 100:  // AttachStateChangeEvent -> CopyHandle
                return ctx.PushCopyHandle(state_event_.readable);
            case 102:  // Scan -> i16 count = 0 (0 networks)
            case 103:  // ScanPrivate -> i16 count = 0
                ctx.resp.Push<i16>(0);
                ctx.resp.PushZero(2);
                return svc_result::kSuccess;
            case 200:  // OpenAccessPoint
                state_ = 2u;
                return svc_result::kSuccess;
            case 201:  // CloseAccessPoint
                state_ = 1u;
                return svc_result::kSuccess;
            case 202:  // CreateNetwork
            case 203:  // CreateNetworkPrivate
                state_ = 3u;
                return svc_result::kSuccess;
            case 204:  // DestroyNetwork
                state_ = 2u;
                return svc_result::kSuccess;
            case 300:  // OpenStation
                state_ = 4u;
                return svc_result::kSuccess;
            case 301:  // CloseStation
                state_ = 1u;
                return svc_result::kSuccess;
            case 304:  // Disconnect
                state_ = 4u;
                return svc_result::kSuccess;
            case 400:  // Initialize
            case 402:  // InitializeSystem2
                state_ = 1u;
                return svc_result::kSuccess;
            case 401:  // Finalize
                state_ = 0u;
                return svc_result::kSuccess;
            case 403:  // SetProtocol (FW 18+/20+ splay)
                protocol_ = ctx.req.ReadArgOr<u32>(0, 0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
    KEventPair state_event_;
    u32 state_ = 0;
    u32 protocol_ = 0;
};

class LdnCreatorService final : public IService {
public:
    explicit LdnCreatorService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // CreateMonitorService / CreateUserLocalCommunicationService / CreateSystemLocalCommunicationService
                const std::string_view sv(name_);
                const bool enabled = ldn::NetworkFor(ctx.kernel).Enabled();
                if (sv == "ldn:u" || sv == "ldn:s") {
                    const char* iface = sv == "ldn:u" ? "IUserLocalCommunicationService"
                                                      : "ISystemLocalCommunicationService";
                    return ctx.PushInterface(enabled ? ldn::CreateLocalCommunicationService(iface)
                                                     : std::make_shared<LdnLocalCommunicationService>(iface));
                }
                return ctx.PushInterface(enabled ? ldn::CreateMonitorService()
                                                 : std::make_shared<LdnMonitorService>());
            }
            case 1:  // CreateClientProcessMonitor (18.0.0+)
                return ctx.PushInterface(std::make_shared<StubSubService>("IClientProcessMonitor"));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

// ============================================================================
// spl: (Security Platform / Hardware Config)
// ============================================================================
class SplGeneralService final : public IService {
public:
    const char* Name() const override { return "spl:"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetConfig(u32 config_item) -> u64
                const u32 item = ctx.req.ReadArgOr<u32>(0, 0);
                u64 val = 0;
                switch (item) {
                    case 4:  val = 0ULL; break;  // HardwareType = 0 (Icosa)
                    case 5:  val = 1ULL; break;  // HardwareState = 1 (Production)
                    case 6:  val = 0ULL; break;  // MemoryArrange = 0
                    case 7:  val = 0ULL; break;  // IsRecoveryBoot = 0
                    case 10: val = 0ULL; break;  // IsDevelopmentFunctionEnabled = 0
                    case 11: val = 0ULL; break;  // RetailInteractiveDisplayState = 0
                    default: val = 0ULL; break;
                }
                ctx.resp.Push<u64>(val);
                return svc_result::kSuccess;
            }
            case 7: {  // GenerateRandomBytes -> OutAutoBuffer
                const u64 cap = ctx.OutAutoBufferSize(0);
                if (cap > 0) {
                    const std::size_t n = static_cast<std::size_t>(std::min<u64>(cap, 0x10000ULL));
                    std::vector<u8> buf(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        prng_state_ += 0x9E3779B97F4A7C15ULL;
                        u64 z = prng_state_;
                        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                        buf[i] = static_cast<u8>((z ^ (z >> 31)) & 0xFFu);
                    }
                    if (std::all_of(buf.begin(), buf.end(), [](u8 b) { return b == 0; })) {
                        buf[0] = 0x5Au;
                    }
                    ctx.WriteOutAutoBuffer(buf.data(), buf.size(), 0);
                }
                return svc_result::kSuccess;
            }
            case 11:  // IsDevelopment -> bool(false)
            case 24:  // IsDevelopment -> bool(false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    u64 prng_state_ = 0x53504C5741534D4EULL;
};

// ============================================================================
// stpl:sys & stpl:u (FW 20+ StreamPlay / GameShare)
// ============================================================================
class StplScopedObjectService final : public IService {
public:
    explicit StplScopedObjectService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 106:
            case 107:
            case 108:
            case 207:
            case 208:
            case 209:
            case 210:
            case 211:
            case 212: {
                if (u64 cap = ctx.OutAutoBufferSize(0); cap > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(std::min<u64>(cap, 0x1000ULL)), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
                }
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kNotSupported;
        }
    }

private:
    const char* name_;
};

class StplService final : public IService {
public:
    StplService(const char* name, bool is_system) : name_(name), is_system_(is_system) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenScopedObject -> ISystemShimScopedObject / IUserShimScopedObject
                return ctx.PushInterface(std::make_shared<StplScopedObjectService>(
                    is_system_ ? "ISystemShimScopedObject" : "IUserShimScopedObject"));
            default:
                return svc_result::kNotSupported;
        }
    }

private:
    const char* name_;
    bool is_system_ = false;
};

// ============================================================================
// wlan:* & btdrv (Clean stubs for starter / netConnect / GameShare)
// ============================================================================
class WlanStubService final : public IService {
public:
    explicit WlanStubService(const char* name)
        : name_(name), state_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        const std::string_view sv(name_);
        if (sv == "wlan:lcl") {
            switch (ctx.req.command_id) {
                case 2: {  // GetMacAddress -> 6 bytes
                    static constexpr u8 kMac[6] = {0x02, 0x57, 0x4E, 0x58, 0x00, 0x01};
                    ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), kMac, kMac + 6);
                    return svc_result::kSuccess;
                }
                case 8:   // GetScanResult -> u32(0)
                case 10:  // GetState -> u32(0)
                case 12:  // GetLocalMode -> u32(0)
                    ctx.resp.Push<u32>(0);
                    return svc_result::kSuccess;
                case 9:   // GetRssi -> i32(-50)
                    ctx.resp.Push<i32>(-50);
                    return svc_result::kSuccess;
                case 11:  // GetStateEvent -> CopyHandle
                    return ctx.PushCopyHandle(state_event_.readable);
                default:
                    break;
            }
        } else if (sv == "wlan:dtc") {
            if (ctx.req.command_id == 4) {  // GetScanResult -> u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
        }
        if (u64 cap = ctx.OutAutoBufferSize(0); cap > 0) {
            std::vector<u8> zeros(static_cast<std::size_t>(std::min<u64>(cap, 0x1000ULL)), 0);
            ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
        }
        return svc_result::kSuccess;
    }

private:
    const char* name_;
    KEventPair state_event_;
};

class BtdrvStubService final : public IService {
public:
    BtdrvStubService()
        : bt_event_(KEventPair::Create(false)),
          ble_event_(KEventPair::Create(false)),
          hid_event_(KEventPair::Create(false)),
          hid_report_event_(KEventPair::Create(false)),
          audio_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "btdrv"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1:   // InitializeBluetooth -> CopyHandle
                return ctx.PushCopyHandle(bt_event_.readable);
            case 16:  // InitializeBle -> CopyHandle
                return ctx.PushCopyHandle(ble_event_.readable);
            case 27:  // InitializeHid -> CopyHandle
                return ctx.PushCopyHandle(hid_event_.readable);
            case 36:  // RegisterHidReportEvent -> CopyHandle
                return ctx.PushCopyHandle(hid_report_event_.readable);
            case 46:  // InitializeAudio -> CopyHandle
                return ctx.PushCopyHandle(audio_event_.readable);
            case 20:  // GetEventInfo -> u32(0)
            case 35:  // GetHidEventInfo -> u32(0)
            case 37:  // GetHidReportEventInfo -> u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            default:
                if (u64 cap = ctx.OutAutoBufferSize(0); cap > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(std::min<u64>(cap, 0x1000ULL)), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
                }
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair bt_event_;
    KEventPair ble_event_;
    KEventPair hid_event_;
    KEventPair hid_report_event_;
    KEventPair audio_event_;
};

class NfcNfpSystemSubService final : public IService {
public:
    explicit NfcNfpSystemSubService(const char* name)
        : name_(name), event_(KEventPair::Create(false)) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 2:    // Nfp ListDevices -> i32 count = 0
            case 404:  // Nfc ListDevices -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 3:    // IsNfcEnabledOld -> bool (true = Airplane Mode OFF)
            case 403:  // IsNfcEnabled -> bool (true = Airplane Mode OFF)
                ctx.resp.Push<u8>(nfc_enabled_ ? 1u : 0u);
                return svc_result::kSuccess;
            case 100:  // SetNfcEnabledOld(bool)
            case 500:  // SetNfcEnabled(bool)
                nfc_enabled_ = (ctx.req.ReadArgOr<u8>(0, 1) != 0);
                return svc_result::kSuccess;
            case 17:   // AttachActivateEvent
            case 18:   // AttachDeactivateEvent
            case 19:   // AttachAvailabilityChangeEvent
            case 408:  // Nfc AttachAvailabilityChangeEvent
                return ctx.PushCopyHandle(event_.readable);
            case 20:   // Nfp GetState -> u32 (0 = NonInitialized)
            case 400:  // Nfc GetState -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
    KEventPair event_;
    bool nfc_enabled_ = true;
};

class NfcNfpManagerService final : public IService {
public:
    explicit NfcNfpManagerService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateSystemInterface
                return ctx.PushInterface(std::make_shared<NfcNfpSystemSubService>(name_));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

class IrSensorServerService final : public IService {
public:
    explicit IrSensorServerService(HorizonKernel& kernel)
        : irs_shmem_(kernel.CreateSharedMemory(0x8000, MemoryPermission::ReadWrite, MemoryPermission::Read)) {}
    const char* Name() const override { return "irs"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 304:  // GetIrsensorSharedMemoryHandle -> CopyHandle
                return ctx.PushCopyHandle(irs_shmem_);
            case 311:  // GetNpadIrCameraHandle -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    std::shared_ptr<KSharedMemory> irs_shmem_;
};

class AudCtlService final : public IService {
public:
    AudCtlService() : target_notif_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "audctl"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetTargetVolume -> i32
                ctx.resp.Push<i32>(volume_);
                return svc_result::kSuccess;
            case 1:  // SetTargetVolume
                volume_ = ctx.req.ReadArgOr<i32>(4, 15);
                return svc_result::kSuccess;
            case 2:  // GetTargetVolumeMin -> i32
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 3:  // GetTargetVolumeMax -> i32
                ctx.resp.Push<i32>(15);
                return svc_result::kSuccess;
            case 4:  // IsTargetMute -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 5:  // SetTargetMute
                return svc_result::kSuccess;
            case 6:  // IsTargetConnected -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 8:  // GetDefaultTarget -> i32
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 9:  // GetAudioOutputMode -> i32 (1 = Stereo)
            case 13: // GetOutputModeSetting -> i32 (1 = Stereo)
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            case 10: // SetAudioOutputMode
            case 11: // SetForceMutePolicy
            case 14: // SetOutputModeSetting
            case 15: // SetOutputTarget
            case 17: // SetHeadphoneOutputLevelMode
            case 22: // NotifyHeadphoneVolumeWarningDisplayedEvent
            case 30: // SetSpeakerAutoMuteEnabled
                return svc_result::kSuccess;
            case 12: // GetForceMutePolicy -> i32 (0 = Disable)
            case 18: // GetHeadphoneOutputLevelMode -> i32 (0 = Normal)
            case 32: // GetActiveOutputTarget -> i32 (0 = BuiltInSpeaker)
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 31: // IsSpeakerAutoMuteEnabled -> bool (false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 34: // AcquireTargetNotification -> CopyHandle
                return ctx.PushCopyHandle(target_notif_event_.readable);
            case 5000: // FW 19+/20+ OpenAudioController -> IAudioController
                return ctx.PushInterface(std::make_shared<AudCtlService>());
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair target_notif_event_;
    i32 volume_ = 15;
};

class AudInSubService final : public IService {
public:
    AudInSubService() : buf_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IAudioIn"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetAudioInState -> u32 (0 = Started, 1 = Stopped)
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            case 4:  // RegisterBufferEvent -> CopyHandle
                return ctx.PushCopyHandle(buf_event_.readable);
            case 5:  // GetReleasedAudioInBuffer -> u32 count = 0
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair buf_event_;
};

class AudInManagerService final : public IService {
public:
    const char* Name() const override { return "audin:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // ListAudioIns -> u32 count = 0
            case 2:  // ListAudioInsAuto -> u32 count = 0
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 1:  // OpenAudioIn -> (sample_rate, ch, pcm_fmt, state, IAudioIn)
            case 3: { // OpenAudioInAuto
                ctx.resp.Push<u32>(48000);
                ctx.resp.Push<u32>(1);
                ctx.resp.Push<u32>(2);  // PcmInt16
                ctx.resp.Push<u32>(1);  // Stopped
                return ctx.PushInterface(std::make_shared<AudInSubService>());
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

class NtcEnsureService final : public IService {
public:
    NtcEnsureService() : finish_event_(KEventPair::Create(true)) {}
    const char* Name() const override { return "IEnsureNetworkClockAvailabilityService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 2:  // GetFinishNotificationEvent -> CopyHandle
                return ctx.PushCopyHandle(finish_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair finish_event_;
};

class NtcStaticService final : public IService {
public:
    const char* Name() const override { return "ntc"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenEnsureNetworkClockAvailabilityService
                return ctx.PushInterface(std::make_shared<NtcEnsureService>());
            default:
                return svc_result::kSuccess;
        }
    }
};

class NsdManagerService final : public IService {
public:
    explicit NsdManagerService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "nsd:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 11: {  // GetEnvironmentIdentifier -> OutBuf(8) "lp1"
                char env[8] = "lp1";
                ctx.WriteOutAutoBuffer(env, sizeof(env), 0);
                return svc_result::kSuccess;
            }
            case 12: {  // GetDeviceId -> 16 bytes
                auto uid = services_.DefaultUserId();
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uid.begin(), uid.end());
                return svc_result::kSuccess;
            }
            case 20:  // Resolve
            case 21: {  // ResolveEx
                auto in = ctx.ReadInAutoBuffer(0);
                if (!in.empty()) ctx.WriteOutAutoBuffer(in.data(), in.size(), 0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class HtcTenvManagerService final : public IService {
public:
    const char* Name() const override { return "htc:tenv"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetServiceInterface
                return ctx.PushInterface(std::make_shared<StubSubService>("htc:tenv::IService"));
            default:
                return svc_result::kSuccess;
        }
    }
};

class OvlnReceiverSubService final : public IService {
public:
    explicit OvlnReceiverSubService(HorizonServices& services)
        : services_(services), receive_event_(KEventPair::Create(false)) {
        services_.RegisterOvlnReceiveEvent(receive_event_.writable);
    }
    const char* Name() const override { return "ovln::IReceiver"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // AddSource(SourceName)
            case 1:  // RemoveSource(SourceName)
                return svc_result::kSuccess;
            case 2:  // GetReceiveEventHandle -> CopyHandle
                return ctx.PushCopyHandle(receive_event_.readable);
            case 3:    // Receive -> (OverlayNotification 0x80, MessageFlags 0x08)
            case 4: {  // ReceiveWithTick -> (OverlayNotification 0x80, MessageFlags 0x08, u64 tick)
                HorizonServices::OvlnQueuedMessage msg{};
                if (!services_.PopOvlnMessage(msg)) {
                    return Result{136, 200};  // Ovln::NoMessages
                }
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), msg.raw.begin(), msg.raw.end());
                ctx.resp.Push<u64>(msg.flags);
                if (ctx.req.command_id == 4) {
                    ctx.resp.Push<u64>(msg.tick);
                }
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    KEventPair receive_event_;
};

class OvlnReceiverService final : public IService {
public:
    explicit OvlnReceiverService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ovln:rcv"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenReceiver -> IReceiver
                return ctx.PushInterface(std::make_shared<OvlnReceiverSubService>(services_));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class SfdnsresService final : public IService {
public:
    const char* Name() const override { return "sfdnsres"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 2:   // GetHostByNameRequest -> (i32 h_errno, i32 errno, u32 size)
            case 3:   // GetHostByAddrRequest
            case 10:  // GetHostByNameRequestWithOptions
            case 11:  // GetHostByAddrRequestWithOptions
                ctx.resp.Push<i32>(1);  // HOST_NOT_FOUND
                ctx.resp.Push<i32>(0);
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 5: {  // GetGaiStringErrorRequest(i32 err) -> OutAutoBuffer string
                static constexpr char kMsg[] = "Host not found";
                const u64 cap = ctx.OutAutoBufferSize(0);
                if (cap > 0) {
                    const std::size_t n = std::min<std::size_t>(sizeof(kMsg), static_cast<std::size_t>(cap));
                    ctx.WriteOutAutoBuffer(kMsg, n, 0);
                }
                return svc_result::kSuccess;
            }
            case 6:   // GetAddrInfoRequest -> (i32 errno, i32 gai_err, u32 size)
            case 12:  // GetAddrInfoRequestWithOptions -> (i32 errno, i32 gai_err, u32 size)
                ctx.resp.Push<i32>(1);  // non-zero error
                ctx.resp.Push<i32>(8);  // EAI_NONAME
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 7:   // GetNameInfoRequest
            case 13:  // GetNameInfoRequestWithOptions
                ctx.resp.Push<i32>(8);  // EAI_NONAME
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 8:  // GetCancelHandleRequest -> u32
                ctx.resp.Push<u32>(next_cancel_handle_++);
                return svc_result::kSuccess;
            case 9:  // CancelRequest(u32 cancel_handle)
                return svc_result::kSuccess;
            case 14: // ResolverSetOptionRequest -> i32
            case 15: // ResolverGetOptionRequest -> i32
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    u32 next_cancel_handle_ = 1;
};

}  // namespace

void RegisterSystemAppletServices(HorizonKernel& kernel, HorizonServices& services) {
    // Retail Application SAC user-tier services (safe for all profiles; prevents 0x1015 SM::NotAllowed in Unity/indie games)
    kernel.RegisterService("psm",      []() { return std::make_shared<PsmServerService>(); });
    kernel.RegisterService("sfdnsres", []() { return std::make_shared<SfdnsresService>(); });
    kernel.RegisterService("spl:",     []() { return std::make_shared<SplGeneralService>(); });
    kernel.RegisterService("irs",      [&kernel]() { return std::make_shared<IrSensorServerService>(kernel); });
    kernel.RegisterService("fatal:u",  [&services]() { return std::make_shared<FatalUserService>(services, "fatal:u"); });
    kernel.RegisterService("ngc:u",    []() { return std::make_shared<NgcService>(); });
    kernel.RegisterService("ngct:u",   []() { return std::make_shared<NgctService>("ngct:u"); });
    kernel.RegisterService("audin:u",  []() { return std::make_shared<AudInManagerService>(); });
    kernel.RegisterService("nsd:u",    [&services]() { return std::make_shared<NsdManagerService>(services); });
    auto reg_priv = [&](const std::string& name, HorizonKernel::ServiceFactory factory) {
        RegisterPrivilegedOrProfileService(kernel, services, name, std::move(factory));
    };

    reg_priv("nsd:a", [&services]() { return std::make_shared<NsdManagerService>(services); });
    reg_priv("fatal:p", [&services]() { return std::make_shared<FatalUserService>(services, "fatal:p"); });
    kernel.RegisterService("stpl:u",   []() { return std::make_shared<StplService>("stpl:u", false); });
    kernel.RegisterService("erpt:c",   []() { return std::make_shared<StubSubService>("erpt:c"); });
    kernel.RegisterService("mii:u",    []() { return std::make_shared<MiiStaticService>(); });
    kernel.RegisterService("ldn:u",    []() { return std::make_shared<LdnCreatorService>("ldn:u"); });
    kernel.RegisterService("lp2p:app", []() { return std::make_shared<LdnCreatorService>("lp2p:app"); });
    kernel.RegisterService("nfc:user", []() { return std::make_shared<NfcNfpManagerService>("nfc:user"); });
    kernel.RegisterService("nfc:mf:u", []() { return std::make_shared<NfcNfpManagerService>("nfc:mf:u"); });
    kernel.RegisterService("nfp:user", []() { return std::make_shared<NfcNfpManagerService>("nfp:user"); });
    kernel.RegisterService("npns:u",   []() { return std::make_shared<NpnsSystemService>(); });
    kernel.RegisterService("caps:u",   []() { return std::make_shared<StubSubService>("caps:u"); });
    kernel.RegisterService("grc:c",    []() { return std::make_shared<StubSubService>("grc:c"); });
    kernel.RegisterService("pcm",      []() { return std::make_shared<StubSubService>("pcm"); });
    kernel.RegisterService("jit:u",    []() { return std::make_shared<StubSubService>("jit:u"); });

    // Privileged System Applet / SAC-gated services
    reg_priv("ns:am2",  [&services]() { return std::make_shared<NsServiceGetterService>(services); });
    reg_priv("ns:ec",   [&services]() { return std::make_shared<NsServiceGetterService>(services); });
    reg_priv("ns:rid",  [&services]() { return std::make_shared<NsServiceGetterService>(services); });
    reg_priv("ns:ro",   [&services]() { return std::make_shared<NsServiceGetterService>(services); });
    reg_priv("ns:rt",   [&services]() { return std::make_shared<NsServiceGetterService>(services); });
    reg_priv("ns:web",  [&services]() { return std::make_shared<NsServiceGetterService>(services); });
    reg_priv("ns:su",   []() { return std::make_shared<NsSystemUpdateService>(); });
    reg_priv("ns:vm",   []() { return std::make_shared<NsVulnerabilityManagerService>(); });
    reg_priv("mii:e",   []() { return std::make_shared<MiiStaticService>(); });
    reg_priv("miiimg",  []() { return std::make_shared<MiiImageDatabaseService>(); });
    reg_priv("hid:sys", [&services]() { return std::make_shared<HidSystemServerService>(services); });
    reg_priv("lbl",     []() { return std::make_shared<LblControllerService>(); });
    reg_priv("pdm:qry",  []() { return std::make_shared<PdmQueryService>(); });
    reg_priv("pdm:ntfy", []() { return std::make_shared<StubSubService>("pdm:ntfy"); });
    reg_priv("news:m",   []() { return std::make_shared<NewsServiceCreator>("news:m"); });
    reg_priv("news:p",   []() { return std::make_shared<NewsServiceCreator>("news:p"); });
    reg_priv("news:c",   []() { return std::make_shared<NewsServiceCreator>("news:c"); });
    reg_priv("news:a",   []() { return std::make_shared<NewsServiceCreator>("news:a"); });
    reg_priv("news:v",   []() { return std::make_shared<NewsServiceCreator>("news:v"); });
    reg_priv("caps:a",   []() { return std::make_shared<CapsAlbumAccessorService>(); });
    reg_priv("notif:s",  []() { return std::make_shared<NotifSystemService>(); });
    reg_priv("bcat:m",   []() { return std::make_shared<BcatServiceCreator>(); });
    reg_priv("nim:shp",  []() { return std::make_shared<NimShopService>(); });
    reg_priv("olsc:s",   []() { return std::make_shared<OlscSystemService>(); });
    reg_priv("ovln:snd", [&services]() { return std::make_shared<OvlnSenderService>(services); });
    reg_priv("ovln:rcv", [&services]() { return std::make_shared<OvlnReceiverService>(services); });
    reg_priv("npns:s",   []() { return std::make_shared<NpnsSystemService>(); });
    reg_priv("btm:sys",  []() { return std::make_shared<BtmSystemService>(); });
    reg_priv("erpt:r",   []() { return std::make_shared<ErptReportSessionService>(); });
    reg_priv("ngct:s",   []() { return std::make_shared<NgctService>("ngct:s"); });
    reg_priv("ldn:m",    []() { return std::make_shared<LdnCreatorService>("ldn:m"); });
    reg_priv("ldn:s",    []() { return std::make_shared<LdnCreatorService>("ldn:s"); });
    reg_priv("lp2p:m",   []() { return std::make_shared<LdnCreatorService>("lp2p:m"); });
    reg_priv("nfc:sys",  []() { return std::make_shared<NfcNfpManagerService>("nfc:sys"); });
    reg_priv("nfp:sys",  []() { return std::make_shared<NfcNfpManagerService>("nfp:sys"); });
    reg_priv("audctl",   []() { return std::make_shared<AudCtlService>(); });
    reg_priv("ntc",      []() { return std::make_shared<NtcStaticService>(); });
    reg_priv("htc",      []() { return std::make_shared<StubSubService>("htc"); });
    reg_priv("htc:tenv", []() { return std::make_shared<HtcTenvManagerService>(); });
    reg_priv("htcs:sys", []() { return std::make_shared<StubSubService>("htcs:sys"); });
    reg_priv("htcs",     []() { return std::make_shared<StubSubService>("htcs"); });
    reg_priv("capmtp",   []() { return std::make_shared<StubSubService>("capmtp"); });
    reg_priv("mig:usr",  []() { return std::make_shared<StubSubService>("mig:usr"); });
    reg_priv("eupld:r",  []() { return std::make_shared<StubSubService>("eupld:r"); });
    reg_priv("banana",   []() { return std::make_shared<StubSubService>("banana"); });
    reg_priv("stpl:sys", []() { return std::make_shared<StplService>("stpl:sys", true); });
    reg_priv("wlan:lcl", []() { return std::make_shared<WlanStubService>("wlan:lcl"); });
    reg_priv("wlan:lg",  []() { return std::make_shared<WlanStubService>("wlan:lg"); });
    reg_priv("wlan:lga", []() { return std::make_shared<WlanStubService>("wlan:lga"); });
    reg_priv("wlan:sg",  []() { return std::make_shared<WlanStubService>("wlan:sg"); });
    reg_priv("wlan:soc", []() { return std::make_shared<WlanStubService>("wlan:soc"); });
    reg_priv("wlan:dtc", []() { return std::make_shared<WlanStubService>("wlan:dtc"); });
    reg_priv("wlan:p",   []() { return std::make_shared<WlanStubService>("wlan:p"); });
    reg_priv("wlan:nd",  []() { return std::make_shared<WlanStubService>("wlan:nd"); });
    reg_priv("btdrv",    []() { return std::make_shared<BtdrvStubService>(); });
}

}  // namespace wasmnx::runtime
