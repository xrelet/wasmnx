#include "runtime/services/services.hpp"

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
    u8 type = 3;             // 0x08 (3 = Installed)
    u8 unknown = 0;          // 0x09
    u8 pad[6]{};             // 0x0A
    u64 view_flags = 0;      // 0x10
};
static_assert(sizeof(NsApplicationRecord) == 0x18);

struct NsApplicationView {
    u64 application_id = 0;         // 0x00
    u32 version = 0;                // 0x08
    u32 flags = 0x00000001u;        // 0x0C (valid / launchable)
    u8 download_state[0x10]{};      // 0x10
    u8 download_progress[0x10]{};   // 0x20
    u32 unk30 = 0;                  // 0x30
    u32 unk34 = 0;                  // 0x34
    u8 reserved[0x18]{};            // 0x38..0x4F
};
static_assert(sizeof(NsApplicationView) == 0x50);

struct NsApplicationViewWithPromotionInfo {
    NsApplicationView view{};       // 0x00..0x4F
    u8 promotion_info[0x20]{};      // 0x50..0x6F
};
static_assert(sizeof(NsApplicationViewWithPromotionInfo) == 0x70);

Result WriteApplicationControlData(HorizonServices& services, IpcContext& ctx, u64 title_id, bool push_icon_size) {
    const InstalledTitleEntry* entry = services.FindTitle(title_id);
    if (!entry) {
        return ns_result::kControlDataNotFound;
    }

    const u64 out_cap = ctx.OutAutoBufferSize(0);
    std::vector<u8> payload;
    payload.reserve(0x4000 + entry->icon_jpeg.size());

    if (entry->nacp_raw.size() == 0x4000) {
        payload.insert(payload.end(), entry->nacp_raw.begin(), entry->nacp_raw.end());
    } else {
        auto nacp = HorizonServices::BuildDefaultNacp(entry->name, entry->author, entry->display_version, entry->title_id);
        payload.insert(payload.end(), nacp.begin(), nacp.end());
    }
    if (!entry->icon_jpeg.empty()) {
        payload.insert(payload.end(), entry->icon_jpeg.begin(), entry->icon_jpeg.end());
    }

    const std::size_t to_write = static_cast<std::size_t>(std::min<u64>(out_cap, payload.size()));
    if (to_write > 0) {
        ctx.WriteOutAutoBuffer(payload.data(), to_write, 0);
    }

    const u32 actual_size = static_cast<u32>(to_write);
    const u32 icon_size = (to_write > 0x4000) ? static_cast<u32>(to_write - 0x4000) : 0u;
    ctx.resp.Push<u32>(actual_size);
    if (push_icon_size) {
        ctx.resp.Push<u32>(icon_size);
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
    explicit NsReadOnlyControlDataService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IReadOnlyApplicationControlDataInterface"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetApplicationControlData(u8 source, u64 application_id) -> (u32 size, OutBuf)
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, false);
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
            case 4: {  // GetApplicationControlData2 (19.0.0+)
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, true);
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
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

class NsApplicationManagerService final : public IService {
public:
    explicit NsApplicationManagerService(HorizonServices& services)
        : services_(services),
          record_update_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IApplicationManagerInterface"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // ListApplicationRecord(i32 entry_offset) -> (i32 count, OutBuf ApplicationRecord[0x18])
                i32 offset = ctx.req.ReadArgOr<i32>(0, 0);
                if (offset < 0) offset = 0;
                const auto& titles = services_.Titles();
                const u64 out_cap = ctx.OutAutoBufferSize(0);
                const std::size_t max_entries = static_cast<std::size_t>(out_cap / sizeof(NsApplicationRecord));

                std::vector<NsApplicationRecord> recs;
                if (static_cast<std::size_t>(offset) < titles.size() && max_entries > 0) {
                    const std::size_t count = std::min(max_entries, titles.size() - static_cast<std::size_t>(offset));
                    recs.reserve(count);
                    for (std::size_t i = 0; i < count; ++i) {
                        NsApplicationRecord r{};
                        r.application_id = titles[static_cast<std::size_t>(offset) + i].title_id;
                        r.type = 3;  // Installed
                        r.unknown = 0;
                        r.view_flags = 0;
                        recs.push_back(r);
                    }
                    ctx.WriteOutAutoBuffer(recs.data(), recs.size() * sizeof(NsApplicationRecord), 0);
                }
                ctx.resp.Push<i32>(static_cast<i32>(recs.size()));
                return svc_result::kSuccess;
            }
            case 1: {  // GenerateApplicationRecordCount -> i32
                ctx.resp.Push<i32>(static_cast<i32>(services_.Titles().size()));
                return svc_result::kSuccess;
            }
            case 2:    // GetApplicationRecordUpdateSystemEvent -> CopyHandle
            case 16: { // GetApplicationRecordUpdateSystemEvent / GameCardUpdateDetectionEvent -> CopyHandle
                return ctx.PushCopyHandle(record_update_event_.readable);
            }
            case 3:      // GetApplicationViewDeprecated
            case 1700:   // GetApplicationViewDeprecated
            case 1701: { // GetApplicationView(InBuf u64[] app_ids) -> OutBuf NsApplicationView[0x50]
                return HandleGetApplicationView(ctx, false);
            }
            case 11: {  // GetApplicationControlData (legacy alias) OR CalculateApplicationOccupiedSize
                if (ctx.OutAutoBufferSize(0) >= 0x4000 && ctx.req.raw_data.size() >= 16) {
                    u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                    return WriteApplicationControlData(services_, ctx, app_id, false);
                }
                ctx.resp.PushZero(0x20);
                return svc_result::kSuccess;
            }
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
            case 2050: { // GetApplicationRightsOnClient -> u32 count = 0
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 41:     // IsAnyApplicationEntityInstalled (alias)
            case 1300: { // IsAnyApplicationEntityInstalled -> bool
                u64 app_id = ctx.req.ReadArgOr<u64>(0, 0);
                bool installed = (app_id != 0) ? (services_.FindTitle(app_id) != nullptr)
                                               : !services_.Titles().empty();
                ctx.resp.Push<u8>(installed ? 1 : 0);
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
            case 302: {  // LaunchLibraryApplet(u64 program_id) -> u64 pid
                ctx.resp.Push<u64>(ctx.kernel.Process().Pid());
                return svc_result::kSuccess;
            }
            case 400: {  // GetApplicationControlData (Horizon OS / Ryujinx) OR GetApplicationView if InBuf provided
                if (!ctx.req.send_buffers.empty() || !ctx.req.send_statics.empty()) {
                    return HandleGetApplicationView(ctx, false);
                }
                u64 app_id = ctx.req.ReadArgOr<u64>(8, 0);
                return WriteApplicationControlData(services_, ctx, app_id, false);
            }
            case 417:    // GetApplicationViewWithPromotionInfo (alias) / InvalidateAllApplicationControlCacheOfTheStage
            case 1703:   // GetApplicationViewWithPromotionInfoDeprecated
            case 1704: { // GetApplicationViewWithPromotionInfo
                if (!ctx.req.send_buffers.empty() || !ctx.req.send_statics.empty()) {
                    return HandleGetApplicationView(ctx, true);
                }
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
            default:
                return svc_result::kSuccess;
        }
    }

private:
    Result HandleGetApplicationView(IpcContext& ctx, bool with_promotion) {
        auto in_bytes = ctx.ReadInAutoBuffer(0);
        const std::size_t in_count = in_bytes.size() / sizeof(u64);
        const u64 out_cap = ctx.OutAutoBufferSize(0);

        if (!with_promotion) {
            const std::size_t max_out = static_cast<std::size_t>(out_cap / sizeof(NsApplicationView));
            const std::size_t n = std::min(in_count, max_out);
            std::vector<NsApplicationView> views(n);
            for (std::size_t i = 0; i < n; ++i) {
                u64 tid = 0;
                std::memcpy(&tid, in_bytes.data() + i * sizeof(u64), sizeof(u64));
                views[i].application_id = tid;
                views[i].version = 0;
                views[i].flags = services_.FindTitle(tid) ? 0x00000001u : 0u;
            }
            if (!views.empty()) {
                ctx.WriteOutAutoBuffer(views.data(), views.size() * sizeof(NsApplicationView), 0);
            }
        } else {
            const std::size_t max_out = static_cast<std::size_t>(out_cap / sizeof(NsApplicationViewWithPromotionInfo));
            const std::size_t n = std::min(in_count, max_out);
            std::vector<NsApplicationViewWithPromotionInfo> views(n);
            for (std::size_t i = 0; i < n; ++i) {
                u64 tid = 0;
                std::memcpy(&tid, in_bytes.data() + i * sizeof(u64), sizeof(u64));
                views[i].view.application_id = tid;
                views[i].view.version = 0;
                views[i].view.flags = services_.FindTitle(tid) ? 0x00000001u : 0u;
            }
            if (!views.empty()) {
                ctx.WriteOutAutoBuffer(views.data(), views.size() * sizeof(NsApplicationViewWithPromotionInfo), 0);
            }
        }
        return svc_result::kSuccess;
    }

    HorizonServices& services_;
    KEventPair record_update_event_;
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
                return ctx.PushInterface(std::make_shared<NsApplicationManagerService>(services_));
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
    m.create_id = {
        0x57, 0x41, 0x53, 0x4D, 0x4D, 0x49, 0x49, 0x00,
        0x40, 0x00, 0x80, 0x00,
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
                ctx.resp.Push<u32>(static_cast<u32>(miis_.size()));
                return svc_result::kSuccess;
            }
            case 3: {  // Get(SourceFlag) -> (i32 count, OutBuf CharInfoElement[0x5C])
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t max_n = static_cast<std::size_t>(cap / sizeof(MiiCharInfoElement));
                const std::size_t n = std::min(max_n, miis_.size());
                std::vector<MiiCharInfoElement> elems(n);
                for (std::size_t i = 0; i < n; ++i) {
                    elems[i].info = miis_[i];
                    elems[i].source = 0;
                }
                if (n > 0) {
                    ctx.WriteOutAutoBuffer(elems.data(), elems.size() * sizeof(MiiCharInfoElement), 0);
                }
                ctx.resp.Push<i32>(static_cast<i32>(n));
                return svc_result::kSuccess;
            }
            case 4: {  // Get1(SourceFlag) -> (i32 count, OutBuf CharInfo[0x58])
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t max_n = static_cast<std::size_t>(cap / sizeof(MiiCharInfo));
                const std::size_t n = std::min(max_n, miis_.size());
                if (n > 0) {
                    ctx.WriteOutAutoBuffer(miis_.data(), n * sizeof(MiiCharInfo), 0);
                }
                ctx.resp.Push<i32>(static_cast<i32>(n));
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
                    ctx.resp.Push(old_info);
                } else {
                    ctx.resp.Push(miis_.empty() ? MakeDefaultMii(1, "WasmNX") : miis_.front());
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
                ctx.resp.Push(MakeDefaultMii(idx + 1, "WasmNX"));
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
    HidSystemServerService()
        : home_btn_event_(KEventPair::Create(false)),
          sleep_btn_event_(KEventPair::Create(false)),
          capture_btn_event_(KEventPair::Create(false)),
          play_report_event_(KEventPair::Create(false)),
          reg_dev_event_(KEventPair::Create(false)),
          unique_pad_conn_event_(KEventPair::Create(false)),
          joy_detach_event_(KEventPair::Create(false)),
          footer_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return "hid:sys"; }

    Result HandleCommand(IpcContext& ctx) override {
        auto write_unique_pad = [&]() {
            u64 pad_id = 1;
            if (ctx.OutPointerSize(0) >= sizeof(u64)) {
                ctx.WriteOutPointer(&pad_id, sizeof(pad_id), 0);
                ctx.resp.Push<i64>(1);
            } else if (ctx.OutAutoBufferSize(0) >= sizeof(u64)) {
                ctx.WriteOutAutoBuffer(&pad_id, sizeof(pad_id), 0);
                ctx.resp.Push<i64>(1);
            } else {
                ctx.resp.Push<i64>(0);
            }
        };

        switch (ctx.req.command_id) {
            case 31:   // SendKeyboardLockKeyEvent
            case 111:  // ActivateHomeButton
            case 131:  // ActivateSleepButton
            case 151:  // ActivateCaptureButton
            case 301:  // ActivateNpadSystem
            case 303:  // ApplyNpadSystemCommonPolicy
            case 304:  // EnableAssigningSingleOnSlSrPress
            case 305:  // DisableAssigningSingleOnSlSrPress
            case 308:  // ApplyNpadSystemCommonPolicyFull
            case 311:  // SetNpadPlayerLedBlinkingDevice
            case 312:  // SetSupportedNpadStyleSetAll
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
            case 851:  // EnableUsbFullKeyController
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
            case 306:  // GetLastActiveNpad -> u32 (Player1 = 0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 307:  // GetNpadSystemExtStyle -> u64
                ctx.resp.Push<u64>(0x3Fu);
                return svc_result::kSuccess;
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
            case 314:  // GetAppletFooterUiType -> u8
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 315:  // GetAppletDetailedUiType -> u64
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            case 321:  // GetUniquePadsFromNpad
            case 703:  // GetUniquePadIds
            case 1004: // GetUniquePads
                write_unique_pad();
                return svc_result::kSuccess;
            case 322:  // GetIrSensorState -> u32
                ctx.resp.Push<u32>(0);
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
            case 540:  // AcquirePlayReportControllerUsageUpdateEvent
                return ctx.PushCopyHandle(play_report_event_.readable);
            case 542:  // AcquirePlayReportRegisteredDeviceUpdateEvent
                return ctx.PushCopyHandle(reg_dev_event_.readable);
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
            case 1150: // AcquireNpadAppletFooterUiTypeUpdateEventHandle
                return ctx.PushCopyHandle(footer_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair home_btn_event_;
    KEventPair sleep_btn_event_;
    KEventPair capture_btn_event_;
    KEventPair play_report_event_;
    KEventPair reg_dev_event_;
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
            case 6:  // QueryLastPlayTime -> i32 count = 0
            case 7:  // QueryPlayEvent -> i32 count = 0
            case 8:  // GetAvailablePlayEventRange -> i32, i32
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
    const char* Name() const override { return "news:m"; }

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

class BcatServiceCreator final : public IService {
public:
    const char* Name() const override { return "bcat:m"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateBcatService
                return ctx.PushInterface(std::make_shared<StubSubService>("IBcatService"));
            case 1:  // CreateDeliveryCacheStorageService
            case 2:  // CreateDeliveryCacheStorageServiceWithApplicationId
                return ctx.PushInterface(std::make_shared<StubSubService>("IDeliveryCacheStorageService"));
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

class OlscSystemService final : public IService {
public:
    const char* Name() const override { return "olsc:s"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // OpenTransferTaskListController
                return ctx.PushInterface(std::make_shared<StubSubService>("ITransferTaskListController"));
            case 1:   // OpenRemoteStorageController
                return ctx.PushInterface(std::make_shared<StubSubService>("IRemoteStorageController"));
            case 2:   // OpenDaemonController
                return ctx.PushInterface(std::make_shared<StubSubService>("IDaemonController"));
            case 10:  // OpenDataTransferPolicyInfoListController
                return ctx.PushInterface(std::make_shared<StubSubService>("IDataTransferPolicyInfoListController"));
            case 100: // ListLastTransferTaskErrorInfo -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class OvlnSenderService final : public IService {
public:
    const char* Name() const override { return "ovln:snd"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenSender -> ISender
                return ctx.PushInterface(std::make_shared<StubSubService>("ovln::ISender"));
            default:
                return svc_result::kSuccess;
        }
    }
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
    BtmSystemCoreService() : event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IBtmSystemCore"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // StartGamepadPairing
            case 1:   // CancelGamepadPairing
            case 2:   // ClearGamepadPairingDatabase
                return svc_result::kSuccess;
            case 3:   // GetPairedGamepadCount -> u8(0)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 10:  // AcquireRadioEvent -> CopyHandle
            case 11:  // AcquireGamepadPairingEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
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
    const char* Name() const override { return "fatal:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        u32 err = ctx.req.ReadArgOr<u32>(0, 0);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "[fatal:u] cmd=%u error=0x%08x", ctx.req.command_id, err);
        ctx.kernel.AppendLog(buf);
        return svc_result::kSuccess;
    }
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

class LdnMonitorService final : public IService {
public:
    const char* Name() const override { return "IMonitorService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetState -> u32 (0 = None)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class LdnCreatorService final : public IService {
public:
    explicit LdnCreatorService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateMonitorService / CreateSystemLocalCommunicationService
                return ctx.PushInterface(std::make_shared<LdnMonitorService>());
            case 1:  // CreateClientProcessMonitor (18.0.0+)
                return ctx.PushInterface(std::make_shared<StubSubService>("IClientProcessMonitor"));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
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
            case 6:  // IsTargetConnected -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 8:  // GetDefaultTarget -> i32
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 15: // GetAudioOutputMode -> i32 (1 = Stereo)
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            case 17: // AcquireTargetNotification -> CopyHandle
                return ctx.PushCopyHandle(target_notif_event_.readable);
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

class SfdnsresService final : public IService {
public:
    const char* Name() const override { return "sfdnsres"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 8:  // GetCancelHandleRequest -> u32
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            case 14: // ResolverSetOptionRequest -> i32
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 2:  // GetHostByNameRequest -> (i32 h_errno, i32 errno, u32 size)
            case 3:  // GetHostByAddrRequest
            case 6:  // GetAddrInfoRequest
                ctx.resp.Push<i32>(1);  // HOST_NOT_FOUND / EAI_AGAIN
                ctx.resp.Push<i32>(0);
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

}  // namespace

void RegisterSystemAppletServices(HorizonKernel& kernel, HorizonServices& services) {
    // CRITICAL: Only unlock privileged System Applet services under ServiceProfile::SystemApplet!
    if (!services.AllowSystemAppletServices()) {
        return;
    }

    // Core Home Menu / Library Applet services
    kernel.RegisterService("ns:am2",  [&services]() { return std::make_shared<NsServiceGetterService>(services); });
    kernel.RegisterService("ns:su",   []() { return std::make_shared<NsSystemUpdateService>(); });
    kernel.RegisterService("mii:e",   []() { return std::make_shared<MiiStaticService>(); });
    kernel.RegisterService("miiimg",  []() { return std::make_shared<MiiImageDatabaseService>(); });
    kernel.RegisterService("hid:sys", []() { return std::make_shared<HidSystemServerService>(); });
    kernel.RegisterService("psm",     []() { return std::make_shared<PsmServerService>(); });
    kernel.RegisterService("lbl",     []() { return std::make_shared<LblControllerService>(); });

    // Remaining qlaunch / swkbd / miiEdit SAC services
    kernel.RegisterService("pdm:qry",  []() { return std::make_shared<PdmQueryService>(); });
    kernel.RegisterService("news:m",   []() { return std::make_shared<NewsServiceCreator>(); });
    kernel.RegisterService("caps:a",   []() { return std::make_shared<CapsAlbumAccessorService>(); });
    kernel.RegisterService("notif:s",  []() { return std::make_shared<NotifSystemService>(); });
    kernel.RegisterService("bcat:m",   []() { return std::make_shared<BcatServiceCreator>(); });
    kernel.RegisterService("nim:shp",  []() { return std::make_shared<NimShopService>(); });
    kernel.RegisterService("olsc:s",   []() { return std::make_shared<OlscSystemService>(); });
    kernel.RegisterService("ovln:snd", []() { return std::make_shared<OvlnSenderService>(); });
    kernel.RegisterService("npns:s",   []() { return std::make_shared<NpnsSystemService>(); });
    kernel.RegisterService("btm:sys",  []() { return std::make_shared<BtmSystemService>(); });
    kernel.RegisterService("erpt:c",   []() { return std::make_shared<StubSubService>("erpt:c"); });
    kernel.RegisterService("erpt:r",   []() { return std::make_shared<ErptReportSessionService>(); });
    kernel.RegisterService("fatal:u",  []() { return std::make_shared<FatalUserService>(); });
    kernel.RegisterService("ngc:u",    []() { return std::make_shared<NgcService>(); });
    kernel.RegisterService("ngct:s",   []() { return std::make_shared<NgctService>("ngct:s"); });
    kernel.RegisterService("ngct:u",   []() { return std::make_shared<NgctService>("ngct:u"); });
    kernel.RegisterService("ldn:m",    []() { return std::make_shared<LdnCreatorService>("ldn:m"); });
    kernel.RegisterService("ldn:s",    []() { return std::make_shared<LdnCreatorService>("ldn:s"); });
    kernel.RegisterService("lp2p:m",   []() { return std::make_shared<LdnCreatorService>("lp2p:m"); });
    kernel.RegisterService("nfc:sys",  []() { return std::make_shared<NfcNfpManagerService>("nfc:sys"); });
    kernel.RegisterService("nfp:sys",  []() { return std::make_shared<NfcNfpManagerService>("nfp:sys"); });
    kernel.RegisterService("irs",      [&kernel]() { return std::make_shared<IrSensorServerService>(kernel); });
    kernel.RegisterService("audctl",   []() { return std::make_shared<AudCtlService>(); });
    kernel.RegisterService("audin:u",  []() { return std::make_shared<AudInManagerService>(); });
    kernel.RegisterService("ntc",      []() { return std::make_shared<NtcStaticService>(); });
    kernel.RegisterService("nsd:u",    [&services]() { return std::make_shared<NsdManagerService>(services); });
    kernel.RegisterService("htc",      []() { return std::make_shared<StubSubService>("htc"); });
    kernel.RegisterService("htc:tenv", []() { return std::make_shared<HtcTenvManagerService>(); });
    kernel.RegisterService("htcs:sys", []() { return std::make_shared<StubSubService>("htcs:sys"); });
    kernel.RegisterService("htcs",     []() { return std::make_shared<StubSubService>("htcs"); });
    kernel.RegisterService("capmtp",   []() { return std::make_shared<StubSubService>("capmtp"); });
    kernel.RegisterService("mig:usr",  []() { return std::make_shared<StubSubService>("mig:usr"); });
    kernel.RegisterService("eupld:r",  []() { return std::make_shared<StubSubService>("eupld:r"); });
    kernel.RegisterService("banana",   []() { return std::make_shared<StubSubService>("banana"); });
    kernel.RegisterService("sfdnsres", []() { return std::make_shared<SfdnsresService>(); });
}

}  // namespace wasmnx::runtime
