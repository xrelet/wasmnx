#pragma once

#include "common/types.hpp"

namespace wasmnx::runtime {

// Horizon OS Result code modules (matching Atmosphere libvapours)
namespace result_module {
inline constexpr u32 kKernel   = 1;
inline constexpr u32 kFs       = 2;
inline constexpr u32 kOs       = 3;
inline constexpr u32 kNcm      = 8;
inline constexpr u32 kSm       = 21;
inline constexpr u32 kRo       = 22;
inline constexpr u32 kSettings = 105;
inline constexpr u32 kHipc     = 11;
inline constexpr u32 kSf       = 10;
inline constexpr u32 kTipc     = 15;
inline constexpr u32 kNs       = 16;
inline constexpr u32 kVi       = 114;
inline constexpr u32 kTime     = 116;
inline constexpr u32 kAccount  = 124;
inline constexpr u32 kMii      = 126;
inline constexpr u32 kAm       = 128;
inline constexpr u32 kAudio    = 153;
inline constexpr u32 kHid      = 202;
}  // namespace result_module

// SVC / Kernel results (module 1)
namespace svc_result {
inline constexpr Result kSuccess                  = ResultSuccess;
inline constexpr Result kOutOfSessions            {result_module::kKernel, 7};
inline constexpr Result kInvalidArgument          {result_module::kKernel, 14};
inline constexpr Result kNotImplemented           {result_module::kKernel, 33};
inline constexpr Result kNoSynchronizationObject  {result_module::kKernel, 57};
inline constexpr Result kTerminationRequested     {result_module::kKernel, 59};
inline constexpr Result kNoEvent                  {result_module::kKernel, 70};
inline constexpr Result kInvalidSize              {result_module::kKernel, 101};
inline constexpr Result kInvalidAddress           {result_module::kKernel, 102};
inline constexpr Result kOutOfResource            {result_module::kKernel, 103};
inline constexpr Result kOutOfMemory              {result_module::kKernel, 104};
inline constexpr Result kOutOfHandles             {result_module::kKernel, 105};
inline constexpr Result kInvalidCurrentMemory     {result_module::kKernel, 106};
inline constexpr Result kInvalidNewMemoryPerm     {result_module::kKernel, 108};
inline constexpr Result kInvalidMemoryRegion      {result_module::kKernel, 110};
inline constexpr Result kInvalidPriority          {result_module::kKernel, 112};
inline constexpr Result kInvalidCoreId            {result_module::kKernel, 113};
inline constexpr Result kInvalidHandle            {result_module::kKernel, 114};
inline constexpr Result kInvalidPointer           {result_module::kKernel, 115};
inline constexpr Result kInvalidCombination       {result_module::kKernel, 116};
inline constexpr Result kTimedOut                 {result_module::kKernel, 117};
inline constexpr Result kCancelled                {result_module::kKernel, 118};
inline constexpr Result kOutOfRange               {result_module::kKernel, 119};
inline constexpr Result kInvalidEnumValue         {result_module::kKernel, 120};
inline constexpr Result kNotFound                 {result_module::kKernel, 121};
inline constexpr Result kBusy                     {result_module::kKernel, 122};
inline constexpr Result kSessionClosed            {result_module::kKernel, 123};
inline constexpr Result kInvalidState             {result_module::kKernel, 125};
inline constexpr Result kReservedUsed             {result_module::kKernel, 126};
inline constexpr Result kNotSupported             {result_module::kKernel, 127};
inline constexpr Result kPortClosed               {result_module::kKernel, 131};
inline constexpr Result kLimitReached             {result_module::kKernel, 132};
inline constexpr Result kOutOfAddressSpace        {result_module::kKernel, 259};
inline constexpr Result kMessageTooLarge          {result_module::kKernel, 260};
inline constexpr Result kInvalidProcessId         {result_module::kKernel, 517};
inline constexpr Result kInvalidThreadId          {result_module::kKernel, 518};
inline constexpr Result kInvalidId                {result_module::kKernel, 519};
}  // namespace svc_result

// SM results (module 21)
namespace sm_result {
inline constexpr Result kOutOfProcesses           {result_module::kSm, 1};
inline constexpr Result kInvalidClient            {result_module::kSm, 2};
inline constexpr Result kOutOfSessions            {result_module::kSm, 3};
inline constexpr Result kAlreadyRegistered        {result_module::kSm, 4};
inline constexpr Result kOutOfServices            {result_module::kSm, 5};
inline constexpr Result kInvalidServiceName       {result_module::kSm, 6};
inline constexpr Result kNotRegistered            {result_module::kSm, 7};
inline constexpr Result kNotAllowed               {result_module::kSm, 8};
}  // namespace sm_result

// FS results (module 2)
namespace fs_result {
inline constexpr Result kPathNotFound             {result_module::kFs, 1};
inline constexpr Result kPathAlreadyExists        {result_module::kFs, 2};
inline constexpr Result kTargetLocked             {result_module::kFs, 7};
inline constexpr Result kDirectoryNotEmpty        {result_module::kFs, 8};
inline constexpr Result kInvalidOffset            {result_module::kFs, 6061};
inline constexpr Result kInvalidSize              {result_module::kFs, 6062};
inline constexpr Result kNullptrArgument          {result_module::kFs, 6063};
inline constexpr Result kInvalidArgument          {result_module::kFs, 6064};
inline constexpr Result kUnsupportedOperation     {result_module::kFs, 6300};
inline constexpr Result kOutOfRange               {result_module::kFs, 6003};
inline constexpr Result kDataCorrupted            {result_module::kFs, 4001};
}  // namespace fs_result

// SF / HIPC results (modules 10, 11)
namespace sf_result {
inline constexpr Result kInvalidCmifInHeader      {result_module::kSf, 211};
inline constexpr Result kInvalidCmifOutHeader     {result_module::kSf, 212};
inline constexpr Result kUnknownCommandId         {result_module::kSf, 221};
inline constexpr Result kDomainObjectNotFound     {result_module::kHipc, 261};
inline constexpr Result kTargetIsNotDomain        {result_module::kHipc, 262};
}  // namespace sf_result

// AM results (module 128)
namespace am_result {
inline constexpr Result kNoMessages               {result_module::kAm, 3};
inline constexpr Result kNoDataInChannel          {result_module::kAm, 2};
inline constexpr Result kInvalidParameters        {result_module::kAm, 503};
inline constexpr Result kNotSupported             {result_module::kAm, 998};
}  // namespace am_result

// Audio results (module 153)
namespace audio_result {
inline constexpr Result kNotFound                 {result_module::kAudio, 1};
inline constexpr Result kOperationFailed          {result_module::kAudio, 2};
inline constexpr Result kInvalidSampleRate        {result_module::kAudio, 3};
inline constexpr Result kInsufficientBuffer       {result_module::kAudio, 4};
inline constexpr Result kOutOfSessions            {result_module::kAudio, 5};
}  // namespace audio_result

// Account results (module 124)
namespace acc_result {
inline constexpr Result kUserNotFound             {result_module::kAccount, 100};
inline constexpr Result kUserListFull             {result_module::kAccount, 101};
inline constexpr Result kSaveDataThumbnailEmpty   {result_module::kAccount, 150};
}  // namespace acc_result

// NS results (module 16)
namespace ns_result {
inline constexpr Result kApplicationNotFound      {result_module::kNs, 80};
inline constexpr Result kControlDataNotFound      {result_module::kNs, 3910};
inline constexpr Result kNotPermittedPort         {result_module::kNs, 8179};
}  // namespace ns_result

// Mii results (module 126)
namespace mii_result {
inline constexpr Result kNotUpdated               {result_module::kMii, 3};
inline constexpr Result kNotFound                 {result_module::kMii, 4};
inline constexpr Result kDatabaseFull             {result_module::kMii, 5};
inline constexpr Result kInvalidCharInfo          {result_module::kMii, 100};
inline constexpr Result kInvalidCoreData          {result_module::kMii, 108};
inline constexpr Result kInvalidStoreData         {result_module::kMii, 109};
}  // namespace mii_result

// RO (Dynamic Module Loader) results (module 22)
namespace ro_result {
inline constexpr Result kOutOfAddressSpace        {result_module::kRo, 2};
inline constexpr Result kAlreadyLoaded            {result_module::kRo, 3};
inline constexpr Result kInvalidNro               {result_module::kRo, 4};
inline constexpr Result kInvalidNrr               {result_module::kRo, 6};
inline constexpr Result kTooManyNro               {result_module::kRo, 7};
inline constexpr Result kTooManyNrr               {result_module::kRo, 8};
inline constexpr Result kNotAuthorized            {result_module::kRo, 9};
inline constexpr Result kInvalidNrrKind           {result_module::kRo, 10};
inline constexpr Result kInvalidBssSize           {result_module::kRo, 11};
inline constexpr Result kInternalError            {result_module::kRo, 1023};
inline constexpr Result kInvalidAddress           {result_module::kRo, 1025};
inline constexpr Result kInvalidSize              {result_module::kRo, 1026};
inline constexpr Result kNotLoaded                {result_module::kRo, 1028};
inline constexpr Result kNotRegistered            {result_module::kRo, 1029};
inline constexpr Result kInvalidSession           {result_module::kRo, 1030};
inline constexpr Result kInvalidProcess           {result_module::kRo, 1031};
}  // namespace ro_result

}  // namespace wasmnx::runtime
