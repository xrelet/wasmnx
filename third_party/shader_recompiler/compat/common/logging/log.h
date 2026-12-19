// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdio>

#include <fmt/format.h>

// Logging is compiled out unless WASMNX_SHADER_LOG is defined, in which case it goes to stderr.
#ifdef WASMNX_SHADER_LOG
#define WASMNX_SHADER_LOG_IMPL(level, log_class, ...)                                              \
    ::fmt::print(stderr, "[" level "] " #log_class ": {}\n", ::fmt::format(__VA_ARGS__))
#else
#define WASMNX_SHADER_LOG_IMPL(level, log_class, ...) ((void)0)
#endif

#define LOG_TRACE(log_class, ...) WASMNX_SHADER_LOG_IMPL("trace", log_class, __VA_ARGS__)
#define LOG_DEBUG(log_class, ...) WASMNX_SHADER_LOG_IMPL("debug", log_class, __VA_ARGS__)
#define LOG_INFO(log_class, ...) WASMNX_SHADER_LOG_IMPL("info", log_class, __VA_ARGS__)
#define LOG_WARNING(log_class, ...) WASMNX_SHADER_LOG_IMPL("warning", log_class, __VA_ARGS__)
#define LOG_ERROR(log_class, ...) WASMNX_SHADER_LOG_IMPL("error", log_class, __VA_ARGS__)
#define LOG_CRITICAL(log_class, ...) WASMNX_SHADER_LOG_IMPL("critical", log_class, __VA_ARGS__)
