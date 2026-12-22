#pragma once

#include <memory>

#include "runtime/ipc/service.hpp"

namespace wasmnx::runtime::ldn {

// IUserLocalCommunicationService / ISystemLocalCommunicationService backed by the VirtualNetwork
// of the calling kernel.
std::shared_ptr<IService> CreateLocalCommunicationService(const char* name);
// IMonitorService: read-only view of the same network state.
std::shared_ptr<IService> CreateMonitorService();

}  // namespace wasmnx::runtime::ldn
