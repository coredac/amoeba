//===- TargetArchitectureParser.cpp - Declarative JSON parser -------------===//
//
// Single canonical JSON parser populating `mlir::taskflow::TargetArchitecture`
// directly (top-level metadata, domains, resources, memories, physical memory
// controllers, unified G_hw links, and optional layout_profile). Fails closed
// on malformed, conflicting, or unknown keys across all 6 object scopes.
//
//===----------------------------------------------------------------------===//

#include "Orbit/Architecture/TargetArchitecture.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <vector>

using namespace mlir::taskflow;

namespace {

using JsonArray = llvm::json::Array;
using JsonObject = llvm::json::Object;
using JsonValue = llvm::json::Value;

bool failParse(std::string &error, const std::string &message) {
  error = "target architecture parser: " + message;
  return false;
}

bool validateObjectSchema(const JsonObject &jsonObject, llvm::StringRef scope,
                          llvm::ArrayRef<llvm::StringRef> allowedKeys,
                          llvm::ArrayRef<llvm::StringRef> stringKeys,
                          std::string &error) {
  for (const auto &entry : jsonObject) {
    const llvm::StringRef key = entry.first;
    if (!llvm::is_contained(allowedKeys, key)) {
      return failParse(error,
                       "unknown key '" + key.str() + "' in " + scope.str());
    }
  }
  for (llvm::StringRef key : stringKeys) {
    if (const JsonValue *jsonValue = jsonObject.get(key)) {
      if (!jsonValue->getAsString()) {
        return failParse(error, "expected string for '" + key.str() + "'");
      }
    }
  }
  return true;
}

bool isSafeProfileName(llvm::StringRef profileName) {
  return !profileName.empty() && profileName != "." && profileName != ".." &&
         !profileName.contains('/') && !profileName.contains('\\');
}

std::string getStringOrEmpty(const JsonObject &jsonObject,
                             llvm::StringRef key) {
  return jsonObject.getString(key).value_or("").str();
}

template <typename IntT>
bool readIntField(const JsonObject &jsonObject, llvm::StringRef key,
                  IntT &parsedValue, std::string &error, uint64_t minValue = 0,
                  bool required = false) {
  const JsonValue *jsonValue = jsonObject.get(key);
  if (!jsonValue) {
    if (required) {
      return failParse(error, "missing required integer '" + key.str() + "'");
    }
    return true;
  }
  auto parsed = jsonValue->getAsInteger();
  if (!parsed || *parsed < 0 || static_cast<uint64_t>(*parsed) < minValue ||
      static_cast<uint64_t>(*parsed) > std::numeric_limits<IntT>::max()) {
    return failParse(error, "invalid integer for '" + key.str() + "'");
  }
  parsedValue = static_cast<IntT>(*parsed);
  return true;
}

template <typename IntT>
bool readOptIntField(const JsonObject &jsonObject, llvm::StringRef key,
                     std::optional<IntT> &parsedValue, std::string &error,
                     uint64_t minValue = 1) {
  if (!jsonObject.get(key)) {
    return true;
  }
  IntT value = 0;
  if (!readIntField(jsonObject, key, value, error, minValue)) {
    return false;
  }
  parsedValue = value;
  return true;
}

bool readRealField(const JsonObject &jsonObject, llvm::StringRef key,
                   double &parsedValue, std::string &error,
                   bool strictMin = false,
                   std::optional<double> maxValue = std::nullopt,
                   bool required = false) {
  const JsonValue *jsonValue = jsonObject.get(key);
  if (!jsonValue) {
    if (required) {
      return failParse(error, "missing required number '" + key.str() + "'");
    }
    return true;
  }
  auto parsed = jsonValue->getAsNumber();
  if (!parsed || !std::isfinite(*parsed) ||
      (strictMin ? (*parsed <= 0.0) : (*parsed < 0.0)) ||
      (maxValue && *parsed > *maxValue)) {
    return failParse(error, "invalid number for '" + key.str() + "'");
  }
  parsedValue = *parsed;
  return true;
}

bool readOptRealField(const JsonObject &jsonObject, llvm::StringRef key,
                      std::optional<double> &parsedValue, std::string &error,
                      bool strictMin = false) {
  if (!jsonObject.get(key)) {
    return true;
  }
  double value = 0.0;
  if (!readRealField(jsonObject, key, value, error, strictMin)) {
    return false;
  }
  parsedValue = value;
  return true;
}

template <typename EnumT>
bool parseEnumField(const JsonObject &jsonObject, llvm::StringRef key,
                    std::initializer_list<std::pair<llvm::StringRef, EnumT>> table,
                    EnumT &parsedValue, std::string &error) {
  const std::string text = getStringOrEmpty(jsonObject, key);
  if (text.empty()) {
    return true;
  }
  for (const auto &entry : table) {
    if (entry.first == text) {
      parsedValue = entry.second;
      return true;
    }
  }
  return failParse(error, "invalid " + key.str() + " '" + text + "'");
}

bool readBoolField(const JsonObject &jsonObject, llvm::StringRef key,
                   bool &parsedValue, std::string &error) {
  const JsonValue *jsonValue = jsonObject.get(key);
  if (!jsonValue) {
    return true;
  }
  auto flag = jsonValue->getAsBoolean();
  if (!flag) {
    return failParse(error, "expected boolean for '" + key.str() + "'");
  }
  parsedValue = *flag;
  return true;
}

bool readStringArray(const JsonObject &jsonObject, llvm::StringRef key,
                     llvm::SmallVector<std::string> &parsedValues,
                     std::string &error) {
  const JsonValue *jsonValue = jsonObject.get(key);
  if (!jsonValue) {
    return true;
  }
  const JsonArray *jsonArray = jsonValue->getAsArray();
  if (!jsonArray) {
    return failParse(error, "expected array for '" + key.str() + "'");
  }
  for (const JsonValue &entry : *jsonArray) {
    auto text = entry.getAsString();
    if (!text || text->empty()) {
      return failParse(error, "invalid string entry in '" + key.str() + "'");
    }
    parsedValues.push_back(text->str());
  }
  return true;
}

bool readPositiveU32Array(const JsonObject &jsonObject, llvm::StringRef key,
                          std::vector<uint32_t> &parsedValues,
                          std::string &error) {
  const JsonValue *jsonValue = jsonObject.get(key);
  if (!jsonValue) {
    return true;
  }
  const JsonArray *jsonArray = jsonValue->getAsArray();
  if (!jsonArray) {
    return failParse(error, "expected array for '" + key.str() + "'");
  }
  parsedValues.clear();
  for (const JsonValue &entry : *jsonArray) {
    auto parsed = entry.getAsInteger();
    if (!parsed || *parsed < 1 ||
        static_cast<uint64_t>(*parsed) > std::numeric_limits<uint32_t>::max()) {
      return failParse(error, "invalid integer entry in '" + key.str() + "'");
    }
    parsedValues.push_back(static_cast<uint32_t>(*parsed));
  }
  return true;
}

bool readU64Map(const JsonObject &jsonObject, llvm::StringRef key,
                uint64_t minValue, std::map<std::string, uint64_t> &parsedMap,
                std::string &error) {
  const JsonValue *jsonValue = jsonObject.get(key);
  if (!jsonValue) {
    return true;
  }
  const JsonObject *mapObject = jsonValue->getAsObject();
  if (!mapObject) {
    return failParse(error, "expected integer object for '" + key.str() + "'");
  }
  for (const auto &entry : *mapObject) {
    auto parsed = entry.second.getAsInteger();
    if (llvm::StringRef(entry.first).empty() || !parsed || *parsed < 0 ||
        static_cast<uint64_t>(*parsed) < minValue) {
      return failParse(error, "invalid entry in '" + key.str() + "'");
    }
    parsedMap[entry.first.str()] = static_cast<uint64_t>(*parsed);
  }
  return true;
}

// Parses optional `domains[]` entries (hierarchical ownership forest with
// optional integer coordinates such as {"col": 0, "row": 1}).
bool parseDomains(const JsonObject &root, TargetArchitecture &arch,
                  std::string &error) {
  const JsonValue *domainsValue = root.get("domains");
  if (!domainsValue) {
    return true;
  }
  const JsonArray *domainsArray = domainsValue->getAsArray();
  if (!domainsArray) {
    return failParse(error, "'domains' must be an array");
  }
  for (const JsonValue &entry : *domainsArray) {
    const JsonObject *entryObject = entry.getAsObject();
    if (!entryObject) {
      return failParse(error, "invalid domain entry");
    }
    if (!validateObjectSchema(*entryObject, "domain",
                              {"id", "parent", "kind", "coordinates"},
                              {"id", "parent", "kind"}, error)) {
      return false;
    }
    ResourceDomain domain{getStringOrEmpty(*entryObject, "id"),
                          getStringOrEmpty(*entryObject, "parent"),
                          getStringOrEmpty(*entryObject, "kind"),
                          {}};
    if (const JsonValue *coordinatesValue = entryObject->get("coordinates")) {
      const JsonObject *coordinatesObject = coordinatesValue->getAsObject();
      if (!coordinatesObject) {
        return failParse(error, "domain 'coordinates' must be integer object");
      }
      for (const auto &coord : *coordinatesObject) {
        auto coordInt = coord.second.getAsInteger();
        if (llvm::StringRef(coord.first).empty() || !coordInt) {
          return failParse(error, "invalid domain coordinate entry");
        }
        domain.coordinates[coord.first.str()] = *coordInt;
      }
    }
    arch.addDomain(std::move(domain));
  }
  return true;
}

// Parses required `resources[]` entries (compute, communication, and shared
// spatial pools), including transitive `shared_resources`, optional `enabled`
// flag, optional `reconfig_latency_ms`, and extensible per-node `capabilities`.
bool parseResources(const JsonArray &resourcesArray, TargetArchitecture &arch,
                    std::string &error) {
  for (const JsonValue &entry : resourcesArray) {
    const JsonObject *entryObject = entry.getAsObject();
    if (!entryObject) {
      return failParse(error, "invalid resource entry");
    }
    if (!validateObjectSchema(
            *entryObject, "resource",
            {"id", "kind", "capacity", "domain", "allocation_mode",
             "shared_resources", "enabled", "reconfig_latency_ms",
             "capabilities"},
            {"id", "kind", "domain", "allocation_mode"}, error)) {
      return false;
    }
    HardwareResource resource;
    resource.id = getStringOrEmpty(*entryObject, "id");
    resource.kind = getStringOrEmpty(*entryObject, "kind");
    resource.domain = getStringOrEmpty(*entryObject, "domain");
    if (auto mode = entryObject->getString("allocation_mode")) {
      resource.allocationMode = mode->str();
    }
    if (!readIntField(*entryObject, "capacity", resource.capacity, error, 1,
                      /*required=*/true) ||
        !readU64Map(*entryObject, "shared_resources", 1,
                    resource.sharedResources, error) ||
        !readBoolField(*entryObject, "enabled", resource.enabled, error) ||
        !readOptRealField(*entryObject, "reconfig_latency_ms",
                          resource.reconfigLatencyMs, error)) {
      return false;
    }
    if (const JsonValue *capabilitiesValue = entryObject->get("capabilities")) {
      if (!capabilitiesValue->getAsObject()) {
        return failParse(error, "resource 'capabilities' must be a JSON object");
      }
      resource.capabilities = *capabilitiesValue;
    }
    arch.addResource(std::move(resource));
  }
  return true;
}

// Parses optional `controllers[]` declaring physical off-chip memory
// controllers with atomic (id, binding_tag, bank_id) bindings, port
// reachability, per-controller peak bandwidth, and contention parameters.
bool parseMemoryControllers(const JsonObject &memoryObject,
                            HardwareMemory &memory, std::string &error) {
  const JsonValue *controllersValue = memoryObject.get("controllers");
  if (!controllersValue) {
    return true;
  }
  const JsonArray *controllersArray = controllersValue->getAsArray();
  if (!controllersArray || controllersArray->empty()) {
    return failParse(error, "'controllers' must be a non-empty array");
  }
  for (const JsonValue &entry : *controllersArray) {
    const JsonObject *controllerObject = entry.getAsObject();
    if (!controllerObject) {
      return failParse(error, "invalid memory controller entry");
    }
    if (!validateObjectSchema(
            *controllerObject, "controller",
            {"id", "binding_tag", "bank_id", "capacity_bytes",
             "reachable_ports", "concurrency_channels",
             "bandwidth_bytes_per_ms", "single_port_floor",
             "contention_penalty_per_extra_port", "min_efficiency",
             "aux_traffic_allowed", "host_cacheable"},
            {"id", "binding_tag"}, error)) {
      return false;
    }
    MemoryController controller;
    controller.id = getStringOrEmpty(*controllerObject, "id");
    if (const JsonValue *bindingTagValue =
            controllerObject->get("binding_tag")) {
      auto bindingTag = bindingTagValue->getAsString();
      if (!bindingTag || bindingTag->empty()) {
        return failParse(error, "'binding_tag' must be a non-empty string");
      }
      controller.bindingTag = bindingTag->str();
    } else {
      controller.bindingTag = controller.id;
    }
    const JsonObject &ctrlObj = *controllerObject;
    if (!readOptIntField(ctrlObj, "bank_id", controller.bankId, error, 0) ||
        !readOptIntField(ctrlObj, "capacity_bytes", controller.capacityBytes,
                         error) ||
        !readIntField(ctrlObj, "reachable_ports", controller.reachablePorts,
                      error) ||
        !readIntField(ctrlObj, "concurrency_channels",
                      controller.concurrencyChannels, error, 1) ||
        !readRealField(ctrlObj, "bandwidth_bytes_per_ms",
                       controller.bandwidthBytesPerMs, error, true,
                       std::nullopt, /*required=*/true) ||
        !readRealField(ctrlObj, "single_port_floor", controller.singlePortFloor,
                       error, true, 1.0) ||
        !readRealField(ctrlObj, "contention_penalty_per_extra_port",
                       controller.contentionPenaltyPerExtraPort, error) ||
        !readRealField(ctrlObj, "min_efficiency", controller.minEfficiency,
                       error, true, 1.0) ||
        !readBoolField(ctrlObj, "aux_traffic_allowed",
                       controller.auxTrafficAllowed, error) ||
        !readBoolField(ctrlObj, "host_cacheable", controller.hostCacheable,
                       error)) {
      return false;
    }
    memory.addController(std::move(controller));
  }
  return true;
}

// Parses required `memories[]` entries using a strict key whitelist.
bool parseMemories(const JsonArray &memoriesArray, TargetArchitecture &arch,
                   std::string &error) {
  for (const JsonValue &entry : memoriesArray) {
    const JsonObject *memoryObject = entry.getAsObject();
    if (!memoryObject) {
      return failParse(error, "invalid memory entry");
    }
    if (!validateObjectSchema(
            *memoryObject, "memory",
            {"id", "kind", "domain", "capacity_bytes", "alignment_bytes",
             "num_banks", "bank_width_bytes", "read_ports", "write_ports",
             "physical_channels", "access_cycles", "bandwidth_bytes_per_ms",
             "contention_penalty_per_extra_port", "shared_bandwidth",
             "accessor_latency_cycles", "accessible_resources",
             "supported_port_counts", "controllers"},
            {"id", "kind", "domain"}, error)) {
      return false;
    }
    HardwareMemory memory;
    const std::string memoryKind = getStringOrEmpty(*memoryObject, "kind");
    memory.setName(getStringOrEmpty(*memoryObject, "id"))
        .setKind(memoryKind.empty() ? "memory" : memoryKind)
        .setDomain(getStringOrEmpty(*memoryObject, "domain"));

    uint64_t alignmentBytes = 1;
    bool sharedBandwidth = false;
    std::optional<uint64_t> capacityBytes;
    std::optional<uint32_t> numBanks, bankWidth, readPorts, writePorts,
        physicalChannels;
    std::optional<double> accessCycles, bandwidth, penalty;
    const JsonValue *capacityValue = memoryObject->get("capacity_bytes");
    const JsonObject &memObj = *memoryObject;
    if ((capacityValue && !capacityValue->getAsNull() &&
         !readOptIntField(memObj, "capacity_bytes", capacityBytes, error)) ||
        !readIntField(memObj, "alignment_bytes", alignmentBytes, error, 1) ||
        !readOptIntField(memObj, "num_banks", numBanks, error) ||
        !readOptIntField(memObj, "bank_width_bytes", bankWidth, error) ||
        !readOptIntField(memObj, "read_ports", readPorts, error) ||
        !readOptIntField(memObj, "write_ports", writePorts, error) ||
        !readOptIntField(memObj, "physical_channels", physicalChannels, error) ||
        !readOptRealField(memObj, "access_cycles", accessCycles, error) ||
        !readOptRealField(memObj, "bandwidth_bytes_per_ms", bandwidth, error) ||
        !readOptRealField(memObj, "contention_penalty_per_extra_port", penalty,
                          error) ||
        !readBoolField(memObj, "shared_bandwidth", sharedBandwidth, error)) {
      return false;
    }
    memory.setCapacityBytes(capacityBytes)
        .setAlignmentBytes(alignmentBytes)
        .setNumBanks(numBanks).setBankWidthBytes(bankWidth)
        .setReadPorts(readPorts).setWritePorts(writePorts)
        .setPhysicalChannels(physicalChannels).setAccessCycles(accessCycles)
        .setBandwidth(bandwidth).setContentionPenaltyPerExtraPort(penalty)
        .setSharedBandwidth(sharedBandwidth);

    if (const JsonValue *latencyValue =
            memoryObject->get("accessor_latency_cycles")) {
      const JsonObject *latencyObject = latencyValue->getAsObject();
      if (!latencyObject) {
        return failParse(error, "'accessor_latency_cycles' must be an object");
      }
      for (const auto &latencyEntry : *latencyObject) {
        auto cycles = latencyEntry.second.getAsNumber();
        if (llvm::StringRef(latencyEntry.first).empty() || !cycles ||
            !std::isfinite(*cycles) || *cycles < 0.0) {
          return failParse(error, "invalid accessor_latency_cycles value");
        }
        memory.setComputeUnitAccessCycles(latencyEntry.first, *cycles);
      }
    }
    llvm::SmallVector<std::string> accessors;
    std::vector<uint32_t> portCounts;
    if (!readStringArray(*memoryObject, "accessible_resources", accessors,
                         error) ||
        !readPositiveU32Array(*memoryObject, "supported_port_counts",
                              portCounts, error) ||
        !parseMemoryControllers(*memoryObject, memory, error)) {
      return false;
    }
    memory.setAccessibleComputeUnits(std::move(accessors))
        .setSupportedPortCounts(std::move(portCounts));
    arch.addMemory(std::move(memory));
  }
  return true;
}

static constexpr llvm::StringRef kLinkAllowedKeys[] = {
    "id", "kind", "source", "target", "source_kind", "target_kind",
    "resource", "domain", "transfer_mode", "comm_mode", "time_unit",
    "latency_ms", "bandwidth_bytes_per_ms", "latency_us",
    "bandwidth_bytes_per_us", "latency_ns", "bandwidth_bytes_per_ns",
    "latency_cycles", "bandwidth_bytes_per_cycle",
    "initiation_interval_ms", "min_bytes", "max_bytes",
    "fifo_depth_bytes", "max_fanout", "repeat_count_max",
    "ports_per_channel", "max_dims", "max_stride_bytes",
    "supports_in_flight_relayout", "bidirectional",
    "static_resource_demands"};
static constexpr llvm::StringRef kLinkStringKeys[] = {
    "id", "kind", "source", "target", "source_kind", "target_kind",
    "resource", "domain", "transfer_mode", "comm_mode", "time_unit"};

// Parses `links[]` entries in the unified hardware graph G_hw = (V, E).
// Supports Memory->Memory, Compute->Compute, and Compute<->Memory directed
// edges via optional `source_kind` / `target_kind` ("memory" | "compute"),
// optional `time_unit` ("ms" | "us" | "ns" | "cycles"), and optional
// `bidirectional: true` (emitting reverse edge `<id>_rev`).
bool parseChannels(const JsonArray &channelsArray, TargetArchitecture &arch,
                   std::string &error) {
  for (const JsonValue &entry : channelsArray) {
    const JsonObject *channelObject = entry.getAsObject();
    if (!channelObject) {
      return failParse(error, "invalid channel entry");
    }
    if (!validateObjectSchema(*channelObject, "link", kLinkAllowedKeys,
                              kLinkStringKeys, error)) {
      return false;
    }

    GraphNodeKind sourceKind = GraphNodeKind::Memory;
    GraphNodeKind targetKind = GraphNodeKind::Memory;
    TransferMode transferMode = TransferMode::Dma;
    CommunicationMode commMode = CommunicationMode::Unicast;
    const auto nodeKinds = std::initializer_list<
        std::pair<llvm::StringRef, GraphNodeKind>>{
        {"memory", GraphNodeKind::Memory}, {"compute", GraphNodeKind::Compute}};
    if (!parseEnumField(*channelObject, "source_kind", nodeKinds, sourceKind,
                        error) ||
        !parseEnumField(*channelObject, "target_kind", nodeKinds, targetKind,
                        error) ||
        !parseEnumField(*channelObject, "transfer_mode",
                        {{"dma", TransferMode::Dma},
                         {"streaming", TransferMode::Streaming}},
                        transferMode, error) ||
        !parseEnumField(
            *channelObject, "comm_mode",
            {{"unicast", CommunicationMode::Unicast},
             {"broadcast", CommunicationMode::Broadcast},
             {"packet_multicast", CommunicationMode::PacketMulticast},
             {"cascade", CommunicationMode::Cascade},
             {"neighbor_shared", CommunicationMode::NeighborShared}},
            commMode, error)) {
      return false;
    }

    struct ChannelUnitSpec {
      llvm::StringRef name;
      TimeUnit unit;
      llvm::StringRef latencyKey;
      llvm::StringRef bandwidthKey;
    };
    static constexpr ChannelUnitSpec kUnitSpecs[] = {
        {"ms", TimeUnit::Milliseconds, "latency_ms", "bandwidth_bytes_per_ms"},
        {"us", TimeUnit::Microseconds, "latency_us", "bandwidth_bytes_per_us"},
        {"ns", TimeUnit::Nanoseconds, "latency_ns", "bandwidth_bytes_per_ns"},
        {"cycles", TimeUnit::Cycles, "latency_cycles",
         "bandwidth_bytes_per_cycle"}};
    const std::string unitText = getStringOrEmpty(*channelObject, "time_unit");
    const ChannelUnitSpec *explicitUnitSpec = nullptr;
    const ChannelUnitSpec *matchedUnitSpec = nullptr;
    for (const ChannelUnitSpec &unitSpec : kUnitSpecs) {
      if (!unitText.empty() && unitText == unitSpec.name) {
        explicitUnitSpec = &unitSpec;
      }
      if (channelObject->get(unitSpec.latencyKey) ||
          channelObject->get(unitSpec.bandwidthKey)) {
        if (matchedUnitSpec) {
          return failParse(error, "mixed channel time-unit keys ('" +
                                      matchedUnitSpec->name.str() + "' vs '" +
                                      unitSpec.name.str() + "')");
        }
        matchedUnitSpec = &unitSpec;
      }
    }
    if (!unitText.empty() && !explicitUnitSpec) {
      return failParse(error, "invalid time_unit '" + unitText + "'");
    }
    if (explicitUnitSpec && matchedUnitSpec &&
        explicitUnitSpec->unit != matchedUnitSpec->unit) {
      return failParse(
          error, "channel 'time_unit' contradicts latency/bandwidth suffixes");
    }
    const ChannelUnitSpec &activeUnitSpec =
        explicitUnitSpec ? *explicitUnitSpec
                         : (matchedUnitSpec ? *matchedUnitSpec : kUnitSpecs[0]);

    double startupLatency = 0.0, initiationIntervalMs = 0.0;
    std::optional<double> bandwidth;
    uint64_t minBytes = 0, fifoDepth = 0;
    std::optional<uint64_t> maxBytes, maxStride;
    uint32_t maxFanout = 1, repeatMax = 1, portsPerChannel = 1;
    std::optional<uint32_t> maxDims;
    bool inFlightRelayout = false, bidirectional = false;
    std::map<std::string, uint64_t> demands;
    const JsonObject &chanObj = *channelObject;
    if (!readRealField(chanObj, activeUnitSpec.latencyKey, startupLatency,
                       error) ||
        !readOptRealField(chanObj, activeUnitSpec.bandwidthKey, bandwidth,
                          error) ||
        !readRealField(chanObj, "initiation_interval_ms", initiationIntervalMs,
                       error) ||
        !readIntField(chanObj, "min_bytes", minBytes, error) ||
        !readOptIntField(chanObj, "max_bytes", maxBytes, error, 0) ||
        !readIntField(chanObj, "fifo_depth_bytes", fifoDepth, error) ||
        !readIntField(chanObj, "max_fanout", maxFanout, error, 1) ||
        !readIntField(chanObj, "repeat_count_max", repeatMax, error, 1) ||
        !readIntField(chanObj, "ports_per_channel", portsPerChannel, error, 1) ||
        !readOptIntField(chanObj, "max_dims", maxDims, error, 0) ||
        !readOptIntField(chanObj, "max_stride_bytes", maxStride, error, 0) ||
        !readBoolField(chanObj, "supports_in_flight_relayout", inFlightRelayout,
                       error) ||
        !readBoolField(chanObj, "bidirectional", bidirectional, error) ||
        !readU64Map(chanObj, "static_resource_demands", 1, demands, error)) {
      return false;
    }

    std::string kind = getStringOrEmpty(chanObj, "kind");
    if (kind.empty()) {
      kind = (sourceKind != targetKind)
                 ? "mem_access"
                 : (sourceKind == GraphNodeKind::Compute
                        ? "noc"
                        : (transferMode == TransferMode::Streaming
                               ? "streaming"
                               : "dma"));
    }
    const std::string channelId = getStringOrEmpty(chanObj, "id");
    const std::string sourceId = getStringOrEmpty(chanObj, "source");
    const std::string targetId = getStringOrEmpty(chanObj, "target");
    HardwareChannel channel(channelId, kind, sourceId, targetId);
    channel.setEndpointNodeKinds(sourceKind, targetKind)
        .setResource(getStringOrEmpty(chanObj, "resource"))
        .setDomain(getStringOrEmpty(chanObj, "domain"))
        .setTransferMode(transferMode).setCommunicationMode(commMode)
        .setTimeUnit(activeUnitSpec.unit).setStartupLatency(startupLatency)
        .setMinBytes(minBytes).setMaxBytes(maxBytes)
        .setInitiationIntervalMs(initiationIntervalMs)
        .setFifoDepthBytes(fifoDepth).setMaxFanout(maxFanout)
        .setRepeatCountMax(repeatMax).setPortsPerChannel(portsPerChannel)
        .setSupportsInFlightRelayout(inFlightRelayout)
        .setStaticResourceDemands(demands)
        .setBandwidth(bandwidth && *bandwidth > 0.0 ? bandwidth : std::nullopt)
        .setMaxDims(maxDims && *maxDims > 0 ? maxDims : std::nullopt)
        .setMaxStrideBytes(maxStride && *maxStride > 0 ? maxStride
                                                       : std::nullopt);
    if (bidirectional) {
      HardwareChannel reverseChannel = channel;
      reverseChannel.setName(channelId + "_rev")
          .setSource(targetId).setTarget(sourceId)
          .setEndpointNodeKinds(targetKind, sourceKind);
      arch.addChannel(std::move(channel));
      arch.addChannel(std::move(reverseChannel));
    } else {
      arch.addChannel(std::move(channel));
    }
  }
  return true;
}

// Resolves a bare layout profile name (e.g., "default" or an alias in
// `aliases.json`) against candidate layout directories (`$ORBIT_LAYOUT_TARGET_DIR`
// and ancestor `targets/layout/` directories relative to `baseDir`).
std::optional<std::string>
resolveNamedLayoutProfile(llvm::StringRef profileName,
                          llvm::StringRef baseDir) {
  if (!isSafeProfileName(profileName)) {
    return std::nullopt;
  }

  llvm::SmallVector<std::string, 8> searchDirs;
  if (const char *envDir = std::getenv("ORBIT_LAYOUT_TARGET_DIR");
      envDir && envDir[0] != '\0') {
    searchDirs.emplace_back(envDir);
  }
  if (!baseDir.empty()) {
    llvm::SmallString<256> currentDir(baseDir);
    while (!currentDir.empty()) {
      llvm::SmallString<256> candidate = currentDir;
      llvm::sys::path::append(candidate, "targets", "layout");
      searchDirs.emplace_back(candidate.str().str());
      llvm::StringRef parent = llvm::sys::path::parent_path(currentDir);
      if (parent.empty() || parent == currentDir) {
        break;
      }
      currentDir.resize(parent.size());
    }
  }

  for (const std::string &directory : searchDirs) {
    if (!llvm::sys::fs::is_directory(directory)) {
      continue;
    }
    std::string resolvedName = profileName.str();
    llvm::SmallString<256> aliasPath(directory);
    llvm::sys::path::append(aliasPath, "aliases.json");
    if (auto aliasBuffer = llvm::MemoryBuffer::getFile(aliasPath)) {
      if (auto aliasValue = llvm::json::parse((*aliasBuffer)->getBuffer())) {
        if (const JsonObject *aliasObject = aliasValue->getAsObject()) {
          const JsonObject *nested = aliasObject->getObject("aliases");
          const JsonObject *aliasMap = nested ? nested : aliasObject;
          if (auto mapped = aliasMap->getString(resolvedName);
              mapped && isSafeProfileName(*mapped)) {
            resolvedName = mapped->str();
          }
        }
      } else {
        llvm::consumeError(aliasValue.takeError());
      }
    }
    for (const std::string &stem : {resolvedName, profileName.str()}) {
      for (llvm::StringRef suffix : {".json", ""}) {
        llvm::SmallString<256> candidatePath(directory);
        llvm::sys::path::append(candidatePath, stem + suffix.str());
        if (llvm::sys::fs::is_regular_file(candidatePath)) {
          return candidatePath.str().str();
        }
      }
    }
  }
  return std::nullopt;
}

bool readJsonFile(llvm::StringRef path, llvm::StringRef label,
                  llvm::json::Value &parsedValue, std::string &error) {
  auto bufferOrError = llvm::MemoryBuffer::getFile(path);
  if (!bufferOrError) {
    return failParse(error, "cannot read " + label.str() + " '" + path.str() +
                                "'");
  }
  auto parsedOrError = llvm::json::parse((*bufferOrError)->getBuffer());
  if (!parsedOrError) {
    const std::string scope =
        label == "file" ? "" : (label.str() + " ");
    return failParse(error, "invalid JSON in " + scope + "'" + path.str() +
                                "': " + llvm::toString(parsedOrError.takeError()));
  }
  parsedValue = std::move(*parsedOrError);
  return true;
}

// Parses optional `layout_profile` (inline JSON object, file path resolved
// relative to `baseDir`, or bare profile name resolved via
// `$ORBIT_LAYOUT_TARGET_DIR` / ancestor `targets/layout/`).
bool parseLayoutProfileField(const JsonObject &root, llvm::StringRef baseDir,
                             TargetArchitecture &arch, std::string &error) {
  const JsonValue *layoutValue = root.get("layout_profile");
  if (!layoutValue) {
    return true;
  }
  if (const JsonObject *inlineObject = layoutValue->getAsObject()) {
    arch.setLayoutProfileJson(llvm::json::Value(JsonObject(*inlineObject)));
    return true;
  }
  auto pathString = layoutValue->getAsString();
  if (!pathString) {
    return failParse(error, "'layout_profile' must be object or path");
  }
  if (pathString->empty()) {
    return failParse(error, "layout profile path cannot be empty");
  }
  llvm::SmallString<256> resolvedPath;
  if (llvm::sys::path::is_relative(*pathString) && !baseDir.empty()) {
    resolvedPath = baseDir;
    llvm::sys::path::append(resolvedPath, *pathString);
  } else {
    resolvedPath = *pathString;
  }
  if (!llvm::sys::fs::is_regular_file(resolvedPath)) {
    if (auto namedPath = resolveNamedLayoutProfile(*pathString, baseDir)) {
      resolvedPath = *namedPath;
    }
  }
  llvm::json::Value fileJson(nullptr);
  if (!readJsonFile(resolvedPath, "layout profile", fileJson, error)) {
    return false;
  }
  const JsonObject *fileObject = fileJson.getAsObject();
  if (!fileObject) {
    return failParse(error, "layout profile file root must be a JSON object");
  }
  arch.setLayoutProfileJson(llvm::json::Value(JsonObject(*fileObject)));
  return true;
}

constexpr uint64_t kMaxExpandedInstances = 100000;

struct AxisSpec {
  std::string name;
  std::vector<int64_t> values;
  bool isRange = false;
};

struct AxisBinding {
  const AxisSpec *spec = nullptr;
  size_t valueIndex = 0;
  int64_t value = 0;
};

bool isValidAxisName(llvm::StringRef name) {
  if (name.empty()) {
    return false;
  }
  const unsigned char first = static_cast<unsigned char>(name[0]);
  if (!std::isalpha(first) && first != '_') {
    return false;
  }
  for (size_t i = 1; i < name.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(name[i]);
    if (!std::isalnum(c) && c != '_') {
      return false;
    }
  }
  return true;
}

bool parseAxes(const JsonObject &parent, std::vector<AxisSpec> &axes,
               uint64_t &totalPoints, std::string &error) {
  const JsonArray *axesArray = parent.getArray("axes");
  if (!axesArray || axesArray->empty()) {
    return failParse(error, "'axes' must be a non-empty array");
  }
  std::set<std::string> seenAxisNames;
  totalPoints = 1;
  for (const JsonValue &entry : *axesArray) {
    const JsonObject *axisObj = entry.getAsObject();
    if (!axisObj) {
      return failParse(error, "invalid axis entry");
    }
    if (!validateObjectSchema(*axisObj, "axis",
                              {"name", "start", "count", "step", "values"},
                              {"name"}, error)) {
      return false;
    }
    AxisSpec spec;
    spec.name = getStringOrEmpty(*axisObj, "name");
    if (!isValidAxisName(spec.name) || !seenAxisNames.insert(spec.name).second) {
      return failParse(error, "invalid or duplicate axis name '" + spec.name +
                                  "'");
    }
    const bool hasValues = axisObj->get("values") != nullptr;
    const bool hasRangeField = axisObj->get("start") != nullptr ||
                               axisObj->get("count") != nullptr ||
                               axisObj->get("step") != nullptr;
    if (hasValues && hasRangeField) {
      return failParse(error, "axis '" + spec.name +
                                  "' cannot mix 'values' with range fields");
    }
    if (hasValues) {
      const JsonArray *vals = axisObj->getArray("values");
      if (!vals || vals->empty()) {
        return failParse(error, "axis '" + spec.name +
                                    "' 'values' must be a non-empty array");
      }
      std::set<int64_t> seenVals;
      for (const JsonValue &v : *vals) {
        auto parsed = v.getAsInteger();
        if (!parsed || !seenVals.insert(*parsed).second) {
          return failParse(error, "invalid or duplicate value in axis '" +
                                      spec.name + "'");
        }
        spec.values.push_back(*parsed);
      }
    } else {
      const JsonValue *startVal = axisObj->get("start");
      const JsonValue *countVal = axisObj->get("count");
      if (!startVal || !countVal) {
        return failParse(error, "axis '" + spec.name +
                                    "' requires 'values' or ('start', 'count')");
      }
      auto start = startVal->getAsInteger();
      if (!start) {
        return failParse(error, "invalid integer for 'start' on axis '" +
                                    spec.name + "'");
      }
      uint32_t count = 0;
      if (!readIntField(*axisObj, "count", count, error, 1,
                        /*required=*/true)) {
        return false;
      }
      int64_t step = 1;
      if (const JsonValue *stepVal = axisObj->get("step")) {
        auto parsedStep = stepVal->getAsInteger();
        if (!parsedStep || *parsedStep == 0) {
          return failParse(error, "invalid non-zero integer for 'step' on axis '" +
                                      spec.name + "'");
        }
        step = *parsedStep;
      }
      if (count > kMaxExpandedInstances) {
        return failParse(error, "axis '" + spec.name +
                                    "' count exceeds expansion limit");
      }
      spec.isRange = true;
      spec.values.reserve(count);
      int64_t current = *start;
      for (uint32_t i = 0; i < count; ++i) {
        spec.values.push_back(current);
        if (i + 1 < count) {
          if ((step > 0 &&
               current > std::numeric_limits<int64_t>::max() - step) ||
              (step < 0 &&
               current < std::numeric_limits<int64_t>::min() - step)) {
            return failParse(error, "coordinate overflow on axis '" +
                                        spec.name + "'");
          }
          current += step;
        }
      }
    }
    const uint64_t dimSize = static_cast<uint64_t>(spec.values.size());
    if (dimSize > kMaxExpandedInstances / totalPoints) {
      return failParse(error, "expanded grid size exceeds limit");
    }
    totalPoints *= dimSize;
    axes.push_back(std::move(spec));
  }
  return true;
}

bool parseExcludedCoordinates(const JsonObject &parent,
                              const std::vector<AxisSpec> &axes,
                              std::set<std::vector<int64_t>> &excluded,
                              std::string &error) {
  const JsonValue *excludeVal = parent.get("exclude_coordinates");
  if (!excludeVal) {
    return true;
  }
  const JsonArray *excludeArr = excludeVal->getAsArray();
  if (!excludeArr) {
    return failParse(error, "'exclude_coordinates' must be an array");
  }
  for (const JsonValue &entry : *excludeArr) {
    const JsonObject *coordObj = entry.getAsObject();
    if (!coordObj || coordObj->size() != axes.size()) {
      return failParse(error, "invalid entry in 'exclude_coordinates'");
    }
    std::vector<int64_t> tuple;
    tuple.reserve(axes.size());
    for (const AxisSpec &axis : axes) {
      const JsonValue *v = coordObj->get(axis.name);
      if (!v) {
        return failParse(error, "missing axis '" + axis.name +
                                    "' in 'exclude_coordinates'");
      }
      auto parsed = v->getAsInteger();
      if (!parsed) {
        return failParse(error, "invalid integer in 'exclude_coordinates'");
      }
      tuple.push_back(*parsed);
    }
    excluded.insert(std::move(tuple));
  }
  return true;
}

bool substituteTemplateString(llvm::StringRef input,
                              const llvm::StringMap<AxisBinding> &bindings,
                              const std::set<std::string> &wrapAxes,
                              std::string &output, std::string &error) {
  output.clear();
  output.reserve(input.size());
  size_t pos = 0;
  while (pos < input.size()) {
    const char ch = input[pos];
    if (ch == '}') {
      return failParse(error, "unmatched '}' in template '" + input.str() + "'");
    }
    if (ch != '{') {
      output.push_back(ch);
      ++pos;
      continue;
    }
    const size_t closePos = input.find('}', pos + 1);
    if (closePos == llvm::StringRef::npos) {
      return failParse(error, "unclosed '{' in template '" + input.str() + "'");
    }
    llvm::StringRef expr = input.slice(pos + 1, closePos);
    size_t opPos = expr.find_first_of("+-");
    llvm::StringRef axisName =
        opPos == llvm::StringRef::npos ? expr : expr.slice(0, opPos);
    auto found = bindings.find(axisName);
    if (axisName.empty() || found == bindings.end()) {
      return failParse(error, "unknown axis placeholder '{" + expr.str() +
                                  "}' in template '" + input.str() + "'");
    }
    int64_t delta = 0;
    if (opPos != llvm::StringRef::npos) {
      const char sign = expr[opPos];
      llvm::StringRef digits = expr.drop_front(opPos + 1);
      if (digits.empty()) {
        return failParse(error, "invalid placeholder '{" + expr.str() + "}'");
      }
      uint64_t mag = 0;
      for (char d : digits) {
        if (!std::isdigit(static_cast<unsigned char>(d))) {
          return failParse(error, "invalid placeholder '{" + expr.str() + "}'");
        }
        const uint64_t digit = static_cast<uint64_t>(d - '0');
        if (mag > (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
                   digit) /
                      10) {
          return failParse(error, "placeholder offset overflow in '{" +
                                      expr.str() + "}'");
        }
        mag = mag * 10 + digit;
      }
      delta = (sign == '-') ? -static_cast<int64_t>(mag)
                            : static_cast<int64_t>(mag);
    }

    const AxisBinding &binding = found->second;
    int64_t resolved = binding.value;
    if (delta != 0) {
      if (wrapAxes.count(axisName.str()) > 0) {
        const int64_t n = static_cast<int64_t>(binding.spec->values.size());
        const int64_t rem = delta % n;
        int64_t wrappedIdx = (static_cast<int64_t>(binding.valueIndex) + rem) % n;
        if (wrappedIdx < 0) {
          wrappedIdx += n;
        }
        resolved = binding.spec->values[static_cast<size_t>(wrappedIdx)];
      } else {
        if ((delta > 0 &&
             binding.value > std::numeric_limits<int64_t>::max() - delta) ||
            (delta < 0 &&
             binding.value < std::numeric_limits<int64_t>::min() - delta)) {
          return failParse(error, "coordinate offset overflow in '{" +
                                      expr.str() + "}'");
        }
        resolved = binding.value + delta;
      }
    }
    output += std::to_string(resolved);
    pos = closePos + 1;
  }
  return true;
}

bool substituteJsonValue(const JsonValue &value,
                         const llvm::StringMap<AxisBinding> &bindings,
                         const std::set<std::string> &wrapAxes, JsonValue &out,
                         std::string &error) {
  if (auto str = value.getAsString()) {
    std::string substituted;
    if (!substituteTemplateString(*str, bindings, wrapAxes, substituted,
                                  error)) {
      return false;
    }
    out = JsonValue(std::move(substituted));
    return true;
  }
  if (const JsonArray *arr = value.getAsArray()) {
    JsonArray result;
    result.reserve(arr->size());
    for (const JsonValue &elem : *arr) {
      JsonValue subElem(nullptr);
      if (!substituteJsonValue(elem, bindings, wrapAxes, subElem, error)) {
        return false;
      }
      result.push_back(std::move(subElem));
    }
    out = JsonValue(std::move(result));
    return true;
  }
  if (const JsonObject *obj = value.getAsObject()) {
    JsonObject result;
    for (const auto &entry : *obj) {
      std::string subKey;
      if (!substituteTemplateString(entry.first, bindings, wrapAxes, subKey,
                                    error)) {
        return false;
      }
      if (result.get(subKey)) {
        return failParse(error, "duplicate key '" + subKey +
                                    "' after template substitution");
      }
      JsonValue subVal(nullptr);
      if (!substituteJsonValue(entry.second, bindings, wrapAxes, subVal,
                               error)) {
        return false;
      }
      result[std::move(subKey)] = std::move(subVal);
    }
    out = JsonValue(std::move(result));
    return true;
  }
  out = value;
  return true;
}

template <typename Fn>
bool forEachGridPoint(const std::vector<AxisSpec> &axes,
                      const std::set<std::vector<int64_t>> &excluded,
                      Fn &&callback) {
  std::vector<size_t> indices(axes.size(), 0);
  std::vector<int64_t> coords(axes.size(), 0);
  while (true) {
    llvm::StringMap<AxisBinding> bindings;
    std::map<std::string, int64_t> coordMap;
    for (size_t i = 0; i < axes.size(); ++i) {
      const int64_t val = axes[i].values[indices[i]];
      coords[i] = val;
      coordMap[axes[i].name] = val;
      bindings[axes[i].name] = AxisBinding{&axes[i], indices[i], val};
    }
    if (!excluded.count(coords)) {
      if (!callback(bindings, coordMap)) {
        return false;
      }
    }
    size_t dim = axes.size();
    while (dim > 0) {
      --dim;
      if (++indices[dim] < axes[dim].values.size()) {
        break;
      }
      indices[dim] = 0;
      if (dim == 0) {
        return true;
      }
    }
  }
}

// Parses optional `arrays[]` coordinate-space tile templates and expands each
// point into concrete ResourceDomain, HardwareResource, and HardwareMemory
// entries in `arch`.
bool parseArrays(const JsonObject &root, TargetArchitecture &arch,
                 std::string &error) {
  const JsonValue *arraysVal = root.get("arrays");
  if (!arraysVal) {
    return true;
  }
  const JsonArray *arraysArr = arraysVal->getAsArray();
  if (!arraysArr) {
    return failParse(error, "'arrays' must be an array");
  }
  std::set<std::string> seenArrayIds;
  const std::set<std::string> noWrap;
  for (const JsonValue &entry : *arraysArr) {
    const JsonObject *arrObj = entry.getAsObject();
    if (!arrObj) {
      return failParse(error, "invalid array entry");
    }
    if (!validateObjectSchema(
            *arrObj, "array",
            {"id", "domain", "domain_template", "axes", "exclude_coordinates",
             "resources", "memories"},
            {"id", "domain"}, error)) {
      return false;
    }
    const std::string arrayId = getStringOrEmpty(*arrObj, "id");
    if (arrayId.empty() || !seenArrayIds.insert(arrayId).second) {
      return failParse(error, "invalid or duplicate array id '" + arrayId + "'");
    }
    const std::string parentDomain = getStringOrEmpty(*arrObj, "domain");

    std::vector<AxisSpec> axes;
    uint64_t totalPoints = 0;
    std::set<std::vector<int64_t>> excluded;
    if (!parseAxes(*arrObj, axes, totalPoints, error) ||
        !parseExcludedCoordinates(*arrObj, axes, excluded, error)) {
      return false;
    }

    std::optional<std::pair<std::string, std::string>> domainTemplate;
    if (const JsonValue *dtVal = arrObj->get("domain_template")) {
      const JsonObject *dtObj = dtVal->getAsObject();
      if (!dtObj) {
        return failParse(error, "'domain_template' must be an object");
      }
      if (!validateObjectSchema(*dtObj, "domain_template", {"id", "kind"},
                                {"id", "kind"}, error)) {
        return false;
      }
      std::string dtId = getStringOrEmpty(*dtObj, "id");
      std::string dtKind = getStringOrEmpty(*dtObj, "kind");
      if (dtId.empty() || dtKind.empty()) {
        return failParse(
            error, "'domain_template' requires non-empty 'id' and 'kind'");
      }
      domainTemplate = std::make_pair(std::move(dtId), std::move(dtKind));
    }

    const JsonArray *resTemplates = nullptr;
    if (const JsonValue *rv = arrObj->get("resources")) {
      resTemplates = rv->getAsArray();
      if (!resTemplates) {
        return failParse(error, "array 'resources' must be an array");
      }
    }
    const JsonArray *memTemplates = nullptr;
    if (const JsonValue *mv = arrObj->get("memories")) {
      memTemplates = mv->getAsArray();
      if (!memTemplates) {
        return failParse(error, "array 'memories' must be an array");
      }
    }
    if (!domainTemplate && (!resTemplates || resTemplates->empty()) &&
        (!memTemplates || memTemplates->empty())) {
      return failParse(error, "array '" + arrayId +
                                  "' must declare domain_template, resources, "
                                  "or memories");
    }

    const bool ok = forEachGridPoint(
        axes, excluded,
        [&](const llvm::StringMap<AxisBinding> &bindings,
            const std::map<std::string, int64_t> &coordMap) -> bool {
          std::string defaultDomain = parentDomain;
          if (domainTemplate) {
            std::string instDomId, instDomKind;
            if (!substituteTemplateString(domainTemplate->first, bindings,
                                          noWrap, instDomId, error) ||
                !substituteTemplateString(domainTemplate->second, bindings,
                                          noWrap, instDomKind, error)) {
              return false;
            }
            arch.addDomain(
                ResourceDomain{instDomId, parentDomain, instDomKind, coordMap});
            defaultDomain = std::move(instDomId);
          }
          if (resTemplates) {
            for (const JsonValue &tmpl : *resTemplates) {
              JsonValue subVal(nullptr);
              if (!substituteJsonValue(tmpl, bindings, noWrap, subVal, error)) {
                return false;
              }
              JsonObject *subObj = subVal.getAsObject();
              if (!subObj) {
                return failParse(error, "invalid resource template in array '" +
                                            arrayId + "'");
              }
              if (!subObj->get("domain") && !defaultDomain.empty()) {
                (*subObj)["domain"] = defaultDomain;
              }
              JsonArray single;
              single.push_back(std::move(subVal));
              if (!parseResources(single, arch, error)) {
                return false;
              }
            }
          }
          if (memTemplates) {
            for (const JsonValue &tmpl : *memTemplates) {
              JsonValue subVal(nullptr);
              if (!substituteJsonValue(tmpl, bindings, noWrap, subVal, error)) {
                return false;
              }
              JsonObject *subObj = subVal.getAsObject();
              if (!subObj) {
                return failParse(error, "invalid memory template in array '" +
                                            arrayId + "'");
              }
              if (!subObj->get("domain") && !defaultDomain.empty()) {
                (*subObj)["domain"] = defaultDomain;
              }
              JsonArray single;
              single.push_back(std::move(subVal));
              if (!parseMemories(single, arch, error)) {
                return false;
              }
            }
          }
          return true;
        });
    if (!ok) {
      return false;
    }
  }
  return true;
}

// Parses optional `link_patterns[]` coordinate-space link templates and expands
// them into concrete HardwareChannel entries in `arch`.
bool parseLinkPatterns(const JsonObject &root, TargetArchitecture &arch,
                       std::string &error) {
  const JsonValue *patternsVal = root.get("link_patterns");
  if (!patternsVal) {
    return true;
  }
  const JsonArray *patternsArr = patternsVal->getAsArray();
  if (!patternsArr) {
    return failParse(error, "'link_patterns' must be an array");
  }
  for (const JsonValue &entry : *patternsArr) {
    const JsonObject *patObj = entry.getAsObject();
    if (!patObj) {
      return failParse(error, "invalid link_pattern entry");
    }
    if (!validateObjectSchema(
            *patObj, "link_pattern",
            {"id", "axes", "exclude_coordinates", "wrap_axes",
             "skip_missing_endpoints", "link"},
            {"id"}, error)) {
      return false;
    }
    std::vector<AxisSpec> axes;
    uint64_t totalPoints = 0;
    std::set<std::vector<int64_t>> excluded;
    if (!parseAxes(*patObj, axes, totalPoints, error) ||
        !parseExcludedCoordinates(*patObj, axes, excluded, error)) {
      return false;
    }
    llvm::SmallVector<std::string> wrapList;
    bool skipMissingEndpoints = false;
    if (!readStringArray(*patObj, "wrap_axes", wrapList, error) ||
        !readBoolField(*patObj, "skip_missing_endpoints", skipMissingEndpoints,
                       error)) {
      return false;
    }
    std::set<std::string> wrapAxes;
    for (const std::string &axisName : wrapList) {
      auto found = llvm::find_if(
          axes, [&](const AxisSpec &a) { return a.name == axisName; });
      if (found == axes.end() || !found->isRange ||
          !wrapAxes.insert(axisName).second) {
        return failParse(error, "invalid or non-range axis '" + axisName +
                                    "' in 'wrap_axes'");
      }
    }
    const JsonValue *linkTmplVal = patObj->get("link");
    const JsonObject *linkTmplObj =
        linkTmplVal ? linkTmplVal->getAsObject() : nullptr;
    if (!linkTmplObj) {
      return failParse(error, "link_pattern requires 'link' object");
    }
    if (!validateObjectSchema(*linkTmplObj, "link", kLinkAllowedKeys,
                              kLinkStringKeys, error)) {
      return false;
    }

    auto endpointExists = [&](llvm::StringRef kindStr,
                              llvm::StringRef endpointId) -> bool {
      if (kindStr.empty() || kindStr == "memory") {
        return arch.findMemory(endpointId) != nullptr;
      }
      if (kindStr == "compute") {
        const HardwareResource *r = arch.findResource(endpointId);
        return r != nullptr && r->kind == "compute";
      }
      return false;
    };

    const bool ok = forEachGridPoint(
        axes, excluded,
        [&](const llvm::StringMap<AxisBinding> &bindings,
            const std::map<std::string, int64_t> &) -> bool {
          JsonValue subVal(nullptr);
          if (!substituteJsonValue(*linkTmplVal, bindings, wrapAxes, subVal,
                                   error)) {
            return false;
          }
          const JsonObject *subObj = subVal.getAsObject();
          if (skipMissingEndpoints && subObj) {
            const std::string srcKind = getStringOrEmpty(*subObj, "source_kind");
            const std::string tgtKind = getStringOrEmpty(*subObj, "target_kind");
            const auto isValidKind = [](llvm::StringRef k) {
              return k.empty() || k == "memory" || k == "compute";
            };
            if (isValidKind(srcKind) && isValidKind(tgtKind)) {
              const std::string src = getStringOrEmpty(*subObj, "source");
              const std::string tgt = getStringOrEmpty(*subObj, "target");
              const std::string resId = getStringOrEmpty(*subObj, "resource");
              if (!endpointExists(srcKind, src) ||
                  !endpointExists(tgtKind, tgt)) {
                return true;
              }
              if (!resId.empty()) {
                const HardwareResource *r = arch.findResource(resId);
                if (!r || r->kind != "communication") {
                  return true;
                }
              }
            }
          }
          JsonArray single;
          single.push_back(std::move(subVal));
          return parseChannels(single, arch, error);
        });
    if (!ok) {
      return false;
    }
  }
  return true;
}

} // namespace

bool TargetArchitecture::parseJson(const llvm::json::Value &json,
                                   TargetArchitecture &result,
                                   std::string &error,
                                   llvm::StringRef baseDir) {
  result = {};
  const JsonObject *root = json.getAsObject();
  if (!root) {
    return failParse(error, "expected top-level JSON object");
  }
  if (!validateObjectSchema(
          *root, "target architecture root",
          {"name", "clock_freq_mhz", "array_cols", "array_rows",
           "compute_capabilities", "domains", "resources", "memories", "links",
           "arrays", "link_patterns", "layout_profile"},
          {}, error)) {
    return false;
  }

  TargetArchitecture parsed;
  if (const JsonValue *nameValue = root->get("name")) {
    auto nameString = nameValue->getAsString();
    if (!nameString) {
      return failParse(error, "'name' must be a string");
    }
    parsed.setName(nameString->str());
  }

  std::optional<double> clockMHz;
  std::optional<uint32_t> cols, rows;
  if (!readOptRealField(*root, "clock_freq_mhz", clockMHz, error, true) ||
      !readOptIntField(*root, "array_cols", cols, error) ||
      !readOptIntField(*root, "array_rows", rows, error)) {
    return false;
  }
  parsed.setClockFreqMHz(clockMHz).setArrayShape(cols, rows);

  if (const JsonValue *capabilitiesValue = root->get("compute_capabilities")) {
    if (!capabilitiesValue->getAsObject()) {
      return failParse(error, "'compute_capabilities' must be a JSON object");
    }
    parsed.setComputeCapabilities(*capabilitiesValue);
  }
  if (!parseDomains(*root, parsed, error)) {
    return false;
  }

  const JsonArray *resourcesArray = root->getArray("resources");
  const JsonArray *memoriesArray = root->getArray("memories");
  const JsonArray *channelsArray = root->getArray("links");
  if (!resourcesArray || !memoriesArray || !channelsArray) {
    return failParse(
        error, "'resources', 'memories', and 'links' arrays are required");
  }

  if (!parseResources(*resourcesArray, parsed, error) ||
      !parseMemories(*memoriesArray, parsed, error) ||
      !parseArrays(*root, parsed, error)) {
    return false;
  }
  if (parsed.getResources().empty() || parsed.getMemories().empty()) {
    return failParse(error,
                     "'resources' and 'memories' arrays must be non-empty");
  }
  if (!parseLayoutProfileField(*root, baseDir, parsed, error) ||
      !parseChannels(*channelsArray, parsed, error) ||
      !parseLinkPatterns(*root, parsed, error) ||
      !parsed.validate(error)) {
    return false;
  }
  result = std::move(parsed);
  return true;
}

bool TargetArchitecture::parseJsonFile(llvm::StringRef path,
                                       TargetArchitecture &result,
                                       std::string &error) {
  result = {};
  llvm::json::Value parsedValue(nullptr);
  if (!readJsonFile(path, "file", parsedValue, error)) {
    return false;
  }
  return parseJson(parsedValue, result, error,
                   llvm::sys::path::parent_path(path));
}
