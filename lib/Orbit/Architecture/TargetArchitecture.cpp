//===- TargetArchitecture.cpp - Hardware memory and channel model ---------===//
//
// Core runtime model for mapping DataflowGraph objects onto a target memory
// hierarchy and checking hardware placement, overlap, and transfer legality.
//
//===----------------------------------------------------------------------===//

#include "Orbit/Architecture/TargetArchitecture.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Format.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <set>
#include <utility>

using namespace mlir::taskflow;

namespace {

// A half-open byte range [begin, end) reserved by one buffer inside a memory
// (e.g., [0, 64) in sram0), used by the sweep-line overlap check below.
struct MemoryInterval {
  uint32_t memoryIndex = 0;
  uint64_t begin = 0;
  uint64_t end = 0;
};

// Checks whether `memory` can act as the source or target endpoint
// (`endpointName`) of `channel`.
//
// Example 1 (ChannelEndpointKind::Memory, e.g., DMA link "ddr" -> "l1"):
//   `endpointName` directly names a memory, so we check `memory.getName()`.
//
// Example 2 (ChannelEndpointKind::ComputeUnit, e.g., NoC link "tile_0" -> "tile_1"):
//   `endpointName` names a compute tile/core rather than an SRAM name.
//   If `left_sram` is directly accessible by `tile_0`, then `left_sram` can
//   feed the "tile_0" side of that NoC link.
bool matchesChannelEndpoint(const HardwareChannel &channel,
                            const HardwareMemory &memory,
                            llvm::StringRef endpointName) {
  if (channel.getEndpointKind() == ChannelEndpointKind::Memory) {
    return memory.getName() == endpointName;
  }
  return llvm::any_of(
      memory.getAccessibleComputeUnits(),
      [&](const std::string &unitName) { return unitName == endpointName; });
}

llvm::StringRef formatTimeUnit(TimeUnit unit) {
  switch (unit) {
  case TimeUnit::Cycles:
    return "cycles";
  case TimeUnit::Nanoseconds:
    return "ns";
  case TimeUnit::Microseconds:
    return "us";
  case TimeUnit::Milliseconds:
    return "ms";
  }
  return "unknown";
}

llvm::StringRef formatCommunicationMode(CommunicationMode mode) {
  switch (mode) {
  case CommunicationMode::Unicast:
    return "unicast";
  case CommunicationMode::Broadcast:
    return "broadcast";
  case CommunicationMode::PacketMulticast:
    return "packet_multicast";
  case CommunicationMode::Cascade:
    return "cascade";
  case CommunicationMode::NeighborShared:
    return "neighbor_shared";
  }
  return "unknown";
}

bool failArch(std::string &error, const std::string &message) {
  error = "target architecture: " + message;
  return false;
}

// Computes the transitive closure of resource demands by repeatedly applying
// `HardwareResource::sharedResources` implications until a fixed point.
//
// Example:
//   Suppose resource "col" has sharedResources={"cores": 4} and "cores" has
//   sharedResources={"l1_ports": 2}. Starting from {"col": 2}:
//     Round 1: implies "cores" >= 8
//     Round 2: implies "l1_ports" >= 16
//   Uses max (not sum) per implied target within one base demand map so shared
//   ancestors are not double-counted inside a single reservation.
bool expandResourceDemands(const TargetArchitecture &arch,
                           const std::map<std::string, uint64_t> &baseDemands,
                           std::map<std::string, uint64_t> &expanded,
                           std::string &error) {
  expanded = baseDemands;
  for (size_t round = 0; round <= arch.getResources().size(); ++round) {
    bool changed = false;
    std::map<std::string, uint64_t> snapshot = expanded;
    for (const auto &entry : snapshot) {
      const HardwareResource *resource = arch.findResource(entry.first);
      if (!resource || entry.second == 0 || entry.second > resource->capacity) {
        return failArch(error,
                        "invalid or over-capacity reservation: " + entry.first);
      }
      for (const auto &share : resource->sharedResources) {
        if (share.second == 0 ||
            entry.second >
                std::numeric_limits<uint64_t>::max() / share.second) {
          return failArch(error,
                          "shared reservation overflow on " + entry.first);
        }
        const uint64_t implied = entry.second * share.second;
        if (expanded[share.first] < implied) {
          expanded[share.first] = implied;
          changed = true;
        }
      }
    }
    if (!changed) {
      return true;
    }
  }
  return failArch(error, "resource implication closure did not converge");
}

// Expands each demand map and sums every resource matching `targetMode`
// ("spatial_static" across the whole program, or "spatial_temporal" within
// one co-executing slice), failing closed on integer overflow or capacity
// overrun.
bool accumulateSpatialModeDemands(
    const TargetArchitecture &arch,
    llvm::ArrayRef<std::map<std::string, uint64_t>> demandMaps,
    llvm::StringRef targetMode, std::map<std::string, uint64_t> &accumulated,
    std::string &error) {
  for (const auto &baseDemands : demandMaps) {
    if (baseDemands.empty()) {
      continue;
    }
    std::map<std::string, uint64_t> expanded;
    if (!expandResourceDemands(arch, baseDemands, expanded, error)) {
      return false;
    }
    for (const auto &entry : expanded) {
      const HardwareResource *resource = arch.findResource(entry.first);
      if (!resource || resource->allocationMode != targetMode) {
        continue;
      }
      uint64_t &sum = accumulated[entry.first];
      if (entry.second > std::numeric_limits<uint64_t>::max() - sum) {
        return failArch(error, targetMode.str() + " budget overflow on " +
                                   entry.first);
      }
      sum += entry.second;
      if (sum > resource->capacity) {
        return failArch(error, targetMode.str() + " budget exceeded on " +
                                   entry.first + " (" + std::to_string(sum) +
                                   " > " + std::to_string(resource->capacity) +
                                   ")");
      }
    }
  }
  return true;
}

} // namespace

//===----------------------------------------------------------------------===//
// HardwareChannel Methods
//===----------------------------------------------------------------------===//

// Linear transfer cost model: `startupLatency + bytes / bandwidth`.
// Returns nullopt if bandwidth is uncalibrated, or if unit conversion lacks a
// clock frequency.
std::optional<TransferCost> HardwareChannel::estimateTransferCost(
    uint64_t bytes, std::optional<TimeUnit> targetUnit) const {
  if (!bandwidth) {
    return std::nullopt;
  }
  double startup = startupLatency.value_or(0.0);
  TransferCost cost{startup + static_cast<double>(bytes) / *bandwidth,
                    timeUnit};
  return targetUnit ? convertTransferCost(cost, *targetUnit, clockFreqMHz)
                    : std::optional<TransferCost>(cost);
}

std::optional<double>
HardwareChannel::estimateTransferCycles(uint64_t bytes) const {
  auto cost = estimateTransferCost(bytes, TimeUnit::Cycles);
  return cost ? std::optional<double>(cost->value) : std::nullopt;
}

//===----------------------------------------------------------------------===//
// TargetArchitecture Methods
//===----------------------------------------------------------------------===//

// Registers a memory level; duplicate names keep resolving to the first entry.
uint32_t TargetArchitecture::addMemory(HardwareMemory memory) {
  uint32_t index = static_cast<uint32_t>(memories.size());
  memoryIndexByName.try_emplace(memory.getName(), index);
  memories.push_back(std::move(memory));
  return index;
}

// Registers a channel and inherits the architecture's default `clockFreqMHz`
// when the channel does not specify its own clock domain.
uint32_t TargetArchitecture::addChannel(HardwareChannel channel) {
  if (!channel.getClockFreqMHz() && clockFreqMHz) {
    channel.setClockFreqMHz(clockFreqMHz);
  }
  uint32_t index = static_cast<uint32_t>(channels.size());
  channelIndexByName.try_emplace(channel.getName(), index);
  channels.push_back(std::move(channel));
  return index;
}

std::optional<uint32_t>
TargetArchitecture::findMemoryIndex(llvm::StringRef name) const {
  auto it = memoryIndexByName.find(name);
  return it != memoryIndexByName.end() ? std::optional<uint32_t>(it->second)
                                       : std::nullopt;
}

std::optional<uint32_t>
TargetArchitecture::findChannelIndex(llvm::StringRef name) const {
  auto it = channelIndexByName.find(name);
  return it != channelIndexByName.end() ? std::optional<uint32_t>(it->second)
                                        : std::nullopt;
}

const HardwareMemory *
TargetArchitecture::findMemory(llvm::StringRef name) const {
  auto idx = findMemoryIndex(name);
  return idx ? &memories[*idx] : nullptr;
}

const HardwareChannel *
TargetArchitecture::findChannel(llvm::StringRef name) const {
  auto idx = findChannelIndex(name);
  return idx ? &channels[*idx] : nullptr;
}

// Places a DataflowGraph object into `memoryName` at `offsetBytes`, checking
// memory alignment and capacity bounds.
bool TargetArchitecture::placeData(const TaskData &data,
                                   llvm::StringRef memoryName,
                                   uint64_t offsetBytes, BufferPlacement &out,
                                   std::string &error) const {
  error.clear();
  // Resolve target memory instance.
  auto memIdx = findMemoryIndex(memoryName);
  if (!memIdx) {
    error = "unknown memory instance";
    return false;
  }
  const HardwareMemory &memory = memories[*memIdx];
  uint64_t size = *data.getSizeBytes();

  // Enforce memory base-offset alignment.
  if (offsetBytes % memory.getAlignmentBytes() != 0) {
    error = "buffer offset violates memory alignment";
    return false;
  }

  // Check against known memory capacity.
  if (auto capacity = memory.getCapacityBytes();
      capacity && offsetBytes + size > *capacity) {
    error = "buffer exceeds memory capacity";
    return false;
  }

  out = BufferPlacement(&data, *memIdx, offsetBytes, size);
  return true;
}

// Checks whether a set of simultaneously live buffers (e.g., an op's input,
// weight, and output tiles resident in SRAM at the same time) can coexist
// without overlapping in the same memory.
//
// Example: in sram0, [0, 64) and [32, 96) conflict (rejected), while [0, 64)
// and [64, 128) are adjacent (accepted); buffers in different memories never
// conflict. Uses an O(B log B) sweep-line pass and applies even to memories
// with unknown capacity (such as host system buffers).
bool TargetArchitecture::verifyCoexistingBuffers(
    llvm::ArrayRef<BufferPlacement> buffers, std::string &error) const {
  error.clear();
  llvm::SmallVector<MemoryInterval> spans;
  spans.reserve(buffers.size());

  for (const BufferPlacement &buf : buffers) {
    if (buf.getSizeBytes() > 0) {
      spans.push_back({buf.getMemoryIndex(), buf.getOffsetBytes(),
                       buf.getOffsetBytes() + buf.getSizeBytes()});
    }
  }

  // Group intervals by memory and sort by start offset, then check adjacent
  // spans for overlap (previous end > next begin).
  std::sort(spans.begin(), spans.end(),
            [](const MemoryInterval &a, const MemoryInterval &b) {
              if (a.memoryIndex != b.memoryIndex)
                return a.memoryIndex < b.memoryIndex;
              if (a.begin != b.begin)
                return a.begin < b.begin;
              return a.end < b.end;
            });
  for (size_t i = 1; i < spans.size(); ++i) {
    if (spans[i - 1].memoryIndex == spans[i].memoryIndex &&
        spans[i - 1].end > spans[i].begin) {
      error = "coexisting buffers overlap in one memory";
      return false;
    }
  }
  return true;
}

// Checks whether moving one DataflowGraph tensor/buffer from `source` to
// `target` over `channel` is legal on this hardware (e.g., copying tensor %A
// from DDR to on-chip L1 via a directed DMA link).
bool TargetArchitecture::verifyTransfer(const BufferPlacement &source,
                                        const BufferPlacement &target,
                                        const HardwareChannel &channel,
                                        std::string &error) const {
  error.clear();
  // 1. Ensure source and target refer to the same DataflowGraph payload.
  if (source.getData()->getValue() != target.getData()->getValue()) {
    error = "source and target buffers hold different data";
    return false;
  }

  // 2. Verify directed channel connectivity from source memory to target memory.
  const HardwareMemory &srcMem = memories[source.getMemoryIndex()];
  const HardwareMemory &dstMem = memories[target.getMemoryIndex()];
  if (!matchesChannelEndpoint(channel, srcMem, channel.getSource()) ||
      !matchesChannelEndpoint(channel, dstMem, channel.getTarget())) {
    error = "channel endpoints do not match source/target memories";
    return false;
  }

  // 3. Enforce the channel's supported [minBytes, maxBytes] payload limits.
  if (source.getSizeBytes() < channel.getMinBytes() ||
      (channel.getMaxBytes() &&
       source.getSizeBytes() > *channel.getMaxBytes())) {
    error = "transfer size outside channel [minBytes, maxBytes] range";
    return false;
  }
  return true;
}

bool TargetArchitecture::verifyBroadcastTransfer(
    const BufferPlacement &source, llvm::ArrayRef<BufferPlacement> targets,
    const HardwareChannel &channel, std::string &error) const {
  error.clear();
  if (targets.empty()) {
    error = "broadcast transfer requires at least one target buffer";
    return false;
  }
  if (targets.size() > 1 &&
      channel.getCommunicationMode() != CommunicationMode::Broadcast &&
      channel.getCommunicationMode() != CommunicationMode::PacketMulticast) {
    error = "channel does not support multi-target broadcast/multicast";
    return false;
  }
  if (targets.size() > channel.getMaxFanout()) {
    error = "broadcast target count exceeds channel maxFanout";
    return false;
  }
  for (const BufferPlacement &target : targets) {
    if (!verifyTransfer(source, target, channel, error))
      return false;
  }
  return true;
}

// Prints a deterministic summary for debugging and FileCheck regression tests.
void TargetArchitecture::print(llvm::raw_ostream &os) const {
  os << "architecture " << (name.empty() ? "<unnamed>" : name)
     << " memories=" << memories.size() << " channels=" << channels.size();
  if (clockFreqMHz) {
    os << " clock_mhz=" << llvm::format("%g", *clockFreqMHz);
  }
  if (arrayCols && arrayRows) {
    os << " array=" << *arrayCols << "x" << *arrayRows;
  }
  os << "\n";

  for (const HardwareMemory &memory : memories) {
    os << "  memory " << memory.getName() << ": kind=" << memory.getKind()
       << " capacity=";
    if (auto cap = memory.getCapacityBytes()) {
      os << *cap;
    } else {
      os << "unknown";
    }
    os << " align=" << memory.getAlignmentBytes();
    if (auto banks = memory.getNumBanks()) {
      os << " banks=" << *banks;
    }
    if (auto ch = memory.getPhysicalChannels()) {
      os << " channels=" << *ch;
    }
    if (auto bw = memory.getBandwidth()) {
      os << " bandwidth=" << llvm::format("%g", *bw);
    }
    llvm::ArrayRef<std::string> units = memory.getAccessibleComputeUnits();
    if (!units.empty()) {
      os << " access=[";
      for (unsigned i = 0; i < units.size(); ++i) {
        if (i > 0) {
          os << ",";
        }
        os << units[i];
      }
      os << "]";
    }
    os << "\n";
  }

  for (const HardwareChannel &channel : channels) {
    os << "  channel " << channel.getName() << ": kind=" << channel.getKind()
       << " " << channel.getSource() << " -> " << channel.getTarget();
    if (auto maxB = channel.getMaxBytes()) {
      os << " max_bytes=" << *maxB;
    }
    os << " latency=";
    if (auto lat = channel.getStartupLatency()) {
      os << llvm::format("%g", *lat);
    } else {
      os << "unknown";
    }
    os << " bandwidth=";
    if (auto bw = channel.getBandwidth()) {
      os << llvm::format("%g", *bw);
    } else {
      os << "unknown";
    }
    if (channel.getTimeUnit() != TimeUnit::Cycles) {
      os << " unit=" << formatTimeUnit(channel.getTimeUnit());
    }
    if (channel.getCommunicationMode() != CommunicationMode::Unicast) {
      os << " comm=" << formatCommunicationMode(channel.getCommunicationMode());
    }
    if (channel.getMaxFanout() > 1) {
      os << " fanout=" << channel.getMaxFanout();
    }
    if (channel.getSupportsInFlightRelayout()) {
      os << " in_flight_relayout=true";
    }
    if (channel.getRepeatCountMax() > 1) {
      os << " repeat_max=" << channel.getRepeatCountMax();
    }
    if (auto freq = channel.getClockFreqMHz()) {
      os << " clock_mhz=" << llvm::format("%g", *freq);
    }
    os << "\n";
  }
}

//===----------------------------------------------------------------------===//
// Streaming/DMA Channel & Unified Hardware Graph TargetArchitecture Methods
//===----------------------------------------------------------------------===//

// Models expected bank-serving efficiency when `concurrentAccesses` (K)
// independent requests access `numBanks` (B) SRAM banks uniformly at random:
//   E[distinct banks hit] = B * (1 - ((B - 1) / B)^K)
//   efficiency            = E[distinct banks hit] / K, clamped to [1/K, 1].
//
// Example: B = 8 banks, K = 4 concurrent accesses
//   E[hit] = 8 * (1 - (7/8)^4) = 3.31 -> efficiency ~= 0.828.
double TargetArchitecture::computeBankConflictEfficiency(
    uint32_t numBanks, uint32_t concurrentAccesses) {
  if (concurrentAccesses <= 1 || numBanks == 0) {
    return 1.0;
  }
  const double banks = static_cast<double>(numBanks);
  const double accesses = static_cast<double>(concurrentAccesses);
  const double served =
      banks * (1.0 - std::pow((banks - 1.0) / banks, accesses));
  return std::clamp(served / accesses, 1.0 / accesses, 1.0);
}

// Computes wall-clock transfer duration in milliseconds, supporting both
// discrete DMA transfers and pipelined on-chip streaming links.
//
// Example (TransferMode::Streaming):
//   startup = 0.01 ms, bytes/bandwidth = 0.10 ms, streamTiles = 4, II = 0.05 ms
//   pipeline body = (4 - 1) * 0.05 = 0.15 ms
//   bodyMs        = max(0.15, 0.10) = 0.15 ms -> total = 0.16 ms.
std::optional<double> HardwareChannel::estimateTransferMs(
    uint64_t bytes, double *outStartupMs, double *outBodyMs,
    uint64_t streamTiles, std::string *error) const {
  auto failEstimate = [&](const std::string &message) -> std::optional<double> {
    if (error) {
      *error = "channel '" + name + "': " + message;
    }
    return std::nullopt;
  };
  if (streamTiles == 0) {
    return failEstimate("streamTiles must be >= 1");
  }
  const double rawStartup = startupLatency.value_or(0.0);
  if (!std::isfinite(initiationIntervalMs) || initiationIntervalMs < 0.0 ||
      !std::isfinite(rawStartup) || rawStartup < 0.0 ||
      (bandwidth && (!std::isfinite(*bandwidth) || *bandwidth < 0.0))) {
    return failEstimate("invalid non-finite or negative cost field");
  }
  if (bytes > 0 && (!bandwidth || *bandwidth <= 0.0)) {
    return failEstimate("uncalibrated bandwidth for non-zero payload");
  }

  auto startupConverted = convertTransferCost(
      TransferCost{rawStartup, timeUnit}, TimeUnit::Milliseconds, clockFreqMHz);
  if (!startupConverted || !std::isfinite(startupConverted->value)) {
    return failEstimate("cannot convert startupLatency to ms");
  }
  double bandwidthMs = 0.0;
  if (bytes > 0) {
    auto bodyConverted = convertTransferCost(
        TransferCost{static_cast<double>(bytes) / *bandwidth, timeUnit},
        TimeUnit::Milliseconds, clockFreqMHz);
    if (!bodyConverted || !std::isfinite(bodyConverted->value)) {
      return failEstimate("cannot convert body duration to ms");
    }
    bandwidthMs = bodyConverted->value;
  }

  double bodyMs = bandwidthMs;
  if (transferMode == TransferMode::Streaming) {
    const double pipelineMs =
        (streamTiles > 1 && initiationIntervalMs > 0.0)
            ? static_cast<double>(streamTiles - 1) * initiationIntervalMs
            : bandwidthMs;
    bodyMs = std::max(pipelineMs, bandwidthMs);
  }
  const double totalMs = startupConverted->value + bodyMs;
  if (!std::isfinite(totalMs)) {
    return failEstimate("non-finite transfer time estimate");
  }
  if (outStartupMs) {
    *outStartupMs = startupConverted->value;
  }
  if (outBodyMs) {
    *outBodyMs = bodyMs;
  }
  return totalMs;
}

bool HardwareChannel::checkDmaCapability(uint32_t dims,
                                         uint64_t reqMaxStrideBytes,
                                         uint64_t payloadBytes,
                                         std::string &error) const {
  error.clear();
  if (payloadBytes < minBytes || (maxBytes && payloadBytes > *maxBytes)) {
    error = "channel '" + name + "' payload out of bounds (" +
            std::to_string(payloadBytes) + " B)";
    return false;
  }
  if (maxDims && dims > *maxDims) {
    error = "channel '" + name + "' exceeds max_dims (" + std::to_string(dims) +
            " > " + std::to_string(*maxDims) + ")";
    return false;
  }
  if (maxStrideBytes && reqMaxStrideBytes > *maxStrideBytes) {
    error = "channel '" + name + "' exceeds max_stride_bytes (" +
            std::to_string(reqMaxStrideBytes) + " > " +
            std::to_string(*maxStrideBytes) + ")";
    return false;
  }
  return true;
}

uint32_t TargetArchitecture::addDomain(ResourceDomain domain) {
  uint32_t index = static_cast<uint32_t>(domains.size());
  domainIndexById.try_emplace(domain.id, index);
  domains.push_back(std::move(domain));
  return index;
}

uint32_t TargetArchitecture::addResource(HardwareResource resource) {
  uint32_t index = static_cast<uint32_t>(resources.size());
  resourceIndexById.try_emplace(resource.id, index);
  resources.push_back(std::move(resource));
  return index;
}

std::optional<uint32_t>
TargetArchitecture::findDomainIndex(llvm::StringRef id) const {
  auto found = domainIndexById.find(id);
  return found != domainIndexById.end() ? std::optional<uint32_t>(found->second)
                                        : std::nullopt;
}

std::optional<uint32_t>
TargetArchitecture::findResourceIndex(llvm::StringRef id) const {
  auto found = resourceIndexById.find(id);
  return found != resourceIndexById.end()
             ? std::optional<uint32_t>(found->second)
             : std::nullopt;
}

const ResourceDomain *TargetArchitecture::findDomain(llvm::StringRef id) const {
  auto domainIndex = findDomainIndex(id);
  return domainIndex ? &domains[*domainIndex] : nullptr;
}

const HardwareResource *
TargetArchitecture::findResource(llvm::StringRef id) const {
  auto resourceIndex = findResourceIndex(id);
  return resourceIndex ? &resources[*resourceIndex] : nullptr;
}

bool TargetArchitecture::domainContains(llvm::StringRef ancestor,
                                        llvm::StringRef descendant) const {
  if (ancestor.empty() || descendant.empty() || !findDomain(ancestor) ||
      !findDomain(descendant)) {
    return false;
  }
  std::set<std::string> visited;
  std::string currentDomainId = descendant.str();
  while (!currentDomainId.empty()) {
    if (currentDomainId == ancestor) {
      return true;
    }
    if (!visited.insert(currentDomainId).second) {
      return false;
    }
    const ResourceDomain *domain = findDomain(currentDomainId);
    if (!domain) {
      return false;
    }
    currentDomainId = domain->parent;
  }
  return false;
}

std::optional<llvm::StringRef>
TargetArchitecture::resourceOwner(llvm::StringRef resourceId) const {
  const HardwareResource *resource = findResource(resourceId);
  if (!resource || resource->domain.empty() || !findDomain(resource->domain)) {
    return std::nullopt;
  }
  return llvm::StringRef(resource->domain);
}

std::vector<const ResourceDomain *> TargetArchitecture::findDomainsAtCoordinate(
    llvm::StringRef parentDomainId,
    const std::map<std::string, int64_t> &coordinates) const {
  std::vector<const ResourceDomain *> matches;
  for (const ResourceDomain &domain : domains) {
    if (!parentDomainId.empty() && domain.parent != parentDomainId) {
      continue;
    }
    if (domain.coordinates == coordinates) {
      matches.push_back(&domain);
    }
  }
  return matches;
}

std::vector<const HardwareResource *>
TargetArchitecture::findResourcesInDomain(llvm::StringRef ancestorDomainId,
                                          llvm::StringRef kindFilter) const {
  std::vector<const HardwareResource *> matches;
  for (const HardwareResource &resource : resources) {
    if (!kindFilter.empty() && resource.kind != kindFilter) {
      continue;
    }
    if (!resource.domain.empty() &&
        domainContains(ancestorDomainId, resource.domain)) {
      matches.push_back(&resource);
    }
  }
  return matches;
}

std::vector<const HardwareMemory *>
TargetArchitecture::findMemoriesInDomain(llvm::StringRef ancestorDomainId) const {
  std::vector<const HardwareMemory *> matches;
  for (const HardwareMemory &memory : memories) {
    if (!memory.getDomain().empty() &&
        domainContains(ancestorDomainId, memory.getDomain())) {
      matches.push_back(&memory);
    }
  }
  return matches;
}

DomainSubtreeSummary TargetArchitecture::summarizeDomainSubtree(
    llvm::StringRef ancestorDomainId) const {
  DomainSubtreeSummary summary;
  summary.domainId = ancestorDomainId.str();
  for (const HardwareResource &resource : resources) {
    if (resource.domain.empty() ||
        !domainContains(ancestorDomainId, resource.domain)) {
      continue;
    }
    if (resource.kind == "compute") {
      ++summary.computeResourceCount;
      if (resource.capacity >
          std::numeric_limits<uint64_t>::max() - summary.totalComputeCapacity) {
        summary.totalComputeCapacity = std::numeric_limits<uint64_t>::max();
      } else {
        summary.totalComputeCapacity += resource.capacity;
      }
    } else if (resource.kind == "communication") {
      ++summary.communicationResourceCount;
    }
  }
  uint64_t totalBytes = 0;
  bool allBounded = true;
  bool overflowed = false;
  for (const HardwareMemory &memory : memories) {
    if (memory.getDomain().empty() ||
        !domainContains(ancestorDomainId, memory.getDomain())) {
      continue;
    }
    ++summary.memoryNodeCount;
    if (!memory.getCapacityBytes()) {
      allBounded = false;
      continue;
    }
    const uint64_t cap = *memory.getCapacityBytes();
    if (!summary.minMemoryCapacityBytes ||
        cap < *summary.minMemoryCapacityBytes) {
      summary.minMemoryCapacityBytes = cap;
    }
    if (cap > std::numeric_limits<uint64_t>::max() - totalBytes) {
      overflowed = true;
    } else {
      totalBytes += cap;
    }
  }
  if (summary.memoryNodeCount > 0 && allBounded && !overflowed) {
    summary.totalMemoryCapacityBytes = totalBytes;
  }
  return summary;
}

// Runs a 4-stage fail-closed integrity check across the hardware topology graph:
//   1. Domain parent references exist and form an acyclic forest.
//   2. Resources have valid kinds/modes, non-negative reconfig latency, and
//      acyclic shared_resources.
//   3. Memories have unique names, valid numeric parameters, and valid compute
//      accessibility.
//   4. Channels reference valid Memory/Compute endpoints, valid communication
//      resources, valid numeric ranges, and legal static_resource_demands.
bool TargetArchitecture::validate(std::string &error) const {
  error.clear();
  if (clockFreqMHz && (!std::isfinite(*clockFreqMHz) || *clockFreqMHz <= 0.0)) {
    return failArch(error, "clock_freq_mhz must be finite and > 0");
  }
  if ((arrayCols && *arrayCols == 0) || (arrayRows && *arrayRows == 0)) {
    return failArch(error, "array dimensions must be > 0 when set");
  }

  // 1. Validate domain DAG.
  std::map<std::string, std::string> domainParents;
  for (const ResourceDomain &domain : domains) {
    for (const auto &axis : domain.coordinates) {
      if (axis.first.empty()) {
        return failArch(error, "empty domain coordinate axis");
      }
    }
    if (domain.id.empty() || domain.kind.empty() ||
        !domainParents.emplace(domain.id, domain.parent).second) {
      return failArch(error, "invalid or duplicate domain '" + domain.id + "'");
    }
  }
  for (const ResourceDomain &domain : domains) {
    std::set<std::string> visited;
    std::string currentDomainId = domain.id;
    while (!currentDomainId.empty()) {
      auto foundParent = domainParents.find(currentDomainId);
      if (foundParent == domainParents.end() ||
          !visited.insert(currentDomainId).second) {
        return failArch(error, "unknown parent or cyclic domain ownership");
      }
      currentDomainId = foundParent->second;
    }
  }
  auto validDomain = [&](llvm::StringRef id) {
    return id.empty() || domainParents.count(id.str()) > 0;
  };

  // 2. Validate resources and acyclic shared implications.
  std::set<std::string> seenResources;
  for (const HardwareResource &resource : resources) {
    const bool validKind =
        (resource.kind == "compute" || resource.kind == "communication" ||
         resource.kind == "shared");
    const bool validMode = (resource.allocationMode == "temporal" ||
                            tracksSpatialCapacity(resource.allocationMode));
    if (resource.id.empty() || !seenResources.insert(resource.id).second ||
        resource.capacity == 0 || !validDomain(resource.domain) || !validKind ||
        !validMode ||
        (resource.reconfigLatencyMs &&
         (!std::isfinite(*resource.reconfigLatencyMs) ||
          *resource.reconfigLatencyMs < 0.0))) {
      return failArch(error, "invalid resource '" + resource.id + "'");
    }
  }
  std::map<std::string, int> visitState;
  std::function<bool(const HardwareResource &)> checkAcyclic =
      [&](const HardwareResource &resource) {
        int &state = visitState[resource.id];
        if (state == 1) {
          return false;
        }
        if (state == 2) {
          return true;
        }
        state = 1;
        for (const auto &entry : resource.sharedResources) {
          const HardwareResource *target = findResource(entry.first);
          if (!target || entry.second == 0 || entry.second > target->capacity ||
              !checkAcyclic(*target)) {
            return false;
          }
        }
        state = 2;
        return true;
      };
  for (const HardwareResource &resource : resources) {
    if (!checkAcyclic(resource)) {
      return failArch(error, "invalid or cyclic shared_resources on '" +
                                 resource.id + "'");
    }
  }

  // 3. Validate memories and compute accessibility.
  if (memories.empty()) {
    return failArch(error, "at least one memory is required");
  }
  std::set<std::string> seenMemories;
  for (const HardwareMemory &memory : memories) {
    if (memory.getName().empty() ||
        !seenMemories.insert(memory.getName().str()).second ||
        memory.getAlignmentBytes() == 0 || !validDomain(memory.getDomain()) ||
        (memory.getCapacityBytes() && *memory.getCapacityBytes() == 0)) {
      return failArch(error, "invalid or duplicate memory '" +
                                 memory.getName().str() + "'");
    }
    if ((memory.getAccessCycles() &&
         (!std::isfinite(*memory.getAccessCycles()) ||
          *memory.getAccessCycles() < 0.0)) ||
        (memory.getBandwidth() && (!std::isfinite(*memory.getBandwidth()) ||
                                   *memory.getBandwidth() < 0.0)) ||
        (memory.getContentionPenaltyPerExtraPort() &&
         (!std::isfinite(*memory.getContentionPenaltyPerExtraPort()) ||
          *memory.getContentionPenaltyPerExtraPort() < 0.0))) {
      return failArch(error, "invalid numeric parameter on memory '" +
                                 memory.getName().str() + "'");
    }
    for (const auto &latencyEntry : memory.getComputeUnitAccessCycles()) {
      if (latencyEntry.getKey().empty() ||
          !std::isfinite(latencyEntry.getValue()) ||
          latencyEntry.getValue() < 0.0) {
        return failArch(error, "invalid accessor_latency_cycles on '" +
                                   memory.getName().str() + "'");
      }
    }
    if (!resources.empty()) {
      std::set<std::string> seenAccessors;
      for (const std::string &accessorId : memory.getAccessibleComputeUnits()) {
        const HardwareResource *accessor = findResource(accessorId);
        if (!accessor || accessor->kind != "compute" ||
            !seenAccessors.insert(accessorId).second) {
          return failArch(error, "unknown or duplicate compute accessor '" +
                                     accessorId + "' on '" +
                                     memory.getName().str() + "'");
        }
      }
    }
    std::set<uint32_t> seenPortCounts;
    for (uint32_t portCount : memory.getSupportedPortCounts()) {
      if (portCount == 0 || !seenPortCounts.insert(portCount).second) {
        return failArch(error, "invalid or duplicate supported_port_counts on '" +
                                   memory.getName().str() + "'");
      }
    }
    std::set<std::string> seenControllers;
    uint64_t totalConcurrencyChannels = 0;
    for (const MemoryController &controller : memory.getControllers()) {
      if (controller.id.empty() ||
          !seenControllers.insert(controller.id).second ||
          controller.bindingTag.empty() || controller.concurrencyChannels == 0 ||
          (controller.capacityBytes && *controller.capacityBytes == 0) ||
          !std::isfinite(controller.bandwidthBytesPerMs) ||
          controller.bandwidthBytesPerMs <= 0.0 ||
          !std::isfinite(controller.singlePortFloor) ||
          controller.singlePortFloor <= 0.0 ||
          controller.singlePortFloor > 1.0 ||
          !std::isfinite(controller.contentionPenaltyPerExtraPort) ||
          controller.contentionPenaltyPerExtraPort < 0.0 ||
          !std::isfinite(controller.minEfficiency) ||
          controller.minEfficiency <= 0.0 || controller.minEfficiency > 1.0) {
        return failArch(error, "invalid controller '" + controller.id +
                                   "' on memory '" + memory.getName().str() +
                                   "'");
      }
      totalConcurrencyChannels += controller.concurrencyChannels;
      if (totalConcurrencyChannels > std::numeric_limits<uint32_t>::max()) {
        return failArch(error, "total controller concurrency_channels exceeds "
                               "uint32_t range on memory '" +
                                   memory.getName().str() + "'");
      }
    }
  }

  // Every memory must be reachable by at least one compute unit — either
  // directly (via `accessible_resources` or a Compute <-> Memory edge) or
  // transitively through a Memory <-> Memory DMA/streaming staging path.
  if (!resources.empty()) {
    std::set<std::string> reachableMemories;
    std::vector<std::string> frontier;
    for (const HardwareMemory &memory : memories) {
      if (!memory.getAccessibleComputeUnits().empty()) {
        if (reachableMemories.insert(memory.getName().str()).second) {
          frontier.push_back(memory.getName().str());
        }
      }
    }
    std::map<std::string, std::vector<std::string>> memAdj;
    for (const HardwareChannel &channel : channels) {
      if (channel.isDirectMemoryAccessEdge()) {
        const std::string memId =
            channel.getSourceNodeKind() == GraphNodeKind::Memory
                ? channel.getSource().str()
                : channel.getTarget().str();
        if (seenMemories.count(memId) &&
            reachableMemories.insert(memId).second) {
          frontier.push_back(memId);
        }
      } else if (channel.getSourceNodeKind() == GraphNodeKind::Memory &&
                 channel.getTargetNodeKind() == GraphNodeKind::Memory) {
        const std::string src = channel.getSource().str();
        const std::string dst = channel.getTarget().str();
        if (seenMemories.count(src) && seenMemories.count(dst)) {
          memAdj[src].push_back(dst);
          memAdj[dst].push_back(src);
        }
      }
    }
    for (size_t head = 0; head < frontier.size(); ++head) {
      auto it = memAdj.find(frontier[head]);
      if (it == memAdj.end()) {
        continue;
      }
      for (const std::string &neighbor : it->second) {
        if (reachableMemories.insert(neighbor).second) {
          frontier.push_back(neighbor);
        }
      }
    }
    for (const HardwareMemory &memory : memories) {
      if (!reachableMemories.count(memory.getName().str())) {
        return failArch(error, "memory '" + memory.getName().str() +
                                   "' requires accessible_resources or a "
                                   "direct compute<->memory edge");
      }
    }
  }

  // 4. Validate channels/edges in the unified hardware topology graph.
  auto validateEndpoint = [&](GraphNodeKind nodeKind,
                              llvm::StringRef endpointId) -> bool {
    if (nodeKind == GraphNodeKind::Memory) {
      return findMemory(endpointId) != nullptr;
    }
    const HardwareResource *resource = findResource(endpointId);
    return resource != nullptr && resource->kind == "compute";
  };

  std::set<std::string> seenChannels;
  for (const HardwareChannel &channel : channels) {
    if (channel.getName().empty() ||
        !seenChannels.insert(channel.getName().str()).second ||
        !validDomain(channel.getDomain())) {
      return failArch(error, "invalid or duplicate channel '" +
                                 channel.getName().str() + "'");
    }
    const GraphNodeKind sourceKind = channel.getSourceNodeKind();
    const GraphNodeKind targetKind = channel.getTargetNodeKind();
    if (!resources.empty() || sourceKind == GraphNodeKind::Memory) {
      if (!validateEndpoint(sourceKind, channel.getSource())) {
        return failArch(error, "invalid channel source endpoint '" +
                                   channel.getSource().str() + "' on '" +
                                   channel.getName().str() + "'");
      }
    }
    if (!resources.empty() || targetKind == GraphNodeKind::Memory) {
      if (!validateEndpoint(targetKind, channel.getTarget())) {
        return failArch(error, "invalid channel target endpoint '" +
                                   channel.getTarget().str() + "' on '" +
                                   channel.getName().str() + "'");
      }
    }
    if (sourceKind == targetKind && channel.getSource() == channel.getTarget()) {
      const bool allowSelf =
          (channel.getCommunicationMode() == CommunicationMode::Cascade ||
           channel.getCommunicationMode() ==
               CommunicationMode::NeighborShared ||
           channel.getTransferMode() == TransferMode::Streaming);
      if (!allowSelf) {
        return failArch(error, "self-loop channel requires streaming/cascade "
                               "mode on '" +
                                   channel.getName().str() + "'");
      }
    }
    if (!channel.getResource().empty() ||
        (!resources.empty() && sourceKind == GraphNodeKind::Memory &&
         targetKind == GraphNodeKind::Memory)) {
      const HardwareResource *linkResource = findResource(channel.getResource());
      if (!linkResource || linkResource->kind != "communication") {
        return failArch(error, "invalid channel resource '" +
                                   channel.getResource().str() + "' on '" +
                                   channel.getName().str() + "'");
      }
    }
    if ((channel.getMaxBytes() &&
         *channel.getMaxBytes() < channel.getMinBytes()) ||
        (channel.getStartupLatency() &&
         (!std::isfinite(*channel.getStartupLatency()) ||
          *channel.getStartupLatency() < 0.0)) ||
        (channel.getBandwidth() && (!std::isfinite(*channel.getBandwidth()) ||
                                    *channel.getBandwidth() < 0.0)) ||
        (channel.getClockFreqMHz() &&
         (!std::isfinite(*channel.getClockFreqMHz()) ||
          *channel.getClockFreqMHz() <= 0.0)) ||
        channel.getMaxFanout() == 0 || channel.getRepeatCountMax() == 0 ||
        channel.getPortsPerChannel() == 0 ||
        !std::isfinite(channel.getInitiationIntervalMs()) ||
        channel.getInitiationIntervalMs() < 0.0) {
      return failArch(error, "invalid parameter on channel '" +
                                 channel.getName().str() + "'");
    }
    for (const auto &demand : channel.getStaticResourceDemands()) {
      const HardwareResource *target = findResource(demand.first);
      if (!target || demand.second == 0 ||
          (!tracksSpatialCapacity(target->allocationMode) &&
           demand.second > target->capacity)) {
        return failArch(error, "invalid static_resource_demands '" +
                                   demand.first + "' on '" +
                                   channel.getName().str() + "'");
      }
    }
  }
  return true;
}

bool TargetArchitecture::isMemoryAccessible(llvm::StringRef memoryId,
                                            llvm::StringRef resourceId) const {
  const HardwareMemory *memory = findMemory(memoryId);
  const HardwareResource *resource = findResource(resourceId);
  if (!memory || !resource || resource->kind != "compute" ||
      !resource->enabled) {
    return false;
  }
  if (llvm::is_contained(memory->getAccessibleComputeUnits(), resourceId)) {
    return true;
  }
  for (const HardwareChannel &channel : channels) {
    if (!channel.isDirectMemoryAccessEdge()) {
      continue;
    }
    if ((channel.getSourceNodeKind() == GraphNodeKind::Compute &&
         channel.getSource() == resourceId &&
         channel.getTarget() == memoryId) ||
        (channel.getTargetNodeKind() == GraphNodeKind::Compute &&
         channel.getTarget() == resourceId &&
         channel.getSource() == memoryId)) {
      return true;
    }
  }
  return false;
}

std::vector<MemoryAccessInfo>
TargetArchitecture::getAccessibleMemories(llvm::StringRef computeId) const {
  std::vector<MemoryAccessInfo> result;
  const HardwareResource *resource = findResource(computeId);
  if (!resource || resource->kind != "compute" || !resource->enabled) {
    return result;
  }

  std::set<std::string> seenMemories;
  // 1. Explicit Compute <-> Memory edges take precedence because they carry
  //    per-edge latency and bandwidth parameters.
  for (const HardwareChannel &channel : channels) {
    if (!channel.isDirectMemoryAccessEdge()) {
      continue;
    }
    llvm::StringRef memoryName;
    if (channel.getSourceNodeKind() == GraphNodeKind::Compute &&
        channel.getSource() == computeId) {
      memoryName = channel.getTarget();
    } else if (channel.getTargetNodeKind() == GraphNodeKind::Compute &&
               channel.getTarget() == computeId) {
      memoryName = channel.getSource();
    } else {
      continue;
    }
    const HardwareMemory *memory = findMemory(memoryName);
    if (!memory || !seenMemories.insert(memoryName.str()).second) {
      continue;
    }
    MemoryAccessInfo info;
    info.memoryName = memoryName.str();
    info.channelName = channel.getName().str();
    if (auto startup = channel.getStartupLatency()) {
      if (auto convertedCycles = convertTransferCost(
              TransferCost{*startup, channel.getTimeUnit()}, TimeUnit::Cycles,
              channel.getClockFreqMHz() ? channel.getClockFreqMHz()
                                        : clockFreqMHz)) {
        info.accessLatencyCycles = convertedCycles->value;
      }
    }
    if (!info.accessLatencyCycles) {
      info.accessLatencyCycles = memory->getAccessCyclesFor(computeId);
    }
    if (auto channelBandwidth = channel.getBandwidth();
        channelBandwidth && *channelBandwidth > 0.0) {
      double startupMs = 0.0;
      double bodyMs = 0.0;
      if (channel.estimateTransferMs(1, &startupMs, &bodyMs) && bodyMs > 0.0) {
        info.bandwidthBytesPerMs = 1.0 / bodyMs;
      }
    } else if (auto memoryBandwidth = memory->getBandwidth();
               memoryBandwidth && *memoryBandwidth > 0.0) {
      info.bandwidthBytesPerMs = *memoryBandwidth;
    }
    result.push_back(std::move(info));
  }

  // 2. Fall back to memories listing `computeId` in `accessibleComputeUnits`.
  for (const HardwareMemory &memory : memories) {
    if (!llvm::is_contained(memory.getAccessibleComputeUnits(), computeId) ||
        !seenMemories.insert(memory.getName().str()).second) {
      continue;
    }
    MemoryAccessInfo info;
    info.memoryName = memory.getName().str();
    info.accessLatencyCycles = memory.getAccessCyclesFor(computeId);
    info.bandwidthBytesPerMs = memory.getBandwidth();
    result.push_back(std::move(info));
  }
  return result;
}

// Breadth-first search over directed Memory -> Memory channels to find a
// minimum-hop transfer route from `sourceMemoryId` to `targetMemoryId`.
//
// Example: with channels "dram -> l2" (dma_in) and "l2 -> l1" (tile_load),
//   findMemoryPath("dram", "l1") returns ["dma_in", "tile_load"].
bool TargetArchitecture::findMemoryPath(llvm::StringRef sourceMemoryId,
                                        llvm::StringRef targetMemoryId,
                                        std::vector<std::string> &linkIds,
                                        std::string &error) const {
  linkIds.clear();
  if (!validate(error)) {
    return false;
  }
  if (!findMemory(sourceMemoryId) || !findMemory(targetMemoryId)) {
    return failArch(error, "unknown path endpoint");
  }
  std::queue<std::string> frontier;
  std::map<std::string, std::pair<std::string, std::string>> predecessors;
  frontier.push(sourceMemoryId.str());
  predecessors[sourceMemoryId.str()] = {"", ""};

  while (!frontier.empty()) {
    std::string currentMemory = frontier.front();
    frontier.pop();
    if (currentMemory == targetMemoryId) {
      for (std::string node = currentMemory; node != sourceMemoryId;
           node = predecessors.at(node).first) {
        linkIds.push_back(predecessors.at(node).second);
      }
      std::reverse(linkIds.begin(), linkIds.end());
      return true;
    }
    for (const HardwareChannel &channel : channels) {
      if (channel.getSourceNodeKind() == GraphNodeKind::Memory &&
          channel.getTargetNodeKind() == GraphNodeKind::Memory &&
          channel.getSource() == currentMemory &&
          !predecessors.count(channel.getTarget().str())) {
        predecessors[channel.getTarget().str()] = {currentMemory,
                                                   channel.getName().str()};
        frontier.push(channel.getTarget().str());
      }
    }
  }
  return failArch(error, "no transfer path from " + sourceMemoryId.str() +
                             " to " + targetMemoryId.str());
}

// Dijkstra shortest-latency routing over the unified hardware graph G_hw=(V,E).
// Nodes are keyed by (GraphNodeKind, nodeId) so identically named memory and
// compute resources remain strictly distinct and disabled compute nodes can
// never be traversed via a memory name collision.
bool TargetArchitecture::findMinLatencyPath(
    GraphNodeKind sourceKind, llvm::StringRef sourceNodeId,
    GraphNodeKind targetKind, llvm::StringRef targetNodeId,
    uint64_t payloadBytes, GraphPathResult &result, std::string &error,
    uint64_t streamTiles) const {
  result = {};
  if (!validate(error)) {
    return false;
  }
  auto isActiveTypedNode = [&](GraphNodeKind nodeKind,
                               llvm::StringRef nodeId) -> bool {
    if (nodeKind == GraphNodeKind::Memory) {
      return findMemory(nodeId) != nullptr;
    }
    const HardwareResource *resource = findResource(nodeId);
    return resource != nullptr && resource->kind == "compute" &&
           resource->enabled;
  };
  if (!isActiveTypedNode(sourceKind, sourceNodeId) ||
      !isActiveTypedNode(targetKind, targetNodeId)) {
    return failArch(error, "unknown or disabled graph path endpoint");
  }
  result.sourceNodeKind = sourceKind;
  result.targetNodeKind = targetKind;

  using NodeKey = std::pair<GraphNodeKind, std::string>;
  const NodeKey sourceKey{sourceKind, sourceNodeId.str()};
  const NodeKey targetKey{targetKind, targetNodeId.str()};
  if (sourceKey == targetKey) {
    return true;
  }

  using QueueEntry = std::pair<double, NodeKey>;
  std::priority_queue<QueueEntry, std::vector<QueueEntry>,
                      std::greater<QueueEntry>>
      frontier;
  std::map<NodeKey, double> bestLatencyByNode;
  std::map<NodeKey, std::pair<NodeKey, std::string>> predecessors;

  bestLatencyByNode[sourceKey] = 0.0;
  frontier.push({0.0, sourceKey});

  while (!frontier.empty()) {
    const auto [currentLatencyMs, currentNode] = frontier.top();
    frontier.pop();
    if (currentLatencyMs > bestLatencyByNode[currentNode]) {
      continue;
    }
    if (currentNode == targetKey) {
      result.totalLatencyMs = currentLatencyMs;
      for (NodeKey traceNode = currentNode; traceNode != sourceKey;
           traceNode = predecessors.at(traceNode).first) {
        result.channelIds.push_back(predecessors.at(traceNode).second);
      }
      std::reverse(result.channelIds.begin(), result.channelIds.end());
      return true;
    }
    for (const HardwareChannel &channel : channels) {
      if (channel.getSourceNodeKind() != currentNode.first ||
          channel.getSource() != currentNode.second) {
        continue;
      }
      const NodeKey nextNode{channel.getTargetNodeKind(),
                             channel.getTarget().str()};
      if (!isActiveTypedNode(nextNode.first, nextNode.second)) {
        continue;
      }
      if (payloadBytes < channel.getMinBytes() ||
          (channel.getMaxBytes() && payloadBytes > *channel.getMaxBytes())) {
        continue;
      }
      auto edgeLatencyMs = channel.estimateTransferMs(payloadBytes, nullptr,
                                                      nullptr, streamTiles);
      if (!edgeLatencyMs) {
        continue;
      }
      const double candidateLatencyMs = currentLatencyMs + *edgeLatencyMs;
      if (!std::isfinite(candidateLatencyMs)) {
        continue;
      }
      auto existing = bestLatencyByNode.find(nextNode);
      if (existing == bestLatencyByNode.end() ||
          candidateLatencyMs < existing->second) {
        bestLatencyByNode[nextNode] = candidateLatencyMs;
        predecessors[nextNode] = {currentNode, channel.getName().str()};
        frontier.push({candidateLatencyMs, nextNode});
      }
    }
  }
  result = {};
  return failArch(error, "no calibrated active graph path from '" +
                             sourceNodeId.str() + "' to '" +
                             targetNodeId.str() + "'");
}

bool TargetArchitecture::findMinLatencyPath(llvm::StringRef sourceNodeId,
                                            llvm::StringRef targetNodeId,
                                            uint64_t payloadBytes,
                                            GraphPathResult &result,
                                            std::string &error,
                                            uint64_t streamTiles) const {
  result = {};
  if (!validate(error)) {
    return false;
  }
  auto resolveNodeKind = [&](llvm::StringRef nodeId,
                             GraphNodeKind &resolvedKind) -> bool {
    const bool hasMemory = findMemory(nodeId) != nullptr;
    const HardwareResource *resource = findResource(nodeId);
    const bool hasCompute = resource != nullptr && resource->kind == "compute";
    if (hasMemory && hasCompute) {
      return failArch(error, "ambiguous graph path endpoint '" + nodeId.str() +
                                 "' matches both memory and compute; specify "
                                 "GraphNodeKind");
    }
    if (hasMemory) {
      resolvedKind = GraphNodeKind::Memory;
      return true;
    }
    if (hasCompute && resource->enabled) {
      resolvedKind = GraphNodeKind::Compute;
      return true;
    }
    return failArch(error, "unknown or disabled graph path endpoint");
  };

  GraphNodeKind sourceKind = GraphNodeKind::Memory;
  GraphNodeKind targetKind = GraphNodeKind::Memory;
  if (!resolveNodeKind(sourceNodeId, sourceKind) ||
      !resolveNodeKind(targetNodeId, targetKind)) {
    return false;
  }
  return findMinLatencyPath(sourceKind, sourceNodeId, targetKind, targetNodeId,
                            payloadBytes, result, error, streamTiles);
}

bool TargetArchitecture::checkStaticSpatialBudget(
    llvm::ArrayRef<std::map<std::string, uint64_t>> activeDemands,
    std::map<std::string, uint64_t> &usedSpatial, std::string &error) const {
  usedSpatial.clear();
  if (!validate(error)) {
    return false;
  }
  std::map<std::string, uint64_t> accumulated;
  if (!accumulateSpatialModeDemands(*this, activeDemands, "spatial_static",
                                    accumulated, error)) {
    return false;
  }
  usedSpatial = std::move(accumulated);
  return true;
}

bool TargetArchitecture::checkSpatialTemporalBudget(
    llvm::ArrayRef<std::vector<std::map<std::string, uint64_t>>> sliceDemands,
    std::map<std::string, uint64_t> &usedSpatial, std::string &error) const {
  usedSpatial.clear();
  if (!validate(error)) {
    return false;
  }
  for (const auto &demandsInSlice : sliceDemands) {
    std::map<std::string, uint64_t> sliceUsed;
    if (!accumulateSpatialModeDemands(*this, demandsInSlice, "spatial_temporal",
                                      sliceUsed, error)) {
      return false;
    }
    for (const auto &entry : sliceUsed) {
      uint64_t &peak = usedSpatial[entry.first];
      if (entry.second > peak) {
        peak = entry.second;
      }
    }
  }
  return true;
}
