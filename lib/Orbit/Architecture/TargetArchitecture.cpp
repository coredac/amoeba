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
#include <cstdint>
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
