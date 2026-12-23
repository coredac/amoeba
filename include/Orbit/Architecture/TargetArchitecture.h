//===- TargetArchitecture.h - Hardware memory and channel model -----------===//
//
// Defines the backend-agnostic target memory hierarchy (`HardwareMemory`),
// communication links (`HardwareChannel`), validated buffer placements
// (`BufferPlacement`), and container (`TargetArchitecture`) used to map
// DataflowGraph objects onto hardware.
//
//===----------------------------------------------------------------------===//

#ifndef AMOEBA_ORBIT_ARCHITECTURE_TARGET_ARCHITECTURE_H
#define AMOEBA_ORBIT_ARCHITECTURE_TARGET_ARCHITECTURE_H

#include "Orbit/Architecture/ResourceInterfaces.h"
#include "Orbit/Graph/DataflowGraph.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir::taskflow {

// Concrete MemoryResource representing one hardware memory level (e.g., on-chip
// SRAM, scratchpad, register file, or off-chip DRAM/system buffer).
class HardwareMemory final : public MemoryResource {
private:
  // Unique memory name within a TargetArchitecture (e.g., "ddr", "sram0").
  std::string name;
  // Architectural category label (e.g., "sram", "dram", "system-bo").
  std::string kind;
  // Total storage capacity in bytes, or nullopt if unbounded or unknown
  // (e.g., dynamically allocated host system buffers).
  std::optional<uint64_t> capacityBytes;
  // Required base-offset byte alignment for buffers placed in this memory
  // (e.g., 4 for 32-bit word alignment, 16/64 for DMA or vector alignment).
  uint64_t alignmentBytes = 1;
  // Optional read/write access latency in target clock cycles for a compute
  // unit accessing this memory (e.g., 1 cycle for local SRAM; nullopt if
  // unmodeled).
  std::optional<double> accessCycles;
  // Peak or calibrated memory bandwidth (nullopt if unknown).
  std::optional<double> bandwidth;
  // Names of compute tiles or cores (e.g., "tile_0", "npu.core") that can
  // directly read/write this memory without an extra transfer.
  llvm::SmallVector<std::string> accessibleComputeUnits;
  // Optional fine-grained bank and port topology (e.g., 8 banks x 16B on
  // AIE-ML L1, 16 banks on MemTile, or 4 physical channels on LPDDR4).
  std::optional<uint32_t> numBanks;
  std::optional<uint32_t> bankWidthBytes;
  std::optional<uint32_t> readPorts;
  std::optional<uint32_t> writePorts;
  std::optional<uint32_t> physicalChannels;
  std::optional<double> contentionPenaltyPerExtraPort;
  // Optional per-compute-unit access latency override in target clock cycles
  // (e.g., local tile = 0 cyc, N/S/E/W neighbor shared L1 = 1 cyc).
  llvm::StringMap<double> computeUnitAccessCycles;

public:
  HardwareMemory() = default;
  HardwareMemory(std::string name, std::string kind,
                 std::optional<uint64_t> capacityBytes = std::nullopt,
                 uint64_t alignmentBytes = 1)
      : name(std::move(name)), kind(std::move(kind)),
        capacityBytes(capacityBytes), alignmentBytes(alignmentBytes) {}

  llvm::StringRef getName() const override { return name; }
  llvm::StringRef getKind() const { return kind; }
  std::optional<uint64_t> getCapacityBytes() const override {
    return capacityBytes;
  }
  uint64_t getAlignmentBytes() const { return alignmentBytes; }
  std::optional<double> getAccessCycles() const override {
    return accessCycles;
  }
  std::optional<double> getBandwidth() const override { return bandwidth; }
  llvm::ArrayRef<std::string> getAccessibleComputeUnits() const {
    return accessibleComputeUnits;
  }
  std::optional<uint32_t> getNumBanks() const { return numBanks; }
  std::optional<uint32_t> getBankWidthBytes() const { return bankWidthBytes; }
  std::optional<uint32_t> getReadPorts() const { return readPorts; }
  std::optional<uint32_t> getWritePorts() const { return writePorts; }
  std::optional<uint32_t> getPhysicalChannels() const {
    return physicalChannels;
  }
  std::optional<double> getContentionPenaltyPerExtraPort() const {
    return contentionPenaltyPerExtraPort;
  }
  std::optional<double> getAccessCyclesFor(llvm::StringRef unitName) const {
    auto it = computeUnitAccessCycles.find(unitName);
    if (it != computeUnitAccessCycles.end())
      return it->second;
    return accessCycles;
  }
  const llvm::StringMap<double> &getComputeUnitAccessCycles() const {
    return computeUnitAccessCycles;
  }

  HardwareMemory &setName(std::string value) {
    name = std::move(value);
    return *this;
  }
  HardwareMemory &setKind(std::string value) {
    kind = std::move(value);
    return *this;
  }
  HardwareMemory &setCapacityBytes(std::optional<uint64_t> value) {
    capacityBytes = value;
    return *this;
  }
  HardwareMemory &setAlignmentBytes(uint64_t value) {
    alignmentBytes = value;
    return *this;
  }
  HardwareMemory &setAccessCycles(std::optional<double> value) {
    accessCycles = value;
    return *this;
  }
  HardwareMemory &setBandwidth(std::optional<double> value) {
    bandwidth = value;
    return *this;
  }
  HardwareMemory &addAccessibleComputeUnit(std::string unitName) {
    accessibleComputeUnits.push_back(std::move(unitName));
    return *this;
  }
  HardwareMemory &
  setAccessibleComputeUnits(llvm::SmallVector<std::string> units) {
    accessibleComputeUnits = std::move(units);
    return *this;
  }
  HardwareMemory &setNumBanks(std::optional<uint32_t> value) {
    numBanks = value;
    return *this;
  }
  HardwareMemory &setBankWidthBytes(std::optional<uint32_t> value) {
    bankWidthBytes = value;
    return *this;
  }
  HardwareMemory &setReadPorts(std::optional<uint32_t> value) {
    readPorts = value;
    return *this;
  }
  HardwareMemory &setWritePorts(std::optional<uint32_t> value) {
    writePorts = value;
    return *this;
  }
  HardwareMemory &setPhysicalChannels(std::optional<uint32_t> value) {
    physicalChannels = value;
    return *this;
  }
  HardwareMemory &
  setContentionPenaltyPerExtraPort(std::optional<double> value) {
    contentionPenaltyPerExtraPort = value;
    return *this;
  }
  HardwareMemory &setComputeUnitAccessCycles(llvm::StringRef unitName,
                                             double cycles) {
    computeUnitAccessCycles[unitName] = cycles;
    return *this;
  }
};

// Specifies the on-chip / inter-memory communication primitive supported by a
// HardwareChannel (e.g., AIE-ML stream broadcast, packet-switched multicast,
// 512-bit accumulator cascade, or direct neighbor shared-memory access).
enum class CommunicationMode : uint8_t {
  Unicast,
  Broadcast,
  PacketMulticast,
  Cascade,
  NeighborShared,
};

// Specifies how a HardwareChannel's `source` and `target` endpoint names are
// matched against HardwareMemory instances:
// - Memory: endpoints directly name memories (e.g., DMA link "ddr" -> "l1").
// - ComputeUnit: endpoints name compute tiles/cores (e.g., NoC link
//   "tile_0" -> "tile_1"), matching any memory attached to that compute unit.
enum class ChannelEndpointKind { Memory, ComputeUnit };

// Concrete CommunicationChannel representing a directed interconnect link,
// DMA engine, or inter-card link.
class HardwareChannel final : public CommunicationChannel {
private:
  // Unique channel name within a TargetArchitecture (e.g., "dma_ddr_to_l1").
  std::string name;
  // Interconnect or transfer engine category (e.g., "dma", "noc").
  std::string kind;
  // Source endpoint name (interpreted according to `endpointKind`).
  std::string source;
  // Target endpoint name (interpreted according to `endpointKind`).
  std::string target;
  // Whether `source`/`target` name Memory instances or ComputeUnit instances.
  ChannelEndpointKind endpointKind = ChannelEndpointKind::Memory;
  // Minimum payload size in bytes accepted by one transfer on this channel.
  uint64_t minBytes = 0;
  // Optional maximum payload size in bytes accepted by one transfer.
  std::optional<uint64_t> maxBytes;
  // Fixed transfer setup/startup overhead in `timeUnit` (0 if unset).
  std::optional<double> startupLatency;
  // Sustained transfer bandwidth in bytes per `timeUnit` (nullopt if unknown).
  std::optional<double> bandwidth;
  // Time unit for `startupLatency` and `bandwidth`.
  TimeUnit timeUnit = TimeUnit::Cycles;
  // Optional clock frequency in MHz for Cycles <-> wall-clock conversion.
  // Inherited from TargetArchitecture::clockFreqMHz on `addChannel()` if unset.
  std::optional<double> clockFreqMHz;
  // On-chip communication primitive, multicast fanout, and DMA relayout/repeat
  // capabilities imported from the target architecture description.
  CommunicationMode commMode = CommunicationMode::Unicast;
  uint32_t maxFanout = 1;
  bool supportsInFlightRelayout = false;
  uint32_t repeatCountMax = 1;
  std::optional<uint32_t> maxDims;
  std::optional<uint64_t> maxStrideBytes;

public:
  HardwareChannel() = default;
  HardwareChannel(std::string name, std::string kind, std::string source,
                  std::string target,
                  ChannelEndpointKind endpointKind =
                      ChannelEndpointKind::Memory)
      : name(std::move(name)), kind(std::move(kind)), source(std::move(source)),
        target(std::move(target)), endpointKind(endpointKind) {}

  llvm::StringRef getName() const override { return name; }
  llvm::StringRef getKind() const { return kind; }
  llvm::StringRef getSource() const { return source; }
  llvm::StringRef getTarget() const { return target; }
  ChannelEndpointKind getEndpointKind() const { return endpointKind; }
  uint64_t getMinBytes() const { return minBytes; }
  std::optional<uint64_t> getMaxBytes() const { return maxBytes; }
  std::optional<double> getStartupLatency() const { return startupLatency; }
  std::optional<double> getBandwidth() const override { return bandwidth; }
  TimeUnit getTimeUnit() const override { return timeUnit; }
  std::optional<double> getClockFreqMHz() const override {
    return clockFreqMHz;
  }
  CommunicationMode getCommunicationMode() const { return commMode; }
  uint32_t getMaxFanout() const { return maxFanout; }
  bool getSupportsInFlightRelayout() const { return supportsInFlightRelayout; }
  uint32_t getRepeatCountMax() const { return repeatCountMax; }
  std::optional<uint32_t> getMaxDims() const { return maxDims; }
  std::optional<uint64_t> getMaxStrideBytes() const { return maxStrideBytes; }

  HardwareChannel &setName(std::string value) {
    name = std::move(value);
    return *this;
  }
  HardwareChannel &setKind(std::string value) {
    kind = std::move(value);
    return *this;
  }
  HardwareChannel &setSource(std::string value) {
    source = std::move(value);
    return *this;
  }
  HardwareChannel &setTarget(std::string value) {
    target = std::move(value);
    return *this;
  }
  HardwareChannel &setEndpointKind(ChannelEndpointKind value) {
    endpointKind = value;
    return *this;
  }
  HardwareChannel &setMinBytes(uint64_t value) {
    minBytes = value;
    return *this;
  }
  HardwareChannel &setMaxBytes(std::optional<uint64_t> value) {
    maxBytes = value;
    return *this;
  }
  HardwareChannel &setStartupLatency(std::optional<double> value) {
    startupLatency = value;
    return *this;
  }
  HardwareChannel &setBandwidth(std::optional<double> value) {
    bandwidth = value;
    return *this;
  }
  HardwareChannel &setTimeUnit(TimeUnit value) {
    timeUnit = value;
    return *this;
  }
  HardwareChannel &setClockFreqMHz(std::optional<double> value) {
    clockFreqMHz = value;
    return *this;
  }
  HardwareChannel &setCommunicationMode(CommunicationMode value) {
    commMode = value;
    return *this;
  }
  HardwareChannel &setMaxFanout(uint32_t value) {
    maxFanout = value;
    return *this;
  }
  HardwareChannel &setSupportsInFlightRelayout(bool value) {
    supportsInFlightRelayout = value;
    return *this;
  }
  HardwareChannel &setRepeatCountMax(uint32_t value) {
    repeatCountMax = value;
    return *this;
  }
  HardwareChannel &setMaxDims(std::optional<uint32_t> value) {
    maxDims = value;
    return *this;
  }
  HardwareChannel &setMaxStrideBytes(std::optional<uint64_t> value) {
    maxStrideBytes = value;
    return *this;
  }

  // Computes `startupLatency + bytes / bandwidth` in native `timeUnit` (or
  // converts to `targetUnit`). Prints an error to llvm::errs() and returns
  // nullopt on invalid parameters or missing clock frequency.
  std::optional<TransferCost> estimateTransferCost(
      uint64_t bytes,
      std::optional<TimeUnit> targetUnit = std::nullopt) const override;

  // Legacy cycle-only estimator required by DataflowGraph; prints an error and
  // returns nullopt if bandwidth or clock frequency is missing.
  std::optional<double> estimateTransferCycles(uint64_t bytes) const override;
};

// Validated placement of one TaskData object at a byte offset in a memory.
// Instances are created exclusively by `TargetArchitecture::placeData()`,
// guaranteeing alignment, overflow, and capacity checks have already passed.
// Uses a stable memory index instead of a raw pointer so placements stay valid
// when more memories are added.
class BufferPlacement {
private:
  friend class TargetArchitecture;

  // Non-owning pointer to the placed TaskData entry inside a DataflowGraph.
  const TaskData *data = nullptr;
  // Index into TargetArchitecture::getMemories() identifying the host memory.
  uint32_t memoryIndex = kInvalidMemoryIndex;
  // Byte offset of the buffer base address within the target memory.
  uint64_t offsetBytes = 0;
  // Total byte footprint occupied by `data` starting at `offsetBytes`.
  uint64_t sizeBytes = 0;

  BufferPlacement(const TaskData *data, uint32_t memoryIndex,
                  uint64_t offsetBytes, uint64_t sizeBytes)
      : data(data), memoryIndex(memoryIndex), offsetBytes(offsetBytes),
        sizeBytes(sizeBytes) {}

public:
  static constexpr uint32_t kInvalidMemoryIndex = UINT32_MAX;

  BufferPlacement() = default;

  const TaskData *getData() const { return data; }
  uint32_t getMemoryIndex() const { return memoryIndex; }
  uint64_t getOffsetBytes() const { return offsetBytes; }
  uint64_t getSizeBytes() const { return sizeBytes; }
};

// Container of hardware memories and communication channels for a target
// accelerator. Provides O(1) lookup, data placement, coexistence overlap
// checking, and transfer validation against a DataflowGraph.
class TargetArchitecture {
private:
  // Human-readable target architecture name (e.g., "NeuraMultiCgra", "AIE2").
  std::string name;
  // Optional default clock frequency in MHz (e.g., 1000.0 for a 1 GHz CGRA or
  // AIE array), automatically inherited by channels added without their own.
  std::optional<double> clockFreqMHz;
  // Optional 2D spatial array dimensions (e.g., 38 cols x 8 rows on VEK280).
  std::optional<uint32_t> arrayCols;
  std::optional<uint32_t> arrayRows;
  std::vector<HardwareMemory> memories;
  std::vector<HardwareChannel> channels;
  llvm::StringMap<uint32_t> memoryIndexByName;
  llvm::StringMap<uint32_t> channelIndexByName;

public:
  TargetArchitecture() = default;
  explicit TargetArchitecture(
      std::string name, std::optional<double> clockFreqMHz = std::nullopt)
      : name(std::move(name)), clockFreqMHz(clockFreqMHz) {}

  llvm::StringRef getName() const { return name; }
  std::optional<double> getClockFreqMHz() const { return clockFreqMHz; }
  std::optional<uint32_t> getArrayCols() const { return arrayCols; }
  std::optional<uint32_t> getArrayRows() const { return arrayRows; }
  llvm::ArrayRef<HardwareMemory> getMemories() const { return memories; }
  llvm::ArrayRef<HardwareChannel> getChannels() const { return channels; }

  TargetArchitecture &setName(std::string value) {
    name = std::move(value);
    return *this;
  }
  TargetArchitecture &setClockFreqMHz(std::optional<double> value) {
    clockFreqMHz = value;
    return *this;
  }
  TargetArchitecture &setArrayShape(std::optional<uint32_t> cols,
                                    std::optional<uint32_t> rows) {
    arrayCols = cols;
    arrayRows = rows;
    return *this;
  }

  uint32_t addMemory(HardwareMemory memory);
  uint32_t addChannel(HardwareChannel channel);

  std::optional<uint32_t> findMemoryIndex(llvm::StringRef name) const;
  std::optional<uint32_t> findChannelIndex(llvm::StringRef name) const;

  const HardwareMemory *getMemory(uint32_t index) const {
    return index < memories.size() ? &memories[index] : nullptr;
  }
  const HardwareChannel *getChannel(uint32_t index) const {
    return index < channels.size() ? &channels[index] : nullptr;
  }

  const HardwareMemory *findMemory(llvm::StringRef name) const;
  const HardwareChannel *findChannel(llvm::StringRef name) const;

  // Assigns `data` to `memoryName` at `offsetBytes` after checking static size,
  // alignment, overflow, and memory capacity.
  bool placeData(const TaskData &data, llvm::StringRef memoryName,
                 uint64_t offsetBytes, BufferPlacement &out,
                 std::string &error) const;

  // Verifies in O(B log B) that simultaneously live `buffers` do not overlap in
  // the same memory (including memories with unknown capacity).
  bool verifyCoexistingBuffers(llvm::ArrayRef<BufferPlacement> buffers,
                               std::string &error) const;

  // Verifies that `channel` legally connects `source` to `target` for the same
  // DataflowGraph payload and supports its byte size.
  bool verifyTransfer(const BufferPlacement &source,
                      const BufferPlacement &target,
                      const HardwareChannel &channel, std::string &error) const;

  // Verifies a 1-to-N broadcast/multicast transfer from `source` to `targets`
  // over `channel`, checking CommunicationMode, maxFanout, and per-target legality.
  bool verifyBroadcastTransfer(const BufferPlacement &source,
                               llvm::ArrayRef<BufferPlacement> targets,
                               const HardwareChannel &channel,
                               std::string &error) const;

  // Prints a stable summary of memories and channels.
  void print(llvm::raw_ostream &os) const;
};

} // namespace mlir::taskflow

#endif // AMOEBA_ORBIT_ARCHITECTURE_TARGET_ARCHITECTURE_H
