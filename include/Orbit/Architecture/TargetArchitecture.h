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
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir::taskflow {

// Returns true for resource allocation modes whose spatial capacity demands
// sum across active tasks:
// - "spatial_static": permanently occupied across the entire schedule.
// - "spatial_temporal": summed concurrently within a time slice and reused
//   temporally across slices.
// Returns false for "temporal", which time-multiplexes sequentially without
// spatial capacity summation.
inline bool tracksSpatialCapacity(llvm::StringRef mode) {
  return mode == "spatial_static" || mode == "spatial_temporal";
}

// Hierarchical hardware ownership domain with optional spatial coordinates.
//
// Example (3-level chip -> array -> tile hierarchy):
//   {"id": "soc",      "parent": "",      "kind": "device"}
//   {"id": "array",    "parent": "soc",   "kind": "spatial_array"}
//   {"id": "tile_0_1", "parent": "array", "kind": "tile",
//    "coordinates": {"col": 0, "row": 1}}
struct ResourceDomain {
  // Unique domain identifier within TargetArchitecture.
  std::string id;
  // Parent domain id, or empty for a root domain (must form a DAG/forest).
  std::string parent;
  // Domain category (e.g., "device", "spatial_array", "fabric", "tile").
  std::string kind;
  // Optional target-defined integer coordinates (e.g., {"col": 0, "row": 1}).
  std::map<std::string, int64_t> coordinates;
};

// Declarative hardware resource (compute engine, DMA/link resource, or shared
// spatial budget) with transitive shared-resource implications.
//
// Example (spatial resource with transitive implications):
//   A "compute_tile" resource (capacity=32, allocationMode="spatial_temporal")
//   may declare sharedResources={"shared_ports": 2}. Reserving 8 compute tiles
//   in one slice automatically reserves 8 * 2 = 16 units of "shared_ports" via
//   checkSpatialTemporalBudget().
struct HardwareResource {
  // Unique resource identifier (e.g., "compute_array", "dma_link",
  // "shared_ports").
  std::string id;
  // Category: "compute", "communication", or "shared".
  std::string kind;
  // Total available units of this resource (must be >= 1).
  uint64_t capacity = 0;
  // Optional owner ResourceDomain id.
  std::string domain;
  // Implied resource consumption per unit reserved: {targetResourceId: multiplier}.
  std::map<std::string, uint64_t> sharedResources;
  // Allocation policy:
  // - "temporal": shared across time (sequential tasks do not sum usage).
  // - "spatial_static": permanently occupied across the entire schedule
  //   (e.g., dedicated hardware engines or fixed interconnect ports).
  // - "spatial_temporal": summed across tasks co-executing in the same slice
  //   and reused temporally across slices (e.g., active cores in one partition).
  std::string allocationMode = "temporal";
  // Whether this hardware node is active and routable (false models masked or
  // faulty tiles or compute nodes in sparse spatial arrays).
  bool enabled = true;
  // Optional hardware reconfiguration or context-switch latency in milliseconds
  // (e.g., context switch, partial reconfiguration, or array reload).
  std::optional<double> reconfigLatencyMs;
  // Extensible per-node capability descriptor (JSON object) consumed by
  // pluggable node cost models:
  // - Learned/ML cost model: {"cost_model": "custom_ml_model",
  //   "array_rows": 4, "array_cols": 4, "num_registers": 32}
  // - Analytical model (e.g., matrix/vector core): {"isa_primitives": {...},
  //   "vector_lane_bits": 512, "program_mem_bytes": 16384}
  std::optional<llvm::json::Value> capabilities;
};

// Declarative physical off-chip memory controller (e.g., DRAM or HBM channel
// group) with atomic (id, bindingTag, bankId) backend binding, port
// reachability, concurrency channels, and contention parameters.
struct MemoryController {
  std::string id;
  std::string bindingTag;
  std::optional<uint32_t> bankId;
  std::optional<uint64_t> capacityBytes;
  uint32_t reachablePorts = 0;
  uint32_t concurrencyChannels = 1;
  double bandwidthBytesPerMs = 0.0;
  double singlePortFloor = 0.5;
  double contentionPenaltyPerExtraPort = 0.0;
  double minEfficiency = 0.2;
  bool auxTrafficAllowed = true;
  // True when host processor accesses to this controller are cache-coherent.
  bool hostCacheable = false;
};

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
  // Optional owner domain within the hardware resource hierarchy.
  std::string domain;
  // Optional multi-controller off-chip memory topology.
  std::vector<uint32_t> supportedPortCounts;
  bool sharedBandwidth = false;
  std::vector<MemoryController> controllers;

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
    if (!controllers.empty()) {
      uint64_t total = 0;
      for (const MemoryController &controller : controllers) {
        total += std::max<uint32_t>(1, controller.concurrencyChannels);
      }
      return static_cast<uint32_t>(
          std::min<uint64_t>(total, std::numeric_limits<uint32_t>::max()));
    }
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
  llvm::StringRef getDomain() const { return domain; }
  llvm::ArrayRef<uint32_t> getSupportedPortCounts() const {
    return supportedPortCounts;
  }
  bool getSharedBandwidth() const { return sharedBandwidth; }
  llvm::ArrayRef<MemoryController> getControllers() const {
    return controllers;
  }
  std::vector<MemoryController> &getMutableControllers() { return controllers; }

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
  HardwareMemory &setDomain(std::string value) {
    domain = std::move(value);
    return *this;
  }
  HardwareMemory &setSupportedPortCounts(std::vector<uint32_t> value) {
    supportedPortCounts = std::move(value);
    return *this;
  }
  HardwareMemory &setSharedBandwidth(bool value) {
    sharedBandwidth = value;
    return *this;
  }
  HardwareMemory &addController(MemoryController controller) {
    controllers.push_back(std::move(controller));
    return *this;
  }
  HardwareMemory &setControllers(std::vector<MemoryController> value) {
    controllers = std::move(value);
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

// Specifies whether a channel operates as a discrete DMA transfer or a
// pipelined on-chip streaming link:
// - Dma: transfer time is `startup + bytes / bandwidth`.
// - Streaming: pipelined tiles overlap; body time is
//   `max((streamTiles - 1) * initiationIntervalMs, bytes / bandwidth)`.
enum class TransferMode : uint8_t {
  Dma,
  Streaming,
};

// Node kind for each endpoint of a directed HardwareChannel in the hardware
// topology graph G_hw = (V, E):
// - Memory  -> Memory : DMA or streaming transfer between two memories.
// - Compute -> Compute: inter-node / inter-tile / cascade / NoC link.
// - Compute -> Memory or Memory -> Compute: direct load/store memory access
//   edge carrying per-edge latency and bandwidth (unifies local SRAM, shared
//   memory groups, neighbor-shared banks, and boundary memory ports).
enum class GraphNodeKind : uint8_t {
  Memory,
  Compute,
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
  uint32_t portsPerChannel = 1;
  std::optional<uint32_t> maxDims;
  std::optional<uint64_t> maxStrideBytes;
  // Optional per-endpoint node kinds for heterogeneous graph edges
  // (Compute <-> Memory). When unset, both endpoints inherit `endpointKind`.
  std::optional<GraphNodeKind> sourceNodeKind;
  std::optional<GraphNodeKind> targetNodeKind;
  // Streaming pipeline and spatial resource metadata for heterogeneous search.
  TransferMode transferMode = TransferMode::Dma;
  double initiationIntervalMs = 0.0;
  uint64_t fifoDepthBytes = 0;
  std::string resource;
  std::string domain;
  std::map<std::string, uint64_t> staticResourceDemands;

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
  GraphNodeKind getSourceNodeKind() const {
    if (sourceNodeKind) {
      return *sourceNodeKind;
    }
    return endpointKind == ChannelEndpointKind::ComputeUnit
               ? GraphNodeKind::Compute
               : GraphNodeKind::Memory;
  }
  GraphNodeKind getTargetNodeKind() const {
    if (targetNodeKind) {
      return *targetNodeKind;
    }
    return endpointKind == ChannelEndpointKind::ComputeUnit
               ? GraphNodeKind::Compute
               : GraphNodeKind::Memory;
  }
  bool isDirectMemoryAccessEdge() const {
    return getSourceNodeKind() != getTargetNodeKind();
  }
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
  uint32_t getPortsPerChannel() const { return portsPerChannel; }
  std::optional<uint32_t> getMaxDims() const { return maxDims; }
  std::optional<uint64_t> getMaxStrideBytes() const { return maxStrideBytes; }
  TransferMode getTransferMode() const { return transferMode; }
  double getInitiationIntervalMs() const { return initiationIntervalMs; }
  uint64_t getFifoDepthBytes() const { return fifoDepthBytes; }
  llvm::StringRef getResource() const { return resource; }
  llvm::StringRef getDomain() const { return domain; }
  const std::map<std::string, uint64_t> &getStaticResourceDemands() const {
    return staticResourceDemands;
  }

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
    sourceNodeKind.reset();
    targetNodeKind.reset();
    return *this;
  }
  HardwareChannel &setEndpointNodeKinds(GraphNodeKind sourceKind,
                                        GraphNodeKind targetKind) {
    sourceNodeKind = sourceKind;
    targetNodeKind = targetKind;
    if (sourceKind == GraphNodeKind::Compute &&
        targetKind == GraphNodeKind::Compute) {
      endpointKind = ChannelEndpointKind::ComputeUnit;
    } else if (sourceKind == GraphNodeKind::Memory &&
               targetKind == GraphNodeKind::Memory) {
      endpointKind = ChannelEndpointKind::Memory;
    }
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
  HardwareChannel &setPortsPerChannel(uint32_t value) {
    portsPerChannel = value;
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
  HardwareChannel &setTransferMode(TransferMode value) {
    transferMode = value;
    return *this;
  }
  HardwareChannel &setInitiationIntervalMs(double value) {
    initiationIntervalMs = value;
    return *this;
  }
  HardwareChannel &setFifoDepthBytes(uint64_t value) {
    fifoDepthBytes = value;
    return *this;
  }
  HardwareChannel &setResource(std::string value) {
    resource = std::move(value);
    return *this;
  }
  HardwareChannel &setDomain(std::string value) {
    domain = std::move(value);
    return *this;
  }
  HardwareChannel &
  setStaticResourceDemands(std::map<std::string, uint64_t> value) {
    staticResourceDemands = std::move(value);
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

  // Streaming-aware wall-clock transfer estimator in milliseconds.
  // For TransferMode::Dma, returns `startupMs + bytes / bandwidth`.
  // For TransferMode::Streaming with `streamTiles > 1`, returns
  // `startupMs + max((streamTiles - 1) * initiationIntervalMs, bwMs)`.
  std::optional<double>
  estimateTransferMs(uint64_t bytes, double *outStartupMs = nullptr,
                     double *outBodyMs = nullptr, uint64_t streamTiles = 1,
                     std::string *error = nullptr) const;

  // Verifies payload bounds [minBytes, maxBytes], dimensionality (<= maxDims),
  // and maximum stride (<= maxStrideBytes) for a DMA transfer on this channel.
  bool checkDmaCapability(uint32_t dims, uint64_t maxStrideBytes,
                          uint64_t payloadBytes, std::string &error) const;
};

// Summary of one direct memory access path available to a compute node in G_hw
// (sourced either from an explicit Compute <-> Memory HardwareChannel edge or
// from HardwareMemory::accessibleComputeUnits).
struct MemoryAccessInfo {
  // Accessible HardwareMemory name.
  std::string memoryName;
  // Direct edge name in `channels[]`, or empty if declared via memory accessors.
  std::string channelName;
  // Access latency in clock cycles (if known/convertible).
  std::optional<double> accessLatencyCycles;
  // Direct access bandwidth in bytes/ms (if calibrated on the edge or memory).
  std::optional<double> bandwidthBytesPerMs;
};

// Minimum-latency route found across the unified hardware graph G_hw = (V, E).
struct GraphPathResult {
  // Resolved node kinds of the path endpoints.
  GraphNodeKind sourceNodeKind = GraphNodeKind::Memory;
  GraphNodeKind targetNodeKind = GraphNodeKind::Memory;
  // Ordered sequence of HardwareChannel names along the route.
  std::vector<std::string> channelIds;
  // Sum of per-hop estimateTransferMs() latencies along `channelIds`.
  double totalLatencyMs = 0.0;
};

// Derived coarse-grained summary aggregated over all resources and memories
// owned by `domainId` or any descendant domain in the physical topology graph.
struct DomainSubtreeSummary {
  std::string domainId;
  uint64_t computeResourceCount = 0;
  uint64_t totalComputeCapacity = 0;
  uint64_t communicationResourceCount = 0;
  uint64_t memoryNodeCount = 0;
  // Sum of memory capacities across the subtree, or nullopt if empty, if any
  // memory in the subtree is unbounded, or if summation overflows uint64_t.
  std::optional<uint64_t> totalMemoryCapacityBytes;
  // Minimum single-node capacity among bounded memories in the subtree.
  std::optional<uint64_t> minMemoryCapacityBytes;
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
  std::vector<ResourceDomain> domains;
  std::vector<HardwareResource> resources;
  llvm::StringMap<uint32_t> domainIndexById;
  llvm::StringMap<uint32_t> resourceIndexById;
  std::optional<llvm::json::Value> computeCapabilities;
  std::optional<llvm::json::Value> layoutProfileJson;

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
  llvm::ArrayRef<ResourceDomain> getDomains() const { return domains; }
  llvm::ArrayRef<HardwareResource> getResources() const { return resources; }
  const std::optional<llvm::json::Value> &getComputeCapabilities() const {
    return computeCapabilities;
  }
  const std::optional<llvm::json::Value> &getLayoutProfileJson() const {
    return layoutProfileJson;
  }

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
  TargetArchitecture &
  setComputeCapabilities(std::optional<llvm::json::Value> value) {
    computeCapabilities = std::move(value);
    return *this;
  }
  TargetArchitecture &
  setLayoutProfileJson(std::optional<llvm::json::Value> value) {
    layoutProfileJson = std::move(value);
    return *this;
  }

  uint32_t addDomain(ResourceDomain domain);
  uint32_t addResource(HardwareResource resource);
  uint32_t addMemory(HardwareMemory memory);
  uint32_t addChannel(HardwareChannel channel);

  std::optional<uint32_t> findDomainIndex(llvm::StringRef id) const;
  std::optional<uint32_t> findResourceIndex(llvm::StringRef id) const;
  std::optional<uint32_t> findMemoryIndex(llvm::StringRef name) const;
  std::optional<uint32_t> findChannelIndex(llvm::StringRef name) const;

  const ResourceDomain *getDomain(uint32_t index) const {
    return index < domains.size() ? &domains[index] : nullptr;
  }
  const HardwareResource *getResource(uint32_t index) const {
    return index < resources.size() ? &resources[index] : nullptr;
  }
  const HardwareMemory *getMemory(uint32_t index) const {
    return index < memories.size() ? &memories[index] : nullptr;
  }
  const HardwareChannel *getChannel(uint32_t index) const {
    return index < channels.size() ? &channels[index] : nullptr;
  }

  const ResourceDomain *findDomain(llvm::StringRef id) const;
  const HardwareResource *findResource(llvm::StringRef id) const;
  const HardwareMemory *findMemory(llvm::StringRef name) const;
  const HardwareChannel *findChannel(llvm::StringRef name) const;

  // Returns true if `descendant` equals `ancestor` or walks up to `ancestor`
  // through ResourceDomain::parent links (e.g., domainContains("soc", "tile_0")).
  bool domainContains(llvm::StringRef ancestor,
                      llvm::StringRef descendant) const;
  // Returns the declared owner domain id of `resourceId`, or nullopt if unset.
  std::optional<llvm::StringRef> resourceOwner(llvm::StringRef resourceId) const;
  // Returns all domains matching `coordinates` (optionally filtered to direct
  // children of `parentDomainId` when non-empty).
  std::vector<const ResourceDomain *> findDomainsAtCoordinate(
      llvm::StringRef parentDomainId,
      const std::map<std::string, int64_t> &coordinates) const;
  // Returns all resources owned by `ancestorDomainId` or its descendants
  // (optionally filtered by `kindFilter`, e.g., "compute" or "communication").
  std::vector<const HardwareResource *>
  findResourcesInDomain(llvm::StringRef ancestorDomainId,
                        llvm::StringRef kindFilter = "") const;
  // Returns all memories owned by `ancestorDomainId` or its descendants.
  std::vector<const HardwareMemory *>
  findMemoriesInDomain(llvm::StringRef ancestorDomainId) const;
  // Auto-aggregates a coarse-grained summary over the physical nodes owned by
  // `ancestorDomainId` or any descendant domain.
  DomainSubtreeSummary
  summarizeDomainSubtree(llvm::StringRef ancestorDomainId) const;

  // Fail-closed validation of domains (acyclic), resources (valid kinds, modes,
  // acyclic shared_resources), memories, and channels.
  bool validate(std::string &error) const;

  // Returns true if enabled compute resource `resourceId` can directly access
  // `memoryId` (either via an explicit Compute <-> Memory graph edge or via
  // HardwareMemory::accessibleComputeUnits).
  bool isMemoryAccessible(llvm::StringRef memoryId,
                          llvm::StringRef resourceId) const;

  // Returns every HardwareMemory directly accessible by enabled compute node
  // `computeId`, along with resolved access latency and bandwidth.
  std::vector<MemoryAccessInfo>
  getAccessibleMemories(llvm::StringRef computeId) const;

  // Finds a shortest-hop sequence of Memory -> Memory channels from
  // `sourceMemoryId` to `targetMemoryId` via BFS (e.g., "dram" -> "l2" -> "l1").
  // Empty `linkIds` when source == target.
  bool findMemoryPath(llvm::StringRef sourceMemoryId,
                      llvm::StringRef targetMemoryId,
                      std::vector<std::string> &linkIds,
                      std::string &error) const;

  // Finds a minimum-latency directed path between two explicitly typed active
  // nodes (`sourceKind`, `sourceNodeId`) -> (`targetKind`, `targetNodeId`) in
  // the unified hardware graph G_hw = (V, E) via Dijkstra's algorithm, skipping
  // disabled compute nodes, non-finite accumulated costs, and edges whose
  // [minBytes, maxBytes] range rejects `payloadBytes`.
  bool findMinLatencyPath(GraphNodeKind sourceKind,
                          llvm::StringRef sourceNodeId,
                          GraphNodeKind targetKind,
                          llvm::StringRef targetNodeId, uint64_t payloadBytes,
                          GraphPathResult &result, std::string &error,
                          uint64_t streamTiles = 1) const;

  // Convenience overload resolving endpoint node kinds automatically. Fails
  // closed if an endpoint ID exists as both a memory and a compute resource
  // (call the typed overload instead).
  //
  // Example 1 (multi-hop NoC):     findMinLatencyPath("node_0", "node_3", 4096)
  // Example 2 (off-chip to local): findMinLatencyPath("dram", "sram_0", 65536)
  // Example 3 (node to memory):    findMinLatencyPath("node_0", "dram", 4096)
  bool findMinLatencyPath(llvm::StringRef sourceNodeId,
                          llvm::StringRef targetNodeId, uint64_t payloadBytes,
                          GraphPathResult &result, std::string &error,
                          uint64_t streamTiles = 1) const;

  // Checks that the sum of transitively expanded `spatial_static` resource
  // demands across all active components does not exceed any resource capacity.
  bool checkStaticSpatialBudget(
      llvm::ArrayRef<std::map<std::string, uint64_t>> activeDemands,
      std::map<std::string, uint64_t> &usedSpatial, std::string &error) const;

  // Checks that transitively expanded `spatial_temporal` demands stay within
  // capacity inside every execution slice and records per-resource peak usage.
  bool checkSpatialTemporalBudget(
      llvm::ArrayRef<std::vector<std::map<std::string, uint64_t>>> sliceDemands,
      std::map<std::string, uint64_t> &usedSpatial, std::string &error) const;

  // Expected bank-serving efficiency when `concurrentAccesses` (K) independent
  // streams hit `numBanks` (B) SRAM banks uniformly at random (in [1/K, 1]).
  // Applies to any banked on-chip SRAM (shared scratchpad or local L1).
  static double computeBankConflictEfficiency(uint32_t numBanks,
                                              uint32_t concurrentAccesses);

  // Parses and validates a declarative TargetArchitecture JSON object or file.
  // Relative external `layout_profile` paths resolve from `baseDir`
  // (automatically set to the file's directory by parseJsonFile).
  static bool parseJson(const llvm::json::Value &json,
                        TargetArchitecture &result, std::string &error,
                        llvm::StringRef baseDir = "");
  static bool parseJsonFile(llvm::StringRef path, TargetArchitecture &result,
                            std::string &error);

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
