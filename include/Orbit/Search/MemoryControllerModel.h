//===- MemoryControllerModel.h - Asymmetric multi-controller striping -----===//
//
// Evaluates and enumerates lock-step multi-port memory striping plans, atomic
// interleaved port bindings, auxiliary/host-readback controller selection, and
// channel backing-port multiplexing directly over `HardwareMemory`,
// `MemoryController`, and `HardwareChannel`.
//
// Example (4-port striping across 2 asymmetric controllers):
//   Suppose "dram" has mc0 (16 GB/s, 2 channels) and mc1 (32 GB/s, 4 channels).
//   Assigning ports [1, 3] stripes 1/4 of every transfer to mc0 and 3/4 to mc1:
//     portBindings: p0->mc0, p1->mc1, p2->mc1, p3->mc1  (interleaved)
//     mc0 time/byte = (1/4) / effBw(mc0, 1)
//     mc1 time/byte = (3/4) / effBw(mc1, 3)
//     effectiveTotalBandwidth = 1 / max(mc0 time/byte, mc1 time/byte)
//   Because lock-step ports wait for the slowest controller, balancing the
//   port ratio with controller bandwidth maximizes effective aggregate BW.
//
//===----------------------------------------------------------------------===//

#ifndef AMOEBA_ORBIT_SEARCH_MEMORY_CONTROLLER_MODEL_H
#define AMOEBA_ORBIT_SEARCH_MEMORY_CONTROLLER_MODEL_H

#include "Orbit/Architecture/TargetArchitecture.h"
#include "llvm/ADT/ArrayRef.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::taskflow {

// Atomic binding of one logical memory/DMA port to a physical memory
// controller.
struct MemoryPortBinding {
  uint32_t portIndex = 0;
  std::string controllerId;
  std::string bindingTag;
  std::optional<uint32_t> bankId;

  bool operator==(const MemoryPortBinding &other) const {
    return portIndex == other.portIndex && controllerId == other.controllerId &&
           bindingTag == other.bindingTag && bankId == other.bankId;
  }
  bool operator!=(const MemoryPortBinding &other) const {
    return !(*this == other);
  }
};

// Per-controller load, scaling efficiency, and bottleneck contribution inside
// one evaluated MemoryStripingPlan.
struct ControllerLoadSummary {
  std::string controllerId;
  std::string bindingTag;
  std::optional<uint32_t> bankId;
  // Number of striped ports mapped to this controller.
  uint32_t assignedPorts = 0;
  // Fraction of total striped bytes routed here (`assignedPorts / totalPorts`).
  double loadFraction = 0.0;
  // Declared peak bandwidth ceiling for this controller (bytes/ms).
  double peakBandwidthBytesPerMs = 0.0;
  // Effective utilization factor in [minEfficiency, 1.0] at `assignedPorts`.
  double efficiency = 0.0;
  // Achievable bandwidth on this controller (`peakBandwidth * efficiency`).
  double effectiveBandwidthBytesPerMs = 0.0;
  // Share of effective bandwidth seen by each port on this controller.
  double perPortBandwidthBytesPerMs = 0.0;
  // Lock-step time per total transfer byte (`loadFraction / effectiveBw`);
  // the controller with the largest value is the plan's bottleneck.
  double transferTimeFactor = 0.0;
  // True when `assignedPorts > controller.concurrencyChannels`.
  bool saturated = false;
};

// Atomic binding of auxiliary (non-striped) memory traffic to one controller.
struct AuxControllerBinding {
  std::string controllerId;
  std::string bindingTag;
  std::optional<uint32_t> bankId;

  bool operator==(const AuxControllerBinding &other) const {
    return controllerId == other.controllerId &&
           bindingTag == other.bindingTag && bankId == other.bankId;
  }
};

// Complete evaluated striping plan: deterministic port-to-controller bindings,
// bottleneck-limited aggregate bandwidth, and optional auxiliary placement.
struct MemoryStripingPlan {
  // Deterministic name encoding port split (e.g., "p4_mc0x2_mc1x2").
  std::string planId;
  uint32_t totalPorts = 0;
  uint32_t activeControllers = 0;
  std::vector<MemoryPortBinding> portBindings;
  std::vector<ControllerLoadSummary> controllerLoads;
  // Controller with the largest `transferTimeFactor` (limits aggregate BW).
  std::string bottleneckControllerId;
  // Lock-step aggregate bandwidth = `1.0 / worstControllerTimePerByteMs`.
  double effectiveTotalBandwidthBytesPerMs = 0.0;
  double worstControllerTimePerByteMs = 0.0;
  // Least-loaded `auxTrafficAllowed` controller with a free reachable port,
  // or nullopt if no controller satisfies both eligibility and port capacity.
  std::optional<AuxControllerBinding> auxBinding;
  // Controller for host-read accelerator outputs: prefers least-loaded
  // `hostCacheable` controllers with a free reachable port, falling back to
  // `auxBinding` (or nullopt if none is available).
  std::optional<AuxControllerBinding> hostReadbackBinding;
};

// Explicit caller-configurable search bounds for integer partition enumeration.
// Both limits must be > 0; enumeration fails closed if either limit is exceeded
// rather than silently returning a truncated subset as optimal.
struct StripingSearchBudget {
  size_t maxSearchExpansions = 16384;
  size_t maxEnumeratedPartitions = 4096;
};

// Maps `logicalStreamPorts` on-chip stream ports onto the minimum backing
// physical channels required (`ceil(logicalStreamPorts / portsPerChannel)`).
uint32_t requiredBackingChannels(const HardwareChannel &channel,
                                 uint32_t logicalStreamPorts);

// Returns true when `memory` declares an explicit per-controller topology.
bool hasDeclarativeControllers(const HardwareMemory &memory);

// Returns the sorted, deduplicated intersection of `memory.supportedPortCounts`
// and `primitivePortCounts` (or whichever list is non-empty).
std::vector<uint32_t>
resolveSupportedPortCounts(const HardwareMemory &memory,
                           llvm::ArrayRef<uint32_t> primitivePortCounts);

// Evaluates a concrete port count assignment across `memory.getControllers()`
// under even lock-step striping across all assigned ports.
bool evaluateMemoryStripingPlan(const HardwareMemory &memory,
                                llvm::ArrayRef<uint32_t> portsPerController,
                                MemoryStripingPlan &result, std::string &error);

// Enumerates feasible single- and multi-controller striping plans for
// `portCount` ports, ordered deterministically from highest effective aggregate
// bandwidth to lowest. When `pruneDominated` is true, keeps only the top plan
// per `activeControllers` count. Fails closed if the partition search space
// exceeds `budget`.
bool enumerateMemoryStripingPlans(const HardwareMemory &memory,
                                  uint32_t portCount,
                                  std::vector<MemoryStripingPlan> &result,
                                  std::string &error,
                                  bool pruneDominated = true,
                                  const StripingSearchBudget &budget = {});

// Selects the highest-bandwidth feasible striping plan for `portCount` ports
// on `memory` within `budget`.
bool planMemoryControllerStriping(const HardwareMemory &memory,
                                  uint32_t portCount,
                                  MemoryStripingPlan &bestPlan,
                                  std::string &error,
                                  const StripingSearchBudget &budget = {});

} // namespace mlir::taskflow

#endif // AMOEBA_ORBIT_SEARCH_MEMORY_CONTROLLER_MODEL_H
