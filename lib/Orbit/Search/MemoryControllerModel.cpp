//===- MemoryControllerModel.cpp - Asymmetric multi-controller striping ---===//
//
// Lock-step multi-port striping evaluator, bounded partition enumerator, atomic
// port/auxiliary controller selector, and channel backing-port multiplexing
// operating directly on `HardwareMemory`, `MemoryController`, and
// `HardwareChannel`.
//
//===----------------------------------------------------------------------===//

#include "Orbit/Search/MemoryControllerModel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>

namespace mlir::taskflow {
namespace {

bool fail(std::string &error, const std::string &message) {
  error = "memory controller model: " + message;
  return false;
}

std::string buildCanonicalPlanId(const HardwareMemory &memory,
                                 uint32_t totalPorts,
                                 llvm::ArrayRef<uint32_t> portsPerController) {
  std::ostringstream stream;
  stream << "p" << totalPorts;
  llvm::ArrayRef<MemoryController> controllers = memory.getControllers();
  for (size_t controllerIndex = 0; controllerIndex < controllers.size();
       ++controllerIndex) {
    if (portsPerController[controllerIndex] > 0) {
      stream << "_" << controllers[controllerIndex].id << "x"
             << portsPerController[controllerIndex];
    }
  }
  return stream.str();
}

// Piecewise controller utilization model as a function of `assignedPorts` (P)
// relative to `concurrencyChannels` (C):
//   1. Ramp-up (P <= C): linearly rises from `singlePortFloor` toward 1.0 as
//      P approaches C (`baseScale = floor + (1 - floor) * min(1, P / C)`).
//   2. Oversubscription (P > C): applies a linear contention decay
//      `1 - contentionPenaltyPerExtraPort * ((P - C) / C)`, clamped below by
//      `minEfficiency`.
//
// Example: C=2, singlePortFloor=0.5, penalty=0.1, minEfficiency=0.2
//   P=1 -> 0.5 + 0.5*(1/2) = 0.75 (under-utilized single port)
//   P=2 -> 1.00                   (full controller concurrency)
//   P=4 -> 1.0 * (1 - 0.1*(2/2)) = 0.90 (oversubscribed contention penalty)
double computeControllerEfficiency(const MemoryController &controller,
                                   uint32_t assignedPorts) {
  if (assignedPorts == 0) {
    return 0.0;
  }
  const double channels =
      static_cast<double>(std::max<uint32_t>(1, controller.concurrencyChannels));
  const double ports = static_cast<double>(assignedPorts);
  const double portScale = std::min(1.0, ports / channels);
  const double baseScale =
      controller.singlePortFloor +
      (1.0 - controller.singlePortFloor) * portScale;
  const double contention =
      (assignedPorts > controller.concurrencyChannels)
          ? std::max(controller.minEfficiency,
                     1.0 - controller.contentionPenaltyPerExtraPort *
                               ((ports - channels) / channels))
          : 1.0;
  return std::max(controller.minEfficiency, baseScale * contention);
}

} // namespace

uint32_t requiredBackingChannels(const HardwareChannel &channel,
                                 uint32_t logicalStreamPorts) {
  const uint32_t portsPerChannel = channel.getPortsPerChannel();
  if (logicalStreamPorts == 0 || portsPerChannel == 0) {
    return 0;
  }
  return 1u + (logicalStreamPorts - 1u) / portsPerChannel;
}

bool hasDeclarativeControllers(const HardwareMemory &memory) {
  return !memory.getControllers().empty();
}

std::vector<uint32_t>
resolveSupportedPortCounts(const HardwareMemory &memory,
                           llvm::ArrayRef<uint32_t> primitivePortCounts) {
  std::set<uint32_t> memoryPortSet(memory.getSupportedPortCounts().begin(),
                                   memory.getSupportedPortCounts().end());
  std::set<uint32_t> primitivePortSet(primitivePortCounts.begin(),
                                      primitivePortCounts.end());
  std::vector<uint32_t> result;
  const bool intersect = !memoryPortSet.empty() && !primitivePortSet.empty();
  const auto &sourceSet =
      !memoryPortSet.empty() ? memoryPortSet : primitivePortSet;
  for (uint32_t portCount : sourceSet) {
    if (portCount > 0 && (!intersect || primitivePortSet.count(portCount) > 0)) {
      result.push_back(portCount);
    }
  }
  return result;
}

bool evaluateMemoryStripingPlan(const HardwareMemory &memory,
                                llvm::ArrayRef<uint32_t> portsPerController,
                                MemoryStripingPlan &result,
                                std::string &error) {
  result = {};
  const llvm::ArrayRef<MemoryController> controllers = memory.getControllers();
  if (controllers.empty()) {
    return fail(error, "memory '" + memory.getName().str() +
                           "' declares no controllers");
  }
  if (portsPerController.size() != controllers.size()) {
    return fail(error, "portsPerController size does not match controller "
                       "count");
  }

  uint32_t totalPorts = 0;
  uint32_t activeControllers = 0;
  for (size_t controllerIndex = 0; controllerIndex < controllers.size();
       ++controllerIndex) {
    const MemoryController &controller = controllers[controllerIndex];
    const uint32_t assignedPorts = portsPerController[controllerIndex];
    if (controller.reachablePorts > 0 &&
        assignedPorts > controller.reachablePorts) {
      return fail(error, "controller '" + controller.id + "' assigned " +
                             std::to_string(assignedPorts) +
                             " ports exceeding reachable_ports " +
                             std::to_string(controller.reachablePorts));
    }
    if (assignedPorts > std::numeric_limits<uint32_t>::max() - totalPorts) {
      return fail(error, "total assigned ports overflows uint32_t range");
    }
    totalPorts += assignedPorts;
    if (assignedPorts > 0) {
      ++activeControllers;
    }
  }
  if (totalPorts == 0) {
    return fail(error, "total assigned ports must be > 0");
  }
  const llvm::ArrayRef<uint32_t> supported = memory.getSupportedPortCounts();
  if (!supported.empty() && !llvm::is_contained(supported, totalPorts)) {
    return fail(error, "port count " + std::to_string(totalPorts) +
                           " not in memory supported_port_counts");
  }

  result.planId = buildCanonicalPlanId(memory, totalPorts, portsPerController);
  result.totalPorts = totalPorts;
  result.activeControllers = activeControllers;

  // Build deterministic round-robin interleaved port bindings while keeping
  // each port's (controllerId, bindingTag, bankId) atomically bound from one
  // controller.
  //
  // Example: portsPerController = [2, 2] over [mc0, mc1] produces:
  //   port 0 -> mc0, port 1 -> mc1, port 2 -> mc0, port 3 -> mc1.
  std::vector<uint32_t> remaining(portsPerController.begin(),
                                  portsPerController.end());
  result.portBindings.reserve(totalPorts);
  uint32_t portIndex = 0;
  while (portIndex < totalPorts) {
    bool progressed = false;
    for (size_t controllerIndex = 0; controllerIndex < controllers.size();
         ++controllerIndex) {
      if (remaining[controllerIndex] > 0) {
        const MemoryController &controller = controllers[controllerIndex];
        result.portBindings.push_back(MemoryPortBinding{
            portIndex++, controller.id, controller.bindingTag,
            controller.bankId});
        --remaining[controllerIndex];
        progressed = true;
      }
    }
    if (!progressed) {
      break;
    }
  }

  // Evaluate lock-step striping bandwidth across controllers:
  // Every port receives an equal 1/totalPorts slice of the tensor, so a
  // controller with P_c ports transfers fraction `loadFraction = P_c / P_tot`
  // of every byte at `effectiveBw_c = peakBw_c * efficiency(P_c)`.
  // Because all ports advance in lock-step, the slowest controller sets the
  // overall transfer time per byte:
  //   worstTimePerByte = max_c(loadFraction_c / effectiveBw_c)
  //   effectiveTotalBw = 1 / worstTimePerByte.
  //
  // Example: mc0 (16 GB/s) and mc1 (16 GB/s), 4 total ports, eff = 1.0:
  //   Split [2, 2]: load = 0.5 each -> time/B = 0.5/16 -> total = 32 GB/s.
  //   Split [3, 1]: mc0 has load 0.75 -> time/B = 0.75/16 -> total = 21.3 GB/s.
  double worstTimePerByte = 0.0;
  std::string bottleneckId;
  result.controllerLoads.reserve(controllers.size());
  for (size_t controllerIndex = 0; controllerIndex < controllers.size();
       ++controllerIndex) {
    const MemoryController &controller = controllers[controllerIndex];
    const uint32_t assignedPorts = portsPerController[controllerIndex];
    ControllerLoadSummary summary;
    summary.controllerId = controller.id;
    summary.bindingTag = controller.bindingTag;
    summary.bankId = controller.bankId;
    summary.assignedPorts = assignedPorts;
    summary.loadFraction =
        static_cast<double>(assignedPorts) / static_cast<double>(totalPorts);
    summary.peakBandwidthBytesPerMs = controller.bandwidthBytesPerMs;
    summary.saturated = (assignedPorts > controller.concurrencyChannels);
    if (assignedPorts > 0) {
      summary.efficiency = computeControllerEfficiency(controller, assignedPorts);
      summary.effectiveBandwidthBytesPerMs =
          controller.bandwidthBytesPerMs * summary.efficiency;
      summary.perPortBandwidthBytesPerMs =
          summary.effectiveBandwidthBytesPerMs /
          static_cast<double>(assignedPorts);
      summary.transferTimeFactor =
          summary.loadFraction / summary.effectiveBandwidthBytesPerMs;
      if (!std::isfinite(summary.effectiveBandwidthBytesPerMs) ||
          !(summary.effectiveBandwidthBytesPerMs > 0.0) ||
          !std::isfinite(summary.transferTimeFactor) ||
          !(summary.transferTimeFactor > 0.0)) {
        result = {};
        return fail(error, "non-finite or degenerate controller bandwidth "
                           "evaluation on controller '" +
                               controller.id + "'");
      }
      if (summary.transferTimeFactor > worstTimePerByte) {
        worstTimePerByte = summary.transferTimeFactor;
        bottleneckId = controller.id;
      }
    }
    result.controllerLoads.push_back(std::move(summary));
  }
  if (!(worstTimePerByte > 0.0) || !std::isfinite(worstTimePerByte)) {
    result = {};
    return fail(error, "degenerate controller bandwidth evaluation");
  }
  const double effectiveTotalBandwidth = 1.0 / worstTimePerByte;
  if (!std::isfinite(effectiveTotalBandwidth) ||
      !(effectiveTotalBandwidth > 0.0)) {
    result = {};
    return fail(error, "aggregate controller bandwidth overflowed finite "
                       "numeric range on memory '" +
                           memory.getName().str() + "'");
  }

  result.bottleneckControllerId = bottleneckId;
  result.worstControllerTimePerByteMs = worstTimePerByte;
  result.effectiveTotalBandwidthBytesPerMs = effectiveTotalBandwidth;

  // Select auxiliary traffic and host-readback controllers among controllers
  // that still have a free reachable port:
  // - `auxBinding`: least-loaded `auxTrafficAllowed` controller (tie-broken by
  //   highest peak bandwidth headroom).
  // - `hostReadbackBinding`: least-loaded `hostCacheable` controller with a
  //   free port, falling back to `auxBinding` (or nullopt if none is available).
  auto selectFreeController =
      [&](bool requireHostCacheable) -> std::optional<AuxControllerBinding> {
    int bestIndex = -1;
    uint32_t bestPorts = std::numeric_limits<uint32_t>::max();
    double bestHeadroom = -1.0;
    for (size_t controllerIndex = 0; controllerIndex < controllers.size();
         ++controllerIndex) {
      const MemoryController &controller = controllers[controllerIndex];
      const bool eligible = requireHostCacheable ? controller.hostCacheable
                                                 : controller.auxTrafficAllowed;
      if (!eligible) {
        continue;
      }
      const uint32_t assignedPorts = portsPerController[controllerIndex];
      if (controller.reachablePorts > 0 &&
          assignedPorts >= controller.reachablePorts) {
        continue;
      }
      const double headroom = controller.bandwidthBytesPerMs;
      if (bestIndex < 0 || assignedPorts < bestPorts ||
          (assignedPorts == bestPorts && headroom > bestHeadroom)) {
        bestIndex = static_cast<int>(controllerIndex);
        bestPorts = assignedPorts;
        bestHeadroom = headroom;
      }
    }
    if (bestIndex < 0) {
      return std::nullopt;
    }
    const MemoryController &selected =
        controllers[static_cast<size_t>(bestIndex)];
    return AuxControllerBinding{selected.id, selected.bindingTag,
                                selected.bankId};
  };
  result.auxBinding = selectFreeController(/*requireHostCacheable=*/false);
  result.hostReadbackBinding =
      selectFreeController(/*requireHostCacheable=*/true);
  if (!result.hostReadbackBinding) {
    result.hostReadbackBinding = result.auxBinding;
  }
  return true;
}

bool enumerateMemoryStripingPlans(const HardwareMemory &memory,
                                  uint32_t portCount,
                                  std::vector<MemoryStripingPlan> &result,
                                  std::string &error, bool pruneDominated,
                                  const StripingSearchBudget &budget) {
  result.clear();
  const llvm::ArrayRef<MemoryController> controllers = memory.getControllers();
  if (controllers.empty()) {
    return fail(error, "memory '" + memory.getName().str() +
                           "' declares no controllers");
  }
  if (portCount == 0) {
    return fail(error, "portCount must be > 0");
  }
  if (budget.maxSearchExpansions == 0 ||
      budget.maxEnumeratedPartitions == 0) {
    return fail(error, "striping search budget limits must be > 0");
  }
  const llvm::ArrayRef<uint32_t> supported = memory.getSupportedPortCounts();
  if (!supported.empty() && !llvm::is_contained(supported, portCount)) {
    return fail(error, "port count " + std::to_string(portCount) +
                           " not supported by memory '" +
                           memory.getName().str() + "'");
  }

  bool anyUnbounded = false;
  uint64_t maxReachableSum = 0;
  for (const MemoryController &controller : controllers) {
    if (controller.reachablePorts == 0) {
      anyUnbounded = true;
    } else {
      maxReachableSum += controller.reachablePorts;
    }
  }
  if (!anyUnbounded && portCount > maxReachableSum) {
    return fail(error, "requested " + std::to_string(portCount) +
                           " ports exceeds total reachable_ports (" +
                           std::to_string(maxReachableSum) + ") on memory '" +
                           memory.getName().str() + "'");
  }

  // Recursively enumerate all valid integer partitions of `portCount` across
  // `controllers` obeying each controller's `reachablePorts` cap. Track both
  // total DFS expansions and feasible leaves against `budget`; fail closed on
  // budget exhaustion rather than silently returning a truncated subset.
  std::vector<uint32_t> assignment(controllers.size(), 0);
  std::vector<MemoryStripingPlan> allPlans;
  size_t searchExpansions = 0;
  bool searchBudgetExhausted = false;
  bool evaluationFailed = false;
  std::string firstEvaluationError;

  auto enumeratePartitions = [&](auto &&self, size_t controllerIndex,
                                 uint32_t remainingPorts) -> void {
    if (searchBudgetExhausted || evaluationFailed) {
      return;
    }
    if (++searchExpansions > budget.maxSearchExpansions) {
      searchBudgetExhausted = true;
      return;
    }
    const MemoryController &controller = controllers[controllerIndex];
    const uint32_t limit = controller.reachablePorts > 0
                               ? std::min(remainingPorts,
                                          controller.reachablePorts)
                               : remainingPorts;
    if (controllerIndex + 1 == controllers.size()) {
      if (remainingPorts <= limit) {
        if (allPlans.size() >= budget.maxEnumeratedPartitions) {
          searchBudgetExhausted = true;
          return;
        }
        assignment[controllerIndex] = remainingPorts;
        MemoryStripingPlan plan;
        std::string evaluationError;
        if (!evaluateMemoryStripingPlan(memory, assignment, plan,
                                        evaluationError)) {
          evaluationFailed = true;
          firstEvaluationError = std::move(evaluationError);
          return;
        }
        allPlans.push_back(std::move(plan));
      }
      return;
    }
    for (uint32_t assigned = 0; assigned <= limit; ++assigned) {
      assignment[controllerIndex] = assigned;
      self(self, controllerIndex + 1, remainingPorts - assigned);
      if (searchBudgetExhausted || evaluationFailed) {
        return;
      }
    }
  };
  enumeratePartitions(enumeratePartitions, 0, portCount);

  if (evaluationFailed) {
    return fail(error, firstEvaluationError);
  }
  if (searchBudgetExhausted) {
    return fail(error, "striping plan search space exceeded budget on memory '" +
                           memory.getName().str() +
                           "'; cannot certify optimal plan");
  }
  if (allPlans.empty()) {
    return fail(error, "no feasible controller striping plan for " +
                           std::to_string(portCount) + " ports on memory '" +
                           memory.getName().str() + "'");
  }

  // Deterministic strict weak ordering: exact descending aggregate bandwidth,
  // then fewest saturated controllers, then fewest active controllers, then
  // canonical planId.
  auto countSaturated = [](const MemoryStripingPlan &plan) {
    uint32_t saturated = 0;
    for (const ControllerLoadSummary &load : plan.controllerLoads) {
      if (load.saturated) {
        ++saturated;
      }
    }
    return saturated;
  };
  std::sort(allPlans.begin(), allPlans.end(),
            [&](const MemoryStripingPlan &lhs, const MemoryStripingPlan &rhs) {
              if (lhs.effectiveTotalBandwidthBytesPerMs !=
                  rhs.effectiveTotalBandwidthBytesPerMs) {
                return lhs.effectiveTotalBandwidthBytesPerMs >
                       rhs.effectiveTotalBandwidthBytesPerMs;
              }
              const uint32_t lhsSaturatedCount = countSaturated(lhs);
              const uint32_t rhsSaturatedCount = countSaturated(rhs);
              if (lhsSaturatedCount != rhsSaturatedCount) {
                return lhsSaturatedCount < rhsSaturatedCount;
              }
              if (lhs.activeControllers != rhs.activeControllers) {
                return lhs.activeControllers < rhs.activeControllers;
              }
              return lhs.planId < rhs.planId;
            });

  if (!pruneDominated) {
    result = std::move(allPlans);
    return true;
  }

  // Dominated pruning: since `allPlans` is already sorted best-first, keeping
  // the first plan seen for each distinct `activeControllers` count retains
  // the Pareto frontier of "best 1-controller plan, best 2-controller plan, ...".
  std::set<uint32_t> keptActiveCounts;
  for (const MemoryStripingPlan &plan : allPlans) {
    if (keptActiveCounts.insert(plan.activeControllers).second) {
      result.push_back(plan);
    }
  }
  return true;
}

bool planMemoryControllerStriping(const HardwareMemory &memory,
                                  uint32_t portCount,
                                  MemoryStripingPlan &bestPlan,
                                  std::string &error,
                                  const StripingSearchBudget &budget) {
  bestPlan = {};
  std::vector<MemoryStripingPlan> plans;
  if (!enumerateMemoryStripingPlans(memory, portCount, plans, error,
                                    /*pruneDominated=*/true, budget)) {
    return false;
  }
  bestPlan = std::move(plans.front());
  return true;
}

} // namespace mlir::taskflow
