//===- ResourceInterfaces.h - Abstract hardware resource interfaces -------===//
//
// Defines backend-agnostic memory and communication channel interfaces plus
// explicit time units and clock-frequency conversion helpers consumed by
// DataflowGraph analyses and target architecture models.
//
//===----------------------------------------------------------------------===//

#ifndef AMOEBA_ORBIT_ARCHITECTURE_RESOURCE_INTERFACES_H
#define AMOEBA_ORBIT_ARCHITECTURE_RESOURCE_INTERFACES_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <optional>

namespace mlir::taskflow {

// Explicit time unit for hardware cost models so cycle-accurate specs (e.g.,
// CGRA or cycle-level AIE models) and wall-clock calibrated specs (e.g.,
// end-to-end host/device DMA measurements) are never silently mixed.
enum class TimeUnit : uint8_t {
  Cycles,
  Nanoseconds,
  Microseconds,
  Milliseconds,
};

struct TransferCost {
  double value = 0.0;
  TimeUnit unit = TimeUnit::Cycles;
};

// Converts `cost` into `targetUnit` so heterogeneous channels can be compared
// on a single time scale. Wall-clock units (ns/us/ms) scale directly by 1000;
// converting between `Cycles` and wall-clock time requires a valid positive
// `clockFreqMHz` (1 MHz = 1 cycle/us), printing an error to llvm::errs() if
// missing or invalid.
inline std::optional<TransferCost>
convertTransferCost(TransferCost cost, TimeUnit targetUnit,
                    std::optional<double> clockFreqMHz = std::nullopt) {
  if (cost.unit == targetUnit) {
    return cost;
  }

  auto toNanosecondsScale = [](TimeUnit u) -> double {
    switch (u) {
    case TimeUnit::Nanoseconds:
      return 1.0;
    case TimeUnit::Microseconds:
      return 1e3;
    case TimeUnit::Milliseconds:
      return 1e6;
    case TimeUnit::Cycles:
      return 0.0;
    }
    return 0.0;
  };

  if (cost.unit != TimeUnit::Cycles && targetUnit != TimeUnit::Cycles) {
    double result =
        cost.value *
        (toNanosecondsScale(cost.unit) / toNanosecondsScale(targetUnit));
    return TransferCost{result, targetUnit};
  }

  if (!clockFreqMHz) {
    llvm::errs() << "Error: clockFreqMHz is required to convert between Cycles "
                    "and wall-clock time units\n";
    return std::nullopt;
  }
  double nsPerCycle = 1e3 / (*clockFreqMHz);
  double result =
      cost.unit == TimeUnit::Cycles
          ? (cost.value * nsPerCycle) / toNanosecondsScale(targetUnit)
          : (cost.value * toNanosecondsScale(cost.unit)) / nsPerCycle;
  return TransferCost{result, targetUnit};
}

// Abstract base class for a target memory resource (e.g., on-chip SRAM,
// scratchpad, off-chip DRAM).
class MemoryResource {
public:
  virtual ~MemoryResource() = default;

  // Identifier for this memory resource (e.g., "sram0", "dram").
  virtual llvm::StringRef getName() const = 0;

  // Total storage capacity in bytes, or nullopt if unbounded or unknown.
  virtual std::optional<uint64_t> getCapacityBytes() const = 0;

  // Access latency in target clock cycles, or nullopt if unmodeled.
  virtual std::optional<double> getAccessCycles() const { return std::nullopt; }

  // Memory bandwidth (e.g., bytes/cycle or bytes/ms), or nullopt if unknown.
  virtual std::optional<double> getBandwidth() const { return std::nullopt; }
};

// Abstract base class for a hardware communication channel (e.g., inter-tile
// link, DMA engine, inter-card link).
class CommunicationChannel {
public:
  virtual ~CommunicationChannel() = default;

  // Identifier for this communication channel (e.g., "tile_noc", "inter_card").
  virtual llvm::StringRef getName() const = 0;

  // Channel bandwidth (in bytes per getTimeUnit()), or nullopt if unknown.
  virtual std::optional<double> getBandwidth() const { return std::nullopt; }

  // Time unit used by this channel's latency and bandwidth parameters.
  virtual TimeUnit getTimeUnit() const { return TimeUnit::Cycles; }

  // Optional clock frequency in MHz for converting between Cycles and
  // wall-clock units (ns/us/ms).
  virtual std::optional<double> getClockFreqMHz() const { return std::nullopt; }

  // Cycle-based transfer estimator required by DataflowGraph.
  virtual std::optional<double>
  estimateTransferCycles(uint64_t bytes) const = 0;

  // Estimates transfer cost with an explicit TimeUnit (optionally converted to
  // `targetUnit`), printing an error to llvm::errs() and returning nullopt if
  // parameters or clock rate are invalid.
  virtual std::optional<TransferCost>
  estimateTransferCost(uint64_t bytes,
                       std::optional<TimeUnit> targetUnit = std::nullopt) const {
    if (getTimeUnit() != TimeUnit::Cycles) {
      llvm::errs() << "Error: CommunicationChannel::estimateTransferCost must "
                      "be overridden for non-cycle channels\n";
      return std::nullopt;
    }
    auto cycles = estimateTransferCycles(bytes);
    if (!cycles) {
      return std::nullopt;
    }
    TransferCost cost{*cycles, TimeUnit::Cycles};
    return targetUnit ? convertTransferCost(cost, *targetUnit, getClockFreqMHz())
                      : std::optional<TransferCost>(cost);
  }
};

} // namespace mlir::taskflow

#endif // AMOEBA_ORBIT_ARCHITECTURE_RESOURCE_INTERFACES_H
