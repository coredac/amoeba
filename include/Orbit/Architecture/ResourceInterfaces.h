#ifndef AMOEBA_ORBIT_ARCHITECTURE_RESOURCE_INTERFACES_H
#define AMOEBA_ORBIT_ARCHITECTURE_RESOURCE_INTERFACES_H

#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <optional>

namespace mlir::taskflow {

// Hardware resource interfaces consumed by DataflowGraph analyses and backend
// cost models. Backends derive concrete classes for their target architecture
// (for example, on-chip SRAM / off-chip DRAM for memory, and inter-tile NoC /
// inter-card links for communication).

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

  // Channel bandwidth (e.g., bytes/cycle or bytes/ms), or nullopt if unknown.
  virtual std::optional<double> getBandwidth() const { return std::nullopt; }

  // Estimates transfer latency in target clock cycles for `bytes` of payload
  // data, or nullopt if required architecture parameters are missing.
  virtual std::optional<double>
  estimateTransferCycles(uint64_t bytes) const = 0;
};

} // namespace mlir::taskflow

#endif // AMOEBA_ORBIT_ARCHITECTURE_RESOURCE_INTERFACES_H
