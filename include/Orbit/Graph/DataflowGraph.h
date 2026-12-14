#ifndef AMOEBA_ORBIT_GRAPH_DATAFLOW_GRAPH_H
#define AMOEBA_ORBIT_GRAPH_DATAFLOW_GRAPH_H

#include "Orbit/Architecture/ResourceInterfaces.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <optional>
#include <string>

namespace mlir::taskflow {

// Computes the total logical payload size in bytes for `type`.
// Example: tensor<2x3xf32> -> 24, memref<4xi32> -> 16, i32 -> 4.
// Returns nullopt for dynamic shapes or non-byte-aligned element types.
std::optional<uint64_t> taskDataBytes(Type type);

// Lightweight transformation annotations attached to a task node for
// analytical performance estimation (e.g. latency modeling) without rewriting
// the underlying MLIR IR on every search step.
//
// Example:
// - replicaCount = 2: models 2 data-parallel replicas (work scales by 1/2),
//   distinct from spatial fabric size (`cgra_count`).
// - tileFactors = {4, 8}: models loop tiling factors along each dimension.
// - fuseGroup = "g0": marks tasks modeled as fused into one execution group.
struct TaskTransformAnnotation {
  std::optional<unsigned> replicaCount;
  llvm::SmallVector<int64_t> tileFactors;
  std::optional<std::string> fuseGroup;

  bool empty() const {
    return !replicaCount && tileFactors.empty() && !fuseGroup;
  }
};

// Graph node representing one top-level `taskflow.task` operation.
// Used by graph analyses, schedulers, and search passes to inspect a task's
// IR operation and optional analytical transformation annotations.
class TaskflowTaskNode {
public:
  explicit TaskflowTaskNode(TaskflowTaskOp operation) : operation(operation) {}

  Operation *getOperation() const { return getTaskOp().getOperation(); }

  TaskflowTaskOp getTaskOp() const { return operation; }

  const TaskTransformAnnotation &getTransform() const { return transform; }

private:
  friend class DataflowGraph;
  TaskflowTaskOp operation;
  TaskTransformAnnotation transform;
};

// Lightweight data-organization annotations attached to a Data node for
// analytical cost and capacity estimation without rewriting MLIR IR.
//
// Example:
// - copyCount = 2: models 2 replicated copies of the tensor/buffer.
// - layoutOrder = {1, 0}: models axis reorder/transpose (dim 1 before dim 0).
// - placement = &sram0: points to the target MemoryResource (SRAM, DRAM, etc.).
// - shardFactors = {2, 1}: models partitioning dim 0 into 2 shards.
struct DataTransformAnnotation {
  std::optional<unsigned> copyCount;
  llvm::SmallVector<int64_t> layoutOrder;
  const MemoryResource *placement = nullptr;
  llvm::SmallVector<int64_t> shardFactors;

  bool empty() const {
    return !copyCount && layoutOrder.empty() && !placement &&
           shardFactors.empty();
  }
};

// One complete data object (tensor, buffer, or scalar) in a DataflowGraph.
class TaskData {
public:
  // Returns the MLIR SSA value for this data entry.
  Value getValue() const { return dataValue; }

  // Returns the MLIR type of getValue().
  Type getType() const { return dataValue ? dataValue.getType() : Type(); }

  // Returns the dimension extents for ranked shaped types, or nullopt for
  // scalars and unranked types.
  std::optional<llvm::ArrayRef<int64_t>> getShape() const {
    auto shaped = dyn_cast_or_null<ShapedType>(getType());
    if (!shaped || !shaped.hasRank()) {
      return std::nullopt;
    }
    return shaped.getShape();
  }

  // Returns the element type for shaped types, or getType() for scalars.
  Type getElementType() const {
    if (auto shaped = dyn_cast_or_null<ShapedType>(getType())) {
      return shaped.getElementType();
    }
    return getType();
  }

  // Returns the total byte size of the whole tensor/buffer/scalar
  // (e.g., memref<4xi32> -> 16 bytes, tensor<2x3xf32> -> 24 bytes).
  std::optional<uint64_t> getSizeBytes() const {
    return dataValue ? taskDataBytes(getType()) : std::nullopt;
  }

  // For memory-backed data, returns the original memref allocation or function
  // argument that owns the storage. Multiple tasks reading/writing the same
  // memory (via done_reads/done_writes results) share the same getBuffer(),
  // allowing backends to map them to one physical buffer/SRAM.
  // Returns a null Value for non-memref data (scalars or tensors).
  Value getBuffer() const { return baseMemref; }

  // Index in DataflowGraph::getTasks() of the task producing this entry,
  // or nullopt for function arguments, constants, and allocations.
  std::optional<unsigned> producer;

  const DataTransformAnnotation &getTransform() const { return transform; }

private:
  friend class DataflowGraph;
  Value dataValue;
  Value baseMemref;
  DataTransformAnnotation transform;
};

// One dependency edge from a producer (or external input) to a consumer input.
// Example: task A produces X and task B uses X as operand 1 ->
// producer = A, consumer = B, data = X, consumerOperand = 1.
struct TaskCommunication {
  TaskCommunication(std::optional<unsigned> producer, unsigned consumer,
                    unsigned data, unsigned operand, bool requiresData)
      : producer(producer), consumer(consumer), data(data),
        consumerOperand(operand), requiresData(requiresData) {}

  // Producer task index in DataflowGraph::getTasks(), or nullopt for external
  // inputs (function arguments, constants, allocations).
  std::optional<unsigned> producer;

  // Consumer task index in DataflowGraph::getTasks().
  unsigned consumer;

  // Data index in DataflowGraph::getData().
  unsigned data;

  // Operand index on the consumer's TaskflowTaskOp.
  unsigned consumerOperand;

  // True when payload data is needed; false for ordering-only synchronization.
  bool requiresData;

  bool carriesData() const { return requiresData; }
};

// Owns the task, data, and communication tables for one `func.func`.
// The MLIR operations remain owned by the source function.
class DataflowGraph {
public:
  // Builds the task, data, and communication tables from top-level
  // `taskflow.task` operations in `source`. On failure, clears all tables
  // while retaining `source` so callers can retry `rebuild()`.
  bool build(func::FuncOp source, std::string &error);

  // Rebuilds the graph from the previously bound function.
  bool rebuild(std::string &error) { return build(function, error); }

  func::FuncOp getFunction() const { return function; }
  llvm::ArrayRef<TaskflowTaskNode> getTasks() const { return tasks; }
  llvm::ArrayRef<TaskData> getData() const { return data; }
  llvm::ArrayRef<TaskCommunication> getCommunications() const {
    return communications;
  }

  // Analytical task transformations (in-memory, without rewriting IR):
  // - setTaskReplicaCount: models data-parallel replication (must be > 0).
  // - setTaskTileFactors: models per-loop tiling factors (all > 0).
  // - setTaskFuseGroup: assigns a non-empty fusion group label.
  bool setTaskReplicaCount(unsigned taskIndex, unsigned replicaCount,
                           std::string &error);
  bool setTaskTileFactors(unsigned taskIndex,
                          llvm::ArrayRef<int64_t> tileFactors,
                          std::string &error);
  bool setTaskFuseGroup(unsigned taskIndex, llvm::StringRef fuseGroup,
                        std::string &error);

  // Analytical data-organization transformations (in-memory, no IR edits):
  // - setDataCopyCount: models replicated copies (must be > 0).
  // - setDataLayoutOrder: models axis permutation of 0..rank-1.
  // - setDataPlacement: assigns a non-null target MemoryResource.
  // - setDataShardFactors: models per-axis sharding factors (all > 0).
  bool setDataCopyCount(unsigned dataIndex, unsigned copyCount,
                        std::string &error);
  bool setDataLayoutOrder(unsigned dataIndex,
                          llvm::ArrayRef<int64_t> layoutOrder,
                          std::string &error);
  bool setDataPlacement(unsigned dataIndex, const MemoryResource *memory,
                        std::string &error);
  bool setDataShardFactors(unsigned dataIndex,
                           llvm::ArrayRef<int64_t> shardFactors,
                           std::string &error);

  // Estimates the transfer latency in clock cycles for edge `edgeIndex` using
  // a hardware `CommunicationChannel`. Returns nullopt when the size or
  // channel cost is unavailable or the edge is ordering-only.
  std::optional<double>
  estimateCommunicationCycles(unsigned edgeIndex,
                              const CommunicationChannel &channel) const;

  // Prints a human-readable summary of tasks, data, and communications.
  void print(llvm::raw_ostream &os) const;

private:
  func::FuncOp function;
  llvm::SmallVector<TaskflowTaskNode> tasks;
  llvm::SmallVector<TaskData> data;
  llvm::SmallVector<TaskCommunication> communications;
};

// Registers `--dump-taskflow-dataflow-graph` for printing built graphs in opt.
void registerDumpDataflowGraphPass();

} // namespace mlir::taskflow

#endif // AMOEBA_ORBIT_GRAPH_DATAFLOW_GRAPH_H
