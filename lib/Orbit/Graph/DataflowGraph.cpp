#include "Orbit/Graph/DataflowGraph.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include <cmath>
#include <cstdint>

using namespace mlir;
using namespace mlir::taskflow;

// Computes total byte size of a statically shaped type or scalar
// (e.g., tensor<2x3xf32> -> 24, memref<4xi32> -> 16, i32 -> 4).
// Returns nullopt for dynamic shapes, non-byte-aligned types, or overflow.
std::optional<uint64_t> mlir::taskflow::taskDataBytes(Type type) {
  uint64_t count = 1;
  if (auto shaped = dyn_cast<ShapedType>(type)) {
    if (!shaped.hasStaticShape()) {
      return std::nullopt;
    }
    // Multiply all static dimensions with overflow check.
    for (int64_t extent : shaped.getShape()) {
      if (extent < 0 || (extent && count > UINT64_MAX / uint64_t(extent))) {
        return std::nullopt;
      }
      count *= uint64_t(extent);
    }
    type = shaped.getElementType();
  }

  if (!type.isIntOrFloat()) {
    return std::nullopt;
  }
  unsigned bits = type.getIntOrFloatBitWidth();
  if (bits == 0 || bits % 8 != 0 || count > UINT64_MAX / (bits / 8)) {
    return std::nullopt;
  }
  return count * (bits / 8);
}

namespace {

// Returns `value` after skipping intermediate `taskflow.channel` and
// `memref.cast` ops (normal values are returned unchanged immediately).
//
// Why this is needed: `taskIndexOf` only records `taskflow.task` ops (such as
// @A and @B), not `taskflow.channel`. Given:
//   %a  = taskflow.task @A ...
//   %ch = taskflow.channel %a : ...
//   %b  = taskflow.task @B ins(%ch : ...) ...
// looking up `%ch`'s defining op would find `taskflow.channel` instead of @A.
// Skipping past `%ch` returns `%a`, whose defining op is @A, so edge A -> B
// can be connected. Returns null only if malformed IR forms a cycle.
Value skipChannelAndCast(Value value) {
  llvm::DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    if (auto channel = value.getDefiningOp<TaskflowChannelOp>()) {
      value = channel.getSource();
    } else if (auto cast = value.getDefiningOp<memref::CastOp>()) {
      value = cast.getSource();
    } else {
      return value;
    }
  }
  return {};
}

// Traces a memref value back to its underlying storage-owning buffer
// (`memref.alloc`, `memref.alloca`, or function argument) by peeling
// `taskflow.channel` and `memref.cast` wrappers.
//
// Under the ins/outs Taskflow semantics, post-bufferized tasks never return
// memref SSA values; every memref operand directly references its physical
// buffer (or a cast/channel view of it).
Value resolveBuffer(Value value) {
  value = skipChannelAndCast(value);
  if (!value || !isa<BaseMemRefType>(value.getType())) {
    return {};
  }
  return value;
}

} // namespace

bool DataflowGraph::build(func::FuncOp sourceFunction, std::string &error) {
  function = sourceFunction;
  tasks.clear();
  data.clear();
  communications.clear();
  error.clear();

  // Step 1: Verify `sourceFunction` is a single-block function with no nested
  // tasks.
  if (!sourceFunction || sourceFunction.isExternal() ||
      !sourceFunction.getBody().hasOneBlock()) {
    error = "dataflow graph requires one defined function block";
    return false;
  }
  Block &entryBlock = sourceFunction.front();
  bool hasNestedTask = false;
  sourceFunction.walk([&](TaskflowTaskOp task) {
    if (task->getBlock() != &entryBlock) {
      hasNestedTask = true;
    }
  });
  if (hasNestedTask) {
    error = "nested tasks are not supported in DataflowGraph";
    return false;
  }

  // Step 2: Create one TaskflowTaskNode per top-level `taskflow.task`.
  llvm::DenseMap<Operation *, unsigned> taskIndexOf;
  for (TaskflowTaskOp task : entryBlock.getOps<TaskflowTaskOp>()) {
    taskIndexOf[task.getOperation()] = tasks.size();
    tasks.emplace_back(task);
  }

  // Step 3: Build the `data` node table.
  // - For pre-bufferized (tensor/scalar SSA) values, each unique SSA value gets
  //   one deduplicated `TaskData` entry so fanout edges share the same data
  //   object.
  // - For post-bufferized memref buffers, each `outs(...)` write produces a new
  //   buffer version (`TaskData` with `producer = writerTaskIdx` and
  //   `baseMemref = rootBuffer`), while external read-only buffers get a single
  //   external `TaskData` entry.
  llvm::DenseMap<Value, unsigned> dataIndexOf;
  auto getOrAddSsaData = [&](Value rawValue) -> unsigned {
    Value value = skipChannelAndCast(rawValue);
    if (auto it = dataIndexOf.find(value); it != dataIndexOf.end()) {
      return it->second;
    }

    TaskData entry;
    entry.dataValue = value;
    if (isa<BaseMemRefType>(value.getType())) {
      entry.baseMemref = resolveBuffer(value);
    }
    if (Operation *defOp = value.getDefiningOp()) {
      if (auto it = taskIndexOf.find(defOp); it != taskIndexOf.end()) {
        entry.producer = it->second;
      }
    }

    unsigned index = data.size();
    data.push_back(entry);
    dataIndexOf[value] = index;
    return index;
  };

  // Register every task SSA result first (tensor and scalar outputs) so unused
  // results still appear in `data` in task order.
  for (const TaskflowTaskNode &node : tasks) {
    for (Value result : node.getOperation()->getResults()) {
      getOrAddSsaData(result);
    }
  }

  // Step 4: Walk tasks in program order to connect SSA edges and post-bufferized
  // memref RAW/WAR/WAW buffer dependencies.
  llvm::DenseMap<Value, unsigned> latestBufferData;
  llvm::DenseMap<Value, llvm::SmallVector<std::pair<unsigned, unsigned>>>
      readersSinceLastWrite;

  for (unsigned consumerIdx = 0; consumerIdx < tasks.size(); ++consumerIdx) {
    TaskflowTaskOp task = tasks[consumerIdx].getTaskOp();
    unsigned operandIdx = 0;

    // 4a. Process `ins(...)` (tensor inputs, scalar inputs, and read memrefs).
    for (Value input : task.getInputs()) {
      Value resolved = skipChannelAndCast(input);
      if (isa<BaseMemRefType>(resolved.getType())) {
        Value rootBuf = resolveBuffer(resolved);
        unsigned dataIdx = 0;
        if (auto it = latestBufferData.find(rootBuf);
            it != latestBufferData.end()) {
          dataIdx = it->second;
        } else {
          dataIdx = getOrAddSsaData(resolved);
        }
        communications.emplace_back(data[dataIdx].producer, consumerIdx,
                                    dataIdx, operandIdx++,
                                    /*requiresData=*/true);
        readersSinceLastWrite[rootBuf].push_back({consumerIdx, dataIdx});
      } else {
        unsigned dataIdx = getOrAddSsaData(resolved);
        communications.emplace_back(data[dataIdx].producer, consumerIdx,
                                    dataIdx, operandIdx++,
                                    /*requiresData=*/true);
      }
    }

    // 4b. Process `outs(...)` (post-bufferized written memrefs).
    for (Value outputMemref : task.getOutputs()) {
      Value rootBuf = resolveBuffer(outputMemref);
      auto &readers = readersSinceLastWrite[rootBuf];
      if (!readers.empty()) {
        // WAR ordering-only dependencies from readers since the last write.
        llvm::DenseSet<unsigned> seenReaders;
        for (auto [readerTask, readDataIdx] : readers) {
          if (readerTask != consumerIdx &&
              seenReaders.insert(readerTask).second) {
            communications.emplace_back(readerTask, consumerIdx, readDataIdx,
                                        operandIdx, /*requiresData=*/false);
          }
        }
        readers.clear();
      } else if (auto it = latestBufferData.find(rootBuf);
                 it != latestBufferData.end()) {
        // WAW ordering-only dependency from the previous writer.
        unsigned prevDataIdx = it->second;
        if (data[prevDataIdx].producer != consumerIdx) {
          communications.emplace_back(data[prevDataIdx].producer, consumerIdx,
                                      prevDataIdx, operandIdx,
                                      /*requiresData=*/false);
        }
      }

      TaskData outEntry;
      outEntry.dataValue = skipChannelAndCast(outputMemref);
      outEntry.baseMemref = rootBuf;
      outEntry.producer = consumerIdx;
      unsigned outDataIdx = data.size();
      data.push_back(outEntry);
      latestBufferData[rootBuf] = outDataIdx;
      ++operandIdx;
    }
  }

  return true;
}

//===----------------------------------------------------------------------===//
// Analytical Task Transformations
//===----------------------------------------------------------------------===//

// Models data-parallel replication of a task (e.g., replicaCount = 2 scales
// parallel work by 1/2). Distinct from spatial fabric size (`cgra_count`).
bool DataflowGraph::setTaskReplicaCount(unsigned taskIndex,
                                        unsigned replicaCount,
                                        std::string &error) {
  error.clear();
  if (taskIndex >= tasks.size()) {
    error = "task index out of range";
    return false;
  }
  if (replicaCount == 0) {
    error = "replicaCount must be positive";
    return false;
  }
  tasks[taskIndex].transform.replicaCount = replicaCount;
  return true;
}

// Models per-loop tiling factors for analytical latency/memory estimation
// (e.g., {4, 8}). All factors must be positive.
bool DataflowGraph::setTaskTileFactors(unsigned taskIndex,
                                       llvm::ArrayRef<int64_t> tileFactors,
                                       std::string &error) {
  error.clear();
  if (taskIndex >= tasks.size()) {
    error = "task index out of range";
    return false;
  }
  for (int64_t factor : tileFactors) {
    if (factor <= 0) {
      error = "tileFactors entries must be positive";
      return false;
    }
  }
  tasks[taskIndex].transform.tileFactors.assign(tileFactors.begin(),
                                                tileFactors.end());
  return true;
}

// Assigns a non-empty fusion group label so analytical estimators can model
// tasks in the same group as fused without rewriting the IR.
bool DataflowGraph::setTaskFuseGroup(unsigned taskIndex,
                                     llvm::StringRef fuseGroup,
                                     std::string &error) {
  error.clear();
  if (taskIndex >= tasks.size()) {
    error = "task index out of range";
    return false;
  }
  if (fuseGroup.empty()) {
    error = "fuseGroup must be non-empty";
    return false;
  }
  tasks[taskIndex].transform.fuseGroup = fuseGroup.str();
  return true;
}

//===----------------------------------------------------------------------===//
// Analytical Data Transformations
//===----------------------------------------------------------------------===//

// Models replicating a data object into `copyCount` copies (e.g., 2 local
// copies to avoid bank contention). Must be positive.
bool DataflowGraph::setDataCopyCount(unsigned dataIndex, unsigned copyCount,
                                     std::string &error) {
  error.clear();
  if (dataIndex >= data.size()) {
    error = "data index out of range";
    return false;
  }
  if (copyCount == 0) {
    error = "copyCount must be positive";
    return false;
  }
  data[dataIndex].transform.copyCount = copyCount;
  return true;
}

// Models internal axis ordering of a ranked tensor/memref in memory (e.g.,
// {0, 1} for row-major vs {1, 0} for transposed column-major). Distinct from
// `setDataPlacement`, which chooses which physical memory holds the data.
bool DataflowGraph::setDataLayoutOrder(unsigned dataIndex,
                                       llvm::ArrayRef<int64_t> layoutOrder,
                                       std::string &error) {
  error.clear();
  if (dataIndex >= data.size()) {
    error = "data index out of range";
    return false;
  }
  if (!layoutOrder.empty()) {
    auto shaped = dyn_cast_or_null<ShapedType>(data[dataIndex].getType());
    if (!shaped || !shaped.hasRank()) {
      error = "layoutOrder requires a ranked shaped type";
      return false;
    }
    int64_t rank = shaped.getRank();
    if (static_cast<int64_t>(layoutOrder.size()) != rank) {
      error = "layoutOrder length must match data rank";
      return false;
    }
    llvm::SmallVector<bool> seen(rank, false);
    for (int64_t axis : layoutOrder) {
      if (axis < 0 || axis >= rank || seen[axis]) {
        error = "layoutOrder must be a permutation of 0..rank-1";
        return false;
      }
      seen[axis] = true;
    }
  }
  data[dataIndex].transform.layoutOrder.assign(layoutOrder.begin(),
                                               layoutOrder.end());
  return true;
}

// Assigns which target MemoryResource holds this data object (e.g., on-chip
// SRAM vs off-chip DRAM), as opposed to `setDataLayoutOrder` which controls
// axis ordering within that buffer.
// TODO: Populate concrete MemoryResource instances (banks, capacities,
// bandwidths) from the target architecture spec.
bool DataflowGraph::setDataPlacement(unsigned dataIndex,
                                     const MemoryResource *memory,
                                     std::string &error) {
  error.clear();
  if (dataIndex >= data.size()) {
    error = "data index out of range";
    return false;
  }
  if (!memory) {
    error = "placement memory resource must be non-null";
    return false;
  }
  data[dataIndex].transform.placement = memory;
  return true;
}

// Models partitioning a ranked tensor/memref across dimensions (e.g., {2, 1}
// splits axis 0 into 2 shards). Length must match rank and all entries > 0.
bool DataflowGraph::setDataShardFactors(unsigned dataIndex,
                                        llvm::ArrayRef<int64_t> shardFactors,
                                        std::string &error) {
  error.clear();
  if (dataIndex >= data.size()) {
    error = "data index out of range";
    return false;
  }
  if (!shardFactors.empty()) {
    auto shaped = dyn_cast_or_null<ShapedType>(data[dataIndex].getType());
    if (!shaped || !shaped.hasRank()) {
      error = "shardFactors requires a ranked shaped type";
      return false;
    }
    if (static_cast<int64_t>(shardFactors.size()) != shaped.getRank()) {
      error = "shardFactors length must match data rank";
      return false;
    }
    for (int64_t factor : shardFactors) {
      if (factor <= 0) {
        error = "shardFactors entries must be positive";
        return false;
      }
    }
  }
  data[dataIndex].transform.shardFactors.assign(shardFactors.begin(),
                                                shardFactors.end());
  return true;
}

// Estimates transfer latency in clock cycles for one data-carrying edge using
// a backend-provided hardware CommunicationChannel.
std::optional<double> DataflowGraph::estimateCommunicationCycles(
    unsigned edgeIndex, const CommunicationChannel &channel) const {
  if (edgeIndex >= communications.size() ||
      !communications[edgeIndex].carriesData()) {
    return std::nullopt;
  }
  auto bytes = data[communications[edgeIndex].data].getSizeBytes();
  if (!bytes) {
    return std::nullopt;
  }
  auto cycles = channel.estimateTransferCycles(*bytes);
  if (!cycles || !std::isfinite(*cycles) || *cycles < 0) {
    return std::nullopt;
  }
  return cycles;
}

// Prints tasks, data objects, and communication edges in a stable, readable
// format for debugging and FileCheck tests.
void DataflowGraph::print(llvm::raw_ostream &os) const {
  func::FuncOp fn = function;
  os << "dataflow_graph @" << (fn ? fn.getSymName() : "<null>") << "\n";

  for (unsigned i = 0; i < tasks.size(); ++i) {
    os << "  task " << i << ": @" << tasks[i].getTaskOp().getTaskName() << "\n";
  }

  for (unsigned i = 0; i < data.size(); ++i) {
    const TaskData &entry = data[i];
    os << "  data " << i << ": type=" << entry.getType() << " bytes=";
    if (auto bytes = entry.getSizeBytes()) {
      os << *bytes;
    } else {
      os << "unknown";
    }
    os << " producer=";
    if (entry.producer) {
      os << *entry.producer;
    } else {
      os << "external";
    }
    if (Value buf = entry.getBuffer()) {
      os << " buffer=";
      if (auto arg = dyn_cast<BlockArgument>(buf)) {
        os << "arg" << arg.getArgNumber();
      } else if (Operation *defOp = buf.getDefiningOp()) {
        os << defOp->getName().getStringRef();
      } else {
        os << "unknown";
      }
    }
    os << "\n";
  }

  for (unsigned i = 0; i < communications.size(); ++i) {
    const TaskCommunication &edge = communications[i];
    os << "  comm " << i << ": producer=";
    if (edge.producer) {
      os << *edge.producer;
    } else {
      os << "external";
    }
    os << " -> consumer=" << edge.consumer
       << " operand=" << edge.consumerOperand << " data=" << edge.data
       << " carries_data=" << (edge.carriesData() ? 1 : 0) << "\n";
  }
}

namespace {

struct DumpDataflowGraphPass
    : public PassWrapper<DumpDataflowGraphPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DumpDataflowGraphPass)

  StringRef getArgument() const override {
    return "dump-taskflow-dataflow-graph";
  }

  StringRef getDescription() const override {
    return "Builds and prints the Taskflow DataflowGraph for each function";
  }

  void runOnOperation() override {
    for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
      DataflowGraph graph;
      std::string error;
      if (!graph.build(func, error)) {
        func->emitError() << error;
        signalPassFailure();
        return;
      }
      graph.print(llvm::errs());
    }
  }
};

} // namespace

void mlir::taskflow::registerDumpDataflowGraphPass() {
  PassRegistration<DumpDataflowGraphPass>();
}
