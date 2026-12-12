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
//   %ch = taskflow.channel %a
//   %b  = taskflow.task @B value_inputs(%ch)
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

// Traces a memref result back to the original storage-owning buffer
// (`memref.alloc`, `memref.alloca`, or function argument).
//
// In Taskflow IR, each read/write task returns a new SSA memref value even
// though all of them access the same physical buffer:
//   %buf = memref.alloc() : memref<4xi32>
//   %r   = taskflow.task @read  will_reads(%buf) ... { ^bb0(%in): yield %in }
//   %w   = taskflow.task @write will_writes(%r) ... { ^bb0(%out): yield %out }
// Walking backwards: %w (result 0 of @write) -> yield operand %out (arg 0) ->
// matching input memref (%buf via original_write_memrefs or %r via will_writes)
// -> stops at `memref.alloc` (%buf).
Value resolveBuffer(Value value) {
  llvm::DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    value = skipChannelAndCast(value);
    if (!value || !isa<BaseMemRefType>(value.getType())) {
      return {};
    }

    // Stop at function arguments or non-task ops (such as memref.alloc).
    auto result = dyn_cast<OpResult>(value);
    if (!result) {
      return value;
    }
    auto task = dyn_cast<TaskflowTaskOp>(result.getOwner());
    if (!task) {
      return value;
    }

    // Map this task result (`done_reads` / `done_writes`) through `yield` to
    // the body block argument that produced it.
    auto yield =
        dyn_cast<TaskflowYieldOp>(task.getBody().front().getTerminator());
    unsigned resNum = result.getResultNumber();
    if (!yield || resNum >= yield.getNumOperands()) {
      return {};
    }
    auto arg = dyn_cast<BlockArgument>(yield.getOperand(resNum));
    if (!arg || arg.getOwner() != &task.getBody().front()) {
      return {};
    }

    // Jump from that body argument to the matching input memref (preferring
    // `original_*_memrefs`, falling back to `will_reads`/`will_writes`).
    unsigned argNum = arg.getArgNumber();
    unsigned numReads = task.getWillReads().size();
    if (argNum < numReads) {
      value = argNum < task.getOriginalReadMemrefs().size()
                  ? task.getOriginalReadMemrefs()[argNum]
                  : task.getWillReads()[argNum];
    } else if (argNum - numReads < task.getWillWrites().size()) {
      unsigned writeIdx = argNum - numReads;
      value = writeIdx < task.getOriginalWriteMemrefs().size()
                  ? task.getOriginalWriteMemrefs()[writeIdx]
                  : task.getWillWrites()[writeIdx];
    } else {
      return {};
    }
  }
  return {};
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

  // Step 3: Build the deduplicated `data` node table.
  // Each unique MLIR value gets one `TaskData` entry and index (`dataIdx`).
  // For example, if @A produces `%a` and both @B and @C consume `%a`, both
  // edges reference the same `dataIdx` so data transforms (copy, placement,
  // layout, sharding) apply consistently to that single data object.
  llvm::DenseMap<Value, unsigned> dataIndexOf;
  auto getOrAddData = [&](Value rawValue) -> unsigned {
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

  // Register every task output first so unused results still appear in `data`.
  for (const TaskflowTaskNode &node : tasks) {
    for (Value result : node.getOperation()->getResults()) {
      getOrAddData(result);
    }
  }

  // Step 4: Create one communication edge for each input of each task.
  for (unsigned consumerIdx = 0; consumerIdx < tasks.size(); ++consumerIdx) {
    TaskflowTaskOp task = tasks[consumerIdx].getTaskOp();
    unsigned operandIdx = 0;

    auto addInputEdge = [&](Value input, bool requiresData) {
      unsigned dataIdx = getOrAddData(input);
      communications.emplace_back(data[dataIdx].producer, consumerIdx, dataIdx,
                                  operandIdx++, requiresData);
    };

    for (Value readMemref : task.getWillReads()) {
      addInputEdge(readMemref, /*requiresData=*/true);
    }
    for (Value writeMemref : task.getWillWrites()) {
      addInputEdge(writeMemref, /*requiresData=*/true);
    }
    for (Value valInput : task.getValueInputs()) {
      // A memref passed via `value_inputs` is only a sync token, not data.
      bool requiresData = !isa<BaseMemRefType>(valInput.getType());
      addInputEdge(valInput, requiresData);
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
