//===- TaskflowDependencyAnalysis.cpp - Taskflow dependency edges ---------===//
//
// Block-level producer-consumer dependency and memref alias helpers for
// Taskflow tasks.
//
//===----------------------------------------------------------------------===//

#include "TaskflowDialect/Analysis/TaskflowDependencyAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;
using namespace mlir::taskflow;

// Extracts producer -> consumer dependency edges across tasks within `block`.
//
// In post-bufferized IR, tasks write into physical `outs(...)` buffers without
// returning memref SSA values, so `%buf.getDefiningOp()` points to the buffer
// allocation rather than the writer task. This helper recovers edges from:
//   1. Direct SSA value edges (scalar/tensor task results).
//   2. RAW buffer edges (`outs(%buf)` of a producer -> `ins(%buf)` of a
//      downstream consumer in the same block, tracking base storage roots).
//
// Example:
//   %buf = memref.alloc() : memref<16xf32>
//   taskflow.task @Task_0 ins(%a)   outs(%buf)  // produces %buf
//   taskflow.task @Task_1 ins(%buf) outs(%out1) // RAW edge: Task_0 -> Task_1
SmallVector<std::pair<TaskflowTaskOp, TaskflowTaskOp>>
mlir::taskflow::collectBlockTaskDependencies(Block &block) {
  llvm::SetVector<std::pair<Operation *, Operation *>> unique_edges;
  llvm::DenseMap<Value, SmallVector<TaskflowTaskOp, 2>> active_value_writers;
  llvm::DenseMap<Attribute, SmallVector<TaskflowTaskOp, 2>>
      active_global_writers;

  auto add_edge = [&](TaskflowTaskOp producer, TaskflowTaskOp consumer) {
    if (producer && consumer && producer != consumer) {
      unique_edges.insert({producer.getOperation(), consumer.getOperation()});
    }
  };
  auto peel_identity_casts = [](Value value) {
    llvm::SmallPtrSet<Value, 4> seen;
    while (value && seen.insert(value).second) {
      if (auto cast_op = value.getDefiningOp<memref::CastOp>()) {
        value = cast_op.getSource();
        continue;
      }
      break;
    }
    return value;
  };
  auto get_writers = [&](Value base) -> SmallVector<TaskflowTaskOp, 2> & {
    if (auto global_op = base.getDefiningOp<memref::GetGlobalOp>()) {
      return active_global_writers[global_op.getNameAttr()];
    }
    return active_value_writers[base];
  };

  for (Operation &op : block) {
    auto task = dyn_cast<TaskflowTaskOp>(&op);
    if (!task) {
      continue;
    }
    for (Value operand : task->getOperands()) {
      if (auto producer = operand.getDefiningOp<TaskflowTaskOp>();
          producer && producer->getBlock() == &block) {
        add_edge(producer, task);
      }
    }
    for (Value mem : task.getReadMemRefs()) {
      for (TaskflowTaskOp writer : get_writers(getBaseMemRef(mem))) {
        add_edge(writer, task);
      }
    }
    for (Value mem : task.getOutputs()) {
      Value stripped = peel_identity_casts(mem);
      Value base = getBaseMemRef(stripped);
      auto &writers = get_writers(base);
      if (stripped == base) {
        writers.assign({task});
      } else if (!llvm::is_contained(writers, task)) {
        writers.push_back(task);
      }
    }
  }

  SmallVector<std::pair<TaskflowTaskOp, TaskflowTaskOp>> result;
  result.reserve(unique_edges.size());
  for (auto [producer_op, consumer_op] : unique_edges) {
    result.emplace_back(cast<TaskflowTaskOp>(producer_op),
        cast<TaskflowTaskOp>(consumer_op));
  }
  return result;
}

Value mlir::taskflow::getBaseMemRef(Value value) {
  llvm::SmallPtrSet<Value, 4> seen;
  while (value && seen.insert(value).second) {
    if (auto view = value.getDefiningOp<ViewLikeOpInterface>()) {
      value = view.getViewSource();
      continue;
    }
    if (auto cast_op = value.getDefiningOp<memref::CastOp>()) {
      value = cast_op.getSource();
      continue;
    }
    break;
  }
  return value;
}

bool mlir::taskflow::mayAliasMemRef(Value memref_a, Value memref_b) {
  Value root_a = getBaseMemRef(memref_a);
  Value root_b = getBaseMemRef(memref_b);
  if (root_a == root_b) {
    return true;
  }
  auto is_local_alloc = [](Value root) {
    return isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(
        root.getDefiningOp());
  };
  auto is_func_entry_arg = [](Value root) {
    auto arg = dyn_cast<BlockArgument>(root);
    return arg && arg.getOwner()->isEntryBlock() &&
           isa_and_nonnull<func::FuncOp>(arg.getOwner()->getParentOp());
  };
  auto global_a = root_a.getDefiningOp<memref::GetGlobalOp>();
  auto global_b = root_b.getDefiningOp<memref::GetGlobalOp>();

  // Fresh local allocations cannot overlap distinct allocs, globals, or
  // function entry arguments, but may flow into CFG phi args or opaque ops.
  if (is_local_alloc(root_a)) {
    return !(is_local_alloc(root_b) || global_b || is_func_entry_arg(root_b));
  }
  if (is_local_alloc(root_b)) {
    return !(is_local_alloc(root_a) || global_a || is_func_entry_arg(root_a));
  }
  if (global_a && global_b) {
    return global_a.getName() == global_b.getName();
  }
  // Under the C-kernel non-aliasing buffer convention, distinct `func.func`
  // entry arguments do not overlap each other, but a caller could still pass a
  // global buffer as an entry argument (`global_a` vs `entry_arg` -> true).
  if (is_func_entry_arg(root_a) && is_func_entry_arg(root_b)) {
    return false;
  }
  return true;
}

bool mlir::taskflow::hasUnscopedMemoryEffects(Operation *op) {
  if (isa<CallOpInterface>(op)) {
    return true;
  }
  if (auto mem_op = dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<MemoryEffects::EffectInstance> effects;
    mem_op.getEffects(effects);
    for (const auto &effect : effects) {
      if (!effect.getValue() &&
          isa<MemoryEffects::Read, MemoryEffects::Write, MemoryEffects::Free>(
              effect.getEffect())) {
        return true;
      }
    }
    return false;
  }
  return !op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() && !isPure(op);
}

bool mlir::taskflow::hasOpaqueTaskBodyEffects(TaskflowTaskOp task) {
  bool opaque = false;
  task.getBody().walk([&](Operation *op) {
    if (isa<TaskflowTaskOp, TaskflowHyperblockOp, TaskflowCounterOp>(op) ||
        op->hasTrait<OpTrait::IsTerminator>()) {
      return WalkResult::advance();
    }
    if (isa<memref::GetGlobalOp>(op) || hasUnscopedMemoryEffects(op)) {
      opaque = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return opaque;
}
