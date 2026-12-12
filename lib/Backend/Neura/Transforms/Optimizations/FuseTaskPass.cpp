//===- FuseTaskPass.cpp - Task fusion for Taskflow dialect ----------------===//
//
// Fuses taskflow.task ops by merging counter chains and hyperblock bodies.
// Supports producer-consumer fusion (with intermediate store/load elimination)
// and sibling fusion (with shared input deduplication).
//
//===----------------------------------------------------------------------===//

#include "Backend/Neura/NeuraBackendPasses.h"
#include "Conversion/NeuraConversionPasses.h"
#include "NeuraDialect/Architecture/Architecture.h"
#include "NeuraDialect/Mapping/mapping_util.h"
#include "NeuraDialect/NeuraOps.h"
#include "NeuraDialect/NeuraPasses.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "fuse-task"

using namespace mlir;
using namespace mlir::taskflow;

namespace {

//===----------------------------------------------------------------------===//
// Counter chain & hyperblock utilities
//===----------------------------------------------------------------------===//

static std::optional<int64_t> getConstantIntValue(Value val) {
  if (auto cst = val.getDefiningOp<arith::ConstantIndexOp>()) {
    return cst.value();
  }
  if (auto cst = val.getDefiningOp<arith::ConstantIntOp>()) {
    return cst.value();
  }
  return std::nullopt;
}

// Extracts all TaskflowCounterOps from a task body in definition order.
static SmallVector<TaskflowCounterOp> extractCounterChain(TaskflowTaskOp task) {
  SmallVector<TaskflowCounterOp> chain;
  for (Operation &op : task.getBody().front()) {
    if (auto counter = dyn_cast<TaskflowCounterOp>(&op)) {
      chain.push_back(counter);
    }
  }
  return chain;
}

// Returns true if two counter chains have identical constant bounds, steps, and
// parent-child topology.
static bool counterChainsMatch(ArrayRef<TaskflowCounterOp> counters_a,
                               ArrayRef<TaskflowCounterOp> counters_b) {
  if (counters_a.size() != counters_b.size()) {
    return false;
  }
  llvm::SmallDenseMap<Value, unsigned> index_of_a, index_of_b;
  for (unsigned i = 0; i < counters_a.size(); ++i) {
    TaskflowCounterOp counter_a = counters_a[i];
    TaskflowCounterOp counter_b = counters_b[i];
    auto lower_a = getConstantIntValue(counter_a.getLowerBound());
    auto lower_b = getConstantIntValue(counter_b.getLowerBound());
    auto upper_a = getConstantIntValue(counter_a.getUpperBound());
    auto upper_b = getConstantIntValue(counter_b.getUpperBound());
    auto step_a = getConstantIntValue(counter_a.getStep());
    auto step_b = getConstantIntValue(counter_b.getStep());
    if (!lower_a || !lower_b || !upper_a || !upper_b || !step_a || !step_b ||
        *lower_a != *lower_b || *upper_a != *upper_b ||
        *step_a != *step_b ||
            counter_a.getResult().getType() != counter_b.getResult().getType()) {
      return false;
    }
    Value parent_a = counter_a.getParentIndex();
    Value parent_b = counter_b.getParentIndex();
    if (static_cast<bool>(parent_a) != static_cast<bool>(parent_b)) {
      return false;
    }
    if (parent_a && (!index_of_a.count(parent_a) ||
        !index_of_b.count(parent_b) ||
            index_of_a[parent_a] != index_of_b[parent_b])) {
      return false;
    }
    index_of_a[counter_a.getResult()] = i;
    index_of_b[counter_b.getResult()] = i;
  }
  return true;
}

// Returns the unique TaskflowHyperblockOp in a task body, or nullptr otherwise.
static TaskflowHyperblockOp findHyperblock(TaskflowTaskOp task) {
  TaskflowHyperblockOp result = nullptr;
  for (Operation &op : task.getBody().front()) {
    if (auto hb = dyn_cast<TaskflowHyperblockOp>(&op)) {
      if (result) {
        return nullptr;
      }
      result = hb;
    }
  }
  return result;
}

// Extracts the inner scf::ForOp in `hb` if at most one exists; sets `valid` to
// false when multiple top-level scf::ForOps appear inside `hb`.
static scf::ForOp findInnerForOp(TaskflowHyperblockOp hb,
                                 bool *valid = nullptr) {
  if (valid) {
    *valid = true;
  }
  scf::ForOp result = nullptr;
  for (Operation &op : hb.getBody().front()) {
    if (auto f = dyn_cast<scf::ForOp>(&op)) {
      if (result) {
        if (valid) {
          *valid = false;
        }
        return nullptr;
      }
      result = f;
    }
  }
  return result;
}

// Returns true if two scf::ForOp loops have identical constant bounds and step.
static bool scfForBoundsMatch(scf::ForOp for_a, scf::ForOp for_b) {
  auto lower_a = getConstantIntValue(for_a.getLowerBound());
  auto lower_b = getConstantIntValue(for_b.getLowerBound());
  auto upper_a = getConstantIntValue(for_a.getUpperBound());
  auto upper_b = getConstantIntValue(for_b.getUpperBound());
  auto step_a = getConstantIntValue(for_a.getStep());
  auto step_b = getConstantIntValue(for_b.getStep());
  return lower_a && lower_b && upper_a && upper_b && step_a && step_b &&
      *lower_a == *lower_b && *upper_a == *upper_b &&
         *step_a == *step_b;
}

//===----------------------------------------------------------------------===//
// Legality checks
//===----------------------------------------------------------------------===//

// Peels view and cast operations back to the underlying root memref value.
static Value getBaseMemRef(Value value) {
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

// Conservatively returns true if two memref values may refer to overlapping
// underlying storage (through views/casts, globals, CFG phi args, or calls).
static bool mayAliasMemRef(Value memref_a, Value memref_b) {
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

// Returns true if `op` can touch arbitrary/unattributed memory (such as a call
// or an op with unknown or value-unscoped memory effects).
static bool hasUnscopedMemoryEffects(Operation *op) {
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

// Returns true if an `IsolatedFromAbove` task body internally accesses symbol
// globals or executes calls / unscoped memory effects not visible on
// `ins`/`outs`.
static bool hasOpaqueTaskBodyEffects(TaskflowTaskOp task) {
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

// Returns true if `first_task` and `second_task` are post-bufferized tasks
// without hidden
// global/call body effects in the same block with `first_task` preceding
// `second_task`.
static bool canFuseTasks(TaskflowTaskOp first_task,
    TaskflowTaskOp second_task) {
  return first_task && second_task && first_task != second_task &&
      first_task.isBufferized() && second_task.isBufferized() &&
         first_task->getBlock() == second_task->getBlock() &&
             first_task->isBeforeInBlock(second_task) &&
         !hasOpaqueTaskBodyEffects(first_task) &&
             !hasOpaqueTaskBodyEffects(second_task);
}

// Returns true if any written buffer (`outs`) or SSA result of `producer`
// feeds or may alias `consumer`'s inputs (`ins`).
static bool hasProducerConsumerRelation(TaskflowTaskOp producer,
                                        TaskflowTaskOp consumer) {
  SmallVector<Value> cons_reads = consumer.getReadMemRefs();
  for (Value written_buf : producer.getOutputs()) {
    for (Value read_buf : cons_reads) {
      if (mayAliasMemRef(written_buf, read_buf)) {
        return true;
      }
    }
  }
  for (Value res : producer.getResults()) {
    if (llvm::is_contained(consumer.getInputs(), res)) {
      return true;
    }
  }
  return false;
}

// Returns true if sinking `first_task` down to `second_task` would cross any op
// (including
// nested regions) that accesses/aliases `first_task`'s outputs/results,
// mutates/aliases
// any buffer read by `first_task` (forward-motion WAR), or has opaque memory
// effects.
static bool hasInterveningHazards(TaskflowTaskOp first_task,
    TaskflowTaskOp second_task) {
  SmallVector<Value> first_outs(first_task.getOutputs().begin(),
      first_task.getOutputs().end());
  llvm::SmallPtrSet<Value, 8> first_results(first_task.getResults().begin(),
                                         first_task.getResults().end());
  SmallVector<Value> first_reads = first_task.getReadMemRefs();

  auto aliasesAny = [](Value value, ArrayRef<Value> list) {
    return isa<BaseMemRefType>(value.getType()) &&
           llvm::any_of(list, [&](Value item) { return mayAliasMemRef(value,
               item); });
  };

  for (Operation *op = first_task->getNextNode(); op &&
      op != second_task.getOperation();
       op = op->getNextNode()) {
    bool found = false;
    op->walk([&](Operation *nested) {
      if (auto mid_task = dyn_cast<TaskflowTaskOp>(nested)) {
        if (hasOpaqueTaskBodyEffects(mid_task)) {
          found = true;
          return WalkResult::interrupt();
        }
        for (Value out : mid_task.getOutputs()) {
          if (aliasesAny(out, first_reads) || aliasesAny(out, first_outs)) {
            found = true;
            return WalkResult::interrupt();
          }
        }
        for (Value in_v : mid_task.getInputs()) {
          if (first_results.count(in_v) || aliasesAny(in_v, first_outs)) {
            found = true;
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      }
      if (auto parent_task = nested->getParentOfType<TaskflowTaskOp>();
          parent_task && op->isAncestor(parent_task)) {
        return WalkResult::advance();
      }
      if (hasUnscopedMemoryEffects(nested)) {
        found = true;
        return WalkResult::interrupt();
      }
      for (Value value : nested->getOperands()) {
        if (first_results.count(value) || aliasesAny(value, first_outs)) {
          found = true;
          return WalkResult::interrupt();
        }
        if (!isPure(nested) && aliasesAny(value, first_reads)) {
          found = true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (found) {
      return true;
    }
  }
  return false;
}

// Returns true if `first_task` and `second_task` share at least one input,
// write to non-aliasing
// output buffers, and have no direct or transitive dependency path between
// them.
static bool areSiblingTasks(TaskflowTaskOp first_task,
    TaskflowTaskOp second_task) {
  llvm::SmallPtrSet<Value, 8> first_inputs(first_task.getInputs().begin(),
                                        first_task.getInputs().end());
  bool share = llvm::any_of(second_task.getInputs(),
                            [&](Value value) { return first_inputs.count(value); });
  if (!share || hasProducerConsumerRelation(first_task, second_task) ||
      hasProducerConsumerRelation(second_task, first_task) ||
          hasInterveningHazards(first_task, second_task)) {
    return false;
  }
  for (Value w1 : first_task.getOutputs()) {
    for (Value w2 : second_task.getOutputs()) {
      if (mayAliasMemRef(w1, w2)) {
        return false;
      }
    }
  }
  // Reject if any intervening task (top-level or nested) feeds `second_task`.
  for (Operation *op = first_task->getNextNode(); op &&
      op != second_task.getOperation();
       op = op->getNextNode()) {
    bool feeds_t2 = false;
    op->walk([&](TaskflowTaskOp mid) {
      if (hasProducerConsumerRelation(mid, second_task)) {
        feeds_t2 = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (feeds_t2) {
      return false;
    }
  }
  return true;
}

// Returns true if `producer` returns no SSA scalar results,
// `intermediate_memref`
// is an unaliased local allocation (or a sole-use `func.func` scratch argument
// per Polygeist C-kernel convention in `test/neura/kernel_fusion/kernel.cpp`)
// whose ONLY users in the function are `{producer, consumer}`, and no secondary
// buffer hazards exist between `producer` and `consumer`.
static bool hasSingleConsumerOutput(TaskflowTaskOp producer,
                                    TaskflowTaskOp consumer,
                                    Value intermediate_memref) {
  if (!producer.getResults().empty()) {
    return false;
  }
  bool is_private_alloc = isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(
      intermediate_memref.getDefiningOp());
  bool is_func_scratch_arg = false;
  if (auto arg = dyn_cast<BlockArgument>(intermediate_memref)) {
    if (auto fn =
        dyn_cast_or_null<func::FuncOp>(arg.getOwner()->getParentOp())) {
      // Only function entry block arguments qualify under the C-kernel scratch
      // argument convention (never CFG non-entry phi arguments), and only when
      // no op in `fn` accesses globals or calls that could observe the buffer.
      if (&fn.getBody().front() == arg.getOwner()) {
        bool has_global_or_call = false;
        fn.walk([&](Operation *op) {
          if (isa<TaskflowTaskOp, TaskflowHyperblockOp, TaskflowCounterOp,
                  func::FuncOp>(op) ||
              op->hasTrait<OpTrait::IsTerminator>()) {
            return WalkResult::advance();
          }
          if (auto parent_t = op->getParentOfType<TaskflowTaskOp>();
              parent_t == producer || parent_t == consumer) {
            return WalkResult::advance();
          }
          if (isa<memref::GetGlobalOp>(op) || hasUnscopedMemoryEffects(op)) {
            has_global_or_call = true;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
        is_func_scratch_arg = !has_global_or_call;
      }
    }
  }
  if (!is_private_alloc && !is_func_scratch_arg) {
    return false;
  }
  for (Operation *user : intermediate_memref.getUsers()) {
    if (user != producer.getOperation() && user != consumer.getOperation()) {
      return false;
    }
  }
  if (hasProducerConsumerRelation(consumer, producer)) {
    return false;
  }
  for (Value p_in : producer.getReadMemRefs()) {
    if (mayAliasMemRef(p_in, intermediate_memref)) {
      return false;
    }
  }
  for (Value c_in : consumer.getReadMemRefs()) {
    if (c_in != intermediate_memref &&
        mayAliasMemRef(c_in, intermediate_memref)) {
      return false;
    }
  }
  for (Value c_out : consumer.getOutputs()) {
    if (mayAliasMemRef(c_out, intermediate_memref)) {
      return false;
    }
  }
  for (Value out : producer.getOutputs()) {
    if (out == intermediate_memref) {
      continue;
    }
    if (mayAliasMemRef(out, intermediate_memref)) {
      return false;
    }
    for (Value c_in : consumer.getReadMemRefs()) {
      if (mayAliasMemRef(out, c_in)) {
        return false;
      }
    }
    for (Value c_out : consumer.getOutputs()) {
      if (mayAliasMemRef(out, c_out)) {
        return false;
      }
    }
  }
  return true;
}

// Verifies that `producer`'s write to `intermediate_memref` can be legally
// replaced by direct in-register forwarding to `consumer`'s loads:
//   Before: producer stores %val -> %tmp[%i, %j]; consumer loads %tmp[%i, %j]
//   After:  fused task computes %val and feeds consumer ops directly (no %tmp)
// Rejects in-place RMW, zero/multiple/nested stores, non-load uses, or
// mismatched access coordinates (such as transpose `%tmp[%j, %i]` or stencil
// `%tmp[%i + 1]`).
static bool canForwardIntermediateAccesses(TaskflowTaskOp producer,
                                           TaskflowTaskOp consumer,
                                           Value intermediate_memref) {
  auto prod_hb = findHyperblock(producer);
  auto cons_hb = findHyperblock(consumer);
  if (!prod_hb || !cons_hb) {
    return false;
  }

  Block &prod_body = producer.getBody().front();
  Block &cons_body = consumer.getBody().front();
  auto prod_ins = producer.getInputs();
  auto prod_outs = producer.getOutputs();
  auto cons_ins = consumer.getInputs();

  for (Value in_v : prod_ins) {
    if (in_v == intermediate_memref) {
      return false;
    }
  }

  BlockArgument prod_intermediate_arg = nullptr;
  unsigned prod_count = 0;
  for (unsigned i = 0; i < prod_outs.size(); ++i) {
    if (prod_outs[i] == intermediate_memref) {
      prod_intermediate_arg = prod_body.getArgument(prod_ins.size() + i);
      ++prod_count;
    }
  }
  BlockArgument cons_intermediate_arg = nullptr;
  unsigned cons_count = 0;
  for (unsigned i = 0; i < cons_ins.size(); ++i) {
    if (cons_ins[i] == intermediate_memref) {
      cons_intermediate_arg = cons_body.getArgument(i);
      ++cons_count;
    }
  }
  if (prod_count != 1 || cons_count != 1) {
    return false;
  }

  auto prod_for = findInnerForOp(prod_hb);
  auto cons_for = findInnerForOp(cons_hb);
  if (static_cast<bool>(prod_for) != static_cast<bool>(cons_for)) {
    return false;
  }

  Block *prod_active_block =
      prod_for ? prod_for.getBody() : &prod_hb.getBody().front();
  Block *cons_active_block =
      cons_for ? cons_for.getBody() : &cons_hb.getBody().front();

  if (!prod_intermediate_arg.hasOneUse()) {
    return false;
  }
  auto store_op =
      dyn_cast<memref::StoreOp>(*prod_intermediate_arg.getUsers().begin());
  if (!store_op || store_op->getBlock() != prod_active_block ||
      store_op.getMemRef() != prod_intermediate_arg) {
    return false;
  }

  // Require store coordinates to be injective across all active loop IVs (with
  // trip count > 1) so distinct iterations never overwrite the same element.
  auto hasMultiTrip = [](Value lb_v, Value ub_v, Value step_v) -> bool {
    auto lb = getConstantIntValue(lb_v);
    auto ub = getConstantIntValue(ub_v);
    auto step = getConstantIntValue(step_v);
    return !lb || !ub || !step || *step <= 0 ||
           (*ub > *lb && (static_cast<uint64_t>(*ub) -
                          static_cast<uint64_t>(*lb)) >
                             static_cast<uint64_t>(*step));
  };
  llvm::SmallPtrSet<Value, 4> store_index_set(store_op.getIndices().begin(),
                                              store_op.getIndices().end());
  Block &p_hb_entry = prod_hb.getBody().front();
  for (unsigned i = 0; i < p_hb_entry.getNumArguments(); ++i) {
    bool multi = true;
    if (i < prod_hb.getIndices().size()) {
      if (auto ctr =
              prod_hb.getIndices()[i].getDefiningOp<TaskflowCounterOp>()) {
        multi =
            hasMultiTrip(ctr.getLowerBound(), ctr.getUpperBound(),
                ctr.getStep());
      }
    }
    if (multi && !store_index_set.count(p_hb_entry.getArgument(i))) {
      return false;
    }
  }
  // Every multi-trip counter in `producer` (including outer parent counters)
  // must drive `prod_hb` and appear in `store_index_set`.
  for (TaskflowCounterOp ctr : extractCounterChain(producer)) {
    if (!hasMultiTrip(ctr.getLowerBound(), ctr.getUpperBound(),
                      ctr.getStep())) {
      continue;
    }
    auto it = llvm::find(prod_hb.getIndices(), ctr.getResult());
    if (it == prod_hb.getIndices().end()) {
      return false;
    }
    unsigned k = std::distance(prod_hb.getIndices().begin(), it);
    if (k >= p_hb_entry.getNumArguments() ||
        !store_index_set.count(p_hb_entry.getArgument(k))) {
      return false;
    }
  }
  if (prod_for &&
      hasMultiTrip(prod_for.getLowerBound(), prod_for.getUpperBound(),
                   prod_for.getStep()) &&
      !store_index_set.count(prod_for.getInductionVar())) {
    return false;
  }

  auto areEquivalentIndices = [&](Value p_idx, Value c_idx) -> bool {
    if (prod_for && cons_for && p_idx == prod_for.getInductionVar() &&
        c_idx == cons_for.getInductionVar()) {
      return true;
    }
    auto p_arg = dyn_cast<BlockArgument>(p_idx);
    auto c_arg = dyn_cast<BlockArgument>(c_idx);
    if (p_arg && c_arg) {
      Block &p_hb_block = prod_hb.getBody().front();
      Block &c_hb_block = cons_hb.getBody().front();
      if (p_arg.getOwner() == &p_hb_block && c_arg.getOwner() == &c_hb_block) {
        return p_arg.getArgNumber() == c_arg.getArgNumber();
      }
      if (p_arg.getOwner() == &prod_body && c_arg.getOwner() == &cons_body &&
          p_arg.getArgNumber() < prod_ins.size() &&
          c_arg.getArgNumber() < cons_ins.size()) {
        return prod_ins[p_arg.getArgNumber()] == cons_ins[c_arg.getArgNumber()];
      }
    }
    Attribute p_const, c_const;
    if (matchPattern(p_idx, m_Constant(&p_const)) &&
        matchPattern(c_idx, m_Constant(&c_const))) {
      return p_const == c_const;
    }
    return false;
  };

  if (cons_intermediate_arg.use_empty()) {
    return false;
  }
  for (Operation *user : cons_intermediate_arg.getUsers()) {
    auto load_op = dyn_cast<memref::LoadOp>(user);
    if (!load_op || load_op->getBlock() != cons_active_block ||
        load_op.getMemRef() != cons_intermediate_arg ||
        load_op.getIndices().size() != store_op.getIndices().size()) {
      return false;
    }
    for (auto [p_idx, c_idx] :
         llvm::zip(store_op.getIndices(), load_op.getIndices())) {
      if (!areEquivalentIndices(p_idx, c_idx)) {
        return false;
      }
    }
  }
  return true;
}

// Returns true if two tasks have compatible counter chains or inner scf.for
// loops without hyperblock iter_args.
static bool haveMatchingLoopStructure(TaskflowTaskOp first_task,
    TaskflowTaskOp second_task) {
  auto first_hyperblock = findHyperblock(first_task);
  auto second_hyperblock = findHyperblock(second_task);
  if (!first_hyperblock || !second_hyperblock ||
      !first_hyperblock.getIterArgs().empty() ||
      !second_hyperblock.getIterArgs().empty() ||
          first_hyperblock.getNumResults() != 0 ||
      second_hyperblock.getNumResults() != 0 ||
      first_hyperblock.getIndices().size() != second_hyperblock.getIndices().size() ||
      first_hyperblock.getBody().front().getArgumentTypes() !=
          second_hyperblock.getBody().front().getArgumentTypes()) {
    return false;
  }

  // Misc ops in the task body must be pure, region-free setup ops preceding the
  // hyperblock and independent of counter/hyperblock results.
  auto hasValidTaskSetupOps = [](TaskflowTaskOp task, TaskflowHyperblockOp hb) {
    for (Operation &op : task.getBody().front()) {
      if (isa<TaskflowCounterOp, TaskflowHyperblockOp, TaskflowYieldOp>(&op)) {
        continue;
      }
      if (!isPure(&op) || op.getNumRegions() != 0 ||
          hb->isBeforeInBlock(&op)) {
        return false;
      }
      for (Value opd : op.getOperands()) {
        if (isa_and_nonnull<TaskflowCounterOp, TaskflowHyperblockOp>(
                opd.getDefiningOp())) {
          return false;
        }
      }
    }
    return true;
  };
  if (!hasValidTaskSetupOps(first_task, first_hyperblock) ||
      !hasValidTaskSetupOps(second_task, second_hyperblock)) {
    return false;
  }

  bool first_for_valid = true, second_for_valid = true;
  auto first_for = findInnerForOp(first_hyperblock, &first_for_valid);
  auto second_for = findInnerForOp(second_hyperblock, &second_for_valid);
  if (!first_for_valid || !second_for_valid ||
      static_cast<bool>(first_for) != static_cast<bool>(second_for)) {
    return false;
  }
  if (first_for && second_for) {
    if (!first_for.getInitArgs().empty() || !second_for.getInitArgs().empty() ||
        first_for.getNumResults() > 0 || second_for.getNumResults() > 0) {
      return false;
    }
    auto hasOpsAfterFor = [](scf::ForOp f) {
      for (Operation *op = f->getNextNode(); op; op = op->getNextNode()) {
        if (!isa<TaskflowHyperblockYieldOp>(op)) {
          return true;
        }
      }
      return false;
    };
    if (hasOpsAfterFor(first_for) || hasOpsAfterFor(second_for) ||
        !scfForBoundsMatch(first_for, second_for)) {
      return false;
    }
  }

  auto first_counters = extractCounterChain(first_task);
  auto second_counters = extractCounterChain(second_task);
  if (first_counters.empty() != second_counters.empty()) {
    return false;
  }
  if (first_counters.empty()) {
    return first_hyperblock.getIndices().empty() &&
        second_hyperblock.getIndices().empty();
  }
  if (!counterChainsMatch(first_counters, second_counters)) {
    return false;
  }
  llvm::SmallDenseMap<Value, unsigned> pos1, pos2;
  for (unsigned i = 0; i < first_counters.size(); ++i) {
    pos1[first_counters[i].getResult()] = i;
    pos2[second_counters[i].getResult()] = i;
  }
  for (unsigned k = 0; k < first_hyperblock.getIndices().size(); ++k) {
    auto it1 = pos1.find(first_hyperblock.getIndices()[k]);
    auto it2 = pos2.find(second_hyperblock.getIndices()[k]);
    if (it1 == pos1.end() || it2 == pos2.end() || it1->second != it2->second) {
      return false;
    }
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Task merging (producer-consumer & sibling)
//===----------------------------------------------------------------------===//

// Clones setup ops (such as `arith.constant` loop bounds) from a task body,
// skipping counters, hyperblocks, and task yields.
static void cloneTaskBodyMiscOps(Block &body, OpBuilder &builder,
                                 IRMapping &mapping) {
  for (Operation &op : body) {
    if (!isa<TaskflowCounterOp, TaskflowHyperblockOp, TaskflowYieldOp>(&op)) {
      builder.clone(op, mapping);
    }
  }
}

// Merges `first_task` and `second_task` into a single taskflow.task by unifying
// their counter
// chain and hyperblock (or inner `scf.for`) body:
//
//   Producer-consumer (`intermediate_memref != nullptr`):
//     Before: @T0 ins(%A) outs(%tmp) { store %v, %tmp[%i] }
//             @T1 ins(%tmp, %B) outs(%D) { %x = load %tmp[%i]; ... }
//     After:  @fused_pc ins(%A, %B) outs(%D) { ... %v directly feeds T1 ops }
//
//   Sibling (`intermediate_memref == nullptr`):
//     Before: @T0 ins(%A) outs(%B) { ... }
//             @T1 ins(%A) outs(%C) { ... }
//     After:  @fused_sibling ins(%A) outs(%B, %C) { T0 ops; T1 ops }
static TaskflowTaskOp mergeTasks(TaskflowTaskOp first_task,
    TaskflowTaskOp second_task,
                                 Value intermediate_memref,
                                 StringRef fused_name, OpBuilder &builder) {
  bool is_pc = static_cast<bool>(intermediate_memref);
  Location loc = is_pc ? second_task.getLoc() : first_task.getLoc();
  auto first_ins = first_task.getInputs();
  auto first_outs = first_task.getOutputs();
  auto second_ins = second_task.getInputs();
  auto second_outs = second_task.getOutputs();

  // Deduplicates `ins` (memrefs first, then non-memref scalars) and `outs`.
  // In producer-consumer mode, `intermediate_memref` is dropped from both
  // `first_task`'s `outs` and `second_task`'s `ins` because
  // `hasSingleConsumerOutput` verified
  // `second_task` never writes to it and its traffic is forwarded in registers.
  SmallVector<Value> fused_ins, fused_outs;
  llvm::SmallDenseMap<Value, unsigned> in_idx, out_idx;
  auto add_unique = [](Value value, SmallVectorImpl<Value> &vec,
                       llvm::SmallDenseMap<Value, unsigned> &idx_map) {
    if (!idx_map.count(value)) {
      idx_map[value] = vec.size();
      vec.push_back(value);
    }
  };

  for (bool want_memref : {true, false}) {
    for (Value value : first_ins) {
      if (isa<BaseMemRefType>(value.getType()) == want_memref) {
        add_unique(value, fused_ins, in_idx);
      }
    }
    for (Value value : second_ins) {
      if ((!is_pc || value != intermediate_memref) &&
          isa<BaseMemRefType>(value.getType()) == want_memref) {
        add_unique(value, fused_ins, in_idx);
      }
    }
  }
  for (Value value : first_outs) {
    if (!is_pc || value != intermediate_memref) {
      add_unique(value, fused_outs, out_idx);
    }
  }
  for (Value value : second_outs) {
    add_unique(value, fused_outs, out_idx);
  }

  SmallVector<Type> val_out_types;
  if (!is_pc) {
    val_out_types.append(first_task.getResultTypes().begin(),
                         first_task.getResultTypes().end());
  }
  val_out_types.append(second_task.getResultTypes().begin(),
      second_task.getResultTypes().end());

  auto fused = builder.create<TaskflowTaskOp>(
      loc, val_out_types, fused_ins, fused_outs,
      builder.getStringAttr(fused_name));

  Block *body = new Block();
  fused.getBody().push_back(body);
  for (Value value : fused_ins) {
    body->addArgument(value.getType(), loc);
  }
  for (Value value : fused_outs) {
    body->addArgument(value.getType(), loc);
  }
  unsigned in_n = fused_ins.size();

  Block &first_body = first_task.getBody().front();
  Block &second_body = second_task.getBody().front();
  IRMapping map1, map2;

  BlockArgument prod_intermediate_arg = nullptr;
  BlockArgument cons_intermediate_arg = nullptr;
  for (unsigned i = 0; i < first_ins.size(); ++i) {
    map1.map(first_body.getArgument(i),
        body->getArgument(in_idx[first_ins[i]]));
  }
  for (unsigned i = 0; i < first_outs.size(); ++i) {
    Value out_val = first_outs[i];
    if (is_pc && out_val == intermediate_memref) {
      assert(!out_idx.count(out_val) &&
             "consumer cannot write intermediate buffer");
      prod_intermediate_arg = first_body.getArgument(first_ins.size() + i);
      continue;
    }
    map1.map(first_body.getArgument(first_ins.size() + i),
             body->getArgument(in_n + out_idx[out_val]));
  }
  for (unsigned i = 0; i < second_ins.size(); ++i) {
    if (is_pc && second_ins[i] == intermediate_memref) {
      cons_intermediate_arg = second_body.getArgument(i);
      continue;
    }
    map2.map(second_body.getArgument(i),
        body->getArgument(in_idx[second_ins[i]]));
  }
  for (unsigned i = 0; i < second_outs.size(); ++i) {
    map2.map(second_body.getArgument(second_ins.size() + i),
             body->getArgument(in_n + out_idx[second_outs[i]]));
  }

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(body);

  // Clone task-level setup ops (e.g. constant bounds) before counters so their
  // SSA mappings are populated when counter operands are looked up.
  cloneTaskBodyMiscOps(first_body, builder, map1);
  cloneTaskBodyMiscOps(second_body, builder, map2);

  auto first_counters = extractCounterChain(first_task);
  auto second_counters = extractCounterChain(second_task);
  assert(first_counters.size() == second_counters.size() &&
      "matched tasks must have equal counters");
  for (unsigned i = 0; i < first_counters.size(); ++i) {
    Operation *cloned_ctr = builder.clone(*first_counters[i], map1);
    map2.map(second_counters[i].getResult(), cloned_ctr->getResult(0));
  }

  auto first_hyperblock = findHyperblock(first_task);
  auto second_hyperblock = findHyperblock(second_task);
  Block &first_hyperblock_body = first_hyperblock.getBody().front();
  Block &second_hyperblock_body = second_hyperblock.getBody().front();

  SmallVector<Value> triggers;
  for (Value value : first_hyperblock.getIndices()) {
    triggers.push_back(map1.lookupOrDefault(value));
  }
  auto fused_hb = builder.create<TaskflowHyperblockOp>(loc, TypeRange{},
                                                       triggers, ValueRange{});
  Block *hb_body = &fused_hb.getBody().emplaceBlock();
  for (BlockArgument arg : first_hyperblock_body.getArguments()) {
    hb_body->addArgument(arg.getType(), loc);
  }
  for (unsigned i = 0; i < first_hyperblock_body.getNumArguments(); ++i) {
    map1.map(first_hyperblock_body.getArgument(i), hb_body->getArgument(i));
  }
  for (unsigned i = 0; i < second_hyperblock_body.getNumArguments(); ++i) {
    map2.map(second_hyperblock_body.getArgument(i), hb_body->getArgument(i));
  }

  // Clones `src1` then `src2` into the active insertion point, intercepting
  // `first_task`'s intermediate store and forwarding its value to
  // `second_task`'s loads.
  auto cloneMergedActiveBody = [&](Block &src1, Block &src2) {
    Value forwarded = nullptr;
    for (Operation &op : src1) {
      if (op.hasTrait<OpTrait::IsTerminator>()) {
        continue;
      }
      if (auto store = dyn_cast<memref::StoreOp>(&op)) {
        if (prod_intermediate_arg &&
            store.getMemRef() == prod_intermediate_arg) {
          forwarded = map1.lookupOrDefault(store.getValueToStore());
          continue;
        }
      }
      builder.clone(op, map1);
    }
    for (Operation &op : src2) {
      if (op.hasTrait<OpTrait::IsTerminator>()) {
        continue;
      }
      if (auto load = dyn_cast<memref::LoadOp>(&op)) {
        if (cons_intermediate_arg && forwarded &&
            load.getMemRef() == cons_intermediate_arg) {
          map2.map(load.getResult(), forwarded);
          continue;
        }
      }
      builder.clone(op, map2);
    }
  };

  {
    OpBuilder::InsertionGuard hb_guard(builder);
    builder.setInsertionPointToStart(hb_body);

    auto for1 = findInnerForOp(first_hyperblock);
    auto for2 = findInnerForOp(second_hyperblock);
    if (for1 && for2) {
      for (Operation &op : first_hyperblock_body) {
        if (!isa<TaskflowHyperblockYieldOp, scf::ForOp>(&op)) {
          builder.clone(op, map1);
        }
      }
      for (Operation &op : second_hyperblock_body) {
        if (!isa<TaskflowHyperblockYieldOp, scf::ForOp>(&op)) {
          builder.clone(op, map2);
        }
      }
      auto merged_for = builder.create<scf::ForOp>(
          loc, map1.lookupOrDefault(for1.getLowerBound()),
          map1.lookupOrDefault(for1.getUpperBound()),
          map1.lookupOrDefault(for1.getStep()));
      map1.map(for1.getInductionVar(), merged_for.getInductionVar());
      map2.map(for2.getInductionVar(), merged_for.getInductionVar());

      OpBuilder::InsertionGuard for_guard(builder);
      builder.setInsertionPoint(merged_for.getBody()->getTerminator());
      cloneMergedActiveBody(*for1.getBody(), *for2.getBody());
    } else {
      cloneMergedActiveBody(first_hyperblock_body, second_hyperblock_body);
    }

    builder.create<TaskflowHyperblockYieldOp>(loc);
  }

  SmallVector<Value> yield_vals;
  if (!is_pc) {
    auto first_yield = cast<TaskflowYieldOp>(first_body.getTerminator());
    for (Value value : first_yield.getResults()) {
      yield_vals.push_back(map1.lookupOrDefault(value));
    }
  }
  auto second_yield = cast<TaskflowYieldOp>(second_body.getTerminator());
  for (Value value : second_yield.getResults()) {
    yield_vals.push_back(map2.lookupOrDefault(value));
  }
  builder.create<TaskflowYieldOp>(loc, yield_vals);
  return fused;
}

static TaskflowTaskOp fuseProducerConsumerTasks(TaskflowTaskOp producer,
                                                TaskflowTaskOp consumer,
                                                Value intermediate_memref,
                                                OpBuilder &builder) {
  return mergeTasks(producer, consumer, intermediate_memref, "fused_pc",
                    builder);
}

static TaskflowTaskOp fuseSiblingTasks(TaskflowTaskOp first_task,
    TaskflowTaskOp second_task,
                                       OpBuilder &builder) {
  return mergeTasks(first_task, second_task, /*intermediate_memref=*/nullptr,
      "fused_sibling",
                    builder);
}

//===----------------------------------------------------------------------===//
// Profitability analysis
//===----------------------------------------------------------------------===//

struct FusionMetrics {
  int rec_mii = 1;
  int res_mii = 1;
};

// Lowers a temporary single-task module through the Taskflow-to-Neura DFG
// pipeline to measure recurrence and resource MII on `@test_fused_kernel`.
static std::optional<FusionMetrics>
computeRealMetrics(ModuleOp test_module,
                   const neura::Architecture &architecture) {
  FusionMetrics metrics;
  auto cloned = test_module.clone();

  {
    PassManager pm(cloned.getContext());
    pm.addPass(amoeba::neura::createClassifyTaskAndCounterPass());
    pm.addPass(amoeba::neura::createConvertTaskflowToNeuraPass());
    pm.enableVerifier(false);
    if (failed(pm.run(cloned))) {
      cloned.erase();
      return std::nullopt;
    }
  }

  // Replace `func.return` with `neura.return` on outlined accelerator kernels
  // before running Neura DFG passes.
  cloned.walk([&](func::ReturnOp ret) {
    auto func_op = ret->getParentOfType<func::FuncOp>();
    if (!func_op || !func_op->getAttrOfType<StringAttr>("accelerator")) {
      return;
    }
    OpBuilder builder(ret);
    auto neura_ret =
        builder.create<neura::ReturnOp>(ret.getLoc(), ret.getOperands());
    neura_ret->setAttr(
        "return_type",
        builder.getStringAttr(ret.getNumOperands() > 0 ? "value" : "void"));
    ret.erase();
  });

  {
    PassManager pm(cloned.getContext());
    pm.addPass(neura::createAssignAcceleratorPass());
    pm.addPass(createLowerArithToNeuraPass());
    pm.addPass(createLowerMemRefToNeuraPass());
    pm.addPass(neura::createCanonicalizeReturnPass());
    pm.addPass(neura::createCanonicalizeCastPass());
    pm.addPass(neura::createPromoteInputArgToConstPass());
    pm.addPass(neura::createCanonicalizeLiveInPass());
    pm.addPass(neura::createLeveragePredicatedValuePass());
    pm.addPass(neura::createTransformCtrlToDataFlowPass());
    pm.enableVerifier(false);
    if (failed(pm.run(cloned))) {
      cloned.erase();
      return std::nullopt;
    }
  }

  bool found_kernel = false;
  cloned.walk([&](func::FuncOp func_op) {
    if (func_op.getName() != "test_fused_kernel") {
      return;
    }
    found_kernel = true;
    metrics.res_mii = neura::calculateResMii(func_op.getBody(), architecture);
    metrics.rec_mii = 1;
    for (const auto &cycle
        : neura::collectRecurrenceCycles(func_op.getBody())) {
      metrics.rec_mii = std::max(metrics.rec_mii, cycle.length);
    }
  });

  cloned.erase();
  if (!found_kernel) {
    return std::nullopt;
  }
  return metrics;
}

// Wraps a single task (when `task2 == nullptr`) or the fused result of
// (`task1`, `task2`) in a standalone `@test_fused_kernel` module for MII
// evaluation.
static ModuleOp buildEvaluationModule(TaskflowTaskOp task1,
                                      TaskflowTaskOp task2,
                                      bool is_producer_consumer,
                                      Value intermediate_memref) {
  OpBuilder builder(task1->getContext());
  Location loc = builder.getUnknownLoc();
  auto module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(module.getBody());

  llvm::SetVector<Value> unique_vals;
  for (Value value : task1->getOperands()) {
    unique_vals.insert(value);
  }
  if (task2) {
    for (Value value : task2->getOperands()) {
      unique_vals.insert(value);
    }
    for (Value value : task1->getResults()) {
      unique_vals.remove(value);
    }
  }

  SmallVector<Type> input_types;
  for (Value value : unique_vals) {
    input_types.push_back(value.getType());
  }
  if (input_types.empty()) {
    input_types.push_back(builder.getI64Type());
  }

  auto func_op = builder.create<func::FuncOp>(
      loc, "test_fused_kernel",
      builder.getFunctionType(input_types, {input_types.front()}));
  func_op->setAttr("accelerator", builder.getStringAttr("neura"));

  Block *entry = func_op.addEntryBlock();
  builder.setInsertionPointToStart(entry);

  IRMapping mapping;
  for (auto [i, value] : llvm::enumerate(unique_vals)) {
    mapping.map(value, entry->getArgument(i));
  }

  auto cloned_first_task =
      cast<TaskflowTaskOp>(builder.clone(*task1.getOperation(), mapping));
  TaskflowTaskOp target_task = cloned_first_task;

  if (task2) {
    for (auto [orig, cloned] :
         llvm::zip(task1->getResults(), cloned_first_task->getResults())) {
      mapping.map(orig, cloned);
    }
    auto cloned_second_task =
        cast<TaskflowTaskOp>(builder.clone(*task2.getOperation(), mapping));
    Value cloned_intermediate =
        (is_producer_consumer && intermediate_memref)
            ? mapping.lookupOrDefault(intermediate_memref)
            : Value();
    target_task = is_producer_consumer
                      ? fuseProducerConsumerTasks(cloned_first_task,
                          cloned_second_task, cloned_intermediate,
                                                  builder)
                      : fuseSiblingTasks(cloned_first_task, cloned_second_task,
                          builder);
    cloned_second_task->erase();
    cloned_first_task->erase();
  }

  SmallVector<Value> ret(target_task->getResults().begin(),
                         target_task->getResults().end());
  if (ret.empty()) {
    ret.push_back(entry->getArgument(0));
  }
  SmallVector<Type> real_output_types;
  for (Value value : ret) {
    real_output_types.push_back(value.getType());
  }
  func_op.setFunctionType(
      builder.getFunctionType(input_types, real_output_types));
  builder.create<func::ReturnOp>(loc, ret);
  return module;
}

// Compares raw MII (`max(rec_mii, res_mii)`) of the fused kernel against the
// unfused tasks: sequential sum `mii1 + mii2` for producer-consumer pairs, and
// parallel `max(mii1, mii2)` for independent siblings.
static bool isFusionProfitable(TaskflowTaskOp task1, TaskflowTaskOp task2,
                               bool is_producer_consumer,
                               Value intermediate = nullptr) {
  neura::Architecture architecture(1, 1);

  auto eval = [&](TaskflowTaskOp first_task_arg,
      TaskflowTaskOp second_task_arg) {
    ModuleOp mod =
        buildEvaluationModule(first_task_arg, second_task_arg,
            is_producer_consumer, intermediate);
    std::optional<FusionMetrics> m = computeRealMetrics(mod, architecture);
    mod.erase();
    return m;
  };

  auto first_metrics = eval(task1, nullptr);
  auto second_metrics = eval(task2, nullptr);
  auto fused = eval(task1, task2);
  if (!first_metrics || !second_metrics || !fused) {
    return false;
  }

  int raw_1 = std::max(first_metrics->rec_mii, first_metrics->res_mii);
  int raw_2 = std::max(second_metrics->rec_mii, second_metrics->res_mii);
  int raw_fused = std::max(fused->rec_mii, fused->res_mii);
  int unfused_mii =
      is_producer_consumer ? (raw_1 + raw_2) : std::max(raw_1, raw_2);
  bool profitable = raw_fused <= unfused_mii;

  LLVM_DEBUG(llvm::dbgs() << "[fuse-task] first_metrics=" << raw_1 << " second_metrics=" << raw_2
                          << " fused=" << raw_fused << " -> "
                          << (profitable ? "PROFITABLE" : "REJECTED") << "\n");
  return profitable;
}

//===----------------------------------------------------------------------===//
// Rewrite patterns
//===----------------------------------------------------------------------===//

struct ProducerConsumerTaskFusion : public OpRewritePattern<TaskflowTaskOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TaskflowTaskOp consumer,
                                PatternRewriter &rewriter) const override {
    TaskflowTaskOp producer = nullptr;
    Value intermediate;

    auto findLatestWriter = [&](Value mem) -> TaskflowTaskOp {
      for (Operation *prev = consumer->getPrevNode(); prev;
           prev = prev->getPrevNode()) {
        if (auto candidate = dyn_cast<TaskflowTaskOp>(prev)) {
          if (llvm::is_contained(candidate.getOutputs(), mem)) {
            return candidate;
          }
        }
      }
      return nullptr;
    };

    for (Value mem : consumer.getReadMemRefs()) {
      TaskflowTaskOp def = findLatestWriter(mem);
      if (!def || !canFuseTasks(def, consumer) ||
          !hasSingleConsumerOutput(def, consumer, mem) ||
          hasInterveningHazards(def, consumer) ||
          !haveMatchingLoopStructure(def, consumer) ||
          !canForwardIntermediateAccesses(def, consumer, mem) ||
          !isFusionProfitable(def, consumer, true, mem)) {
        continue;
      }
      producer = def;
      intermediate = mem;
      break;
    }
    if (!producer) {
      return failure();
    }

    auto fused =
        fuseProducerConsumerTasks(producer, consumer, intermediate, rewriter);
    for (auto [old_result, new_result] : llvm::zip(consumer.getResults(),
        fused.getResults())) {
      rewriter.replaceAllUsesWith(old_result, new_result);
    }
    rewriter.eraseOp(consumer);
    rewriter.eraseOp(producer);
    if (Operation *def_op = intermediate.getDefiningOp();
        isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(def_op) &&
        intermediate.use_empty()) {
      rewriter.eraseOp(def_op);
    }
    return success();
  }
};

struct SiblingTaskFusion : public OpRewritePattern<TaskflowTaskOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TaskflowTaskOp first_task,
                                PatternRewriter &rewriter) const override {
    TaskflowTaskOp second_task = nullptr;
    for (Operation *op = first_task->getNextNode(); op; op =
        op->getNextNode()) {
      auto next = dyn_cast<TaskflowTaskOp>(op);
      if (!next) {
        continue;
      }
      if (canFuseTasks(first_task, next) && areSiblingTasks(first_task, next) &&
          haveMatchingLoopStructure(first_task, next) &&
          isFusionProfitable(first_task, next, false)) {
        second_task = next;
        break;
      }
    }
    if (!second_task) {
      return failure();
    }

    // Insert at `second_task` so any SSA operands or buffer allocations defined
    // between
    // `first_task` and `second_task` dominate the fused task (`areSiblingTasks`
    // already verified
    // that no op between `first_task` and `second_task` uses `first_task`'s
    // outputs or results).
    rewriter.setInsertionPoint(second_task);
    auto fused = fuseSiblingTasks(first_task, second_task, rewriter);
    unsigned first_vo = first_task.getResults().size();
    for (unsigned i = 0; i < first_vo; ++i) {
      rewriter.replaceAllUsesWith(first_task.getResults()[i],
          fused.getResults()[i]);
    }
    for (unsigned i = 0; i < second_task.getResults().size(); ++i) {
      rewriter.replaceAllUsesWith(second_task.getResults()[i],
                                  fused.getResults()[first_vo + i]);
    }
    rewriter.eraseOp(first_task);
    rewriter.eraseOp(second_task);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

struct FuseTaskPass
    : public PassWrapper<FuseTaskPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseTaskPass)

  StringRef getArgument() const override { return "fuse-task"; }
  StringRef getDescription() const override {
    return "Fuses taskflow.task ops via counter chain and hyperblock merging.";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<LLVM::LLVMDialect, func::FuncDialect, arith::ArithDialect,
                memref::MemRefDialect, scf::SCFDialect, cf::ControlFlowDialect,
                math::MathDialect, affine::AffineDialect, neura::NeuraDialect,
                taskflow::TaskflowDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ProducerConsumerTaskFusion>(&getContext(), /*benefit=*/10);
    patterns.add<SiblingTaskFusion>(&getContext(), /*benefit=*/5);
    if (failed(applyPatternsGreedily(
            getOperation(), FrozenRewritePatternSet(std::move(patterns))))) {
      signalPassFailure();
    }
  }
};

} // namespace

namespace mlir::amoeba::neura {
std::unique_ptr<Pass> createFuseTaskPass() {
  return std::make_unique<FuseTaskPass>();
}
} // namespace mlir::amoeba::neura
