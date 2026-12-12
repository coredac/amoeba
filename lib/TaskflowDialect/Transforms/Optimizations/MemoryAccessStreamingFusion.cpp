//===- MemoryAccessStreamingFusion.cpp - Fuses tasks by memory deps -------===//
//
// Fuses producer-consumer `taskflow.task` pairs connected by a single-reader
// intermediate memref buffer (`outs(%tmp)` -> `ins(%tmp)`), forwarding the
// stored value directly in registers across shared `affine.for` loop nests and
// erasing dead intermediate `memref.alloc` buffers.
//
//===----------------------------------------------------------------------===//

#include "TaskflowDialect/Analysis/TaskflowDependencyAnalysis.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "TaskflowDialect/TaskflowPasses.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "memory-access-streaming-fusion"

using namespace mlir;
using namespace mlir::taskflow;

namespace {

struct FusionCandidate {
  TaskflowTaskOp writer;
  TaskflowTaskOp reader;
  Value intermediate;
  int benefit;
};

//===----------------------------------------------------------------------===//
// Loop-nest & legality helpers
//===----------------------------------------------------------------------===//

// Walks a chain of single nested `affine.for` loops starting from `outermost`.
// Stops at the first level containing zero or multiple child `affine.for` ops.
static SmallVector<affine::AffineForOp>
collectNestedLoopChain(affine::AffineForOp outermost) {
  SmallVector<affine::AffineForOp> chain;
  affine::AffineForOp current = outermost;
  while (current) {
    chain.push_back(current);
    affine::AffineForOp nested = nullptr;
    for (Operation &op : current.getBody()->getOperations()) {
      if (auto for_op = dyn_cast<affine::AffineForOp>(op)) {
        if (nested) {
          nested = nullptr;
          break;
        }
        nested = for_op;
      }
    }
    current = nested;
  }
  return chain;
}

// Extracts the unique top-level `affine.for` chain from `task_op`, or returns
// an empty vector if zero or multiple top-level loops exist.
static SmallVector<affine::AffineForOp>
extractTaskLoopChain(TaskflowTaskOp task_op) {
  affine::AffineForOp outermost = nullptr;
  for (Operation &op : task_op.getBody().front()) {
    if (auto for_op = dyn_cast<affine::AffineForOp>(op)) {
      if (outermost) {
        return {};
      }
      outermost = for_op;
    }
  }
  if (!outermost) {
    return {};
  }
  return collectNestedLoopChain(outermost);
}

// Returns true if both loop chains have equal depth, no `iter_args`, and
// identical constant lower/upper bounds and steps.
static bool areLoopBoundsCompatible(
    SmallVectorImpl<affine::AffineForOp> &writer_loops,
    SmallVectorImpl<affine::AffineForOp> &reader_loops) {
  if (writer_loops.empty() || writer_loops.size() != reader_loops.size()) {
    return false;
  }
  for (size_t i = 0; i < writer_loops.size(); ++i) {
    if (!writer_loops[i].getInits().empty() ||
        !reader_loops[i].getInits().empty() ||
        !writer_loops[i].hasConstantBounds() ||
        !reader_loops[i].hasConstantBounds() ||
        writer_loops[i].getConstantLowerBound() !=
            reader_loops[i].getConstantLowerBound() ||
        writer_loops[i].getConstantUpperBound() !=
            reader_loops[i].getConstantUpperBound() ||
        writer_loops[i].getStepAsInt() != reader_loops[i].getStepAsInt()) {
      return false;
    }
  }
  return true;
}

// Finds the unique shared intermediate memref written by `writer` (`outs`) and
// read by `reader` (`ins`). Returns nullptr if none exist or if any other
// writer output aliases a reader input.
static Value findUniqueIntermediateMemref(TaskflowTaskOp writer,
                                          TaskflowTaskOp reader) {
  SmallVector<Value> reader_reads = reader.getReadMemRefs();
  Value found = nullptr;
  for (Value write_buf : writer.getOutputs()) {
    for (Value read_buf : reader_reads) {
      if (write_buf == read_buf) {
        if (found && found != write_buf) {
          return nullptr;
        }
        found = write_buf;
      } else if (mayAliasMemRef(write_buf, read_buf)) {
        return nullptr;
      }
    }
  }
  return found;
}

// Verifies that `writer_op`'s store to `intermediate` and `reader_op`'s loads
// from `intermediate` execute at identical affine coordinates in the innermost
// loop and leave no unmapped outer/intermediate operations behind:
//   Before: writer `affine.store %v, %tmp[%i, %j]`;
//           reader `affine.load %tmp[%i, %j]`
//   After:  reader uses `%v` directly in the shared `(%i, %j)` iteration.
static bool canStreamIntermediateInRegisters(
    TaskflowTaskOp writer_op, TaskflowTaskOp reader_op,
    SmallVectorImpl<affine::AffineForOp> &writer_loops,
    SmallVectorImpl<affine::AffineForOp> &reader_loops, Value intermediate) {
  Block &writer_body = writer_op.getBody().front();
  Block &reader_body = reader_op.getBody().front();

  // Reject in-place RMW where `writer_op` also reads `intermediate`.
  if (llvm::is_contained(writer_op.getInputs(), intermediate)) {
    return false;
  }

  for (Block *body : {&writer_body, &reader_body}) {
    for (Operation &op : *body) {
      if (!isa<affine::AffineForOp>(op) &&
          !op.hasTrait<OpTrait::IsTerminator>() && !isPure(&op)) {
        return false;
      }
    }
  }

  // Only the innermost reader loop body is merged; non-innermost reader loops
  // must be strictly perfectly nested.
  for (size_t i = 0; i + 1 < reader_loops.size(); ++i) {
    for (Operation &op : reader_loops[i].getBody()->getOperations()) {
      if (&op != reader_loops[i + 1].getOperation() &&
          !op.hasTrait<OpTrait::IsTerminator>()) {
        return false;
      }
    }
  }

  unsigned w_num_ins = writer_op.getInputs().size();
  BlockArgument writer_interm_arg = nullptr;
  unsigned writer_interm_count = 0;
  for (unsigned i = 0; i < writer_op.getOutputs().size(); ++i) {
    if (writer_op.getOutputs()[i] == intermediate) {
      writer_interm_arg = writer_body.getArgument(w_num_ins + i);
      ++writer_interm_count;
    }
  }
  BlockArgument reader_interm_arg = nullptr;
  unsigned reader_interm_count = 0;
  for (unsigned i = 0; i < reader_op.getInputs().size(); ++i) {
    if (reader_op.getInputs()[i] == intermediate) {
      reader_interm_arg = reader_body.getArgument(i);
      ++reader_interm_count;
    }
  }
  if (writer_interm_count != 1 || reader_interm_count != 1 ||
      !writer_interm_arg.hasOneUse() || reader_interm_arg.use_empty()) {
    return false;
  }

  Block *writer_inner_block = writer_loops.back().getBody();
  Block *reader_inner_block = reader_loops.back().getBody();

  auto store_op =
      dyn_cast<affine::AffineStoreOp>(*writer_interm_arg.getUsers().begin());
  if (!store_op || store_op->getBlock() != writer_inner_block ||
      store_op.getMemRef() != writer_interm_arg) {
    return false;
  }

  // Verify injectivity of `store_op` coordinates over all multi-trip writer
  // loop IVs: each multi-trip IV must appear in an expression of the form
  // `±d_k + c` so no two iterations overwrite the same intermediate element.
  auto extract_unit_dim = [](AffineExpr expr,
                             auto &self) -> std::optional<unsigned> {
    if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
      return dim.getPosition();
    }
    if (auto bin = dyn_cast<AffineBinaryOpExpr>(expr)) {
      if (bin.getKind() == AffineExprKind::Add) {
        if (isa<AffineConstantExpr>(bin.getRHS())) {
          return self(bin.getLHS(), self);
        }
        if (isa<AffineConstantExpr>(bin.getLHS())) {
          return self(bin.getRHS(), self);
        }
      } else if (bin.getKind() == AffineExprKind::Mul) {
        if (auto constant_expr = dyn_cast<AffineConstantExpr>(bin.getRHS())) {
          if (constant_expr.getValue() == 1 || constant_expr.getValue() == -1) {
            return self(bin.getLHS(), self);
          }
        }
      }
    }
    return std::nullopt;
  };

  AffineMap store_map = store_op.getAffineMap();
  llvm::SmallPtrSet<Value, 4> injective_ivs;
  for (AffineExpr result_expr : store_map.getResults()) {
    if (auto dim_pos = extract_unit_dim(result_expr, extract_unit_dim)) {
      if (*dim_pos < store_map.getNumDims()) {
        injective_ivs.insert(store_op.getMapOperands()[*dim_pos]);
      }
    }
  }
  for (affine::AffineForOp loop : writer_loops) {
    int64_t lb = loop.getConstantLowerBound();
    int64_t ub = loop.getConstantUpperBound();
    int64_t step = loop.getStepAsInt();
    if (ub > lb && step > 0 &&
        (static_cast<uint64_t>(ub) - static_cast<uint64_t>(lb)) >
            static_cast<uint64_t>(step) &&
        !injective_ivs.count(loop.getInductionVar())) {
      return false;
    }
  }

  auto are_equivalent_coords = [&](Value w_val, Value r_val) -> bool {
    for (size_t k = 0; k < writer_loops.size(); ++k) {
      if (w_val == writer_loops[k].getInductionVar() &&
          r_val == reader_loops[k].getInductionVar()) {
        return true;
      }
    }
    auto w_arg = dyn_cast<BlockArgument>(w_val);
    auto r_arg = dyn_cast<BlockArgument>(r_val);
    if (w_arg && r_arg && w_arg.getOwner() == &writer_body &&
        r_arg.getOwner() == &reader_body &&
        w_arg.getArgNumber() < writer_op.getInputs().size() &&
        r_arg.getArgNumber() < reader_op.getInputs().size()) {
      return writer_op.getInputs()[w_arg.getArgNumber()] ==
             reader_op.getInputs()[r_arg.getArgNumber()];
    }
    Attribute w_const, r_const;
    if (matchPattern(w_val, m_Constant(&w_const)) &&
        matchPattern(r_val, m_Constant(&r_const))) {
      return w_const == r_const;
    }
    return false;
  };

  for (Operation *user : reader_interm_arg.getUsers()) {
    auto load_op = dyn_cast<affine::AffineLoadOp>(user);
    if (!load_op || load_op->getBlock() != reader_inner_block ||
        load_op.getMemRef() != reader_interm_arg ||
        load_op.getAffineMap() != store_op.getAffineMap() ||
        load_op.getMapOperands().size() != store_op.getMapOperands().size()) {
      return false;
    }
    for (auto [w_opd, r_opd] :
         llvm::zip(store_op.getMapOperands(), load_op.getMapOperands())) {
      if (!are_equivalent_coords(w_opd, r_opd)) {
        return false;
      }
    }
  }
  return true;
}

// Verifies all block-level and intra-loop legality conditions for fusing
// `writer_op` into `reader_op` at `reader_op`'s position.
static bool canFuseStreamingPair(TaskflowTaskOp writer_op,
                                 TaskflowTaskOp reader_op,
                                 Value &intermediate) {
  if (!writer_op || !reader_op || writer_op == reader_op ||
      writer_op->getBlock() != reader_op->getBlock() ||
      !writer_op->isBeforeInBlock(reader_op) ||
      !writer_op.getResults().empty() ||
      hasOpaqueTaskBodyEffects(writer_op) ||
      hasOpaqueTaskBodyEffects(reader_op)) {
    return false;
  }

  intermediate = findUniqueIntermediateMemref(writer_op, reader_op);
  if (!intermediate ||
      !isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(
          intermediate.getDefiningOp())) {
    return false;
  }

  auto writer_loops = extractTaskLoopChain(writer_op);
  auto reader_loops = extractTaskLoopChain(reader_op);
  if (!areLoopBoundsCompatible(writer_loops, reader_loops)) {
    return false;
  }

  for (Operation *user : intermediate.getUsers()) {
    if (user != writer_op.getOperation() && user != reader_op.getOperation()) {
      return false;
    }
  }

  for (Value w_out : writer_op.getOutputs()) {
    for (Value r_out : reader_op.getOutputs()) {
      if (mayAliasMemRef(w_out, r_out)) {
        return false;
      }
    }
  }

  SmallVector<Value> writer_reads = writer_op.getReadMemRefs();
  for (Value w_read : writer_reads) {
    for (Value r_out : reader_op.getOutputs()) {
      if (w_read != intermediate && mayAliasMemRef(w_read, r_out)) {
        return false;
      }
    }
  }

  // Since the fused task is inserted at `reader_op`, no intervening op (or
  // nested region) between `writer_op` and `reader_op` may access/alias
  // `writer_op`'s outputs, mutate/alias any buffer read by `writer_op`, or
  // perform opaque memory effects.
  SmallVector<Value> writer_outs(writer_op.getOutputs().begin(),
                                 writer_op.getOutputs().end());
  auto aliases_any = [](Value value, ArrayRef<Value> list) {
    return isa<BaseMemRefType>(value.getType()) &&
           llvm::any_of(list, [&](Value item) { return mayAliasMemRef(value,
               item); });
  };
  for (Operation *op = writer_op->getNextNode();
       op && op != reader_op.getOperation(); op = op->getNextNode()) {
    bool hazard = false;
    op->walk([&](Operation *nested) {
      if (auto mid_task = dyn_cast<TaskflowTaskOp>(nested)) {
        if (hasOpaqueTaskBodyEffects(mid_task)) {
          hazard = true;
          return WalkResult::interrupt();
        }
        for (Value mid_out : mid_task.getOutputs()) {
          if (aliases_any(mid_out, writer_reads) ||
              aliases_any(mid_out, writer_outs)) {
            hazard = true;
            return WalkResult::interrupt();
          }
        }
        for (Value mid_in : mid_task.getInputs()) {
          if (aliases_any(mid_in, writer_outs)) {
            hazard = true;
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      }
      if (nested->getParentOfType<TaskflowTaskOp>()) {
        return WalkResult::advance();
      }
      if (hasUnscopedMemoryEffects(nested)) {
        hazard = true;
        return WalkResult::interrupt();
      }
      for (Value operand : nested->getOperands()) {
        if (aliases_any(operand, writer_outs)) {
          hazard = true;
          return WalkResult::interrupt();
        }
        if (!isPure(nested) && aliases_any(operand, writer_reads)) {
          hazard = true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (hazard) {
      return false;
    }
  }

  return canStreamIntermediateInRegisters(writer_op, reader_op, writer_loops,
                                          reader_loops, intermediate);
}

//===----------------------------------------------------------------------===//
// Streaming loop-nest fusion transformation
//===----------------------------------------------------------------------===//

// Fuses `writer_op` into `reader_op` across `intermediate`:
//   Before:
//     taskflow.task @T0 ins(%A) outs(%tmp, %side) {
//       affine.for %i = 0 to N { store %v, %tmp[%i]; store %s, %side[%i] }
//     }
//     taskflow.task @T1 ins(%tmp) outs(%out) {
//       affine.for %i = 0 to N { %x = load %tmp[%i]; store f(%x), %out[%i] }
//     }
//   After:
//     taskflow.task @T0_T1_fused ins(%A) outs(%out, %side) {
//       affine.for %i = 0 to N { store %s, %side[%i]; store f(%v), %out[%i] }
//     }
static bool fuseStreamingPair(const FusionCandidate &cand) {
  TaskflowTaskOp writer_op = cand.writer;
  TaskflowTaskOp reader_op = cand.reader;
  Value intermediate = cand.intermediate;

  SmallVector<Value> fused_inputs, fused_writes;
  llvm::SmallDenseMap<Value, unsigned> in_idx, out_idx;
  auto add_unique = [](Value value, SmallVectorImpl<Value> &vec,
                       llvm::SmallDenseMap<Value, unsigned> &idx_map) {
    if (!idx_map.count(value)) {
      idx_map[value] = vec.size();
      vec.push_back(value);
    }
  };

  for (Value value : writer_op.getReadMemRefs()) {
    if (value != intermediate) {
      add_unique(value, fused_inputs, in_idx);
    }
  }
  for (Value value : reader_op.getReadMemRefs()) {
    if (value != intermediate) {
      add_unique(value, fused_inputs, in_idx);
    }
  }
  for (Value value : writer_op.getNonMemRefInputs()) {
    add_unique(value, fused_inputs, in_idx);
  }
  for (Value value : reader_op.getNonMemRefInputs()) {
    add_unique(value, fused_inputs, in_idx);
  }

  for (Value value : reader_op.getOutputs()) {
    if (value != intermediate) {
      add_unique(value, fused_writes, out_idx);
    }
  }
  for (Value value : writer_op.getOutputs()) {
    if (value != intermediate) {
      add_unique(value, fused_writes, out_idx);
    }
  }

  SmallVector<Type> result_types(reader_op.getResultTypes().begin(),
                                 reader_op.getResultTypes().end());
  OpBuilder builder(reader_op);
  std::string fused_name =
      (writer_op.getTaskName() + "_" + reader_op.getTaskName() + "_fused")
          .str();
  auto fused_task = builder.create<TaskflowTaskOp>(
      writer_op.getLoc(), result_types, fused_inputs, fused_writes, fused_name);

  Block *fused_block = new Block();
  fused_task.getBody().push_back(fused_block);
  for (Value value : fused_inputs) {
    fused_block->addArgument(value.getType(), value.getLoc());
  }
  for (Value value : fused_writes) {
    fused_block->addArgument(value.getType(), value.getLoc());
  }
  unsigned num_fused_ins = fused_inputs.size();

  auto map_block_args = [&](TaskflowTaskOp task_op, IRMapping &mapping) {
    Block &orig_body = task_op.getBody().front();
    auto ins = task_op.getInputs();
    auto outs = task_op.getOutputs();
    for (unsigned i = 0; i < ins.size(); ++i) {
      if (ins[i] != intermediate) {
        mapping.map(orig_body.getArgument(i),
                    fused_block->getArgument(in_idx[ins[i]]));
      }
    }
    for (unsigned i = 0; i < outs.size(); ++i) {
      if (outs[i] != intermediate) {
        mapping.map(orig_body.getArgument(ins.size() + i),
                    fused_block->getArgument(num_fused_ins + out_idx[outs[i]]));
      }
    }
  };

  IRMapping writer_mapping, reader_mapping;
  map_block_args(writer_op, writer_mapping);
  map_block_args(reader_op, reader_mapping);

  Block &writer_body = writer_op.getBody().front();
  Block &reader_body = reader_op.getBody().front();
  auto writer_orig_loops = extractTaskLoopChain(writer_op);
  auto reader_loops = extractTaskLoopChain(reader_op);
  if (writer_orig_loops.empty() || reader_loops.empty()) {
    fused_task.erase();
    return false;
  }

  OpBuilder body_builder(fused_block, fused_block->end());
  for (Operation &op : writer_body) {
    if (!isa<affine::AffineForOp>(op) &&
        !op.hasTrait<OpTrait::IsTerminator>()) {
      body_builder.clone(op, writer_mapping);
    }
  }
  for (Operation &op : reader_body) {
    if (!isa<affine::AffineForOp>(op) &&
        !op.hasTrait<OpTrait::IsTerminator>()) {
      body_builder.clone(op, reader_mapping);
    }
  }

  auto cloned_writer_outer = cast<affine::AffineForOp>(
      body_builder.clone(*writer_orig_loops.front(), writer_mapping));
  auto cloned_writer_loops = collectNestedLoopChain(cloned_writer_outer);
  if (cloned_writer_loops.size() != reader_loops.size()) {
    fused_task.erase();
    return false;
  }
  for (size_t i = 0; i < reader_loops.size(); ++i) {
    reader_mapping.map(reader_loops[i].getInductionVar(),
                       cloned_writer_loops[i].getInductionVar());
  }

  // Locate the single `affine.store` writing to `writer_op`'s unmapped
  // intermediate block argument inside the cloned innermost writer loop.
  Block *innermost_writer_body = cloned_writer_loops.back().getBody();
  Value forwarded_val = nullptr;
  Operation *intermediate_store = nullptr;
  for (Operation &op : innermost_writer_body->getOperations()) {
    auto store_op = dyn_cast<affine::AffineStoreOp>(op);
    if (!store_op) {
      continue;
    }
    auto block_arg = dyn_cast<BlockArgument>(store_op.getMemRef());
    if (!block_arg || block_arg.getOwner() != &writer_body ||
        writer_op->getOperand(block_arg.getArgNumber()) != intermediate) {
      continue;
    }
    if (intermediate_store) {
      fused_task.erase();
      return false;
    }
    forwarded_val = store_op.getValueToStore();
    intermediate_store = &op;
  }
  if (!forwarded_val) {
    fused_task.erase();
    return false;
  }

  OpBuilder inner_builder(innermost_writer_body,
                          innermost_writer_body->getTerminator()->getIterator());
  for (Operation &op : reader_loops.back().getBody()->getOperations()) {
    if (op.hasTrait<OpTrait::IsTerminator>()) {
      continue;
    }
    if (auto load_op = dyn_cast<affine::AffineLoadOp>(op)) {
      if (auto block_arg = dyn_cast<BlockArgument>(load_op.getMemRef())) {
        if (block_arg.getOwner() == &reader_body &&
            reader_op->getOperand(block_arg.getArgNumber()) == intermediate) {
          reader_mapping.map(load_op.getResult(), forwarded_val);
          continue;
        }
      }
    }
    inner_builder.clone(op, reader_mapping);
  }
  intermediate_store->erase();

  SmallVector<Value> yield_values;
  auto reader_yield = cast<TaskflowYieldOp>(reader_body.getTerminator());
  for (Value value : reader_yield.getResults()) {
    yield_values.push_back(reader_mapping.lookupOrDefault(value));
  }
  body_builder.create<TaskflowYieldOp>(reader_op.getLoc(), yield_values);

  // Safety net: abort if any cloned op or yield operand still references a
  // value inside the original `writer_op` or `reader_op` regions.
  bool has_dangling_source_use = false;
  fused_block->walk([&](Operation *nested_op) {
    for (Value operand : nested_op->getOperands()) {
      if (auto block_arg = dyn_cast<BlockArgument>(operand)) {
        Operation *parent = block_arg.getOwner()->getParentOp();
        if (parent &&
            (writer_op->isAncestor(parent) || reader_op->isAncestor(parent))) {
          has_dangling_source_use = true;
        }
      } else if (Operation *def_op = operand.getDefiningOp()) {
        if (writer_op->isProperAncestor(def_op) ||
            reader_op->isProperAncestor(def_op)) {
          has_dangling_source_use = true;
        }
      }
    }
  });
  if (has_dangling_source_use) {
    fused_task.erase();
    return false;
  }

  for (auto [old_res, new_res] :
       llvm::zip(reader_op.getResults(), fused_task.getResults())) {
    old_res.replaceAllUsesWith(new_res);
  }
  reader_op.erase();
  writer_op.erase();
  if (Operation *def_op = intermediate.getDefiningOp();
      isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(def_op) &&
      intermediate.use_empty()) {
    def_op->erase();
  }

  LLVM_DEBUG(llvm::dbgs() << "[streaming-fusion] Fused -> " << fused_name
                          << "\n");
  return true;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

struct MemoryAccessStreamingFusionPass
    : public PassWrapper<MemoryAccessStreamingFusionPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MemoryAccessStreamingFusionPass)

  StringRef getArgument() const final {
    return "memory-access-streaming-fusion";
  }

  StringRef getDescription() const final {
    return "Memory Access Streaming Fusion";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    constexpr unsigned kMaxIterations = 100;

    for (unsigned iter = 0; iter < kMaxIterations; ++iter) {
      SmallVector<FusionCandidate> candidates;

      for (Block &block : func.getBlocks()) {
        DenseMap<Operation *, SmallVector<TaskflowTaskOp>> readers_by_writer;
        for (auto [producer, consumer] : collectBlockTaskDependencies(block)) {
          auto &vec = readers_by_writer[producer.getOperation()];
          if (!llvm::is_contained(vec, consumer)) {
            vec.push_back(consumer);
          }
        }

        for (Operation &op : block) {
          auto writer = dyn_cast<TaskflowTaskOp>(&op);
          if (!writer) {
            continue;
          }
          auto it = readers_by_writer.find(writer.getOperation());
          if (it == readers_by_writer.end() || it->second.size() != 1) {
            continue;
          }
          TaskflowTaskOp reader = it->second.front();
          Value intermediate;
          if (!canFuseStreamingPair(writer, reader, intermediate)) {
            continue;
          }
          int benefit = 100;
          if (writer.getOutputs().size() == 1 &&
              reader.getReadMemRefs().size() == 1) {
            benefit += 50;
          }
          candidates.push_back({writer, reader, intermediate, benefit});
        }
      }

      if (candidates.empty()) {
        break;
      }

      llvm::stable_sort(
          candidates, [](const FusionCandidate &a, const FusionCandidate &b) {
            return a.benefit > b.benefit;
          });

      DenseSet<Operation *> consumed;
      unsigned round_fusions = 0;
      for (FusionCandidate &cand : candidates) {
        Operation *w_op = cand.writer.getOperation();
        Operation *r_op = cand.reader.getOperation();
        if (consumed.count(w_op) || consumed.count(r_op)) {
          continue;
        }
        Value rechecked_interm;
        if (round_fusions > 0 &&
            (!canFuseStreamingPair(cand.writer, cand.reader,
                                   rechecked_interm) ||
             rechecked_interm != cand.intermediate)) {
          continue;
        }
        if (fuseStreamingPair(cand)) {
          consumed.insert(w_op);
          consumed.insert(r_op);
          ++round_fusions;
        }
      }
      if (round_fusions == 0) {
        break;
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::taskflow::createMemoryAccessStreamingFusionPass() {
  return std::make_unique<MemoryAccessStreamingFusionPass>();
}
