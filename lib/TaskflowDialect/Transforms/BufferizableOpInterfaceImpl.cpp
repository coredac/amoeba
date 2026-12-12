//===----------------------------------------------------------------------===//
// BufferizableOpInterfaceImpl.cpp
//
// Integrates Taskflow operations with MLIR's One-Shot Bufferization framework
// so tensor-level task graphs participate in whole-program in-place reuse and
// lower directly to memref-level `ins(...)` / `outs(...)` tasks:
//   1. Alias analysis sees across task boundaries to reuse buffers in-place
//      when safe and insert copies only on true read/write hazards.
//   2. Rewriting hoists inner output allocations before each task, binds read
//      buffers and scalars to `ins(...)`, binds written buffers to `outs(...)`,
//      and keeps only scalar outputs as task results.
//
// Example:
//   Before:
// %0 = taskflow.task @Add ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
//         : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
//     ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
//       %e = tensor.empty() : tensor<16xf32>
//       %r = linalg.add ins(%a, %b) outs(%e) -> tensor<16xf32>
//       taskflow.yield %r : tensor<16xf32>
//     }
//
//   After:
//     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
//     taskflow.task @Add
//         ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>)
//         outs(%alloc : memref<16xf32>)
//         : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
//     ^bb0(%a: memref<16xf32>, %b: memref<16xf32>, %out: memref<16xf32>):
//       linalg.add ins(%a, %b) outs(%out)
//       taskflow.yield
//     }
//===----------------------------------------------------------------------===//

#include "TaskflowDialect/Transforms/BufferizableOpInterfaceImpl.h"

#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::bufferization;
using namespace mlir::taskflow;

namespace {

struct MemRefInput {
  Value outer_buf;
  BlockArgument old_arg;
  bool is_read = false;
  bool is_written = false;
  // Freshly hoisted output allocations carry no incoming data, so they only
  // appear in `outs(...)` even if read back internally after writing.
  bool is_hoisted_alloc = false;
};

struct TaskBufferizeCtx {
  TaskflowTaskOp task_op;
  Block &body;
  RewriterBase &rewriter;
  const BufferizationOptions &options;
  DenseMap<BlockArgument, Value> bb_arg_to_outer;
  IRMapping hoist_mapping;
  SmallVector<MemRefInput> memref_inputs;
  DenseMap<BlockArgument, size_t> old_arg_to_memref_idx;

  TaskBufferizeCtx(TaskflowTaskOp task, Block &body_block,
                   RewriterBase &rewriter_ref,
                   const BufferizationOptions &bufferize_opts)
      : task_op(task), body(body_block), rewriter(rewriter_ref),
        options(bufferize_opts) {}

  size_t addHoistedOutput(Value hoisted_buf, Location loc,
                          BlockArgument *out_arg = nullptr) {
    BlockArgument alloc_arg = body.addArgument(hoisted_buf.getType(), loc);
    size_t idx = memref_inputs.size();
    bb_arg_to_outer[alloc_arg] = hoisted_buf;
    old_arg_to_memref_idx[alloc_arg] = idx;
    memref_inputs.push_back({hoisted_buf, alloc_arg, false, true, true});
    if (out_arg) {
      *out_arg = alloc_arg;
    }
    return idx;
  }
};

// Peels bridge ops, casts, and views to locate the underlying buffer or
// unbufferized tensor allocation inside a task body.
static Value peelBufferOrigin(Value value) {
  DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    if (auto cast_op = value.getDefiningOp<memref::CastOp>()) {
      value = cast_op.getSource();
      continue;
    }
    if (auto view = value.getDefiningOp<ViewLikeOpInterface>()) {
      value = view.getViewSource();
      continue;
    }
    if (auto to_memref = value.getDefiningOp<bufferization::ToMemrefOp>()) {
      value = to_memref.getTensor();
      continue;
    }
    if (auto to_tensor = value.getDefiningOp<bufferization::ToTensorOp>()) {
      value = to_tensor.getMemref();
      continue;
    }
    break;
  }
  return value;
}

// Checks whether a yielded tensor or memref is (or writes in-place into) a
// sliced/reshaped view rather than a whole buffer, peeling bridge ops, shape
// casts, and destination-style init operands so pre-bufferization
// `getBufferType` and post-bufferization `bufferize` agree on materialization.
static bool isEscapingViewOrSlice(Value value) {
  DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    if (auto cast_op = value.getDefiningOp<memref::CastOp>()) {
      value = cast_op.getSource();
      continue;
    }
    if (auto tensor_cast = value.getDefiningOp<tensor::CastOp>()) {
      value = tensor_cast.getSource();
      continue;
    }
    if (auto to_memref = value.getDefiningOp<bufferization::ToMemrefOp>()) {
      value = to_memref.getTensor();
      continue;
    }
    if (auto to_tensor = value.getDefiningOp<bufferization::ToTensorOp>()) {
      value = to_tensor.getMemref();
      continue;
    }
    if (value.getDefiningOp<ViewLikeOpInterface>() ||
        value.getDefiningOp<tensor::ExtractSliceOp>() ||
        value.getDefiningOp<tensor::CollapseShapeOp>() ||
        value.getDefiningOp<tensor::ExpandShapeOp>()) {
      return true;
    }
    if (auto op_result = dyn_cast<OpResult>(value)) {
      if (auto dps_op =
              dyn_cast<DestinationStyleOpInterface>(op_result.getOwner())) {
        unsigned result_num = op_result.getResultNumber();
        if (result_num < dps_op.getNumDpsInits()) {
          value = dps_op.getDpsInitOperand(result_num)->get();
          continue;
        }
      }
    }
    break;
  }
  return false;
}

static FailureOr<Value>
castOrReallocIfNeeded(RewriterBase &rewriter, Value source_buffer,
                      Type expected_type,
                      const BufferizationOptions &options) {
  if (!expected_type || source_buffer.getType() == expected_type) {
    return source_buffer;
  }
  auto target_type = dyn_cast<MemRefType>(expected_type);
  if (!target_type) {
    return failure();
  }
  return bufferization::castOrReallocMemRefValue(rewriter, source_buffer,
                                                 target_type, options);
}

// Folds all `to_memref(to_tensor(x))` bridge pairs inside `body` using MLIR's
// built-in folder so subsequent effect queries inspect direct memref operands.
static void foldBodyBridgePairs(Block &body, RewriterBase &rewriter,
                                const BufferizationOptions &options) {
  SmallVector<bufferization::ToMemrefOp> to_memrefs;
  body.walk([&](bufferization::ToMemrefOp op) { to_memrefs.push_back(op); });
  OpBuilder::InsertionGuard insertion_guard(rewriter);
  for (bufferization::ToMemrefOp to_memref : to_memrefs) {
    rewriter.setInsertionPoint(to_memref);
    (void)bufferization::foldToMemrefToTensorPair(rewriter, to_memref, options);
  }
}

// Clones pure index/dimension computations required by a dynamic allocation out
// before the task, remapping inner block arguments back to outer values.
//
// Example:
//   Inside task:  %d0 = memref.dim %bbArg0, %c0  ;  %a = memref.alloc(%d0)
//   Hoisted out:  %d0 = memref.dim %arg0, %c0    ;  %a = memref.alloc(%d0)
static FailureOr<Value> hoistIndexOperand(TaskBufferizeCtx &ctx, Value value) {
  if (Value mapped = ctx.hoist_mapping.lookupOrNull(value)) {
    return mapped;
  }
  if (auto bb_arg = dyn_cast<BlockArgument>(value)) {
    if (bb_arg.getOwner() != &ctx.body) {
      if (ctx.task_op->isProperAncestor(bb_arg.getOwner()->getParentOp())) {
        return failure();
      }
      return value;
    }
    auto it = ctx.bb_arg_to_outer.find(bb_arg);
    if (it == ctx.bb_arg_to_outer.end()) {
      return failure();
    }
    ctx.hoist_mapping.map(value, it->second);
    return it->second;
  }
  Operation *def_op = value.getDefiningOp();
  if (!def_op) {
    return failure();
  }
  if (def_op->getBlock() != &ctx.body) {
    if (ctx.task_op->isProperAncestor(def_op)) {
      return failure();
    }
    return value;
  }
  if (def_op->getNumRegions() != 0 ||
      (!isPure(def_op) && !isa<memref::DimOp>(def_op))) {
    return failure();
  }

  for (Value operand : def_op->getOperands()) {
    if (failed(hoistIndexOperand(ctx, operand))) {
      return failure();
    }
  }

  OpBuilder::InsertionGuard insertion_guard(ctx.rewriter);
  ctx.rewriter.setInsertionPoint(ctx.task_op);
  Operation *cloned = ctx.rewriter.clone(*def_op, ctx.hoist_mapping);
  Value res = ctx.hoist_mapping.lookupOrNull(value);
  return res ? res : cloned->getResult(0);
}

// Hoists an inner output allocation before the task and forwards it into the
// task body as an `outs(...)` buffer argument.
static FailureOr<size_t> hoistInnerAllocation(TaskBufferizeCtx &ctx,
                                              Operation *alloc_op) {
  if (auto alloc_tensor = dyn_cast<bufferization::AllocTensorOp>(alloc_op)) {
    FailureOr<BaseMemRefType> maybe_type =
        bufferization::getBufferType(alloc_tensor.getResult(), ctx.options);
    if (failed(maybe_type) || !isa<MemRefType>(*maybe_type)) {
      return ctx.task_op.emitOpError(
          "cannot determine ranked memref type for inner allocation");
    }
    auto memref_type = cast<MemRefType>(*maybe_type);

    SmallVector<Value> dyn_sizes;
    for (Value dynamic_size : alloc_tensor.getDynamicSizes()) {
      FailureOr<Value> hoisted = hoistIndexOperand(ctx, dynamic_size);
      if (failed(hoisted)) {
        return ctx.task_op.emitOpError("cannot hoist dynamic allocation size");
      }
      dyn_sizes.push_back(*hoisted);
    }

    Value hoisted_buf;
    {
      OpBuilder::InsertionGuard insertion_guard(ctx.rewriter);
      ctx.rewriter.setInsertionPoint(ctx.task_op);
      FailureOr<Value> alloc = ctx.options.createAlloc(
          ctx.rewriter, alloc_tensor.getLoc(), memref_type, dyn_sizes);
      if (failed(alloc)) {
        return failure();
      }
      hoisted_buf = *alloc;
    }

    BlockArgument alloc_arg;
    size_t idx =
        ctx.addHoistedOutput(hoisted_buf, alloc_tensor.getLoc(), &alloc_arg);
    {
      OpBuilder::InsertionGuard insertion_guard(ctx.rewriter);
      ctx.rewriter.setInsertionPoint(alloc_tensor);
      if (Value copy_src = alloc_tensor.getCopy()) {
        FailureOr<Value> src_buf =
            getBuffer(ctx.rewriter, copy_src, ctx.options);
        if (failed(src_buf) ||
            failed(ctx.options.createMemCpy(ctx.rewriter, alloc_tensor.getLoc(),
                                            *src_buf, alloc_arg))) {
          return failure();
        }
      }
      replaceOpWithBufferizedValues(ctx.rewriter, alloc_tensor,
                                    ValueRange{alloc_arg});
    }
    foldBodyBridgePairs(ctx.body, ctx.rewriter, ctx.options);
    return idx;
  }

  // Already-bufferized `memref.alloc` or `memref.alloca`.
  for (Value operand : alloc_op->getOperands()) {
    if (failed(hoistIndexOperand(ctx, operand))) {
      return ctx.task_op.emitOpError("cannot hoist dynamic allocation size");
    }
  }
  Value hoisted_buf;
  {
    OpBuilder::InsertionGuard insertion_guard(ctx.rewriter);
    ctx.rewriter.setInsertionPoint(ctx.task_op);
    hoisted_buf =
        ctx.rewriter.clone(*alloc_op, ctx.hoist_mapping)->getResult(0);
  }
  BlockArgument alloc_arg;
  size_t idx =
      ctx.addHoistedOutput(hoisted_buf, alloc_op->getLoc(), &alloc_arg);
  ctx.hoist_mapping.erase(alloc_op->getResult(0));
  ctx.rewriter.replaceAllUsesWith(alloc_op->getResult(0), alloc_arg);
  ctx.rewriter.eraseOp(alloc_op);
  return idx;
}

// Materializes an escaping subview into a dedicated contiguous output buffer
// allocated before the task and copied at task exit, because `outs(...)`
// operands represent whole buffers rather than strided subviews.
static FailureOr<size_t> materializeEscapingView(TaskBufferizeCtx &ctx,
                                                 Value yielded_val,
                                                 TaskflowYieldOp yield_op) {
  auto view_type = dyn_cast<MemRefType>(yielded_val.getType());
  if (!view_type) {
    return ctx.task_op.emitOpError("cannot materialize unranked escaping view");
  }
  auto contiguous_type =
      cast<MemRefType>(bufferization::getMemRefTypeWithStaticIdentityLayout(
          RankedTensorType::get(view_type.getShape(),
                                view_type.getElementType()),
          view_type.getMemorySpace()));

  Value view_val = yielded_val;
  while (auto cast_op = view_val.getDefiningOp<memref::CastOp>()) {
    view_val = cast_op.getSource();
  }
  SmallVector<Value> dyn_sizes;
  for (auto [dim, size] : llvm::enumerate(view_type.getShape())) {
    if (!ShapedType::isDynamic(size)) {
      continue;
    }
    Value inner_dim;
    if (auto subview = view_val.getDefiningOp<memref::SubViewOp>()) {
      llvm::SmallBitVector dropped = subview.getDroppedDims();
      SmallVector<OpFoldResult> mixed_sizes = subview.getMixedSizes();
      unsigned res_cursor = 0;
      for (unsigned src_dim = 0; src_dim < mixed_sizes.size(); ++src_dim) {
        if (dropped.test(src_dim)) {
          continue;
        }
        if (res_cursor == dim) {
          inner_dim = dyn_cast<Value>(mixed_sizes[src_dim]);
          break;
        }
        ++res_cursor;
      }
    } else if (auto view_op =
                   view_val.getDefiningOp<OffsetSizeAndStrideOpInterface>()) {
      SmallVector<OpFoldResult> mixed_sizes = view_op.getMixedSizes();
      if (mixed_sizes.size() == static_cast<size_t>(view_type.getRank())) {
        inner_dim = dyn_cast<Value>(mixed_sizes[dim]);
      }
    }
    if (!inner_dim) {
      OpBuilder::InsertionGuard insertion_guard(ctx.rewriter);
      ctx.rewriter.setInsertionPoint(yield_op);
      inner_dim = ctx.rewriter.createOrFold<memref::DimOp>(
          yielded_val.getLoc(), view_val, dim);
    }
    FailureOr<Value> hoisted_dim = hoistIndexOperand(ctx, inner_dim);
    if (failed(hoisted_dim)) {
      return ctx.task_op.emitOpError(
          "cannot hoist dynamic size for escaping view");
    }
    dyn_sizes.push_back(*hoisted_dim);
  }

  Value hoisted_buf;
  {
    OpBuilder::InsertionGuard insertion_guard(ctx.rewriter);
    ctx.rewriter.setInsertionPoint(ctx.task_op);
    FailureOr<Value> alloc = ctx.options.createAlloc(
        ctx.rewriter, yielded_val.getLoc(), contiguous_type, dyn_sizes);
    if (failed(alloc)) {
      return failure();
    }
    hoisted_buf = *alloc;
  }

  BlockArgument alloc_arg;
  size_t idx =
      ctx.addHoistedOutput(hoisted_buf, yielded_val.getLoc(), &alloc_arg);
  {
    OpBuilder::InsertionGuard insertion_guard(ctx.rewriter);
    ctx.rewriter.setInsertionPoint(yield_op);
    if (failed(ctx.options.createMemCpy(ctx.rewriter, yielded_val.getLoc(),
                                        yielded_val, alloc_arg))) {
      return failure();
    }
  }
  return idx;
}

// Inspects memory effects inside the task body to classify each buffer into
// read (`ins`), write (`outs`), or read-modify-write (both `ins` and `outs`).
static void classifyMemRefEffects(TaskBufferizeCtx &ctx,
                                  TaskflowYieldOp yield_op) {
  auto mark_origin_args = [&](Value value, bool read, bool written) {
    SmallVector<Value, 4> worklist{value};
    DenseSet<Value> seen;
    while (!worklist.empty()) {
      Value cur = peelBufferOrigin(worklist.pop_back_val());
      if (!cur || !seen.insert(cur).second) {
        continue;
      }
      if (auto bb_arg = dyn_cast<BlockArgument>(cur)) {
        if (bb_arg.getOwner() == &ctx.body) {
          auto it = ctx.old_arg_to_memref_idx.find(bb_arg);
          if (it != ctx.old_arg_to_memref_idx.end()) {
            ctx.memref_inputs[it->second].is_read |= read;
            ctx.memref_inputs[it->second].is_written |= written;
          }
          continue;
        }
        Operation *parent_op = bb_arg.getOwner()->getParentOp();
        if (auto branch =
                dyn_cast_or_null<RegionBranchOpInterface>(parent_op)) {
          Region *target_region = bb_arg.getParentRegion();
          SmallVector<RegionSuccessor> entry_successors;
          branch.getSuccessorRegions(RegionBranchPoint::parent(),
                                     entry_successors);
          for (const RegionSuccessor &succ : entry_successors) {
            if (succ.getSuccessor() != target_region) {
              continue;
            }
            OperandRange entry_operands =
                branch.getEntrySuccessorOperands(RegionBranchPoint(succ));
            ValueRange succ_inputs = succ.getSuccessorInputs();
            for (auto [arg_idx, in_val] : llvm::enumerate(succ_inputs)) {
              if (in_val == bb_arg && arg_idx < entry_operands.size()) {
                worklist.push_back(entry_operands[arg_idx]);
              }
            }
          }
          for (Region &source_region : branch->getRegions()) {
            for (Block &source_block : source_region) {
              if (!source_block.mightHaveTerminator()) {
                continue;
              }
              auto term_op = dyn_cast<RegionBranchTerminatorOpInterface>(
                  source_block.getTerminator());
              if (!term_op) {
                continue;
              }
              SmallVector<RegionSuccessor> region_successors;
              branch.getSuccessorRegions(RegionBranchPoint(source_region),
                                         region_successors);
              for (const RegionSuccessor &succ : region_successors) {
                if (succ.getSuccessor() != target_region) {
                  continue;
                }
                MutableOperandRange term_operands =
                    term_op.getMutableSuccessorOperands(
                        RegionBranchPoint(succ));
                ValueRange succ_inputs = succ.getSuccessorInputs();
                for (auto [arg_idx, in_val] : llvm::enumerate(succ_inputs)) {
                  if (in_val == bb_arg && arg_idx < term_operands.size()) {
                    worklist.push_back(term_operands[arg_idx].get());
                  }
                }
              }
            }
          }
        }
        continue;
      }
      if (auto op_result = dyn_cast<OpResult>(cur)) {
        if (auto select_op = dyn_cast<arith::SelectOp>(op_result.getOwner())) {
          worklist.push_back(select_op.getTrueValue());
          worklist.push_back(select_op.getFalseValue());
          continue;
        }
        if (auto branch =
                dyn_cast<RegionBranchOpInterface>(op_result.getOwner())) {
          SmallVector<RegionSuccessor> entry_successors;
          branch.getSuccessorRegions(RegionBranchPoint::parent(),
                                     entry_successors);
          for (const RegionSuccessor &succ : entry_successors) {
            if (!succ.isParent()) {
              continue;
            }
            OperandRange entry_operands =
                branch.getEntrySuccessorOperands(RegionBranchPoint::parent());
            ValueRange succ_outputs = succ.getSuccessorInputs();
            for (auto [out_idx, out_val] : llvm::enumerate(succ_outputs)) {
              if (out_val == op_result && out_idx < entry_operands.size()) {
                worklist.push_back(entry_operands[out_idx]);
              }
            }
          }
          for (Region &branch_region : branch->getRegions()) {
            for (Block &branch_block : branch_region) {
              if (!branch_block.mightHaveTerminator()) {
                continue;
              }
              auto term_op = dyn_cast<RegionBranchTerminatorOpInterface>(
                  branch_block.getTerminator());
              if (!term_op) {
                continue;
              }
              SmallVector<RegionSuccessor> region_successors;
              branch.getSuccessorRegions(RegionBranchPoint(branch_region),
                                         region_successors);
              for (const RegionSuccessor &succ : region_successors) {
                if (!succ.isParent()) {
                  continue;
                }
                MutableOperandRange term_ops =
                    term_op.getMutableSuccessorOperands(
                        RegionBranchPoint::parent());
                ValueRange succ_outputs = succ.getSuccessorInputs();
                for (auto [out_idx, out_val] : llvm::enumerate(succ_outputs)) {
                  if (out_val == op_result && out_idx < term_ops.size()) {
                    worklist.push_back(term_ops[out_idx].get());
                  }
                }
              }
            }
          }
          continue;
        }
        for (Value owner_operand : op_result.getOwner()->getOperands()) {
          if (isa<BaseMemRefType>(owner_operand.getType())) {
            worklist.push_back(owner_operand);
          }
        }
      }
    }
  };

  ctx.body.walk([&](Operation *nested) {
    // Ignore terminator and temporary bridge ops that One-Shot Bufferize erases
    // once all operations in the worklist have been rewritten.
    if (nested == yield_op ||
        isa<bufferization::ToTensorOp, bufferization::ToMemrefOp>(nested)) {
      return;
    }
    if (auto effect_op = dyn_cast<MemoryEffectOpInterface>(nested)) {
      SmallVector<MemoryEffects::EffectInstance> effects;
      effect_op.getEffects(effects);
      for (const auto &effect : effects) {
        bool read = isa<MemoryEffects::Read>(effect.getEffect());
        bool written = isa<MemoryEffects::Write>(effect.getEffect());
        if (!read && !written) {
          continue;
        }
        if (Value target = effect.getValue()) {
          if (isa<BaseMemRefType>(target.getType())) {
            mark_origin_args(target, read, written);
          }
          continue;
        }
        for (Value operand : nested->getOperands()) {
          if (isa<BaseMemRefType>(operand.getType())) {
            mark_origin_args(operand, read, written);
          }
        }
      }
      return;
    }
    if (isMemoryEffectFree(nested) || isa<ViewLikeOpInterface>(nested) ||
        nested->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
      return;
    }
    for (Value operand : nested->getOperands()) {
      if (isa<BaseMemRefType>(operand.getType())) {
        mark_origin_args(operand, /*read=*/true, /*written=*/true);
      }
    }
  });

  // Buffers still referenced inside `body` (for example by `memref.dim`) or
  // yielded directly out of the task default to read-only; dead unreferenced
  // init arguments whose writes were out-of-place allocated are pruned.
  for (MemRefInput &info : ctx.memref_inputs) {
    if (!info.is_read && !info.is_written && !info.old_arg.use_empty()) {
      info.is_read = true;
    }
  }
}

//===----------------------------------------------------------------------===//
// External Models: TaskflowChannelOp, TaskflowYieldOp, TaskflowTaskOp
//===----------------------------------------------------------------------===//

// `taskflow.channel` is a zero-copy pass-through edge:
//   `%c = taskflow.channel %t : tensor<16xf32> -> tensor<16xf32>`
// lowers directly to:
//   `%c = taskflow.channel %m : memref<16xf32> -> memref<16xf32>`
struct TaskflowChannelOpInterface
    : public BufferizableOpInterface::ExternalModel<TaskflowChannelOpInterface,
                                                    TaskflowChannelOp> {
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const {
    return false;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const {
    return false;
  }
  AliasingValueList getAliasingValues(Operation *op, OpOperand &,
                                      const AnalysisState &) const {
    return {{cast<TaskflowChannelOp>(op).getTarget(),
             BufferRelation::Equivalent}};
  }
  FailureOr<BaseMemRefType>
  getBufferType(Operation *op, Value, const BufferizationOptions &options,
                SmallVector<Value> &invocation_stack) const {
    return bufferization::getBufferType(cast<TaskflowChannelOp>(op).getSource(),
                                        options, invocation_stack);
  }
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    FailureOr<Value> src_buf =
        getBuffer(rewriter, cast<TaskflowChannelOp>(op).getSource(), options);
    if (failed(src_buf)) {
      return failure();
    }
    replaceOpWithNewBufferizedOp<TaskflowChannelOp>(rewriter, op, *src_buf);
    return success();
  }
};

// `taskflow.yield` marks yielded tensors as live out of the task body and ties
// each yielded value 1-to-1 to the corresponding result of the enclosing task.
// Its terminator operands are rewritten when the parent task is bufferized.
struct TaskflowYieldOpInterface
    : public BufferizableOpInterface::ExternalModel<TaskflowYieldOpInterface,
                                                    TaskflowYieldOp> {
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const {
    return false;
  }
  bool mustBufferizeInPlace(Operation *, OpOperand &,
                            const AnalysisState &) const {
    return true;
  }
  AliasingValueList getAliasingValues(Operation *op, OpOperand &op_operand,
                                      const AnalysisState &) const {
    auto task_op = dyn_cast<TaskflowTaskOp>(op->getParentOp());
    unsigned idx = op_operand.getOperandNumber();
    if (!task_op || idx >= task_op.getResults().size()) {
      return {};
    }
    return {{task_op.getResult(idx), BufferRelation::Equivalent}};
  }
  LogicalResult bufferize(Operation *op, RewriterBase &,
                          const BufferizationOptions &) const {
    if (!isa<TaskflowTaskOp>(op->getParentOp())) {
      return op->emitOpError("expected taskflow.task parent");
    }
    return success();
  }
};

// Links a tensor-level task's outer inputs and results with its inner block
// arguments and `taskflow.yield` operands for global alias analysis, then
// rewrites the task into memref-level `ins(...)` / `outs(...)` form.
struct TaskflowTaskOpInterface
    : public BufferizableOpInterface::ExternalModel<TaskflowTaskOpInterface,
                                                    TaskflowTaskOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &op_operand,
                              const AnalysisState &state) const {
    auto task_op = cast<TaskflowTaskOp>(op);
    unsigned idx = op_operand.getOperandNumber();
    if (idx >= task_op.getInputs().size()) {
      return false;
    }
    return state.isValueRead(task_op.getInputBlockArg(idx));
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const {
    // Writes happen on the aliased block argument inside the task body.
    return false;
  }
  bool isWritable(Operation *op, Value value,
                  const AnalysisState &state) const {
    if (auto bb_arg = dyn_cast<BlockArgument>(value)) {
      auto task_op = cast<TaskflowTaskOp>(op);
      unsigned idx = bb_arg.getArgNumber();
      if (idx >= task_op.getInputs().size() || !state.isValueRead(bb_arg)) {
        return false;
      }
      // Post-bufferized Taskflow orders tasks solely via SSA and `outs -> ins`
      // RAW edges. Reusing an incoming tensor buffer in-place is hazard-free
      // only when `bb_arg` is also read (RMW accumulation) and no sibling
      // reader shares any upstream aliased tensor value.
      SmallVector<Value> worklist{task_op.getInputs()[idx]};
      DenseSet<Value> visited;
      while (!worklist.empty()) {
        Value cur = worklist.pop_back_val();
        if (!visited.insert(cur).second) {
          continue;
        }
        if (!cur.hasOneUse()) {
          return false;
        }
        if (isa<BlockArgument>(cur)) {
          AliasingOpOperandList aliases = state.getAliasingOpOperands(cur);
          for (AliasingOpOperand alias : aliases) {
            worklist.push_back(alias.opOperand->get());
          }
          continue;
        }
        Operation *def_op = cur.getDefiningOp();
        if (!def_op || !isa<BufferizableOpInterface>(def_op) ||
            isa<tensor::ExtractSliceOp, tensor::CollapseShapeOp,
                tensor::ExpandShapeOp, ViewLikeOpInterface>(def_op)) {
          return false;
        }
        if (auto prod_task = dyn_cast<TaskflowTaskOp>(def_op)) {
          TaskflowYieldOp prod_yield = prod_task.getYieldOp();
          unsigned res_num = cast<OpResult>(cur).getResultNumber();
          if (!prod_yield || res_num >= prod_yield.getResults().size()) {
            return false;
          }
          Value target_yield = prod_yield.getResults()[res_num];
          for (auto [other_result_idx, other_result] :
               llvm::enumerate(prod_task.getResults())) {
            if (other_result_idx == res_num || other_result.use_empty()) {
              continue;
            }
            if (other_result_idx < prod_yield.getResults().size() &&
                state.areAliasingBufferizedValues(
                    prod_yield.getResults()[other_result_idx], target_yield)) {
              return false;
            }
          }
          // Walk inside `prod_task` from its yielded value: every path reaching
          // an entry block arg of `prod_task` must pass through an inner memory
          // write (so `prod_task` emits `outs` and forms a RAW edge to
          // `task_op`), and we then continue checking that outer input.
          SmallVector<std::pair<Value, bool>> inner_worklist{
              {target_yield, false}};
          DenseSet<std::pair<Value, int>> inner_seen;
          while (!inner_worklist.empty()) {
            auto [inner_value, saw_write] = inner_worklist.pop_back_val();
            if (!inner_seen.insert({inner_value, saw_write ? 1 : 0}).second) {
              continue;
            }
            if (auto producer_arg = dyn_cast<BlockArgument>(inner_value)) {
              if (producer_arg.getOwner() == &prod_task.getBody().front()) {
                if (!saw_write || producer_arg.getArgNumber() >=
                                      prod_task.getInputs().size()) {
                  return false;
                }
                worklist.push_back(
                    prod_task.getInputs()[producer_arg.getArgNumber()]);
                continue;
              }
              AliasingOpOperandList aliases =
                  state.getAliasingOpOperands(inner_value);
              if (aliases.getNumAliases() == 0) {
                return false;
              }
              for (AliasingOpOperand alias : aliases) {
                bool next_write =
                    saw_write ||
                    state.bufferizesToMemoryWrite(*alias.opOperand);
                inner_worklist.push_back({alias.opOperand->get(), next_write});
              }
              continue;
            }
            Operation *inner_def = inner_value.getDefiningOp();
            if (!inner_def || !isa<BufferizableOpInterface>(inner_def) ||
                isa<tensor::ExtractSliceOp, tensor::CollapseShapeOp,
                    tensor::ExpandShapeOp, ViewLikeOpInterface>(inner_def)) {
              return false;
            }
            for (AliasingOpOperand alias :
                 state.getAliasingOpOperands(inner_value)) {
              bool next_write =
                  saw_write || state.bufferizesToMemoryWrite(*alias.opOperand);
              inner_worklist.push_back({alias.opOperand->get(), next_write});
            }
          }
          continue;
        }
        for (AliasingOpOperand alias : state.getAliasingOpOperands(cur)) {
          worklist.push_back(alias.opOperand->get());
        }
      }
      return true;
    }
    return true;
  }
  bool isNotConflicting(Operation *op, OpOperand *u_read, OpOperand *u_write,
                        const AnalysisState &state) const {
    // Prevents a false read/write conflict between a task's outer `ins` edge
    // and an in-place write to that same entry block argument inside its body
    // (for example, `@Matmul` accumulating into `@Fill`'s buffer in-place).
    auto task_op = cast<TaskflowTaskOp>(op);
    if (u_read->getOwner() != op ||
        !op->isProperAncestor(u_write->getOwner())) {
      return false;
    }
    unsigned idx = u_read->getOperandNumber();
    return idx < task_op.getInputs().size() &&
           state.areAliasingBufferizedValues(task_op.getInputBlockArg(idx),
                                             u_write->get());
  }
  AliasingValueList getAliasingValues(Operation *op, OpOperand &op_operand,
                                      const AnalysisState &) const {
    auto task_op = cast<TaskflowTaskOp>(op);
    unsigned idx = op_operand.getOperandNumber();
    if (idx >= task_op.getInputs().size()) {
      return {};
    }
    return {{task_op.getInputBlockArg(idx), BufferRelation::Equivalent}};
  }
  AliasingOpOperandList getAliasingOpOperands(Operation *op, Value value,
                                              const AnalysisState &) const {
    auto task_op = cast<TaskflowTaskOp>(op);
    if (auto bb_arg = dyn_cast<BlockArgument>(value)) {
      unsigned arg_num = bb_arg.getArgNumber();
      if (arg_num < task_op->getNumOperands()) {
        return {{&task_op->getOpOperand(arg_num), BufferRelation::Equivalent}};
      }
      return {};
    }
    if (auto res = dyn_cast<OpResult>(value)) {
      TaskflowYieldOp yield_op = task_op.getYieldOp();
      unsigned idx = res.getResultNumber();
      if (!yield_op || idx >= yield_op->getNumOperands()) {
        return {};
      }
      return {{&yield_op->getOpOperand(idx), BufferRelation::Equivalent}};
    }
    return {};
  }
  FailureOr<BaseMemRefType>
  getBufferType(Operation *op, Value value, const BufferizationOptions &options,
                SmallVector<Value> &invocation_stack) const {
    auto task_op = cast<TaskflowTaskOp>(op);
    if (auto bb_arg = dyn_cast<BlockArgument>(value)) {
      if (bb_arg.getOwner() != &task_op.getBody().front() ||
          bb_arg.getArgNumber() >= task_op->getNumOperands()) {
        return failure();
      }
      Value source = task_op->getOperand(bb_arg.getArgNumber());
      if (auto memref_type = dyn_cast<BaseMemRefType>(source.getType())) {
        return memref_type;
      }
      return bufferization::getBufferType(source, options, invocation_stack);
    }
    FailureOr<BaseMemRefType> buf_type =
        bufferization::detail::defaultGetBufferType(value, options,
                                                    invocation_stack);
    if (failed(buf_type)) {
      return failure();
    }
    // Escaping slices (including destination-style writes into slices) and
    // non-identity layouts materialize into a contiguous hoisted allocation.
    if (auto op_result = dyn_cast<OpResult>(value)) {
      TaskflowYieldOp yield_op = task_op.getYieldOp();
      if (auto ranked = dyn_cast<MemRefType>(*buf_type)) {
        bool escaping_slice =
            yield_op &&
            op_result.getResultNumber() < yield_op.getResults().size() &&
            isEscapingViewOrSlice(
                yield_op.getResults()[op_result.getResultNumber()]);
        if (escaping_slice || !ranked.getLayout().isIdentity()) {
          return bufferization::getMemRefTypeWithStaticIdentityLayout(
              RankedTensorType::get(ranked.getShape(), ranked.getElementType()),
              ranked.getMemorySpace());
        }
      }
    }
    return buf_type;
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto task_op = cast<TaskflowTaskOp>(op);
    if (!task_op.hasTensorSemantics()) {
      return success();
    }
    Location loc = task_op.getLoc();
    Block &body = task_op.getBody().front();
    TaskflowYieldOp yield_op = task_op.getYieldOp();
    if (!yield_op) {
      return task_op.emitOpError("missing taskflow.yield terminator");
    }

    // 1. Convert entry block arguments from tensors to memrefs using MLIR's
    // built-in block-signature bufferizer and fold bridge pairs inside `body`.
    SmallVector<bool> was_tensor_input;
    was_tensor_input.reserve(task_op.getInputs().size());
    for (Value input_val : task_op.getInputs()) {
      was_tensor_input.push_back(isa<TensorType>(input_val.getType()));
    }
    if (failed(
            bufferization::bufferizeBlockSignature(&body, rewriter, options))) {
      return failure();
    }
    foldBodyBridgePairs(body, rewriter, options);

    TaskBufferizeCtx ctx{task_op, body, rewriter, options};
    SmallVector<std::pair<Value, BlockArgument>> scalar_inputs;
    for (auto [idx, input_val] : llvm::enumerate(task_op.getInputs())) {
      BlockArgument old_arg = body.getArgument(idx);
      if (was_tensor_input[idx]) {
        rewriter.setInsertionPoint(task_op);
        FailureOr<Value> maybe_buf = getBuffer(rewriter, input_val, options);
        if (failed(maybe_buf)) {
          return failure();
        }
        FailureOr<Value> outer_buf =
            castOrReallocIfNeeded(rewriter, *maybe_buf, old_arg.getType(),
                                  options);
        if (failed(outer_buf)) {
          return failure();
        }
        ctx.bb_arg_to_outer[old_arg] = *outer_buf;
        ctx.old_arg_to_memref_idx[old_arg] = ctx.memref_inputs.size();
        ctx.memref_inputs.push_back({*outer_buf, old_arg});
      } else {
        ctx.bb_arg_to_outer[old_arg] = input_val;
        scalar_inputs.push_back({input_val, old_arg});
      }
    }

    struct YieldedResult {
      bool is_tensor = false;
      Value val;
      size_t mem_idx = 0;
      Type expected_memref_type;
    };
    SmallVector<YieldedResult> results;

    // 2. Resolve each yielded tensor to an input buffer, a hoisted inner
    // allocation, or a materialized contiguous buffer for an escaping view.
    for (auto [idx, orig_res] : llvm::enumerate(task_op.getResults())) {
      Value yielded_val = yield_op.getResults()[idx];
      if (!isa<TensorType>(orig_res.getType())) {
        results.push_back({false, yielded_val, 0, Type()});
        continue;
      }
      if (!isa<BaseMemRefType>(yielded_val.getType())) {
        OpBuilder::InsertionGuard insertion_guard(rewriter);
        rewriter.setInsertionPoint(yield_op);
        FailureOr<Value> buf = getBuffer(rewriter, yielded_val, options);
        if (failed(buf)) {
          return failure();
        }
        yielded_val = *buf;
      }

      if (isEscapingViewOrSlice(yielded_val)) {
        FailureOr<size_t> mem_idx =
            materializeEscapingView(ctx, yielded_val, yield_op);
        if (failed(mem_idx)) {
          return failure();
        }
        results.push_back({true, Value(), *mem_idx,
                           ctx.memref_inputs[*mem_idx].outer_buf.getType()});
        continue;
      }

      Type yielded_type = yielded_val.getType();
      Value root = peelBufferOrigin(yielded_val);
      if (auto root_arg = dyn_cast<BlockArgument>(root)) {
        auto it = ctx.old_arg_to_memref_idx.find(root_arg);
        if (it == ctx.old_arg_to_memref_idx.end()) {
          return task_op.emitOpError("yielded memref traces to untracked arg");
        }
        results.push_back({true, Value(), it->second, yielded_type});
        continue;
      }

      Operation *alloc_op = root.getDefiningOp();
      if (alloc_op && alloc_op->getBlock() == &body &&
          isa<memref::AllocOp, memref::AllocaOp,
              bufferization::AllocTensorOp>(alloc_op)) {
        FailureOr<size_t> mem_idx = hoistInnerAllocation(ctx, alloc_op);
        if (failed(mem_idx)) {
          return failure();
        }
        results.push_back({true, Value(), *mem_idx, yielded_type});
        continue;
      }
      return task_op.emitOpError("cannot bufferize yielded tensor");
    }

    // 3. Classify buffers into `ins(...)` (reads + scalars) and `outs(...)`
    // (writes). A read-modify-write buffer appears in both `ins` and `outs`.
    classifyMemRefEffects(ctx, yield_op);

    SmallVector<Value> new_ins, new_outs;
    SmallVector<size_t> read_idxs, write_idxs;
    for (auto [idx, info] : llvm::enumerate(ctx.memref_inputs)) {
      if (info.is_read && !info.is_hoisted_alloc) {
        read_idxs.push_back(idx);
        new_ins.push_back(info.outer_buf);
      }
      if (info.is_written) {
        write_idxs.push_back(idx);
        new_outs.push_back(info.outer_buf);
      }
    }
    for (auto &[val, _] : scalar_inputs) {
      new_ins.push_back(val);
    }

    SmallVector<Type> scalar_out_types;
    for (const YieldedResult &yielded_result : results) {
      if (!yielded_result.is_tensor) {
        scalar_out_types.push_back(yielded_result.val.getType());
      }
    }

    // 4. Rebuild the task, entry block arguments `(ins..., outs...)`, and
    // scalar-only `taskflow.yield`.
    rewriter.setInsertionPoint(task_op);
    auto new_task = rewriter.create<TaskflowTaskOp>(
        loc, scalar_out_types, new_ins, new_outs, task_op.getTaskNameAttr());
    for (NamedAttribute attr : task_op->getDiscardableAttrs()) {
      new_task->setAttr(attr.getName(), attr.getValue());
    }

    Block *new_body = new Block();
    new_task.getBody().push_back(new_body);

    DenseMap<size_t, BlockArgument> mem_to_body_arg;
    for (size_t idx : read_idxs) {
      mem_to_body_arg[idx] =
          new_body->addArgument(ctx.memref_inputs[idx].outer_buf.getType(),
                                loc);
    }
    SmallVector<Value> arg_replacements(body.getNumArguments(), Value());
    for (auto &[val, old_arg] : scalar_inputs) {
      arg_replacements[old_arg.getArgNumber()] =
          new_body->addArgument(val.getType(), loc);
    }
    // Bind read-modify-write buffers to their `outs` argument inside the body.
    for (size_t idx : write_idxs) {
      mem_to_body_arg[idx] =
          new_body->addArgument(ctx.memref_inputs[idx].outer_buf.getType(),
                                loc);
    }
    for (auto [idx, info] : llvm::enumerate(ctx.memref_inputs)) {
      auto it = mem_to_body_arg.find(idx);
      arg_replacements[info.old_arg.getArgNumber()] =
          it != mem_to_body_arg.end() ? Value(it->second) : info.outer_buf;
    }
    rewriter.mergeBlocks(&body, new_body, arg_replacements);

    auto merged_yield = cast<TaskflowYieldOp>(new_body->getTerminator());
    SmallVector<Value> scalar_yield_vals;
    for (auto [idx, yielded_result] : llvm::enumerate(results)) {
      if (!yielded_result.is_tensor) {
        scalar_yield_vals.push_back(merged_yield.getResults()[idx]);
      }
    }
    rewriter.setInsertionPoint(merged_yield);
    rewriter.replaceOpWithNewOp<TaskflowYieldOp>(merged_yield,
                                                 scalar_yield_vals);

    // 5. Forward each old result to its physical buffer or scalar task output,
    // inserting a compatible memref cast if the yielded tensor had a shape
    // cast.
    rewriter.setInsertionPointAfter(new_task);
    SmallVector<Value> replacements;
    unsigned scalar_cursor = 0;
    for (const YieldedResult &yielded_result : results) {
      if (!yielded_result.is_tensor) {
        replacements.push_back(new_task.getResult(scalar_cursor++));
        continue;
      }
      Value base_buffer = ctx.memref_inputs[yielded_result.mem_idx].outer_buf;
      FailureOr<Value> replacement_buffer = castOrReallocIfNeeded(
          rewriter, base_buffer, yielded_result.expected_memref_type, options);
      if (failed(replacement_buffer)) {
        return failure();
      }
      replacements.push_back(*replacement_buffer);
    }
    replaceOpWithBufferizedValues(rewriter, task_op, replacements);
    return success();
  }
};

} // namespace

void mlir::taskflow::registerBufferizableOpInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, TaskflowDialect *) {
    TaskflowTaskOp::attachInterface<TaskflowTaskOpInterface>(*ctx);
    TaskflowYieldOp::attachInterface<TaskflowYieldOpInterface>(*ctx);
    TaskflowChannelOp::attachInterface<TaskflowChannelOpInterface>(*ctx);
  });
}
