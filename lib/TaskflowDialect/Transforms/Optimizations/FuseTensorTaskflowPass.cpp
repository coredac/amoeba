//===- FuseTensorTaskflowPass.cpp - Pre-bufferize tensor task fusion ------===//
//
// Fuses pre-bufferized tensor-level `taskflow.task` operations across pure SSA
// tensor edges before One-Shot Bufferization runs:
//   1. Producer-consumer fusion eliminates single-use intermediate tensors by
//      fusing producer and consumer `linalg` ops inside one `taskflow.task`.
//   2. Shared-input sibling fusion deduplicates redundant input loads across
//      parallel tasks over identical iteration domains.
//   3. Optional independent utilization fusion merges parallel tasks over
//      identical iteration domains when approved by a target cost model.
//
//===----------------------------------------------------------------------===//

#include "TaskflowDialect/Analysis/TaskFusionCostModel.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "TaskflowDialect/TaskflowPasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <limits>
#include <optional>

namespace mlir::taskflow {
#define GEN_PASS_DEF_FUSETENSORTASKFLOW
#include "TaskflowDialect/TaskflowPasses.h.inc"
} // namespace mlir::taskflow

using namespace mlir;
using namespace mlir::taskflow;

namespace {

// Estimates element volume for heuristic candidate ordering, substituting
// `kNominalDynamicExtent` for dynamic dimensions with saturating arithmetic.
static int64_t estimateTensorElements(Type type) {
  auto tensor_type = dyn_cast<RankedTensorType>(type);
  if (!tensor_type) {
    return 0;
  }
  int64_t count = 1;
  constexpr int64_t kNominalDynamicExtent = 16;
  constexpr int64_t kMaxCount = std::numeric_limits<int64_t>::max() / 64;
  for (int64_t dim_size : tensor_type.getShape()) {
    int64_t factor =
        ShapedType::isDynamic(dim_size) ? kNominalDynamicExtent : dim_size;
    if (factor <= 0) {
      return 0;
    }
    count = (count > kMaxCount / factor) ? kMaxCount : (count * factor);
  }
  return count;
}

// Verifies that `task_op` is a pre-bufferized tensor task containing a single
// pure-tensor `linalg` operation with a pure payload region plus optional pure,
// region-free setup ops (such as `tensor.empty`, `arith.constant`, `tensor.dim`).
static bool isEligibleTensorTask(TaskflowTaskOp task_op) {
  if (!task_op || !task_op.hasTensorSemantics() ||
      !task_op.getOutputs().empty() || !task_op.getBody().hasOneBlock()) {
    return false;
  }
  for (Type res_type : task_op.getResultTypes()) {
    if (!isa<RankedTensorType>(res_type)) {
      return false;
    }
  }
  TaskflowYieldOp yield_op = task_op.getYieldOp();
  if (!yield_op || yield_op.getResults().size() != task_op.getNumResults()) {
    return false;
  }

  linalg::LinalgOp unique_linalg = nullptr;
  for (Operation &body_op : task_op.getBody().front()) {
    if (&body_op == yield_op.getOperation()) {
      continue;
    }
    if (auto linalg_op = dyn_cast<linalg::LinalgOp>(&body_op)) {
      if (unique_linalg || !linalg_op.hasPureTensorSemantics()) {
        return false;
      }
      unique_linalg = linalg_op;
    } else if (!isPure(&body_op) || body_op.getNumRegions() != 0) {
      return false;
    }
  }
  if (!unique_linalg) {
    return false;
  }
  for (Region &payload_region : unique_linalg->getRegions()) {
    for (Block &payload_block : payload_region) {
      for (Operation &inner_op : payload_block.without_terminator()) {
        if (!isPure(&inner_op) || inner_op.getNumRegions() != 0) {
          return false;
        }
      }
    }
  }

  llvm::SmallPtrSet<Value, 4> seen_yields;
  for (Value yielded_val : yield_op.getResults()) {
    if (yielded_val.getDefiningOp() != unique_linalg.getOperation() ||
        !seen_yields.insert(yielded_val).second) {
      return false;
    }
  }
  for (Value linalg_res : unique_linalg->getResults()) {
    for (Operation *user_op : linalg_res.getUsers()) {
      if (user_op != yield_op.getOperation()) {
        return false;
      }
    }
  }
  return true;
}

// Checks whether sinking `first_task` down to `second_task` within the same
// basic block would violate SSA dominance because an intervening operation (or
// nested region) between them consumes any result of `first_task`. This single
// check prevents both direct use-before-def and multi-hop DAG cycles.
static bool hasInterveningResultUse(TaskflowTaskOp first_task,
                                    TaskflowTaskOp second_task) {
  llvm::SmallPtrSet<Value, 4> first_results(first_task.getResults().begin(),
                                            first_task.getResults().end());
  for (Value first_in : first_task.getInputs()) {
    if (first_in.getDefiningOp() == second_task.getOperation()) {
      return true;
    }
  }
  for (Operation *mid_op = first_task->getNextNode();
       mid_op && mid_op != second_task.getOperation();
       mid_op = mid_op->getNextNode()) {
    bool uses_first = false;
    mid_op->walk([&](Operation *nested_op) {
      for (Value operand : nested_op->getOperands()) {
        if (first_results.contains(operand)) {
          uses_first = true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (uses_first) {
      return true;
    }
  }
  return false;
}

// Identifies the outer runtime dimension source for dynamic loop `loop_dim` of
// `generic_op` inside `candidate_task`, returning either `(outer_tensor, dim)`
// or `(outer_index_scalar, -1)`. Two generics may merge a dynamic loop iff both
// resolve to the identical outer dimension token.
static std::optional<std::pair<Value, int64_t>>
resolveOuterDynamicLoopSource(TaskflowTaskOp candidate_task,
                              linalg::GenericOp generic_op, unsigned loop_dim) {
  Block &task_body = candidate_task.getBody().front();
  for (OpOperand &op_operand : generic_op->getOpOperands()) {
    AffineMap indexing_map = generic_op.getMatchingIndexingMap(&op_operand);
    for (auto [tensor_dim, result_expr] :
         llvm::enumerate(indexing_map.getResults())) {
      auto dim_expr = dyn_cast<AffineDimExpr>(result_expr);
      if (!dim_expr || dim_expr.getPosition() != loop_dim) {
        continue;
      }
      Value inner_tensor = op_operand.get();
      if (auto body_arg = dyn_cast<BlockArgument>(inner_tensor)) {
        if (body_arg.getOwner() == &task_body &&
            body_arg.getArgNumber() < candidate_task.getInputs().size()) {
          return std::make_pair(
              candidate_task.getInputs()[body_arg.getArgNumber()],
              static_cast<int64_t>(tensor_dim));
        }
      }
      if (auto empty_op = inner_tensor.getDefiningOp<tensor::EmptyOp>()) {
        OpFoldResult mixed_sz = empty_op.getMixedSizes()[tensor_dim];
        if (auto dyn_val = dyn_cast<Value>(mixed_sz)) {
          if (auto sz_arg = dyn_cast<BlockArgument>(dyn_val)) {
            if (sz_arg.getOwner() == &task_body &&
                sz_arg.getArgNumber() < candidate_task.getInputs().size()) {
              return std::make_pair(
                  candidate_task.getInputs()[sz_arg.getArgNumber()],
                  static_cast<int64_t>(-1));
            }
          }
        }
      }
    }
  }
  return std::nullopt;
}

// Merges two independent all-parallel `linalg.generic` ops with provably
// identical iteration spaces into one multi-output `linalg.generic`, sharing
// identical `(input_tensor, indexing_map)` operands so shared inputs are loaded
// once per iteration.
static LogicalResult
mergeIndependentParallelGenerics(IRRewriter &rewriter,
                                 TaskflowTaskOp candidate_task,
                                 linalg::GenericOp first_generic,
                                 linalg::GenericOp second_generic,
                                 TensorTaskFusionStats &stats) {
  unsigned num_loops = first_generic.getNumLoops();
  if (num_loops == 0 || num_loops != second_generic.getNumLoops() ||
      first_generic.getNumParallelLoops() != num_loops ||
      second_generic.getNumParallelLoops() != num_loops) {
    return failure();
  }

  SmallVector<int64_t> first_loop_ranges = first_generic.getStaticLoopRanges();
  SmallVector<int64_t> second_loop_ranges =
      second_generic.getStaticLoopRanges();
  if (first_loop_ranges != second_loop_ranges) {
    return failure();
  }
  for (unsigned loop_dim = 0; loop_dim < num_loops; ++loop_dim) {
    if (!ShapedType::isDynamic(first_loop_ranges[loop_dim])) {
      continue;
    }
    auto first_loop_source =
        resolveOuterDynamicLoopSource(candidate_task, first_generic, loop_dim);
    auto second_loop_source =
        resolveOuterDynamicLoopSource(candidate_task, second_generic, loop_dim);
    if (!first_loop_source || !second_loop_source ||
        *first_loop_source != *second_loop_source) {
      return failure();
    }
  }

  SmallVector<Value> merged_inputs, merged_inits;
  SmallVector<AffineMap> merged_input_maps, merged_init_maps;
  SmallVector<Type> merged_result_types;
  DenseMap<std::pair<Value, AffineMap>, unsigned> input_slot_map;
  SmallVector<unsigned> first_input_slots, second_input_slots;
  unsigned first_unique_inputs = 0;
  DenseSet<unsigned> counted_shared_slots;
  auto register_generic_inputs = [&](linalg::GenericOp generic_op,
                                     SmallVectorImpl<unsigned> &slots,
                                     bool count_dedup) {
    for (OpOperand *in_operand : generic_op.getDpsInputOperands()) {
      Value in_val = in_operand->get();
      AffineMap in_map = generic_op.getMatchingIndexingMap(in_operand);
      auto [slot_it, inserted] =
          input_slot_map.try_emplace({in_val, in_map}, merged_inputs.size());
      if (inserted) {
        merged_inputs.push_back(in_val);
        merged_input_maps.push_back(in_map);
      } else if (count_dedup && slot_it->second < first_unique_inputs &&
                 isa<RankedTensorType>(in_val.getType()) &&
                 counted_shared_slots.insert(slot_it->second).second) {
        stats.num_deduplicated_inputs++;
        stats.deduplicated_input_elements +=
            estimateTensorElements(in_val.getType());
        stats.has_dynamic_deduplicated_input |=
            !cast<RankedTensorType>(in_val.getType()).hasStaticShape();
      }
      slots.push_back(slot_it->second);
    }
  };
  register_generic_inputs(first_generic, first_input_slots, false);
  first_unique_inputs = merged_inputs.size();
  register_generic_inputs(second_generic, second_input_slots, true);

  for (linalg::GenericOp generic_op : {first_generic, second_generic}) {
    for (OpOperand &init_opd : generic_op.getDpsInitsMutable()) {
      merged_inits.push_back(init_opd.get());
      merged_init_maps.push_back(generic_op.getMatchingIndexingMap(&init_opd));
      merged_result_types.push_back(init_opd.get().getType());
    }
  }

  SmallVector<AffineMap> all_maps = merged_input_maps;
  all_maps.append(merged_init_maps.begin(), merged_init_maps.end());
  SmallVector<utils::IteratorType> iter_types(num_loops,
                                              utils::IteratorType::parallel);

  OpBuilder::InsertionGuard insertion_guard(rewriter);
  rewriter.setInsertionPoint(second_generic);
  auto merged_generic = rewriter.create<linalg::GenericOp>(
      second_generic.getLoc(), merged_result_types, merged_inputs, merged_inits,
      all_maps, iter_types);

  Block *merged_region_block = new Block();
  merged_generic.getRegion().push_back(merged_region_block);
  for (Value operand_val : llvm::concat<Value>(merged_inputs, merged_inits)) {
    Type elem_type =
        isa<ShapedType>(operand_val.getType())
            ? cast<ShapedType>(operand_val.getType()).getElementType()
            : operand_val.getType();
    merged_region_block->addArgument(elem_type, second_generic.getLoc());
  }

  rewriter.setInsertionPointToStart(merged_region_block);
  SmallVector<Value> merged_yield_vals;
  unsigned num_merged_ins = merged_inputs.size();
  auto clone_generic_body = [&](linalg::GenericOp generic_op,
                                ArrayRef<unsigned> in_slots,
                                unsigned out_offset) {
    IRMapping region_map;
    Block &src_block = generic_op.getRegion().front();
    for (unsigned input_idx = 0; input_idx < in_slots.size(); ++input_idx) {
      region_map.map(src_block.getArgument(input_idx),
                     merged_region_block->getArgument(in_slots[input_idx]));
    }
    unsigned num_outs = generic_op.getNumDpsInits();
    for (unsigned output_idx = 0; output_idx < num_outs; ++output_idx) {
      region_map.map(
          src_block.getArgument(in_slots.size() + output_idx),
          merged_region_block->getArgument(num_merged_ins + out_offset +
                                           output_idx));
    }
    for (Operation &inner_op : src_block) {
      if (auto yield_op = dyn_cast<linalg::YieldOp>(&inner_op)) {
        for (Value yielded_value : yield_op.getValues()) {
          merged_yield_vals.push_back(
              region_map.lookupOrDefault(yielded_value));
        }
      } else {
        rewriter.clone(inner_op, region_map);
      }
    }
    for (unsigned output_idx = 0; output_idx < num_outs; ++output_idx) {
      rewriter.replaceAllUsesWith(
          generic_op.getResult(output_idx),
          merged_generic.getResult(out_offset + output_idx));
    }
  };
  clone_generic_body(first_generic, first_input_slots, 0);
  clone_generic_body(second_generic, second_input_slots,
                     first_generic.getNumDpsInits());
  rewriter.create<linalg::YieldOp>(second_generic.getLoc(), merged_yield_vals);
  rewriter.eraseOp(second_generic);
  rewriter.eraseOp(first_generic);
  return success();
}

// Invokes `linalg::fuseElementwiseOps` directly and replaces only uses strictly
// dominated by `fused_op` in `candidate_body` (such as `taskflow.yield`),
// preventing use-before-def cycles when consumer setup ops read the producer.
struct FuseTaskLinalgElementwisePattern
    : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern<linalg::GenericOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp generic_op,
                                PatternRewriter &rewriter) const override {
    for (OpOperand &op_operand : generic_op->getOpOperands()) {
      if (!linalg::areElementwiseOpsFusable(&op_operand)) {
        continue;
      }
      FailureOr<linalg::ElementwiseOpFusionResult> fusion_result =
          linalg::fuseElementwiseOps(rewriter, &op_operand);
      if (failed(fusion_result)) {
        continue;
      }
      Operation *fused_op = fusion_result->fusedOp;
      Block *parent_block = fused_op->getBlock();
      for (auto [orig_val, replacement] : fusion_result->replacements) {
        rewriter.replaceUsesWithIf(
            orig_val, replacement, [&](OpOperand &operand_use) {
              Operation *user_in_block =
                  parent_block->findAncestorOpInBlock(*operand_use.getOwner());
              return user_in_block && fused_op->isBeforeInBlock(user_in_block);
            });
      }
      rewriter.eraseOp(generic_op);
      return success();
    }
    return failure();
  }
};

struct CandidateBuildResult {
  TaskflowTaskOp candidate_task;
  TensorTaskFusionKind fusion_kind;
  TensorTaskFusionStats stats;
  SmallVector<Value> replaced_results;
};

// Speculatively builds `@A_B_fused` right before `second_task` (e.g., fusing
// `@Task_0 ins(%a,%b)->%0` + `@Task_1 ins(%0,%c)->%1` into `@Task_0_Task_1_fused
// ins(%a,%b,%c)->%1` with one `linalg.generic`) without mutating inputs.
static std::optional<CandidateBuildResult>
tryBuildFusedCandidate(TaskflowTaskOp first_task, TaskflowTaskOp second_task,
                       const TensorTaskFusionOptions &fusion_options) {
  if (!isEligibleTensorTask(first_task) || !isEligibleTensorTask(second_task) ||
      first_task == second_task ||
      first_task->getBlock() != second_task->getBlock() ||
      !first_task->isBeforeInBlock(second_task) ||
      hasInterveningResultUse(first_task, second_task)) {
    return std::nullopt;
  }

  bool has_pc_edge = llvm::any_of(second_task.getInputs(), [&](Value in_val) {
    return in_val.getDefiningOp() == first_task.getOperation();
  });
  llvm::SmallPtrSet<Value, 8> first_tensor_ins;
  for (Value in_val : first_task.getInputs()) {
    if (isa<RankedTensorType>(in_val.getType())) {
      first_tensor_ins.insert(in_val);
    }
  }
  bool shares_outer_tensor =
      llvm::any_of(second_task.getInputs(), [&](Value in_val) {
        return first_tensor_ins.contains(in_val);
      });

  TensorTaskFusionKind fusion_kind =
      has_pc_edge ? TensorTaskFusionKind::ProducerConsumer
                  : (shares_outer_tensor
                         ? TensorTaskFusionKind::SharedInputSibling
                         : TensorTaskFusionKind::IndependentUtilization);
  if ((has_pc_edge && !fusion_options.enable_producer_consumer) ||
      (!has_pc_edge && shares_outer_tensor &&
       !fusion_options.enable_shared_input_sibling) ||
      (!has_pc_edge && !shares_outer_tensor &&
       !fusion_options.enable_independent_utilization)) {
    return std::nullopt;
  }

  TensorTaskFusionStats stats;
  SmallVector<Value> retained_first_results;
  SmallVector<unsigned> retained_first_indices;
  for (auto [res_idx, first_res] : llvm::enumerate(first_task.getResults())) {
    bool used_outside = llvm::any_of(first_res.getUsers(), [&](Operation *usr) {
      return usr != second_task.getOperation();
    });
    if (has_pc_edge && !used_outside) {
      if (!first_res.use_empty()) {
        stats.num_eliminated_tensors++;
        stats.eliminated_intermediate_elements +=
            estimateTensorElements(first_res.getType());
        stats.has_dynamic_eliminated_tensor |=
            !cast<RankedTensorType>(first_res.getType()).hasStaticShape();
      }
      continue;
    }
    retained_first_results.push_back(first_res);
    retained_first_indices.push_back(res_idx);
  }

  // Deduplicate outer inputs (tensors first, then scalars), omitting direct
  // `first_task -> second_task` SSA tensor edges that become internal.
  SmallVector<Value> fused_inputs;
  DenseMap<Value, unsigned> input_to_arg_idx;
  for (bool want_tensor : {true, false}) {
    for (TaskflowTaskOp src_task : {first_task, second_task}) {
      for (Value outer_val : src_task.getInputs()) {
        if (outer_val.getDefiningOp() != first_task.getOperation() &&
            isa<TensorType>(outer_val.getType()) == want_tensor &&
            input_to_arg_idx.try_emplace(outer_val, fused_inputs.size())
                .second) {
          fused_inputs.push_back(outer_val);
        }
      }
    }
  }

  SmallVector<Type> fused_result_types;
  SmallVector<Value> replaced_results;
  for (Value out_val :
       llvm::concat<Value>(retained_first_results, second_task.getResults())) {
    fused_result_types.push_back(out_val.getType());
    replaced_results.push_back(out_val);
  }

  IRRewriter rewriter(second_task.getContext());
  rewriter.setInsertionPoint(second_task);
  std::string fused_name =
      (first_task.getTaskName() + "_" + second_task.getTaskName() + "_fused")
          .str();
  auto candidate_task = rewriter.create<TaskflowTaskOp>(
      second_task.getLoc(), fused_result_types, fused_inputs, ValueRange{},
      rewriter.getStringAttr(fused_name));
  Block *candidate_body = new Block();
  candidate_task.getBody().push_back(candidate_body);
  for (Value outer_val : fused_inputs) {
    candidate_body->addArgument(outer_val.getType(), second_task.getLoc());
  }

  IRMapping first_map, second_map;
  Block &first_body = first_task.getBody().front();
  Block &second_body = second_task.getBody().front();
  for (auto [input_idx, outer_val] : llvm::enumerate(first_task.getInputs())) {
    first_map.map(first_body.getArgument(input_idx),
                  candidate_body->getArgument(input_to_arg_idx[outer_val]));
  }

  rewriter.setInsertionPointToStart(candidate_body);
  TaskflowYieldOp first_yield = first_task.getYieldOp();
  for (Operation &body_op : first_body.without_terminator()) {
    rewriter.clone(body_op, first_map);
  }
  SmallVector<Value> cloned_first_yields;
  for (Value yielded_value : first_yield.getResults()) {
    cloned_first_yields.push_back(first_map.lookupOrDefault(yielded_value));
  }

  for (auto [input_idx, outer_val] : llvm::enumerate(second_task.getInputs())) {
    Value mapped_arg =
        (outer_val.getDefiningOp() == first_task.getOperation())
            ? cloned_first_yields[cast<OpResult>(outer_val).getResultNumber()]
            : candidate_body->getArgument(input_to_arg_idx[outer_val]);
    second_map.map(second_body.getArgument(input_idx), mapped_arg);
  }
  TaskflowYieldOp second_yield = second_task.getYieldOp();
  for (Operation &body_op : second_body.without_terminator()) {
    rewriter.clone(body_op, second_map);
  }

  SmallVector<Value> fused_yield_operands;
  for (unsigned kept_idx : retained_first_indices) {
    fused_yield_operands.push_back(cloned_first_yields[kept_idx]);
  }
  for (Value yielded_value : second_yield.getResults()) {
    fused_yield_operands.push_back(second_map.lookupOrDefault(yielded_value));
  }
  rewriter.create<TaskflowYieldOp>(second_task.getLoc(), fused_yield_operands);

  auto abort_candidate = [&]() -> std::optional<CandidateBuildResult> {
    candidate_task.erase();
    return std::nullopt;
  };
  // Generalize any named `linalg` operations inside `candidate_body` so
  // elementwise and parallel-loop merging operate uniformly on `GenericOp`.
  SmallVector<linalg::LinalgOp> named_ops;
  for (linalg::LinalgOp linalg_op : candidate_body->getOps<linalg::LinalgOp>()) {
    if (!isa<linalg::GenericOp>(linalg_op.getOperation())) {
      named_ops.push_back(linalg_op);
    }
  }
  for (linalg::LinalgOp named_op : named_ops) {
    rewriter.setInsertionPoint(named_op);
    if (failed(linalg::generalizeNamedOp(rewriter, named_op))) {
      return abort_candidate();
    }
  }

  SmallVector<linalg::GenericOp> generics(
      candidate_body->getOps<linalg::GenericOp>());
  if (generics.size() != 2) {
    return abort_candidate();
  }
  if (fusion_kind == TensorTaskFusionKind::ProducerConsumer) {
    MLIRContext *mlir_context = candidate_task.getContext();
    RewritePatternSet patterns(mlir_context);
    memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
    tensor::DimOp::getCanonicalizationPatterns(patterns, mlir_context);
    patterns.add<FuseTaskLinalgElementwisePattern>(mlir_context);
    linalg::populateEraseUnusedOperandsAndResultsPatterns(patterns);
    linalg::GenericOp::getCanonicalizationPatterns(patterns, mlir_context);
    if (failed(applyPatternsGreedily(candidate_task, std::move(patterns)))) {
      return abort_candidate();
    }
  } else if (failed(mergeIndependentParallelGenerics(
                 rewriter, candidate_task, generics[0], generics[1], stats))) {
    return abort_candidate();
  }

  // Require the fused task to collapse into a single `linalg.generic` kernel,
  // then erase dead setup ops and prune unused entry block arguments.
  auto remaining_linalg = candidate_body->getOps<linalg::LinalgOp>();
  if (!llvm::hasSingleElement(remaining_linalg) ||
      !isa<linalg::GenericOp>(*remaining_linalg.begin())) {
    return abort_candidate();
  }
  for (bool progress = true; progress;) {
    progress = false;
    for (Operation &body_op :
         llvm::make_early_inc_range(llvm::reverse(*candidate_body))) {
      if (!body_op.hasTrait<OpTrait::IsTerminator>() &&
          isOpTriviallyDead(&body_op)) {
        body_op.erase();
        progress = true;
      }
    }
  }
  for (int arg_idx = static_cast<int>(candidate_body->getNumArguments()) - 1;
       arg_idx >= 0; --arg_idx) {
    if (candidate_body->getArgument(arg_idx).use_empty()) {
      candidate_body->eraseArgument(arg_idx);
      candidate_task.getInputsMutable().erase(arg_idx, 1);
    }
  }
  return CandidateBuildResult{candidate_task, fusion_kind, stats,
                              std::move(replaced_results)};
}

LogicalResult fuseTensorTasksInFunc(
    func::FuncOp func_op, const TaskFusionCostModel &cost_model,
    const TensorTaskFusionOptions &fusion_options) {
  for (Block &block : func_op.getBlocks()) {
    for (bool fused_in_round = true; fused_in_round;) {
      fused_in_round = false;
      SmallVector<TaskflowTaskOp> block_tasks;
      for (TaskflowTaskOp task_op : block.getOps<TaskflowTaskOp>()) {
        if (isEligibleTensorTask(task_op)) {
          block_tasks.push_back(task_op);
        }
      }
      TaskflowTaskOp best_first = nullptr, best_second = nullptr;
      int best_priority = -1;
      int64_t best_gain = -1;

      for (size_t first_idx = 0; first_idx < block_tasks.size(); ++first_idx) {
        for (size_t second_idx = first_idx + 1; second_idx < block_tasks.size();
             ++second_idx) {
          std::optional<CandidateBuildResult> built = tryBuildFusedCandidate(
              block_tasks[first_idx], block_tasks[second_idx], fusion_options);
          if (!built) {
            continue;
          }
          bool profitable = cost_model.isFusionProfitable(
              block_tasks[first_idx], block_tasks[second_idx],
              built->candidate_task, built->fusion_kind, built->stats);
          int priority =
              (built->fusion_kind == TensorTaskFusionKind::ProducerConsumer)
                  ? 2
                  : (built->fusion_kind ==
                             TensorTaskFusionKind::SharedInputSibling
                         ? 1
                         : 0);
          int64_t gain = built->stats.eliminated_intermediate_elements * 2 +
                         built->stats.deduplicated_input_elements;
          built->candidate_task.erase();
          if (profitable &&
              (priority > best_priority ||
               (priority == best_priority && gain > best_gain))) {
            best_priority = priority;
            best_gain = gain;
            best_first = block_tasks[first_idx];
            best_second = block_tasks[second_idx];
          }
        }
      }
      if (!best_first || !best_second) {
        break;
      }
      std::optional<CandidateBuildResult> committed =
          tryBuildFusedCandidate(best_first, best_second, fusion_options);
      if (!committed) {
        break;
      }
      for (auto [old_res, new_res] :
           llvm::zip(committed->replaced_results,
                     committed->candidate_task.getResults())) {
        old_res.replaceAllUsesWith(new_res);
      }
      best_second.erase();
      best_first.erase();
      fused_in_round = true;
    }
  }
  return success();
}

struct FuseTensorTaskflowPass
    : public mlir::taskflow::impl::FuseTensorTaskflowBase<
          FuseTensorTaskflowPass> {
  using FuseTensorTaskflowBase::FuseTensorTaskflowBase;
  FuseTensorTaskflowPass(
      std::shared_ptr<const TaskFusionCostModel> custom_cost_model,
      const TensorTaskFusionOptions &custom_options)
      : custom_cost_model_(std::move(custom_cost_model)),
        custom_options_(custom_options) {}

  void runOnOperation() override {
    TensorTaskFusionOptions fusion_options =
        custom_options_.value_or(TensorTaskFusionOptions{
            enableProducerConsumer, enableSiblingFusion,
            enableUtilizationFusion});
    AnalyticalTaskFusionCostModel default_cost_model;
    const TaskFusionCostModel &cost_model =
        custom_cost_model_
            ? *custom_cost_model_
            : static_cast<const TaskFusionCostModel &>(default_cost_model);
    if (failed(fuseTensorTasksInFunc(getOperation(), cost_model,
                                     fusion_options))) {
      signalPassFailure();
    }
  }

private:
  std::shared_ptr<const TaskFusionCostModel> custom_cost_model_;
  std::optional<TensorTaskFusionOptions> custom_options_;
};

} // namespace

std::unique_ptr<Pass> mlir::taskflow::createFuseTensorTaskflowPass() {
  return std::make_unique<FuseTensorTaskflowPass>();
}

std::unique_ptr<Pass> mlir::taskflow::createFuseTensorTaskflowPass(
    std::shared_ptr<const TaskFusionCostModel> cost_model,
    const TensorTaskFusionOptions &fusion_options) {
  return std::make_unique<FuseTensorTaskflowPass>(std::move(cost_model),
                                                  fusion_options);
}
