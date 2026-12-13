//===- ConvertCopyToAffineLoopsPass.cpp - Converts memref.copy to loops ---===//
//
// This pass converts memref.copy operations into explicit affine loop nests.
//
//===----------------------------------------------------------------------===//

#include "Conversion/AmoebaConversionPasses.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;

namespace {

// Checks whether any operation strictly before `target_op` in its block may write
// to memory. Used to confirm a leading `memref.copy` inside a `taskflow.task`
// can safely execute as a dedicated preceding task.
static bool hasPrecedingMemoryWrite(Operation *target_op) {
  for (Operation *op = target_op->getPrevNode(); op != nullptr;
       op = op->getPrevNode()) {
    if (!isMemoryEffectFree(op)) {
      return true;
    }
  }
  return false;
}

// Generates a unique task symbol name inside `used_names` derived from
// `<base_name>_copy`.
static std::string makeUniqueCopyTaskName(StringRef base_name,
                                          llvm::StringSet<> &used_names) {
  std::string candidate = (base_name + "_copy").str();
  if (used_names.insert(candidate).second) {
    return candidate;
  }
  for (unsigned idx = 1;; ++idx) {
    candidate = (base_name + "_copy_" + std::to_string(idx)).str();
    if (used_names.insert(candidate).second) {
      return candidate;
    }
  }
}

// Splits leading bufferization `memref.copy` ops out of multi-loop
// `taskflow.task` bodies into dedicated preceding `taskflow.task` ops so each
// post-lowering task retains a single top-level loop nest (required by
// hyperblock construction and single-kernel CGRA mapping).
static void splitTaskCopiesIntoDedicatedTasks(func::FuncOp func_op) {
  llvm::StringSet<> used_names;
  SmallVector<taskflow::TaskflowTaskOp> tasks;
  func_op.walk([&](taskflow::TaskflowTaskOp task_op) {
    used_names.insert(task_op.getTaskName());
    tasks.push_back(task_op);
  });

  for (taskflow::TaskflowTaskOp task_op : tasks) {
    if (task_op.hasTensorSemantics() || task_op.getBody().empty()) {
      continue;
    }
    Block &body = task_op.getBody().front();

    SmallVector<memref::CopyOp> copies;
    affine::AffineForOp first_loop = nullptr;
    unsigned loop_count = 0;
    for (Operation &op : body) {
      if (auto copy_op = dyn_cast<memref::CopyOp>(&op)) {
        copies.push_back(copy_op);
      } else if (auto for_op = dyn_cast<affine::AffineForOp>(&op)) {
        if (!first_loop) {
          first_loop = for_op;
        }
        ++loop_count;
      }
    }
    if (copies.empty() || copies.size() + loop_count <= 1) {
      continue;
    }

    for (memref::CopyOp copy_op : copies) {
      if (first_loop && !copy_op->isBeforeInBlock(first_loop)) {
        continue;
      }
      if (hasPrecedingMemoryWrite(copy_op)) {
        continue;
      }
      auto src_arg = dyn_cast<BlockArgument>(copy_op.getSource());
      auto dst_arg = dyn_cast<BlockArgument>(copy_op.getTarget());
      if (!src_arg || !dst_arg || src_arg.getOwner() != &body ||
          dst_arg.getOwner() != &body) {
        continue;
      }
      unsigned num_ins = task_op.getInputs().size();
      if (dst_arg.getArgNumber() < num_ins) {
        continue;
      }

      Value outer_src = task_op->getOperand(src_arg.getArgNumber());
      Value outer_dst = task_op->getOperand(dst_arg.getArgNumber());
      Location loc = copy_op.getLoc();

      OpBuilder outer_builder(task_op);
      std::string copy_task_name =
          makeUniqueCopyTaskName(task_op.getTaskName(), used_names);
      auto copy_task = outer_builder.create<taskflow::TaskflowTaskOp>(
          loc, /*results=*/TypeRange{},
          /*inputs=*/ValueRange{outer_src},
          /*outputs=*/ValueRange{outer_dst},
          outer_builder.getStringAttr(copy_task_name));
      Block *copy_body = new Block();
      copy_task.getBody().push_back(copy_body);
      BlockArgument copy_src =
          copy_body->addArgument(outer_src.getType(), loc);
      BlockArgument copy_dst =
          copy_body->addArgument(outer_dst.getType(), loc);
      OpBuilder copy_builder(copy_body, copy_body->begin());
      copy_builder.create<memref::CopyOp>(loc, copy_src, copy_dst);
      copy_builder.create<taskflow::TaskflowYieldOp>(loc);

      copy_op.erase();

      // Adds `outer_dst` to `task_op`'s `ins(...)` so downstream task-graph
      // dependency analysis observes the RAW edge from `copy_task`.
      if (!llvm::is_contained(task_op.getInputs(), outer_dst)) {
        unsigned insert_idx = task_op.getInputs().size();
        task_op.getInputsMutable().append(outer_dst);
        body.insertArgument(insert_idx, outer_dst.getType(), loc);
      }

      // Prunes `src_arg` from `task_op`'s `ins(...)` once no other op reads it.
      if (src_arg.getArgNumber() < task_op.getInputs().size() &&
          src_arg.use_empty()) {
        unsigned src_idx = src_arg.getArgNumber();
        task_op.getInputsMutable().erase(src_idx, 1);
        body.eraseArgument(src_idx);
      }
    }
  }
}

// Converts memref.copy to nested affine loops with affine.load/store.
struct CopyOpLoweringPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copy,
                                PatternRewriter &rewriter) const override {
    // Checks if the target has any users besides this copy.
    // If the target (e.g., a subview) is only used by this copy and nothing
    // else, this copy is dead code and should be removed without conversion.
    Value target = copy.getTarget();
    bool has_other_users = false;
    for (auto *user : target.getUsers()) {
      if (user != copy.getOperation()) {
        has_other_users = true;
        break;
      }
    }

    // A BlockArgument target (function argument or taskflow.task outs buffer)
    // is live-out to the caller, so never erase copies into it as dead.
    if (!isa<BlockArgument>(target) && !has_other_users) {
      // Target has no users besides this copy, so just erase the copy.
      rewriter.eraseOp(copy);
      return success();
    }

    // Target has other users, convert copy to affine loops.
    rewriter.setInsertionPoint(copy);
    auto loc = copy.getLoc();
    MemRefType memref_type = dyn_cast<MemRefType>(copy.getSource().getType());

    // Creates explicit memory copy using an affine loop nest.
    SmallVector<Value> ivs;
    auto makeBound =
        [&](Value src, int dim_idx,
            int64_t static_size) -> std::pair<AffineMap, SmallVector<Value>> {
      if (ShapedType::isDynamic(static_size)) {
        Value idx = rewriter.create<arith::ConstantIndexOp>(loc, dim_idx);
        Value runtime_size = rewriter.create<memref::DimOp>(loc, src, idx);
        AffineMap map = AffineMap::get(
            /*dimCount=*/0, /*symbolCount=*/1, rewriter.getAffineSymbolExpr(0));
        return {map, {runtime_size}};
      }
      return {AffineMap::getConstantMap(static_size, rewriter.getContext()),
              {}};
    };

    for (int i = 0; i < memref_type.getRank(); ++i) {
      // Loop lower bound is always 0 for memref.copy.
      auto [lb_map, lb_operands] = makeBound(copy.getSource(), i, 0);
      auto [ub_map, ub_operands] =
          makeBound(copy.getSource(), i, memref_type.getShape()[i]);
      auto loop = rewriter.create<affine::AffineForOp>(
          loc, lb_operands, lb_map, ub_operands, ub_map, /*step=*/1);
      rewriter.setInsertionPointToStart(loop.getBody());
      ivs.push_back(loop.getInductionVar());
    }

    // Creates affine load from source and store to target.
    Value value =
        rewriter.create<affine::AffineLoadOp>(loc, copy.getSource(), ivs);
    rewriter.create<affine::AffineStoreOp>(loc, value, copy.getTarget(), ivs);

    rewriter.eraseOp(copy);
    return success();
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Pass implementation
//===----------------------------------------------------------------------===//

namespace {
struct ConvertCopyToAffineLoopsPass
    : public PassWrapper<ConvertCopyToAffineLoopsPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertCopyToAffineLoopsPass)

  StringRef getArgument() const final { return "convert-copy-to-affine-loops"; }

  StringRef getDescription() const final {
    return "Convert memref.copy to explicit affine loop nests";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, memref::MemRefDialect,
                    func::FuncDialect, taskflow::TaskflowDialect>();
  }

  void runOnOperation() override {
    splitTaskCopiesIntoDedicatedTasks(getOperation());
    RewritePatternSet patterns(&getContext());
    patterns.add<CopyOpLoweringPattern>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<Pass> mlir::createConvertCopyToAffineLoopsPass() {
  return std::make_unique<ConvertCopyToAffineLoopsPass>();
}
