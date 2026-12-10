//===----------------------------------------------------------------------===//
// LinalgToTaskflowPass.cpp
//
// Wraps each top-level tensor-level `linalg` op into a `taskflow.task` before
// bufferization, so graph analysis, fusion, and scheduling can work on clean
// SSA tensor edges without memory aliasing hazards.
//
// Example:
//   Before:
//     %e = tensor.empty() : tensor<16xf32>
//     %0 = linalg.add ins(%arg0, %arg1) outs(%e) -> tensor<16xf32>
//
//   After:
//     %0 = taskflow.task @Task_0
//            value_inputs(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
//            : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
//     ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
//       %e = tensor.empty() : tensor<16xf32>
//       %r = linalg.add ins(%a, %b) outs(%e) -> tensor<16xf32>
//       taskflow.yield values(%r : tensor<16xf32>)
//     }
//===----------------------------------------------------------------------===//

#include "Conversion/AmoebaConversionPasses.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
using namespace mlir::taskflow;

namespace {

// Extracts values passed in from outside the task scope when inspecting an op
// (a task body is isolated and cannot directly reference outside values).
//
// Example:
//   func.func @f(%arg0: tensor<16xf32>, %scale: f32) {
//     %e = tensor.empty() : tensor<16xf32>       // inside task -> skip
//     %r = linalg.generic ins(%arg0) outs(%e) {
//     ^bb0(%x: f32, %out: f32):                  // inside task -> skip
//       %m = arith.mulf %x, %scale : f32         // from outside -> collect
//       linalg.yield %m : f32
//     }
//   }
//   Collected outside inputs: %arg0, %scale.
static void collectExternalValues(Operation *root_op,
                                  const DenseSet<Operation *> &scope_ops,
                                  SetVector<Value> &external_values) {
  root_op->walk<WalkOrder::PreOrder>([&](Operation *op) {
    for (Value operand : op->getOperands()) {
      // A block argument belongs to its enclosing op (e.g. `linalg.generic` or
      // `func.func`); a normal SSA value belongs to the op that produced it.
      Operation *owner =
          isa<BlockArgument>(operand)
              ? cast<BlockArgument>(operand).getOwner()->getParentOp()
              : operand.getDefiningOp();
      if (!owner || !scope_ops.contains(owner)) {
        external_values.insert(operand);
      }
    }
  });
}

// Wraps a single tensor-level `linalg` op into a `taskflow.task`.
//
// Output shape placeholders (`tensor.empty` in `outs(...)`) carry no real input
// data, so they are copied inside the task body rather than exposed as task
// inputs; only real data inputs (followed by any dynamic size scalars) enter
// `value_inputs`:
//
//   %d0 = tensor.dim %arg0, %c0
//   %e  = tensor.empty(%d0)                      // copied inside task
//   %r  = linalg.add ins(%arg0, %arg1) outs(%e)  // inputs: (%arg0, %arg1, %d0)
static FailureOr<TaskflowTaskOp>
convertLinalgOpToTask(OpBuilder &builder, linalg::LinalgOp linalg_op,
                      int task_id, SetVector<Operation *> &candidate_empties) {
  Operation *op = linalg_op.getOperation();
  Location loc = op->getLoc();

  // Defer deleting outer `tensor.empty` ops until the whole block is converted,
  // since multiple `linalg` ops may share the same `tensor.empty`.
  SetVector<Operation *> sunk_ops;
  for (Value init_operand : linalg_op.getDpsInits()) {
    if (auto empty_op = init_operand.getDefiningOp<tensor::EmptyOp>()) {
      sunk_ops.insert(empty_op);
      candidate_empties.insert(empty_op);
    }
  }

  DenseSet<Operation *> scope_ops;
  op->walk([&](Operation *nested) { scope_ops.insert(nested); });
  scope_ops.insert(sunk_ops.begin(), sunk_ops.end());

  SetVector<Value> external_values;
  collectExternalValues(op, scope_ops, external_values);
  for (Operation *sunk : sunk_ops) {
    collectExternalValues(sunk, scope_ops, external_values);
  }

  // Tensor-level tasks must not mix tensors and memrefs.
  if (llvm::any_of(external_values,
                   [](Value v) { return isa<BaseMemRefType>(v.getType()); })) {
    return failure();
  }

  auto task_op = builder.create<TaskflowTaskOp>(
      loc, /*done_reads=*/TypeRange{}, /*done_writes=*/TypeRange{},
      /*value_outputs=*/op->getResultTypes(), /*will_reads=*/ValueRange{},
      /*will_writes=*/ValueRange{},
      /*value_inputs=*/external_values.getArrayRef(),
      builder.getStringAttr("Task_" + std::to_string(task_id)),
      /*original_read_memrefs=*/ValueRange{},
      /*original_write_memrefs=*/ValueRange{});

  Block *body = new Block();
  task_op.getBody().push_back(body);
  IRMapping mapping;
  for (Value v : external_values) {
    mapping.map(v, body->addArgument(v.getType(), loc));
  }

  // Clone `tensor.empty` first so `outs(...)` redirects to the inner copy when
  // the `linalg` op is cloned next.
  OpBuilder task_builder(body, body->begin());
  for (Operation *sunk : sunk_ops) {
    task_builder.clone(*sunk, mapping);
  }
  Operation *cloned = task_builder.clone(*op, mapping);
  task_builder.create<TaskflowYieldOp>(loc, /*done_reads=*/ValueRange{},
                                       /*done_writes=*/ValueRange{},
                                       /*value_results=*/cloned->getResults());
  return task_op;
}

// Replaces top-level tensor `linalg` ops in program order so producer ->
// consumer tensor edges automatically connect consecutive tasks.
static void convertFuncLinalgToTaskflow(func::FuncOp func_op) {
  int task_id = 0;
  for (Block &block : func_op.getBlocks()) {
    // Snapshot ops upfront so inserting tasks does not invalidate iteration.
    SmallVector<Operation *> ops;
    for (Operation &op : block) {
      ops.push_back(&op);
    }

    SmallVector<Operation *> to_erase;
    SetVector<Operation *> candidate_empties;
    for (Operation *op : ops) {
      auto linalg_op = dyn_cast<linalg::LinalgOp>(op);
      // Skip 0-D scalar ops (`getNumLoops() == 0`) so every task maps to a real
      // loop nest, matching `AffineToTaskflow`.
      if (!linalg_op || !linalg_op.hasPureTensorSemantics() ||
          op->getNumResults() == 0 || linalg_op.getNumLoops() == 0) {
        continue;
      }

      OpBuilder builder(op);
      auto task_op =
          convertLinalgOpToTask(builder, linalg_op, task_id, candidate_empties);
      if (failed(task_op)) {
        continue;
      }

      ++task_id;
      op->replaceAllUsesWith(task_op->getValueOutputs());
      to_erase.push_back(op);
    }

    for (Operation *op : to_erase) {
      op->erase();
    }
    for (Operation *empty_op : candidate_empties) {
      if (empty_op->use_empty()) {
        empty_op->erase();
      }
    }
  }
}

class ConvertLinalgToTaskflowPass
    : public PassWrapper<ConvertLinalgToTaskflowPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertLinalgToTaskflowPass)

  StringRef getArgument() const final { return "convert-linalg-to-taskflow"; }
  StringRef getDescription() const final {
    return "Convert top-level tensor-level Linalg operations into "
           "pre-bufferized Taskflow tasks";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TaskflowDialect, linalg::LinalgDialect,
                    tensor::TensorDialect, arith::ArithDialect,
                    func::FuncDialect>();
  }
  void runOnOperation() override {
    getOperation().walk(
        [](func::FuncOp f) { convertFuncLinalgToTaskflow(f); });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::createConvertLinalgToTaskflowPass() {
  return std::make_unique<ConvertLinalgToTaskflowPass>();
}
