//===----------------------------------------------------------------------===//
// AffineToTaskflowPass.cpp
//
// Wraps each top-level `affine.for` loop nest in a function into an isolated
// post-bufferized `taskflow.task` whose `ins(...)` carries read physical
// buffers and external scalars and whose `outs(...)` carries written physical
// buffers.
//
// Example:
//   Before:
//     affine.for %i = 0 to 16 {
//       %v = affine.load %A[%i] : memref<16xf32>
//       %s = arith.addf %v, %bias : f32
//       affine.store %s, %B[%i] : memref<16xf32>
//     }
//
//   After:
//     taskflow.task @Task_0 ins(%A, %bias : memref<16xf32>, f32)
//                           outs(%B : memref<16xf32>)
//         : (memref<16xf32>, f32, memref<16xf32>) -> () {
//     ^bb0(%a: memref<16xf32>, %b: f32, %out: memref<16xf32>):
//       affine.for %i = 0 to 16 {
//         %v = affine.load %a[%i] : memref<16xf32>
//         %s = arith.addf %v, %b : f32
//         affine.store %s, %out[%i] : memref<16xf32>
//       }
//       taskflow.yield
//     }
//===----------------------------------------------------------------------===//

#include "Conversion/AmoebaConversionPasses.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::taskflow;

namespace {

// Collects physical memref buffers read within a loop nest.
static void collectReadMemrefs(Operation *op, SetVector<Value> &read_memrefs) {
  op->walk([&](Operation *nested_op) {
    if (auto load_op = dyn_cast<affine::AffineLoadOp>(nested_op)) {
      read_memrefs.insert(load_op.getMemRef());
    } else if (auto load_op = dyn_cast<memref::LoadOp>(nested_op)) {
      read_memrefs.insert(load_op.getMemRef());
    }
  });
}

// Collects physical memref buffers written within a loop nest.
static void collectWrittenMemrefs(Operation *op,
                                  SetVector<Value> &written_memrefs) {
  op->walk([&](Operation *nested_op) {
    if (auto store_op = dyn_cast<affine::AffineStoreOp>(nested_op)) {
      written_memrefs.insert(store_op.getMemRef());
    } else if (auto store_op = dyn_cast<memref::StoreOp>(nested_op)) {
      written_memrefs.insert(store_op.getMemRef());
    }
  });
}

// Collects non-memref SSA values passed into the loop nest from outside.
static void collectExternalValues(Operation *root_op,
                                  const DenseSet<Operation *> &scope_ops,
                                  SetVector<Value> &external_values) {
  root_op->walk<WalkOrder::PreOrder>([&](Operation *op) {
    for (Value operand : op->getOperands()) {
      if (isa<BaseMemRefType>(operand.getType())) {
        continue;
      }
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

// Converts one top-level `affine.for` loop nest into a `taskflow.task`.
static TaskflowTaskOp
convertLoopToTask(OpBuilder &builder, affine::AffineForOp for_op,
                  const DenseMap<Value, Value> &value_mapping, int task_id) {
  Location loc = for_op.getLoc();
  DenseSet<Operation *> scope_ops;
  for_op->walk([&](Operation *op) { scope_ops.insert(op); });

  SetVector<Value> read_memrefs;
  SetVector<Value> write_memrefs;
  SetVector<Value> external_values;
  collectReadMemrefs(for_op.getOperation(), read_memrefs);
  collectWrittenMemrefs(for_op.getOperation(), write_memrefs);
  collectExternalValues(for_op.getOperation(), scope_ops, external_values);

  // `ins(...)` carries read memrefs followed by external scalar inputs;
  // `outs(...)` carries written memrefs.
  SmallVector<Value> inputs;
  inputs.append(read_memrefs.begin(), read_memrefs.end());
  for (Value val : external_values) {
    Value resolved = value_mapping.lookup(val);
    inputs.push_back(resolved ? resolved : val);
  }
  SmallVector<Value> outputs(write_memrefs.begin(), write_memrefs.end());

  auto task_op = builder.create<TaskflowTaskOp>(
      loc, for_op.getResultTypes(), inputs, outputs,
      builder.getStringAttr("Task_" + std::to_string(task_id)));

  Block *task_body = new Block();
  task_op.getBody().push_back(task_body);

  // Map `^bb0(ins..., outs...)`. Mapping `write_memrefs` last ensures
  // read-modify-write buffers bind to their `outs` block argument in the body.
  IRMapping mapping;
  for (Value memref : read_memrefs) {
    mapping.map(memref, task_body->addArgument(memref.getType(), loc));
  }
  for (Value val : external_values) {
    mapping.map(val, task_body->addArgument(val.getType(), loc));
  }
  for (Value memref : write_memrefs) {
    mapping.map(memref, task_body->addArgument(memref.getType(), loc));
  }

  OpBuilder task_builder(task_body, task_body->begin());
  Operation *cloned_loop = task_builder.clone(*for_op.getOperation(), mapping);
  task_builder.create<TaskflowYieldOp>(loc, cloned_loop->getResults());
  return task_op;
}

static LogicalResult convertFuncToTaskflow(func::FuncOp func_op) {
  int task_id_counter = 0;
  DenseMap<Value, Value> value_mapping;

  for (Block &block : func_op.getBlocks()) {
    SmallVector<Operation *> ops_to_process;
    for (Operation &op : block) {
      ops_to_process.push_back(&op);
    }

    SmallVector<affine::AffineForOp> loops_to_erase;
    for (Operation *op : ops_to_process) {
      auto for_op = dyn_cast<affine::AffineForOp>(op);
      if (!for_op) {
        for (OpOperand &operand : op->getOpOperands()) {
          if (Value mapped = value_mapping.lookup(operand.get())) {
            operand.set(mapped);
          }
        }
        continue;
      }

      OpBuilder builder(for_op);
      TaskflowTaskOp task_op =
          convertLoopToTask(builder, for_op, value_mapping, task_id_counter++);
      for (auto [loop_res, task_res] :
           llvm::zip(for_op.getResults(), task_op.getResults())) {
        value_mapping[loop_res] = task_res;
        loop_res.replaceAllUsesWith(task_res);
      }
      loops_to_erase.push_back(for_op);
    }

    for (affine::AffineForOp for_op : loops_to_erase) {
      for_op.erase();
    }
  }
  return success();
}

class ConvertAffineToTaskflowPass
    : public PassWrapper<ConvertAffineToTaskflowPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertAffineToTaskflowPass)

  StringRef getArgument() const final { return "convert-affine-to-taskflow"; }

  StringRef getDescription() const final {
    return "Convert Affine operations to Taskflow operations";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TaskflowDialect, affine::AffineDialect, func::FuncDialect,
                    arith::ArithDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    WalkResult result = getOperation().walk([](func::FuncOp func_op) {
      if (failed(convertFuncToTaskflow(func_op))) {
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::createConvertAffineToTaskflowPass() {
  return std::make_unique<ConvertAffineToTaskflowPass>();
}
