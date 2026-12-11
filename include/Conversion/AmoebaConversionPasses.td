// AmoebaConversionPasses.td - Passes for Amoeba dialect conversion

#ifndef AMOEBA_CONVERSION_PASSES_TD
#define AMOEBA_CONVERSION_PASSES_TD

include "mlir/Pass/PassBase.td"

//=========================================================//
// Taskflow conversion passes.
//=========================================================//

def ConvertLinalgToTaskflow : Pass<"convert-linalg-to-taskflow", "ModuleOp"> {
  let summary =
      "Convert top-level tensor-level Linalg operations to Taskflow dialect";
  let description = [{
    Wraps top-level tensor-level linalg operations into pre-bufferized
    taskflow.task operations whose inputs flow through ins(...) and whose
    outputs are returned as SSA tensor and scalar results. Destination
    tensor.empty allocations are sunk into each task body so the task graph
    exposes only true producer-consumer data dependencies.
  }];

  let constructor = "mlir::createConvertLinalgToTaskflowPass()";
  let dependentDialects = ["mlir::taskflow::TaskflowDialect",
                           "mlir::linalg::LinalgDialect",
                           "mlir::tensor::TensorDialect",
                           "mlir::func::FuncDialect",
                           "mlir::arith::ArithDialect"];
}

def ConvertAffineToTaskflow : Pass<"convert-affine-to-taskflow", "ModuleOp"> {
  let summary = "Convert top-level affine.for operations to Taskflow dialect";
  let description = [{
    This pass converts top-level affine.for loops in a function into
    taskflow.task operations within a taskflow.graph. Each top-level loop
    becomes a separate task, and data dependencies between tasks are made
    explicit through taskflow.channel operations.

    The pass:
    1. Identifies all top-level affine.for operations
    2. Analyzes data dependencies (RAW, WAR, WAW) between loops
    3. Creates a taskflow.graph containing the loops
    4. Converts each loop to a taskflow.task
    5. Inserts taskflow.channel operations for data dependencies
  }];

  let constructor = "mlir::createConvertAffineToTaskflowPass()";
  let dependentDialects = ["mlir::taskflow::TaskflowDialect",
                           "mlir::affine::AffineDialect",
                           "mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::arith::ArithDialect"];
}

def FoldSubView : Pass<"fold-subview", "func::FuncOp"> {
  let summary = "Folds memref.subview into affine load/store operations";
  let description = [{
    Eliminates memref.subview operations by folding them into their users
    (affine.load and affine.store). Adjusts indices to account for subview
    offsets and strides, enabling direct access to the source memref.
  }];
  let constructor = "mlir::createFoldSubViewPass()";
  let dependentDialects = ["mlir::affine::AffineDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::func::FuncDialect"];
}

def ConvertCopyToAffineLoops
    : Pass<"convert-copy-to-affine-loops", "func::FuncOp"> {
  let summary = "Converts memref.copy to explicit affine loop nests";
  let description = [{
    Converts memref.copy operations into explicit affine.for loop nests
    with affine.load and affine.store operations. This makes data movement
    explicit for CGRA compilation with global addressing.
  }];
  let constructor = "mlir::createConvertCopyToAffineLoopsPass()";
  let dependentDialects = ["mlir::affine::AffineDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::func::FuncDialect"];
}

#endif // AMOEBA_CONVERSION_PASSES_TD
