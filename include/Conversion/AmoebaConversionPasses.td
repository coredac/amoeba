// AmoebaConversionPasses.td - Passes for Amoeba dialect conversion

#ifndef AMOEBA_CONVERSION_PASSES_TD
#define AMOEBA_CONVERSION_PASSES_TD

include "mlir/Pass/PassBase.td"

//=========================================================//
// Taskflow conversion passes.
//=========================================================//

def ConvertAffineToTaskflow : Pass<"convert-affine-to-taskflow", "ModuleOp"> {
  let summary = "Convert top-level affine.for operations to Taskflow dialect";
  let description = [{
    This pass converts every top-level affine.for loop of a function into a
    taskflow.task operation, in program order. The tasks stay in the function
    body; no enclosing graph operation is created.

    Dependencies between tasks are explicit SSA values, not separate edge
    operations. A task takes the memref dependence states it reads and writes
    (will_reads, will_writes) and the scalar values it uses (value_inputs),
    and yields the states after its accesses (done_reads, done_writes) and
    its results (value_outputs).

    The pass:
    1. Records the memrefs that each top-level affine.for reads and writes
    2. Converts each loop to a taskflow.task whose body is the cloned loop
    3. Gives a reader the latest write state of each memref it reads (RAW)
    4. Gives a writer the pending read states of each memref it writes, or
       the latest write state when no read is pending (WAR, WAW). Two readers
       of the same memref get no dependency on each other
    5. Rewrites the other operations of the function to use the task results
    6. Erases the original loops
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
