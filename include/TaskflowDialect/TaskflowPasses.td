// TaskflowPasses.td - Passes for the Taskflow dialect

#ifndef TASKFLOW_PASSES_TD
#define TASKFLOW_PASSES_TD

include "mlir/Pass/PassBase.td"

//=========================================================//
// Passes for Task Level Optimizations
//=========================================================//
def AffineLoopTreeSerialization
    : Pass<"affine-loop-tree-serialization", "ModuleOp"> {
  let summary =
      "Serializes top-level affine.for loops into minimized task operations";
  let description = [{
    This pass converts top-level affine.for loops in a function into
    minimized and canonicalized task operations.
  }];
  let constructor = "taskflow::createAffineLoopTreeSerializationPass()";
  let dependentDialects = ["mlir::taskflow::TaskflowDialect",
                           "mlir::affine::AffineDialect",
                           "mlir::func::FuncDialect"];
}

def AffineLoopPerfection : Pass<"affine-loop-perfection", "func::FuncOp"> {
  let summary =
      "Perfectionizes affine.for loops into perfect nested loop bands";
  let description = [{
    This pass transforms affine.for loops into perfect nested loop bands by
    applying loop transformations such as loop fusion, loop interchange, and
    loop tiling.
  }];
  let constructor = "taskflow::createAffineLoopPerfectionPass()";
  let dependentDialects = ["mlir::affine::AffineDialect",
                           "mlir::func::FuncDialect"];
}

def FuseTensorTaskflow : Pass<"fuse-tensor-taskflow", "func::FuncOp"> {
  let summary =
      "Fuses pre-bufferized tensor taskflow.task operations across SSA edges";
  let description = [{
    Fuses pre-bufferized tensor-level taskflow.task operations before One-Shot
    Bufferization runs, eliminating intermediate tensor allocations and
    deduplicating shared input reads on pure SSA value edges.

    Supports producer-consumer elementwise linalg fusion, shared-input sibling
    parallel loop fusion, and optional independent parallel co-execution fusion.

    Example:
      %0 = taskflow.task @Task_0 ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
          : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) { ... }
      %1 = taskflow.task @Task_1 ins(%0, %c : tensor<16xf32>, tensor<16xf32>)
          : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) { ... }
    Fuses into @Task_0_Task_1_fused producing %1 without allocating a buffer
    for %0.
  }];
  let options = [
    Option<"enableProducerConsumer", "enable-producer-consumer", "bool",
           "true", "Enable producer-consumer tensor task fusion.">,
    Option<"enableSiblingFusion", "enable-sibling-fusion", "bool",
           "true", "Enable shared-input sibling tensor task fusion.">,
    Option<"enableUtilizationFusion", "enable-utilization-fusion", "bool",
           "false", "Enable independent parallel task co-execution fusion.">
  ];
  let constructor = "taskflow::createFuseTensorTaskflowPass()";
  let dependentDialects = ["mlir::taskflow::TaskflowDialect",
                           "mlir::linalg::LinalgDialect",
                           "mlir::tensor::TensorDialect",
                           "mlir::func::FuncDialect"];
}

#endif // TASKFLOW_PASSES_TD
