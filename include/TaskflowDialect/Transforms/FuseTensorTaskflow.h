//===- FuseTensorTaskflow.h - Pre-bufferize tensor task fusion API --------===//
//
// Declares the target-independent tensor-level Taskflow fusion utility invoked
// by both FuseTensorTaskflowPass and backend-specific fusion passes.
//
//===----------------------------------------------------------------------===//

#ifndef TASKFLOW_DIALECT_TRANSFORMS_FUSE_TENSOR_TASKFLOW_H
#define TASKFLOW_DIALECT_TRANSFORMS_FUSE_TENSOR_TASKFLOW_H

#include "TaskflowDialect/Analysis/TaskFusionCostModel.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir {
namespace taskflow {

LogicalResult
fuseTensorTasksInFunc(func::FuncOp func_op,
                      const TaskFusionCostModel &cost_model,
                      const TensorTaskFusionOptions &fusion_options = {});

} // namespace taskflow
} // namespace mlir

#endif // TASKFLOW_DIALECT_TRANSFORMS_FUSE_TENSOR_TASKFLOW_H
