// TaskflowPasses.h - Header file for Taskflow passes

#ifndef TASKFLOW_PASSES_H
#define TASKFLOW_PASSES_H

#include "TaskflowDialect/Analysis/TaskFusionCostModel.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LogicalResult.h"

#include <memory>
namespace mlir {
namespace taskflow {

void registerTosaToAffineConversionPassPipeline();
void registerLinalgToAffineConversionPassPipeline();
void registerTaskflowBufferizationPassPipeline();
void registerTosaToTaskflowPassPipeline();
void registerLinalgToTaskflowPassPipeline();

// Passes defined in TaskflowPasses.td
#define GEN_PASS_DECL
#include "TaskflowDialect/TaskflowPasses.h.inc"

//=========================================================//
// Optimization Passes
//=========================================================//
std::unique_ptr<mlir::Pass> createAffineLoopTreeSerializationPass();
std::unique_ptr<mlir::Pass> createAffineLoopPerfectionPass();
std::unique_ptr<mlir::Pass> createFuseTensorTaskflowPass();

LogicalResult
fuseTensorTasksInFunc(func::FuncOp func_op,
                      const TaskFusionCostModel &cost_model,
                      const TensorTaskFusionOptions &fusion_options = {});

#define GEN_PASS_REGISTRATION
#include "TaskflowDialect/TaskflowPasses.h.inc"
} // namespace taskflow
} // namespace mlir

#endif // TASKFLOW_PASSES_H
