// TaskFlowOps.h - TaskFlow dialect operations.
#ifndef TASKFLOW_OPS_H
#define TASKFLOW_OPS_H

#include "TaskflowDialect/TaskflowTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SmallVector.h"
#include <utility>

// First includes the interface declarations.
#define GET_OP_INTERFACE_CLASSES
#include "TaskflowDialect/Taskflow.h.inc"
#undef GET_OP_INTERFACE_CLASSES

// Then includes the op declarations.
#define GET_OP_DECLARATIONS
#include "TaskflowDialect/Taskflow.h.inc"
#undef GET_OP_DECLARATIONS

// Finally includes the op definitions.
#define GET_OP_CLASSES
#include "TaskflowDialect/Taskflow.h.inc"
#undef GET_OP_CLASSES

namespace mlir::taskflow {

/// Strips pass-through channels, casts, and memref views to recover the
/// underlying storage-owning SSA value.
Value resolveRootMemRef(Value value);

/// Computes direct producer -> consumer edges across all `taskflow.task` ops
/// within a block, combining SSA value edges with program-order RAW, WAW, and
/// sparse WAR shared-buffer dependencies.
SmallVector<std::pair<TaskflowTaskOp, TaskflowTaskOp>>
collectBlockTaskDependencies(Block &block);

} // namespace mlir::taskflow

#endif // TASKFLOW_OPS_H
