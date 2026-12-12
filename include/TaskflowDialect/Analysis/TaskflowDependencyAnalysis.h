//===- TaskflowDependencyAnalysis.h - Taskflow dependency edges -*- C++ -*-===//
//
// Block-level producer-consumer dependency and memref alias helpers for
// Taskflow tasks.
//
//===----------------------------------------------------------------------===//

#ifndef TASKFLOW_ANALYSIS_TASKFLOWDEPENDENCYANALYSIS_H
#define TASKFLOW_ANALYSIS_TASKFLOWDEPENDENCYANALYSIS_H

#include "TaskflowDialect/TaskflowOps.h"
#include "llvm/ADT/SmallVector.h"
#include <utility>

namespace mlir::taskflow {

// Computes direct producer -> consumer edges across `taskflow.task` ops in
// `block`, combining SSA result edges with `outs(%buf)` -> `ins(%buf)` RAW
// buffer dependencies.
llvm::SmallVector<std::pair<TaskflowTaskOp, TaskflowTaskOp>>
collectBlockTaskDependencies(Block &block);

// Peels view and cast operations back to the underlying root memref value.
Value getBaseMemRef(Value v);

// Conservatively returns true if two memref values may refer to overlapping
// underlying storage (through views/casts, globals, or opaque producers).
bool mayAliasMemRef(Value a, Value b);

// Returns true if `op` can touch arbitrary or value-unscoped memory (such as a
// call or an op without value-scoped `MemoryEffectOpInterface` effects).
bool hasUnscopedMemoryEffects(Operation *op);

// Returns true if an `IsolatedFromAbove` task body internally accesses symbol
// globals or executes calls / unscoped memory effects invisible on `ins`/`outs`.
bool hasOpaqueTaskBodyEffects(TaskflowTaskOp task);

} // namespace mlir::taskflow

#endif // TASKFLOW_ANALYSIS_TASKFLOWDEPENDENCYANALYSIS_H
