// NeuraBackendPasses.td - Passes owned by the Neura backend

#ifndef AMOEBA_BACKEND_NEURA_PASSES_TD
#define AMOEBA_BACKEND_NEURA_PASSES_TD

include "mlir/Pass/PassBase.td"

def FuseTask : Pass<"fuse-task", "ModuleOp"> {
  let summary =
      "Fuse pre-bufferized tensor Taskflow tasks with Neura MII cost modeling";
  let description = [{
    Fuses pre-bufferized tensor-level taskflow.task operations across pure SSA
    tensor edges using speculative Neura lowering and hardware ResMII/RecMII
    profitability evaluation on an isolated scratch ModuleOp.

    Supports producer-consumer fusion, shared-input sibling fusion, and optional
    independent parallel co-execution fusion while rejecting merges whose fused
    dataflow graph inflates CGRA initiation interval beyond profitable bounds.
  }];
  let options = [
    Option<"enableProducerConsumer", "enable-producer-consumer", "bool",
           "true", "Enable producer-consumer tensor task fusion.">,
    Option<"enableSiblingFusion", "enable-sibling-fusion", "bool",
           "true", "Enable shared-input sibling tensor task fusion.">,
    Option<"enableUtilizationFusion", "enable-utilization-fusion", "bool",
           "false", "Enable independent parallel task co-execution fusion.">
  ];
  let constructor = "::mlir::amoeba::neura::createFuseTaskPass()";
  let dependentDialects = ["mlir::LLVM::LLVMDialect",
                           "mlir::affine::AffineDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::bufferization::BufferizationDialect",
                           "mlir::cf::ControlFlowDialect",
                           "mlir::func::FuncDialect",
                           "mlir::linalg::LinalgDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::neura::NeuraDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::taskflow::TaskflowDialect",
                           "mlir::tensor::TensorDialect"];
}

def ConvertTaskflowToNeura : Pass<"convert-taskflow-to-neura", "ModuleOp"> {
  let summary = "Convert Taskflow operations to neura.kernel";
  let description = [{
    Converts taskflow.hyperblock operations and their counters into
    neura.kernel operations suitable for CGRA tile-array mapping.
  }];
  let constructor =
      "::mlir::amoeba::neura::createConvertTaskflowToNeuraPass()";
  let dependentDialects = ["mlir::taskflow::TaskflowDialect",
                           "mlir::neura::NeuraDialect",
                           "mlir::affine::AffineDialect"];
}

def ConstructHyperblockFromTask
    : Pass<"construct-hyperblock-from-task", "func::FuncOp"> {
  let summary = "Construct Taskflow hyperblocks for the Neura backend";
  let description = [{
    Selects one of two transforms based on the Neura architecture.
    With counter support, the pass detects perfect nested loop bands.
    Without counter support, it wraps the innermost loop as a hyperblock.
  }];
  let constructor =
      "::mlir::amoeba::neura::createConstructHyperblockFromTaskPass()";
}

def ClassifyTaskAndCounter : Pass<"classify-task-and-counter", "ModuleOp"> {
  let summary = "Classify tasks and counters for Neura runtime management";
  let description = [{
    Annotates taskflow.task and taskflow.counter operations with the
    structural and runtime-management information consumed by Neura.
  }];
  let constructor =
      "::mlir::amoeba::neura::createClassifyTaskAndCounterPass()";
  let dependentDialects = ["mlir::affine::AffineDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::taskflow::TaskflowDialect"];
}

def OrchestrateTasksOnAccelerators
    : Pass<"orchestrate-tasks-on-accelerators", "func::FuncOp"> {
  let summary = "Orchestrate Taskflow tasks on a Neura multi-CGRA grid";
  let description = [{
    Computes task resource allocation, placement, and scheduling for the
    Neura multi-CGRA architecture. Selects an orchestration strategy and
    invokes the shared scheduler. The routing-critical-path strategy is the
    default. The analytical-based-task-orchestration strategy consumes a
    materialized task candidate and preserves its spatial shape rotation.
  }];
  let options = [Option<
      "schedulingMode", "scheduling-mode", "std::string",
      /*default=*/"\"spatial-temporal\"",
      "Task scheduling mode: 'spatial' (one task per CGRA) or "
      "'spatial-temporal' (time-multiplexes CGRAs).">,
    Option<
      "orchestrationStrategy", "orchestration-strategy", "std::string",
      /*default=*/"\"routing-critical-path\"",
      "Task orchestration strategy: 'routing-critical-path' (default) or "
      "'analytical-based-task-orchestration' (requires a materialized "
      "analytical task candidate).">];
  let constructor =
      "::mlir::amoeba::neura::createOrchestrateTasksOnAcceleratorsPass()";
}

def ResourceAwareTaskOptimization
    : Pass<"resource-aware-task-optimization", "func::FuncOp"> {
  let summary =
      "Allocate spatial CGRA resources to critical-path Taskflow bottlenecks";
  let description = [{
    Balances multi-CGRA pipeline latency by assigning additional CGRA spatial
    shapes to critical-path bottleneck tasks on lowered Neura kernels. Compiled
    estimation runs the Neura lowering and mapping flow; analytical estimation
    uses ResMII and RecMII estimates.
  }];
  let options = [
    Option<"estimationMode", "estimation-mode", "std::string",
           /*default=*/"\"compiled\"",
           "Profiling mode: 'compiled' runs Neura lowering and mapping; "
           "'analytical' uses ResMII and RecMII estimates.">,
    Option<"balanceSkipMapper", "balance-skip-mapper", "bool",
           /*default=*/"true",
           "Skip full Neura mapper during iterative balance probes and use "
           "analytical ResMII and RecMII estimates.">
  ];
  let constructor =
      "::mlir::amoeba::neura::createResourceAwareTaskOptimizationPass()";
  let dependentDialects = ["mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::neura::NeuraDialect",
                           "mlir::taskflow::TaskflowDialect"];
}

#endif // AMOEBA_BACKEND_NEURA_PASSES_TD
