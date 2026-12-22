//===- FuseTaskPass.cpp - Neura-guided pre-bufferize task fusion ----------===//
//
// Fuses pre-bufferized tensor-level `taskflow.task` operations using
// speculative Neura lowering on an isolated scratch `ModuleOp` to obtain exact
// CGRA `ResMII` and `RecMII` profitability metrics without mutating caller IR.
//
//===----------------------------------------------------------------------===//

#include "Backend/Neura/NeuraBackendPasses.h"
#include "Conversion/AmoebaConversionPasses.h"
#include "Conversion/NeuraConversionPasses.h"
#include "NeuraDialect/Architecture/Architecture.h"
#include "NeuraDialect/Mapping/mapping_util.h"
#include "NeuraDialect/NeuraOps.h"
#include "NeuraDialect/NeuraPasses.h"
#include "TaskflowDialect/Analysis/TaskFusionCostModel.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "TaskflowDialect/TaskflowPasses.h"
#include "TaskflowDialect/Interfaces/BufferizableOpInterfaceImpl.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>

#define DEBUG_TYPE "neura-fuse-task"

namespace mlir::amoeba::neura {
#define GEN_PASS_DEF_FUSETASK
#include "Backend/Neura/NeuraBackendPasses.h.inc"
} // namespace mlir::amoeba::neura

using namespace mlir;
using namespace mlir::taskflow;

namespace {

struct NeuraTaskMiiMetrics {
  int res_mii = 1;
  int rec_mii = 1;
  int rawMii() const { return std::max(res_mii, rec_mii); }
};

// Guards `ConstructHyperblockFromTaskPass` (which asserts a single top-level
// `affine.for` per task) by failing speculative lowering cleanly on 0-D scalar
// tasks or bufferized tasks that materialized an extra copy loop.
struct VerifySingleTopLevelLoopPass
    : public PassWrapper<VerifySingleTopLevelLoopPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifySingleTopLevelLoopPass)

  void runOnOperation() override {
    WalkResult check_result =
        getOperation().walk([](TaskflowTaskOp task_op) -> WalkResult {
          if (task_op.getBody().empty()) {
            return WalkResult::interrupt();
          }
          unsigned top_loops =
              llvm::count_if(task_op.getBody().front(), [](Operation &body_op) {
                return isa<affine::AffineForOp>(&body_op);
              });
          return (top_loops == 1) ? WalkResult::advance()
                                  : WalkResult::interrupt();
        });
    if (check_result.wasInterrupted()) {
      signalPassFailure();
    }
  }
};

// Populates the speculative lowering pipeline from a pre-bufferized tensor
// `taskflow.task` module down to predicated `neura.kernel` dataflow IR.
static void
populateSpeculativeNeuraLoweringPipeline(OpPassManager &pass_manager) {
  bufferization::OneShotBufferizationOptions bufferization_options;
  bufferization_options.bufferizeFunctionBoundaries = true;
  bufferization_options.allowReturnAllocsFromLoops = true;
  bufferization_options.setFunctionBoundaryTypeConversion(
      bufferization::LayoutMapOption::IdentityLayoutMap);
  pass_manager.addPass(
      bufferization::createOneShotBufferizePass(bufferization_options));
  pass_manager.addPass(createCanonicalizerPass());

  pass_manager.addPass(createConvertLinalgToAffineLoopsPass());
  pass_manager.addPass(memref::createFoldMemRefAliasOpsPass());
  pass_manager.addPass(createFoldSubViewPass());
  pass_manager.addPass(createConvertCopyToAffineLoopsPass());
  pass_manager.addPass(affine::createAffineLoopNormalizePass());
  pass_manager.addPass(affine::createSimplifyAffineStructuresPass());
  pass_manager.addPass(std::make_unique<VerifySingleTopLevelLoopPass>());
  pass_manager.addPass(amoeba::neura::createConstructHyperblockFromTaskPass());
  pass_manager.addPass(amoeba::neura::createClassifyTaskAndCounterPass());
  pass_manager.addPass(amoeba::neura::createConvertTaskflowToNeuraPass());

  pass_manager.addPass(createLowerAffinePass());
  pass_manager.addPass(createConvertSCFToCFPass());
  pass_manager.addPass(createConvertControlFlowToLLVMPass());
  pass_manager.addPass(mlir::neura::createAssignAcceleratorPass());
  pass_manager.addPass(createLowerMemRefToNeuraPass());
  pass_manager.addPass(createLowerArithToNeuraPass());
  pass_manager.addPass(createLowerBuiltinToNeuraPass());
  pass_manager.addPass(createLowerLlvmToNeuraPass());
  pass_manager.addPass(mlir::neura::createPromoteInputArgToConstPass());
  pass_manager.addPass(mlir::neura::createFoldConstantPass());
  pass_manager.addPass(mlir::neura::createCanonicalizeReturnPass());
  pass_manager.addPass(mlir::neura::createCanonicalizeLiveInPass());
  pass_manager.addPass(mlir::neura::createLeveragePredicatedValuePass());
  pass_manager.addPass(mlir::neura::createTransformCtrlToDataFlowPass());
  pass_manager.addPass(mlir::neura::createFoldConstantPass());
}

// Wraps `tensor_task` into an isolated single-function `ModuleOp` so the full
// bufferization -> affine -> hyperblock -> Neura dataflow lowering pipeline can
// run speculatively without touching the caller's function. Outer zero-operand
// `ConstantLike` inputs are cloned inside the wrapper rather than abstracted as
// `func.func` arguments so Neura constant promotion/folding matches real codegen:
//   Before: %r = taskflow.task @T ins(%a, %cst2 : tensor<64xf32>, f32) -> ...
//   After:  module { func.func @__neura_speculative_task__(%arg0: tensor<64xf32>)
//                      { %c = arith.constant 2.0; %r = taskflow.task @T ... } }
static OwningOpRef<ModuleOp>
buildSpeculativeModuleForTask(TaskflowTaskOp tensor_task) {
  if (!tensor_task || !tensor_task.hasTensorSemantics() ||
      !tensor_task.getOutputs().empty()) {
    return {};
  }
  MLIRContext *mlir_context = tensor_task.getContext();
  OpBuilder builder(mlir_context);
  Location unknown_loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> scratch_module = ModuleOp::create(unknown_loc);
  builder.setInsertionPointToStart(scratch_module->getBody());

  llvm::SetVector<Value> func_arg_inputs;
  llvm::SetVector<Value> outer_constants;
  for (Value outer_val : tensor_task.getInputs()) {
    Operation *defining_op = outer_val.getDefiningOp();
    if (defining_op && defining_op->hasTrait<OpTrait::ConstantLike>() &&
        defining_op->getNumOperands() == 0 &&
        defining_op->getNumResults() == 1) {
      outer_constants.insert(outer_val);
    } else {
      func_arg_inputs.insert(outer_val);
    }
  }

  SmallVector<Type> func_input_types;
  for (Value arg_val : func_arg_inputs) {
    func_input_types.push_back(arg_val.getType());
  }
  SmallVector<Type> func_result_types(tensor_task.getResultTypes());

  auto eval_func = builder.create<func::FuncOp>(
      unknown_loc, "__neura_speculative_task__",
      builder.getFunctionType(func_input_types, func_result_types));
  Block *entry_block = eval_func.addEntryBlock();
  builder.setInsertionPointToStart(entry_block);

  IRMapping input_mapping;
  for (auto [arg_idx, outer_val] : llvm::enumerate(func_arg_inputs)) {
    input_mapping.map(outer_val, entry_block->getArgument(arg_idx));
  }
  for (Value const_val : outer_constants) {
    Operation *cloned_const = builder.clone(*const_val.getDefiningOp());
    input_mapping.map(const_val, cloned_const->getResult(0));
  }

  auto cloned_task = cast<TaskflowTaskOp>(
      builder.clone(*tensor_task.getOperation(), input_mapping));
  builder.create<func::ReturnOp>(unknown_loc, cloned_task.getResults());
  return scratch_module;
}

// Speculative Neura cost model implementing `TaskFusionCostModel`. Lowers each
// candidate tensor task to `neura.kernel` predicated dataflow IR on a single
// CGRA tile array and compares `max(ResMII, RecMII)` before vs. after fusion.
class NeuraSpeculativeFusionCostModel : public TaskFusionCostModel {
public:
  NeuraSpeculativeFusionCostModel() {
    const mlir::neura::Architecture &base_arch = mlir::neura::getArchitecture();
    single_cgra_arch_ = base_arch.cloneWithNewDimensions(
        base_arch.getPerCgraRows(), base_arch.getPerCgraColumns());
  }

  bool isFusionProfitable(TaskflowTaskOp first_task, TaskflowTaskOp second_task,
                          TaskflowTaskOp candidate_fused_task,
                          TensorTaskFusionKind fusion_kind,
                          const TensorTaskFusionStats &stats) const override {
    if (fusion_kind == TensorTaskFusionKind::ProducerConsumer &&
        stats.num_eliminated_tensors == 0) {
      return false;
    }
    if (fusion_kind == TensorTaskFusionKind::SharedInputSibling &&
        stats.num_deduplicated_inputs == 0) {
      return false;
    }

    std::optional<NeuraTaskMiiMetrics> first_metrics =
        evaluateTaskMetrics(first_task);
    std::optional<NeuraTaskMiiMetrics> second_metrics =
        evaluateTaskMetrics(second_task);
    std::optional<NeuraTaskMiiMetrics> fused_metrics =
        evaluateTaskMetrics(candidate_fused_task);
    if (!first_metrics || !second_metrics || !fused_metrics) {
      return false;
    }

    // Sequential producer-consumer stages execute back-to-back on 1 CGRA with
    // combined steady-state cycle budget `first_mii + second_mii` while saving
    // intermediate memory traffic; parallel sibling/utilization merges share 1
    // CGRA simultaneously and therefore must not exceed `max(first_mii, second_mii)`.
    int64_t first_mii = first_metrics->rawMii();
    int64_t second_mii = second_metrics->rawMii();
    int64_t fused_mii = fused_metrics->rawMii();
    int64_t max_allowed_mii =
        (fusion_kind == TensorTaskFusionKind::ProducerConsumer)
            ? (first_mii + second_mii)
            : std::max(first_mii, second_mii);
    bool is_profitable = fused_mii <= max_allowed_mii;

    LLVM_DEBUG(llvm::dbgs()
               << "[fuse-task] " << first_task.getTaskName() << " + "
               << second_task.getTaskName() << ": first_mii=" << first_mii
               << " second_mii=" << second_mii << " fused_mii=" << fused_mii
               << " limit=" << max_allowed_mii
               << (is_profitable ? " -> PROFITABLE\n" : " -> REJECTED\n"));
    return is_profitable;
  }

private:
  std::optional<NeuraTaskMiiMetrics>
  evaluateTaskMetrics(TaskflowTaskOp tensor_task) const {
    OwningOpRef<ModuleOp> scratch_module =
        buildSpeculativeModuleForTask(tensor_task);
    if (!scratch_module || failed(mlir::verify(*scratch_module))) {
      return std::nullopt;
    }

    // Key the cache on the self-contained scratch ModuleOp rather than
    // standalone `tensor_task.print()` so distinct outer constant literals,
    // runtime scalar arguments, and input aliasing patterns never collide.
    std::string cache_key;
    llvm::raw_string_ostream key_stream(cache_key);
    scratch_module->print(key_stream);
    key_stream.flush();

    auto cached_it = metrics_cache_.find(cache_key);
    if (cached_it != metrics_cache_.end()) {
      return cached_it->second;
    }

    MLIRContext *mlir_context = tensor_task.getContext();
    PassManager pass_manager(mlir_context, ModuleOp::getOperationName(),
                             OpPassManager::Nesting::Implicit);
    pass_manager.enableVerifier(true);
    populateSpeculativeNeuraLoweringPipeline(pass_manager);

    LogicalResult pipeline_status = failure();
    {
      ScopedDiagnosticHandler quiet_speculative_diagnostics(
          mlir_context, [](Diagnostic &diag) -> LogicalResult {
            LLVM_DEBUG(llvm::dbgs()
                       << "[fuse-task] speculative lowering diagnostic: "
                       << diag << "\n");
            return success();
          });
      pipeline_status = pass_manager.run(*scratch_module);
    }
    if (failed(pipeline_status)) {
      metrics_cache_[cache_key] = std::nullopt;
      return std::nullopt;
    }

    SmallVector<mlir::neura::KernelOp> lowered_kernels;
    scratch_module->walk([&](mlir::neura::KernelOp kernel_op) {
      lowered_kernels.push_back(kernel_op);
    });
    if (lowered_kernels.size() != 1 ||
        lowered_kernels.front().getBody().empty()) {
      metrics_cache_[cache_key] = std::nullopt;
      return std::nullopt;
    }

    Region &kernel_region = lowered_kernels.front().getBody();
    NeuraTaskMiiMetrics metrics;
    metrics.res_mii =
        mlir::neura::calculateResMii(kernel_region, *single_cgra_arch_);
    if (metrics.res_mii <= 0 ||
        metrics.res_mii == std::numeric_limits<int>::max()) {
      metrics_cache_[cache_key] = std::nullopt;
      return std::nullopt;
    }
    metrics.rec_mii = 1;
    SmallVector<mlir::neura::RecurrenceCycle> recurrence_cycles =
        mlir::neura::collectRecurrenceCycles(kernel_region);
    for (const mlir::neura::RecurrenceCycle &cycle : recurrence_cycles) {
      metrics.rec_mii = std::max(metrics.rec_mii, cycle.length);
    }

    metrics_cache_[cache_key] = metrics;
    return metrics;
  }

  std::unique_ptr<mlir::neura::Architecture> single_cgra_arch_;
  mutable llvm::StringMap<std::optional<NeuraTaskMiiMetrics>> metrics_cache_;
};

struct FuseTaskPass
    : public mlir::amoeba::neura::impl::FuseTaskBase<FuseTaskPass> {
  using FuseTaskBase::FuseTaskBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    FuseTaskBase::getDependentDialects(registry);
    arith::registerBufferizableOpInterfaceExternalModels(registry);
    bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(
        registry);
    linalg::registerBufferizableOpInterfaceExternalModels(registry);
    tensor::registerBufferizableOpInterfaceExternalModels(registry);
    taskflow::registerBufferizableOpInterfaceExternalModels(registry);

    OpPassManager speculative_pm(ModuleOp::getOperationName(),
                                 OpPassManager::Nesting::Implicit);
    populateSpeculativeNeuraLoweringPipeline(speculative_pm);
    speculative_pm.getDependentDialects(registry);
  }

  void runOnOperation() override {
    TensorTaskFusionOptions fusion_options{
        enableProducerConsumer, enableSiblingFusion, enableUtilizationFusion};
    std::shared_ptr<const TaskFusionCostModel> cost_model =
        std::make_shared<NeuraSpeculativeFusionCostModel>();
    OpPassManager fusion_pm(func::FuncOp::getOperationName());
    fusion_pm.addPass(
        taskflow::createFuseTensorTaskflowPass(cost_model, fusion_options));
    for (func::FuncOp func_op : getOperation().getOps<func::FuncOp>()) {
      if (func_op.isExternal()) {
        continue;
      }
      if (failed(runPipeline(fusion_pm, func_op))) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

namespace mlir::amoeba::neura {
std::unique_ptr<Pass> createFuseTaskPass() {
  return std::make_unique<FuseTaskPass>();
}
} // namespace mlir::amoeba::neura
