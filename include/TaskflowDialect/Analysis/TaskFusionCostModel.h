//===- TaskFusionCostModel.h - Pre-bufferize task fusion cost ---*- C++ -*-===//
//
// Hardware-agnostic cost-model interface and options for pre-bufferized
// tensor-level Taskflow fusion. Core passes use the analytical traffic model,
// while target backends (such as Neura) can plug in speculative lowering and
// hardware MII evaluators without leaking target dependencies into Core.
//
//===----------------------------------------------------------------------===//

#ifndef TASKFLOW_ANALYSIS_TASKFUSIONCOSTMODEL_H
#define TASKFLOW_ANALYSIS_TASKFUSIONCOSTMODEL_H

#include "TaskflowDialect/TaskflowOps.h"
#include <cstdint>

namespace mlir::taskflow {

enum class TensorTaskFusionKind {
  ProducerConsumer,
  SharedInputSibling,
  IndependentUtilization,
};

struct TensorTaskFusionStats {
  int64_t eliminated_intermediate_elements = 0;
  int64_t deduplicated_input_elements = 0;
  unsigned num_eliminated_tensors = 0;
  unsigned num_deduplicated_inputs = 0;
  bool has_dynamic_eliminated_tensor = false;
  bool has_dynamic_deduplicated_input = false;
};

struct TensorTaskFusionOptions {
  bool enable_producer_consumer = true;
  bool enable_shared_input_sibling = true;
  bool enable_independent_utilization = false;
};

class TaskFusionCostModel {
public:
  virtual ~TaskFusionCostModel() = default;
  virtual bool isFusionProfitable(TaskflowTaskOp first_task,
                                  TaskflowTaskOp second_task,
                                  TaskflowTaskOp candidate_fused_task,
                                  TensorTaskFusionKind fusion_kind,
                                  const TensorTaskFusionStats &stats) const = 0;
};

// Default target-independent cost model based on memory traffic reduction.
class AnalyticalTaskFusionCostModel : public TaskFusionCostModel {
public:
  bool isFusionProfitable(TaskflowTaskOp, TaskflowTaskOp, TaskflowTaskOp,
                          TensorTaskFusionKind fusion_kind,
                          const TensorTaskFusionStats &stats) const override {
    if (fusion_kind == TensorTaskFusionKind::ProducerConsumer) {
      return stats.num_eliminated_tensors > 0;
    }
    if (fusion_kind == TensorTaskFusionKind::SharedInputSibling) {
      return stats.num_deduplicated_inputs > 0;
    }
    return fusion_kind == TensorTaskFusionKind::IndependentUtilization;
  }
};

} // namespace mlir::taskflow

#endif // TASKFLOW_ANALYSIS_TASKFUSIONCOSTMODEL_H
