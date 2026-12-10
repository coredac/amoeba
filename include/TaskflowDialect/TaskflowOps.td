#ifndef TASKFLOW_OPS_TD
#define TASKFLOW_OPS_TD

include "TaskflowDialect/TaskflowDialect.td"
include "TaskflowDialect/TaskflowTypes.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/CommonAttrConstraints.td"

//----------------------------------------------------------------------
// Base Class for all Taskflow operations.
//----------------------------------------------------------------------
class TaskflowOpBase<string mnemonic, list<Trait> traits = []>
    : Op<TaskflowDialect, mnemonic, traits>;

//----------------------------------------------------------------------
// Task Level Operations.
//----------------------------------------------------------------------

// Defines a uniform computation task operation within a Taskflow graph.
def TaskflowTaskOp
    : TaskflowOpBase<
          "task", [IsolatedFromAbove, AutomaticAllocationScope,
                   AttrSizedOperandSegments, AttrSizedResultSegments,
                   SingleBlockImplicitTerminator<"TaskflowYieldOp">,
                   NativeOpTrait<"AffineScope">]> {
  let summary = "Computation task operation within a Taskflow graph.";

  let description = [{
    Represents a computational task that consumes and produces explicit
    SSA dependencies. Tasks are isolated from their surrounding scope
    and can only communicate through these explicit operands and results.

    taskflow.task supports two cleanly separated levels of abstraction:

    1. Pre-bufferized (tensor-level) Taskflow:
       Tensor and scalar SSA values flow through value_inputs and
       value_outputs, preserving producer-consumer dataflow for ML graph
       analysis, fusion, partitioning, and orchestration before bufferization.
       Memory-state operands and results (will_reads, will_writes,
       done_reads, done_writes, original_read_memrefs, and
       original_write_memrefs) are empty at this level.

    2. Post-bufferized (memref-level) Taskflow:
       Mutable buffers use explicit memory dependence states (will_reads,
       will_writes, done_reads, done_writes) together with
       original_read_memrefs and original_write_memrefs to capture
       RAW/WAR/WAW ordering and buffer identity, while non-memref scalars
       continue flowing through value_inputs and value_outputs.

    The two semantics are kept strictly separate: value_inputs and
    value_outputs must never carry memref types, and a task cannot mix
    tensor value edges with memref memory-state dependencies.

    Pre-bufferized (tensor-level) example:
      %out = taskflow.task @Task_0
        value_inputs(%a, %b : tensor<16xf32>, tensor<16xf32>)
        : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
      ^bb0(%in0: tensor<16xf32>, %in1: tensor<16xf32>):
        %empty = tensor.empty() : tensor<16xf32>
        %res = linalg.add ins(%in0, %in1 : tensor<16xf32>, tensor<16xf32>)
                          outs(%empty : tensor<16xf32>) -> tensor<16xf32>
        taskflow.yield values(%res : tensor<16xf32>)
      }

    Post-bufferized (memref-level) example:
      %done_r, %done_w, %out_val = taskflow.task @Task_0
        will_reads(%mem_state : memref<4xi32>)
        will_writes(%out_state : memref<?xi32>)
        value_inputs(%val : i32)
        [original_read_memrefs(%arg0 : memref<4xi32>),
         original_write_memrefs(%arg5 : memref<?xi32>)]
        : (memref<4xi32>, memref<?xi32>, i32) -> (memref<4xi32>, memref<?xi32>, i32) {
      ^bb0(%a0: memref<4xi32>, %a1: memref<?xi32>, %a2: i32):
        affine.for %i = 0 to 4 {
          %v = affine.load %a0[%i] : memref<4xi32>
          %sum = arith.addi %v, %a2 : i32
          affine.store %sum, %a1[%i] : memref<?xi32>
        }
        taskflow.yield done_reads(%a0 : memref<4xi32>) done_writes(%a1 : memref<?xi32>) values(%a2 : i32)
      }
  }];

  let arguments = (ins Variadic<AnyMemRef>:$will_reads,
      Variadic<AnyMemRef>:$will_writes, Variadic<AnyType>:$value_inputs,
      StrAttr:$task_name, Variadic<AnyMemRef>:$original_read_memrefs,
      Variadic<AnyMemRef>:$original_write_memrefs);

  let results = (outs Variadic<AnyMemRef>:$done_reads,
      Variadic<AnyMemRef>:$done_writes,
      Variadic<AnyType>:$value_outputs);

  let regions = (region SizedRegion<1>:$body);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// Returns true if any value input, value output, or entry block argument
    /// has a tensor type.
    bool hasTensorSemantics();

    /// Returns true if the task has any memref memory-state dependencies or
    /// original memref annotations.
    bool hasMemRefDependencies();

    /// Returns true if this is a pre-bufferized tensor-level task.
    bool isTensorLevel() {
      return hasTensorSemantics() && !hasMemRefDependencies();
    }

    /// Returns true if this task has no tensor operands, results, or block
    /// arguments.
    bool isBufferized() { return !hasTensorSemantics(); }

    /// Returns the entry block argument corresponding to value_inputs[idx].
    mlir::BlockArgument getValueInputBlockArg(unsigned idx);

    /// Returns the terminator taskflow.yield op of this task body, or null
    /// if the body is empty or does not terminate with taskflow.yield.
    TaskflowYieldOp getYieldOp();
  }];
}

// Defines the yield operation to terminate a Taskflow task.
def TaskflowYieldOp
    : TaskflowOpBase<"yield", [Terminator, Pure, ReturnLike,
                               AttrSizedOperandSegments,
                               ParentOneOf<["TaskflowTaskOp"]>]> {
  let summary = "Yield operation for Taskflow task";
  let description = [{
    Yields dependence-state and value results from a task body. Read results
    are sparse: a task only needs to yield a read state when a later writer must
    depend on that read for WAR ordering. The number and types of operands must
    match the result types of the parent taskflow.task operation.

    values(...) carries tensor and scalar SSA results and must not contain
    memref values (which belong in done_reads(...) or done_writes(...)).

    Example:
      taskflow.task @Task_0 will_reads(%arg0 : memref<4xi32>) value_inputs(%arg1 : i32) : (memref<4xi32>, i32) -> (memref<4xi32>) {
      ^bb0(%a0: memref<4xi32>, %a1: i32):
        ...
        taskflow.yield done_reads(%a0 : memref<4xi32>)
      }
  }];

  let arguments = (ins Variadic<AnyMemRef>:$done_reads,
      Variadic<AnyMemRef>:$done_writes, Variadic<AnyType>:$value_results);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let builders = [
      // Default builder for empty yield.
      OpBuilder<(ins), [{
    build($_builder, $_state, ValueRange{}, ValueRange{}, ValueRange{});
    }]>];
}

// Defines the data dependency edge operation that carries data dependencies
// between tasks in a Taskflow graph.
def TaskflowChannelOp
    : TaskflowOpBase<"channel", [Pure, SameOperandsAndResultType]> {
  let summary = "Data dependency edge that carries data dependencies between "
                "tasks in a Taskflow graph";
  let description = [{
    Represents a data dependency edge between tasks in the taskflow graph.
    A channel connects a producer task's output to a consumer task's input.

    Channels enforce explicit data dependencies and can be used for:
    - Producer-consumer relationships
    - Read-after-write (RAW) dependencies
    - Write-after-read (WAR) dependencies
    - Write-after-write (WAW) dependencies

    Example:
      %0 = taskflow.task "producer_task" (...) { ... } : (...) -> memref<4xi32>
      %1 = taskflow.channel %0 : memref<4xi32>
      %2 = taskflow.task "consumer_task" (%1, ...) { ... } : (memref<4xi32>, ...) -> ...
  }];

  let arguments = (ins AnyType:$source);
  let results = (outs AnyType:$target);

  let assemblyFormat = [{
    $source attr-dict `:` type($source) `->` type($target)
  }];
}

//----------------------------------------------------------------------
// Intra-Task Operations.
//----------------------------------------------------------------------
// Counter operation representing loop iteration control within a Taskflow task.
def TaskflowCounterOp : TaskflowOpBase<"counter", []> {
  let summary = "Loop counter operation with hardware counter semantics";

  let description = [{
    Represents a hardware loop counter. Bounds and step are all SSA values,
    supporting both static and dynamic trip counts uniformly.

    Counter classification:
    - "root": Top-level counter with no parent (drives entire loop nest)
    - "relay": Intermediate counter with both parent and child counters
    - "leaf": Innermost counter with no child counters (maps to CGRA tile array)

    Example:
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %i = taskflow.counter from %c0 to %c16 step %c1 : index
      %j = taskflow.counter parent(%i : index) from %c0 to %N step %c1 : index
  }];

  let arguments = (ins Optional<AnyType>:$parent_index,
      Index:$lower_bound,
      Index:$upper_bound,
      Index:$step,
      OptionalAttr<StrAttr>:$counter_hierarchy,
      OptionalAttr<StrAttr>:$counter_dynamism,
      OptionalAttr<I32Attr>:$counter_id);

  let results = (outs AnyType:$counter_index);

  let assemblyFormat = [{
    (`parent` `(` $parent_index^ `:` type($parent_index) `)`)?
    `from` $lower_bound `to` $upper_bound `step` $step
    attr-dict-with-keyword
    `:` type($counter_index)
  }];
}

def TaskflowHyperblockOp
    : TaskflowOpBase<"hyperblock", [AutomaticAllocationScope,
                                    AttrSizedOperandSegments,
                                    SingleBlockImplicitTerminator<
                                        "TaskflowHyperblockYieldOp">]> {
  let summary = "Hyperblock operation containing loop body computation";

  let description = [{
    Represents the loop body computation as a hyperblock controlled by taskflow.counter operation.
    The hyperblock takes the counter indices as input to trigger its execution.

    If the hyperblock has a return value, it must return the final value produced by the hyperblock (i.e., from the last iteration).

    Example:
      %result = taskflow.hyperblock indices(%i : index), iter_args(%init_val : i32) {
        ^bb0(%idx: index, %arg: i32):
          // Loop body computation using %idx and %arg
          ...
          taskflow.hyperblock.yield %output : i32
      } -> i32
  }];

  let arguments = (ins Variadic<AnyType>:$indices,
      Variadic<AnyType>:$iter_args);

  let results = (outs Variadic<AnyType>:$outputs);

  let regions = (region SizedRegion<1>:$body);

  // let assemblyFormat = [{
  //   (`indices` `(` $indices^ `:` type($indices) `)`)?
  //   attr-dict-with-keyword
  //   $body
  //   `->` `(` type($outputs) `)`
  // }];
}

def TaskflowHyperblockYieldOp
    : TaskflowOpBase<
          "hyperblock.yield", [Terminator, Pure, ReturnLike,
                               AttrSizedOperandSegments,
                               ParentOneOf<["TaskflowHyperblockOp"]>]> {
  let summary = "Yield operation for Taskflow hyperblock";

  let description = [{
    Terminates the hyperblock body.
  }];

  let arguments = (ins Variadic<AnyType>:$iter_args_next,
      Variadic<AnyType>:$results);

  let assemblyFormat = [{
    (`iter_args_next` `(` $iter_args_next^ `:` type($iter_args_next) `)`)?
    (`results` `(` $results^ `:` type($results) `)`)?
    attr-dict
  }];

  let builders = [OpBuilder<
      (ins), [{build($_builder, $_state, ValueRange{}, ValueRange{});}]>];
}

#endif // TASKFLOW_OPS_TD
