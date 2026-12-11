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
                   AttrSizedOperandSegments,
                   SingleBlockImplicitTerminator<"TaskflowYieldOp">,
                   NativeOpTrait<"AffineScope">]> {
  let summary = "Computation task operation within a Taskflow graph.";

  let description = [{
    Represents an isolated computational task in a Taskflow graph using a
    Linalg-style ins / outs interface across two cleanly separated levels of
    abstraction:

    1. Pre-bufferized (tensor-level) Taskflow:
       Read-only tensor and scalar SSA inputs are passed through ins(...),
       outs(...) is empty, and computed tensor and scalar SSA outputs are
       returned as task results via taskflow.yield.

    2. Post-bufferized (memref-level) Taskflow:
       Every memref operand directly references a physical memory buffer (such
       as a memref.alloc buffer or function argument). Read buffers and scalar
       inputs are passed through ins(...), written buffers are passed through
       outs(...), and only non-memref scalar results (if any) are returned by
       the task.

    The two levels are kept strictly separate: task results must never have
    memref types, and a single task cannot mix tensor value semantics with
    memref buffer operands.

    Pre-bufferized (tensor-level) example:
      %out = taskflow.task @Task_0
        ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
        : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
      ^bb0(%in0: tensor<16xf32>, %in1: tensor<16xf32>):
        %empty = tensor.empty() : tensor<16xf32>
        %res = linalg.add ins(%in0, %in1 : tensor<16xf32>, tensor<16xf32>)
                          outs(%empty : tensor<16xf32>) -> tensor<16xf32>
        taskflow.yield %res : tensor<16xf32>
      }

    Post-bufferized (memref-level) example:
      taskflow.task @Task_0
        ins(%mem_in, %val : memref<4xi32>, i32)
        outs(%mem_out : memref<?xi32>)
        : (memref<4xi32>, i32, memref<?xi32>) -> () {
      ^bb0(%a0: memref<4xi32>, %a1: i32, %a2: memref<?xi32>):
        affine.for %i = 0 to 4 {
          %v = affine.load %a0[%i] : memref<4xi32>
          %sum = arith.addi %v, %a1 : i32
          affine.store %sum, %a2[%i] : memref<?xi32>
        }
        taskflow.yield
      }
  }];

  let arguments = (ins Variadic<AnyType>:$inputs,
      Variadic<AnyMemRef>:$outputs,
      StrAttr:$task_name);

  let results = (outs Variadic<AnyType>:$results);

  let regions = (region SizedRegion<1>:$body);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let builders = [
      // Temporary compatibility builders until downstream passes migrate to
      // ins/outs in follow-up PRs.
      OpBuilder<(ins "TypeRange":$read_outputs, "TypeRange":$write_outputs,
                     "TypeRange":$value_outputs, "ValueRange":$read_inputs,
                     "ValueRange":$write_inputs, "ValueRange":$value_inputs,
                     "StringAttr":$task_name,
                     "ValueRange":$original_read_memrefs,
                     "ValueRange":$original_write_memrefs), [{
    llvm::SmallVector<mlir::Value> combined_ins(read_inputs.begin(),
                                                read_inputs.end());
    combined_ins.append(value_inputs.begin(), value_inputs.end());
    build($_builder, $_state, value_outputs, combined_ins, write_inputs,
          task_name);
    }]>,
      OpBuilder<(ins "TypeRange":$read_outputs, "TypeRange":$write_outputs,
                     "TypeRange":$value_outputs, "ValueRange":$read_inputs,
                     "ValueRange":$write_inputs, "ValueRange":$value_inputs,
                     "StringRef":$task_name,
                     "ValueRange":$original_read_memrefs,
                     "ValueRange":$original_write_memrefs), [{
    llvm::SmallVector<mlir::Value> combined_ins(read_inputs.begin(),
                                                read_inputs.end());
    combined_ins.append(value_inputs.begin(), value_inputs.end());
    build($_builder, $_state, value_outputs, combined_ins, write_inputs,
          task_name);
    }]>];

  let extraClassDeclaration = [{
    /// Returns true if any input, result, or entry block argument has a tensor
    /// type.
    bool hasTensorSemantics();

    /// Returns true if any input or output operand has a memref type.
    bool hasMemRefOperands();

    /// Returns true if this is a pre-bufferized tensor-level task.
    bool isTensorLevel() {
      return hasTensorSemantics() && !hasMemRefOperands();
    }

    /// Returns true if this task has no tensor operands, results, or block
    /// arguments.
    bool isBufferized() { return !hasTensorSemantics(); }

    /// Returns the memref operands in ins(...).
    llvm::SmallVector<mlir::Value> getReadMemRefs();

    /// Returns the non-memref operands (tensors or scalars) in ins(...).
    llvm::SmallVector<mlir::Value> getNonMemRefInputs();

    /// Returns the entry block argument corresponding to inputs[idx].
    mlir::BlockArgument getInputBlockArg(unsigned idx);

    /// Returns the entry block argument corresponding to outputs[idx].
    mlir::BlockArgument getOutputBlockArg(unsigned idx);

    /// Returns the terminator taskflow.yield op of this task body, or null
    /// if the body is empty or does not terminate with taskflow.yield.
    TaskflowYieldOp getYieldOp();

    /// Temporary compatibility accessors until downstream passes migrate to
    /// ins/outs in follow-up PRs.
    llvm::SmallVector<mlir::Value> getValueInputs() {
      return getNonMemRefInputs();
    }
    mlir::OperandRange getWillReads() { return getInputs(); }
    mlir::OperandRange getWillWrites() { return getOutputs(); }
    mlir::OperandRange getOriginalReadMemrefs() { return getInputs(); }
    mlir::OperandRange getOriginalWriteMemrefs() { return getOutputs(); }
    mlir::ResultRange getDoneReads() { return getResults().slice(0, 0); }
    mlir::ResultRange getDoneWrites() { return getResults().slice(0, 0); }
    mlir::ResultRange getValueOutputs() { return getResults(); }
  }];
}

// Defines the yield operation to terminate a Taskflow task.
def TaskflowYieldOp
    : TaskflowOpBase<"yield", [Terminator, Pure, ReturnLike,
                               ParentOneOf<["TaskflowTaskOp"]>]> {
  let summary = "Yield operation for Taskflow task";
  let description = [{
    Terminates a taskflow.task body and yields its non-memref SSA results
    (tensors or scalars before bufferization, scalars only after bufferization).

    Example:
      taskflow.task @Task_0 ins(%a : memref<4xi32>) outs(%b : memref<4xi32>)
        : (memref<4xi32>, memref<4xi32>) -> () {
      ^bb0(%in: memref<4xi32>, %out: memref<4xi32>):
        ...
        taskflow.yield
      }
  }];

  let arguments = (ins Variadic<AnyType>:$results);

  let assemblyFormat = "($results^ `:` type($results))? attr-dict";
  let hasVerifier = 1;

  let builders = [
      OpBuilder<(ins), [{
    build($_builder, $_state, ValueRange{});
    }]>,
      // Temporary compatibility builder until downstream passes migrate to
      // ins/outs in follow-up PRs.
      OpBuilder<(ins "ValueRange":$done_reads, "ValueRange":$done_writes,
                     "ValueRange":$value_results), [{
    build($_builder, $_state, value_results);
    }]>];

  let extraClassDeclaration = [{
    /// Temporary compatibility accessors until downstream passes migrate to
    /// ins/outs in follow-up PRs.
    mlir::OperandRange getDoneReads() { return getResults().slice(0, 0); }
    mlir::OperandRange getDoneWrites() { return getResults().slice(0, 0); }
    mlir::OperandRange getValueResults() { return getResults(); }
  }];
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
      %0 = taskflow.task @Producer ins(%a : tensor<4xi32>) : (tensor<4xi32>) -> (tensor<4xi32>) { ... }
      %1 = taskflow.channel %0 : tensor<4xi32> -> tensor<4xi32>
      %2 = taskflow.task @Consumer ins(%1 : tensor<4xi32>) : (tensor<4xi32>) -> (tensor<4xi32>) { ... }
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
