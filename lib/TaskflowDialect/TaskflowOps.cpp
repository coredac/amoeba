#include "TaskflowDialect/TaskflowOps.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
using namespace mlir::taskflow;

//===----------------------------------------------------------------------===//
// TaskflowTaskOp
//===----------------------------------------------------------------------===//

ParseResult TaskflowTaskOp::parse(OpAsmParser &parser, OperationState &result) {
  // Parses required task symbol name: @Task_0.
  StringAttr task_name;
  if (parser.parseSymbolName(task_name, "task_name", result.attributes)) {
    return failure();
  }

  // Parses optional ins(%arg0, %scalar : memref<?xi32>, i32).
  SmallVector<OpAsmParser::UnresolvedOperand> in_operands;
  SmallVector<Type> in_types;
  if (succeeded(parser.parseOptionalKeyword("ins"))) {
    if (parser.parseLParen() || parser.parseOperandList(in_operands) ||
        parser.parseColonTypeList(in_types) || parser.parseRParen()) {
      return failure();
    }
  }

  // Parses optional outs(%arg5 : memref<?xi32>).
  SmallVector<OpAsmParser::UnresolvedOperand> out_operands;
  SmallVector<Type> out_types;
  if (succeeded(parser.parseOptionalKeyword("outs"))) {
    if (parser.parseLParen() || parser.parseOperandList(out_operands) ||
        parser.parseColonTypeList(out_types) || parser.parseRParen()) {
      return failure();
    }
  }

  // Validates operand/type count match.
  if (in_operands.size() != in_types.size() ||
      out_operands.size() != out_types.size()) {
    return parser.emitError(parser.getCurrentLocation(),
                            "operand and type count mismatch");
  }

  // Resolves all operands in segment order: ins first, then outs.
  if (parser.resolveOperands(in_operands, in_types, parser.getCurrentLocation(),
                             result.operands) ||
      parser.resolveOperands(out_operands, out_types,
                             parser.getCurrentLocation(), result.operands)) {
    return failure();
  }

  // Parses optional attributes.
  if (parser.parseOptionalAttrDict(result.attributes)) {
    return failure();
  }

  // Parses function type: : (...) -> (...).
  FunctionType func_type;
  if (parser.parseColon() || parser.parseType(func_type)) {
    return failure();
  }

  // Validates that function input types match (ins..., outs...).
  SmallVector<Type> expected_input_types;
  expected_input_types.append(in_types.begin(), in_types.end());
  expected_input_types.append(out_types.begin(), out_types.end());
  if (func_type.getInputs() != ArrayRef<Type>(expected_input_types)) {
    return parser.emitError(parser.getCurrentLocation(),
                            "task function input types do not match operands");
  }

  // Adds result types.
  result.addTypes(func_type.getResults());

  // Parses region (terminator verification is deferred to verify() so malformed
  // or empty bodies produce a clean diagnostic instead of an assertion).
  Region *body = result.addRegion();
  if (parser.parseRegion(*body, /*args=*/{}, /*argTypes=*/{})) {
    return failure();
  }

  // Adds operand segment sizes for [inputs, outputs].
  result.addAttribute("operandSegmentSizes",
                      parser.getBuilder().getDenseI32ArrayAttr(
                          {static_cast<int32_t>(in_operands.size()),
                           static_cast<int32_t>(out_operands.size())}));
  return success();
}

void TaskflowTaskOp::print(OpAsmPrinter &printer) {
  // Prints task name.
  printer << " @" << getTaskName();

  // Prints ins(...).
  if (!getInputs().empty()) {
    printer << " ins(";
    llvm::interleaveComma(getInputs(), printer);
    printer << " : ";
    llvm::interleaveComma(getInputs().getTypes(), printer);
    printer << ")";
  }

  // Prints outs(...).
  if (!getOutputs().empty()) {
    printer << " outs(";
    llvm::interleaveComma(getOutputs(), printer);
    printer << " : ";
    llvm::interleaveComma(getOutputs().getTypes(), printer);
    printer << ")";
  }

  // Prints attributes (skip internal operandSegmentSizes and task_name).
  SmallVector<StringRef> elided_attrs = {"operandSegmentSizes", "task_name"};
  printer.printOptionalAttrDict((*this)->getAttrs(), elided_attrs);

  // Prints function type: : (ins..., outs...) -> (results...).
  printer << " : (";
  llvm::interleaveComma(
      llvm::concat<const Type>(getInputs().getTypes(), getOutputs().getTypes()),
      printer);
  printer << ") -> (";
  llvm::interleaveComma(getResults().getTypes(), printer);
  printer << ")";

  // Prints region.
  printer << " ";
  printer.printRegion(getBody(), /*printEntryBlockArgs=*/true);
}

// Checks whether the task operates at the pre-bufferized tensor level by
// inspecting outer inputs, results, and entry block arguments.
bool TaskflowTaskOp::hasTensorSemantics() {
  if (llvm::any_of(getInputs().getTypes(),
                   [](Type t) { return isa<TensorType>(t); }) ||
      llvm::any_of(getResults().getTypes(),
                   [](Type t) { return isa<TensorType>(t); })) {
    return true;
  }
  if (!getBody().empty()) {
    if (llvm::any_of(getBody().front().getArgumentTypes(),
                     [](Type t) { return isa<TensorType>(t); })) {
      return true;
    }
  }
  return false;
}

// Checks whether the task carries any post-bufferized memref buffer in
// `ins(...)` or `outs(...)`.
bool TaskflowTaskOp::hasMemRefOperands() {
  if (!getOutputs().empty()) {
    return true;
  }
  return llvm::any_of(getInputs().getTypes(),
                      [](Type t) { return isa<BaseMemRefType>(t); });
}

// Splits `ins(...)` by type: `getReadMemRefs()` extracts read physical buffers
// while `getNonMemRefInputs()` extracts scalar or tensor values.
// Example: for `ins(%buf, %scale : memref<4xf32>, f32)`, `getReadMemRefs()`
// returns `[%buf]` and `getNonMemRefInputs()` returns `[%scale]`.
SmallVector<Value> TaskflowTaskOp::getReadMemRefs() {
  SmallVector<Value> memrefs;
  for (Value v : getInputs()) {
    if (isa<BaseMemRefType>(v.getType())) {
      memrefs.push_back(v);
    }
  }
  return memrefs;
}

SmallVector<Value> TaskflowTaskOp::getNonMemRefInputs() {
  SmallVector<Value> values;
  for (Value v : getInputs()) {
    if (!isa<BaseMemRefType>(v.getType())) {
      values.push_back(v);
    }
  }
  return values;
}

// Entry block arguments always appear in this fixed order:
//   ^bb0(ins..., outs...)
// Example: if a task has 2 `ins` operands and 1 `outs` operand, then the first
// `outs` operand maps to block argument #2 (2 + 0).
BlockArgument TaskflowTaskOp::getInputBlockArg(unsigned idx) {
  return getBody().front().getArgument(idx);
}

BlockArgument TaskflowTaskOp::getOutputBlockArg(unsigned idx) {
  return getBody().front().getArgument(getInputs().size() + idx);
}

// Safely retrieves the `taskflow.yield` terminator without asserting when the
// task body is empty or lacks a terminator during diagnostics.
TaskflowYieldOp TaskflowTaskOp::getYieldOp() {
  if (getBody().empty() || !getBody().front().mightHaveTerminator()) {
    return {};
  }
  return dyn_cast<TaskflowYieldOp>(getBody().front().getTerminator());
}

// Verifies the two-level invariants of `taskflow.task`:
//   1. Task results only carry tensors or scalars, never memrefs (written
//      buffers must be passed through `outs(...)`).
//   2. A single task cannot mix pre-bufferized tensors with post-bufferized
//      memref operands.
//      Example rejected:
//        %0 = taskflow.task @Bad ins(%t : tensor<4xf32>) outs(%m : memref<4xf32>)
//   3. Entry block arguments `^bb0(...)` match `(ins..., outs...)` 1-to-1 in
//      count and type.
//   4. The `taskflow.yield` terminator matches task results in count and type.
LogicalResult TaskflowTaskOp::verify() {
  for (Type t : getResults().getTypes()) {
    if (isa<BaseMemRefType>(t)) {
      return emitOpError(
          "results must not contain memref types; use outs(...) instead");
    }
  }

  if (hasTensorSemantics() && hasMemRefOperands()) {
    return emitOpError("cannot mix tensor value semantics with memref "
                       "operands on the same task");
  }

  if (getBody().empty()) {
    return emitOpError("task body must contain a single block");
  }

  Block &entry = getBody().front();
  SmallVector<Type> expected_arg_types;
  expected_arg_types.append(getInputs().getTypes().begin(),
                            getInputs().getTypes().end());
  expected_arg_types.append(getOutputs().getTypes().begin(),
                            getOutputs().getTypes().end());

  if (entry.getNumArguments() != expected_arg_types.size()) {
    return emitOpError("entry block argument count (")
           << entry.getNumArguments() << ") does not match task operand count ("
           << expected_arg_types.size() << ")";
  }
  for (auto [idx, actual_type, expected_type] :
       llvm::enumerate(entry.getArgumentTypes(), expected_arg_types)) {
    if (actual_type != expected_type) {
      return emitOpError("entry block argument #")
             << idx << " type (" << actual_type
             << ") does not match task operand type (" << expected_type << ")";
    }
  }

  auto yield_op = getYieldOp();
  if (!yield_op) {
    return emitOpError("task body must terminate with taskflow.yield");
  }
  if (yield_op.getResults().getTypes() != getResults().getTypes()) {
    return emitOpError(
        "taskflow.yield operand types do not match task result types");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// TaskflowYieldOp
//===----------------------------------------------------------------------===//

// Output buffers are passed in-place via `outs(...)`, so `taskflow.yield` may
// only return tensor values (pre-bufferization) or scalar values.
LogicalResult TaskflowYieldOp::verify() {
  for (Type t : getResults().getTypes()) {
    if (isa<BaseMemRefType>(t)) {
      return emitOpError(
          "taskflow.yield must not yield memref types; use outs(...) instead");
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Shared MemRef Identity & Dependency Helpers
//===----------------------------------------------------------------------===//

// Peels off pass-through channels, casts, and subviews to recover the
// underlying physical storage buffer.
//
// Example:
//   %sub = memref.subview %alloc[0] [8] [1] : memref<16xf32> to ...
//   %ch  = taskflow.channel %sub : ...
//   --> returns %alloc so tasks accessing different views of %alloc still
//       recognize the shared physical buffer.
Value mlir::taskflow::resolveRootMemRef(Value value) {
  DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    if (auto channel = value.getDefiningOp<TaskflowChannelOp>()) {
      value = channel.getSource();
      continue;
    }
    if (auto cast = value.getDefiningOp<memref::CastOp>()) {
      value = cast.getSource();
      continue;
    }
    if (auto view = value.getDefiningOp<ViewLikeOpInterface>()) {
      value = view.getViewSource();
      continue;
    }
    break;
  }
  return value;
}

// Extracts direct producer -> consumer edges across tasks within a block by
// combining SSA value edges (tensor or scalar results) with program-order
// shared-buffer RAW, WAW, and sparse WAR dependencies.
//
// Example (program order on shared buffer %buf):
//   Task_0 outs(%buf)       // writes %buf
//   Task_1 ins(%buf)        // reads %buf  --> RAW edge: Task_0 -> Task_1
//   Task_2 ins(%buf)        // reads %buf  --> RAW edge: Task_0 -> Task_2
//                           //                 (Task_1 & Task_2 stay parallel)
//   Task_3 outs(%buf)       // overwrites  --> WAR edges: Task_1 -> Task_3,
//                           //                            Task_2 -> Task_3
SmallVector<std::pair<TaskflowTaskOp, TaskflowTaskOp>>
mlir::taskflow::collectBlockTaskDependencies(Block &block) {
  SetVector<std::pair<Operation *, Operation *>> unique_edges;
  DenseMap<Value, TaskflowTaskOp> latest_writer;
  DenseMap<Value, SmallVector<TaskflowTaskOp>> readers_since_write;

  auto add_edge = [&](TaskflowTaskOp producer, TaskflowTaskOp consumer) {
    if (producer && consumer && producer != consumer) {
      unique_edges.insert({producer.getOperation(), consumer.getOperation()});
    }
  };

  for (Operation &op : block) {
    auto task = dyn_cast<TaskflowTaskOp>(&op);
    if (!task) {
      continue;
    }

    // 1. Direct SSA value edges (peeling any `taskflow.channel` wrappers).
    for (Value operand : task->getOperands()) {
      Value src = operand;
      while (auto ch = src.getDefiningOp<TaskflowChannelOp>()) {
        src = ch.getSource();
      }
      if (auto producer = src.getDefiningOp<TaskflowTaskOp>()) {
        add_edge(producer, task);
      }
    }

    // 2. Normalize read and write memrefs to their underlying root buffers.
    SetVector<Value> reads, writes;
    for (Value mem : task.getReadMemRefs()) {
      reads.insert(resolveRootMemRef(mem));
    }
    for (Value mem : task.getOutputs()) {
      writes.insert(resolveRootMemRef(mem));
    }

    // Connect RAW edges from the most recent writer of each read buffer.
    for (Value mem : reads) {
      if (auto writer = latest_writer.lookup(mem)) {
        add_edge(writer, task);
      }
    }

    // Connect WAR edges from all readers since the last write; if no reader
    // intervened, connect a WAW edge directly from the previous writer.
    for (Value mem : writes) {
      auto &readers = readers_since_write[mem];
      if (!readers.empty()) {
        for (TaskflowTaskOp reader : readers) {
          add_edge(reader, task);
        }
      } else if (auto writer = latest_writer.lookup(mem)) {
        add_edge(writer, task);
      }
    }

    // Record pure readers for future WAR checks; a write advances the latest
    // writer and clears prior readers that are now ordered before this write.
    for (Value mem : reads) {
      if (!writes.contains(mem)) {
        readers_since_write[mem].push_back(task);
      }
    }
    for (Value mem : writes) {
      latest_writer[mem] = task;
      readers_since_write[mem].clear();
    }
  }

  SmallVector<std::pair<TaskflowTaskOp, TaskflowTaskOp>> result;
  result.reserve(unique_edges.size());
  for (auto [p, c] : unique_edges) {
    result.emplace_back(cast<TaskflowTaskOp>(p), cast<TaskflowTaskOp>(c));
  }
  return result;
}
