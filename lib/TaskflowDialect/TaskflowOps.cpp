#include "TaskflowDialect/TaskflowOps.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include <cstddef>

using namespace mlir;
using namespace mlir::taskflow;

//===----------------------------------------------------------------------===//
// TaskflowTaskOp
//===----------------------------------------------------------------------===//

ParseResult TaskflowTaskOp::parse(OpAsmParser &parser, OperationState &result) {
  // Parses optional task name: @Task_0.
  StringAttr task_name;
  if (succeeded(parser.parseOptionalSymbolName(task_name))) {
    result.addAttribute("task_name", task_name);
  }

  // Parses will_reads(%arg0, %arg1 : memref<?xi32>, memref<?xi32>).
  SmallVector<OpAsmParser::UnresolvedOperand> read_operands;
  SmallVector<Type> read_types;
  if (succeeded(parser.parseOptionalKeyword("will_reads"))) {
    if (parser.parseLParen() || parser.parseOperandList(read_operands) ||
        parser.parseColonTypeList(read_types) || parser.parseRParen()) {
      return failure();
    }
  }

  // Parses will_writes(%arg5 : memref<?xi32>).
  SmallVector<OpAsmParser::UnresolvedOperand> write_operands;
  SmallVector<Type> write_types;
  if (succeeded(parser.parseOptionalKeyword("will_writes"))) {
    if (parser.parseLParen() || parser.parseOperandList(write_operands) ||
        parser.parseColonTypeList(write_types) || parser.parseRParen()) {
      return failure();
    }
  }

  // Parses value_inputs: value_inputs(%scalar : i32).
  SmallVector<OpAsmParser::UnresolvedOperand> value_operands;
  SmallVector<Type> value_types;
  if (succeeded(parser.parseOptionalKeyword("value_inputs"))) {
    if (parser.parseLParen() || parser.parseOperandList(value_operands) ||
        parser.parseColonTypeList(value_types) || parser.parseRParen()) {
      return failure();
    }
  }

  // Parses original memrefs with explicit types:
  // [original_read_memrefs(%arg0, %arg1 : type1, type2),
  // original_write_memrefs(%arg5 : type3)].
  SmallVector<OpAsmParser::UnresolvedOperand> original_read_operands;
  SmallVector<Type> original_read_types;
  SmallVector<OpAsmParser::UnresolvedOperand> original_write_operands;
  SmallVector<Type> original_write_types;

  if (succeeded(parser.parseOptionalLSquare())) {
    // original_read_memrefs with types.
    if (succeeded(parser.parseOptionalKeyword("original_read_memrefs"))) {
      if (parser.parseLParen() ||
          parser.parseOperandList(original_read_operands) ||
          parser.parseColonTypeList(original_read_types) ||
          parser.parseRParen()) {
        return failure();
      }
    }

    // optional comma.
    (void)parser.parseOptionalComma();

    // original_write_memrefs with types.
    if (succeeded(parser.parseOptionalKeyword("original_write_memrefs"))) {
      if (parser.parseLParen() ||
          parser.parseOperandList(original_write_operands) ||
          parser.parseColonTypeList(original_write_types) ||
          parser.parseRParen()) {
        return failure();
      }
    }

    if (parser.parseRSquare()) {
      return failure();
    }
  }

  // Validates operand/type count match.
  if (read_operands.size() != read_types.size() ||
      write_operands.size() != write_types.size() ||
      value_operands.size() != value_types.size() ||
      original_read_operands.size() != original_read_types.size() ||
      original_write_operands.size() != original_write_types.size()) {
    return parser.emitError(parser.getCurrentLocation(),
                            "operand and type count mismatch");
  }

  // Resolves all operands.
  if (parser.resolveOperands(read_operands, read_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(write_operands, write_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(value_operands, value_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(original_read_operands, original_read_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(original_write_operands, original_write_types,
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

  // Validates function input types against parsed operands.
  SmallVector<Type> expected_input_types;
  expected_input_types.append(read_types.begin(), read_types.end());
  expected_input_types.append(write_types.begin(), write_types.end());
  expected_input_types.append(value_types.begin(), value_types.end());
  if (func_type.getInputs() != ArrayRef<Type>(expected_input_types)) {
    return parser.emitError(parser.getCurrentLocation(),
                            "task function input types do not match operands");
  }

  // Adds result types.
  result.addTypes(func_type.getResults());

  // Parses region.
  Region *body = result.addRegion();
  if (parser.parseRegion(*body, /*args=*/{}, /*argTypes=*/{})) {
    return failure();
  }

  // Adds operand segment sizes.
  result.addAttribute(
      "operandSegmentSizes",
      parser.getBuilder().getDenseI32ArrayAttr(
          {static_cast<int32_t>(read_operands.size()),
           static_cast<int32_t>(write_operands.size()),
           static_cast<int32_t>(value_operands.size()),
           static_cast<int32_t>(original_read_operands.size()),
           static_cast<int32_t>(original_write_operands.size())}));

  // Adds result segment sizes. Read/write outputs are inferred from the
  // terminator, because multiple will_writes states may map to a single
  // done_writes state.
  size_t num_read_outputs = 0;
  size_t num_write_outputs = 0;
  if (!body->empty() && body->front().mightHaveTerminator()) {
    if (auto yield_op =
            dyn_cast<TaskflowYieldOp>(body->front().getTerminator())) {
      num_read_outputs = yield_op.getDoneReads().size();
      num_write_outputs = yield_op.getDoneWrites().size();
    }
  }

  size_t num_value_outputs = 0;
  size_t total_memref_results = 0;
  for (Type t : func_type.getResults()) {
    if (isa<BaseMemRefType>(t)) {
      total_memref_results++;
    } else {
      num_value_outputs++;
    }
  }
  if (total_memref_results != num_read_outputs + num_write_outputs) {
    return parser.emitError(parser.getCurrentLocation(),
                            "taskflow.yield memref result count does not "
                            "match task function result type");
  }
  result.addAttribute("resultSegmentSizes",
                      parser.getBuilder().getDenseI32ArrayAttr(
                          {static_cast<int32_t>(num_read_outputs),
                           static_cast<int32_t>(num_write_outputs),
                           static_cast<int32_t>(num_value_outputs)}));

  return success();
}

void TaskflowTaskOp::print(OpAsmPrinter &printer) {
  // Prints task name.
  printer << " @" << getTaskName();

  // Prints will_reads.
  if (!getWillReads().empty()) {
    printer << " will_reads(";
    llvm::interleaveComma(getWillReads(), printer);
    printer << " : ";
    llvm::interleaveComma(getWillReads().getTypes(), printer);
    printer << ")";
  }

  // Prints will_writes.
  if (!getWillWrites().empty()) {
    printer << " will_writes(";
    llvm::interleaveComma(getWillWrites(), printer);
    printer << " : ";
    llvm::interleaveComma(getWillWrites().getTypes(), printer);
    printer << ")";
  }

  // Prints value_inputs.
  if (!getValueInputs().empty()) {
    printer << " value_inputs(";
    llvm::interleaveComma(getValueInputs(), printer);
    printer << " : ";
    llvm::interleaveComma(getValueInputs().getTypes(), printer);
    printer << ")";
  }

  // Prints original memrefs with types.
  if (!getOriginalReadMemrefs().empty() || !getOriginalWriteMemrefs().empty()) {
    printer << " [";

    if (!getOriginalReadMemrefs().empty()) {
      printer << "original_read_memrefs(";
      llvm::interleaveComma(getOriginalReadMemrefs(), printer);
      printer << " : ";
      llvm::interleaveComma(getOriginalReadMemrefs().getTypes(), printer);
      printer << ")";
    }

    if (!getOriginalReadMemrefs().empty() &&
        !getOriginalWriteMemrefs().empty()) {
      printer << ", ";
    }

    if (!getOriginalWriteMemrefs().empty()) {
      printer << "original_write_memrefs(";
      llvm::interleaveComma(getOriginalWriteMemrefs(), printer);
      printer << " : ";
      llvm::interleaveComma(getOriginalWriteMemrefs().getTypes(), printer);
      printer << ")";
    }

    printer << "]";
  }

  // Prints attributes (skip operandSegmentSizes, resultSegmentSizes,
  // task_name).
  SmallVector<StringRef> elidedAttrs = {"operandSegmentSizes",
                                        "resultSegmentSizes", "task_name"};
  printer.printOptionalAttrDict((*this)->getAttrs(), elidedAttrs);

  // Prints function type.
  printer << " : (";
  llvm::interleaveComma(
      llvm::concat<const Type>(getWillReads().getTypes(),
                               getWillWrites().getTypes(),
                               getValueInputs().getTypes()),
      printer);
  printer << ") -> (";
  llvm::interleaveComma(
      llvm::concat<const Type>(getDoneReads().getTypes(),
                               getDoneWrites().getTypes(),
                               getValueOutputs().getTypes()),
      printer);
  printer << ")";

  // Prints region.
  printer << " ";
  printer.printRegion(getBody(), /*printEntryBlockArgs=*/true);
}

bool TaskflowTaskOp::hasTensorSemantics() {
  if (llvm::any_of(getValueInputs().getTypes(),
                   [](Type t) { return isa<TensorType>(t); }) ||
      llvm::any_of(getValueOutputs().getTypes(),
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

bool TaskflowTaskOp::hasMemRefDependencies() {
  return !getWillReads().empty() || !getWillWrites().empty() ||
         !getDoneReads().empty() || !getDoneWrites().empty() ||
         !getOriginalReadMemrefs().empty() ||
         !getOriginalWriteMemrefs().empty();
}

// Entry block arguments always appear in this fixed order:
//   ^bb0(will_reads..., will_writes..., value_inputs...)
// Example: if a task has 2 `will_reads` and 1 `will_writes`, then
// `value_inputs[0]` maps to block argument #3 (2 + 1 + 0).
BlockArgument TaskflowTaskOp::getValueInputBlockArg(unsigned idx) {
  unsigned offset = getWillReads().size() + getWillWrites().size();
  return getBody().front().getArgument(offset + idx);
}

TaskflowYieldOp TaskflowTaskOp::getYieldOp() {
  if (getBody().empty() || !getBody().front().mightHaveTerminator()) {
    return {};
  }
  return dyn_cast<TaskflowYieldOp>(getBody().front().getTerminator());
}

// Verifies the core invariants of `taskflow.task`:
//   1. `value_inputs` / `value_outputs` only carry tensors or scalars, never
//      memrefs (memrefs must go through `will_reads` / `will_writes` /
//      `done_reads` / `done_writes`).
//   2. A single task cannot mix pre-bufferized tensors and post-bufferized
//      memref dependencies.
//      Example rejected:
//        taskflow.task @Bad will_reads(%m : memref<4xf32>)
//                           value_inputs(%t : tensor<4xf32>) ...
//   3. The `^bb0(...)` entry block arguments match
//      `(will_reads..., will_writes..., value_inputs...)` in count and type.
//   4. The `taskflow.yield` terminator matches `(done_reads, done_writes,
//      value_outputs)` in count and type.
LogicalResult TaskflowTaskOp::verify() {
  for (Type t : getValueInputs().getTypes()) {
    if (isa<BaseMemRefType>(t)) {
      return emitOpError("value_inputs must not contain memref types; use "
                         "will_reads or will_writes instead");
    }
  }
  for (Type t : getValueOutputs().getTypes()) {
    if (isa<BaseMemRefType>(t)) {
      return emitOpError("value_outputs must not contain memref types; use "
                         "done_reads or done_writes instead");
    }
  }

  if (hasTensorSemantics() && hasMemRefDependencies()) {
    return emitOpError("cannot mix tensor value semantics with memref "
                       "memory-state dependencies on the same task");
  }

  if (getBody().empty()) {
    return emitOpError("task body must contain a single block");
  }

  Block &entry = getBody().front();
  SmallVector<Type> expected_arg_types;
  expected_arg_types.append(getWillReads().getTypes().begin(),
                            getWillReads().getTypes().end());
  expected_arg_types.append(getWillWrites().getTypes().begin(),
                            getWillWrites().getTypes().end());
  expected_arg_types.append(getValueInputs().getTypes().begin(),
                            getValueInputs().getTypes().end());

  if (entry.getNumArguments() != expected_arg_types.size()) {
    return emitOpError("entry block argument count (")
           << entry.getNumArguments()
           << ") does not match task input count (" << expected_arg_types.size()
           << ")";
  }
  for (auto [idx, actual_type, expected_type] :
       llvm::enumerate(entry.getArgumentTypes(), expected_arg_types)) {
    if (actual_type != expected_type) {
      return emitOpError("entry block argument #")
             << idx << " type (" << actual_type
             << ") does not match task input type (" << expected_type << ")";
    }
  }

  auto yield_op = getYieldOp();
  if (!yield_op) {
    return emitOpError("task body must terminate with taskflow.yield");
  }

  if (yield_op.getDoneReads().getTypes() != getDoneReads().getTypes()) {
    return emitOpError("taskflow.yield done_reads types do not match task "
                       "done_reads result types");
  }
  if (yield_op.getDoneWrites().getTypes() != getDoneWrites().getTypes()) {
    return emitOpError("taskflow.yield done_writes types do not match task "
                       "done_writes result types");
  }
  if (yield_op.getValueResults().getTypes() != getValueOutputs().getTypes()) {
    return emitOpError("taskflow.yield values types do not match task "
                       "value_outputs result types");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// TaskflowYieldOp
//===----------------------------------------------------------------------===//

ParseResult TaskflowYieldOp::parse(OpAsmParser &parser,
                                   OperationState &result) {
  SmallVector<OpAsmParser::UnresolvedOperand> read_operands;
  SmallVector<Type> read_types;
  SmallVector<OpAsmParser::UnresolvedOperand> write_operands;
  SmallVector<Type> write_types;
  SmallVector<OpAsmParser::UnresolvedOperand> value_operands;
  SmallVector<Type> value_types;

  // Parses done_reads (WAR dependency passthrough).
  if (succeeded(parser.parseOptionalKeyword("done_reads"))) {
    if (parser.parseLParen() || parser.parseOperandList(read_operands) ||
        parser.parseColonTypeList(read_types) || parser.parseRParen()) {
      return failure();
    }
  }

  // Parses done_writes.
  if (succeeded(parser.parseOptionalKeyword("done_writes"))) {
    if (parser.parseLParen() || parser.parseOperandList(write_operands) ||
        parser.parseColonTypeList(write_types) || parser.parseRParen()) {
      return failure();
    }
  }

  // Parses values.
  if (succeeded(parser.parseOptionalKeyword("values"))) {
    if (parser.parseLParen() || parser.parseOperandList(value_operands) ||
        parser.parseColonTypeList(value_types) || parser.parseRParen()) {
      return failure();
    }
  }

  if (read_operands.size() != read_types.size() ||
      write_operands.size() != write_types.size() ||
      value_operands.size() != value_types.size()) {
    return parser.emitError(parser.getCurrentLocation(),
                            "operand and type count mismatch");
  }

  if (parser.resolveOperands(read_operands, read_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(write_operands, write_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(value_operands, value_types,
                             parser.getCurrentLocation(), result.operands)) {
    return failure();
  }

  result.addAttribute("operandSegmentSizes",
                      parser.getBuilder().getDenseI32ArrayAttr(
                          {static_cast<int32_t>(read_operands.size()),
                           static_cast<int32_t>(write_operands.size()),
                           static_cast<int32_t>(value_operands.size())}));

  return success();
}

void TaskflowYieldOp::print(OpAsmPrinter &printer) {
  if (!getDoneReads().empty()) {
    printer << " done_reads(";
    llvm::interleaveComma(getDoneReads(), printer);
    printer << " : ";
    llvm::interleaveComma(getDoneReads().getTypes(), printer);
    printer << ")";
  }

  if (!getDoneWrites().empty()) {
    printer << " done_writes(";
    llvm::interleaveComma(getDoneWrites(), printer);
    printer << " : ";
    llvm::interleaveComma(getDoneWrites().getTypes(), printer);
    printer << ")";
  }

  if (!getValueResults().empty()) {
    printer << " values(";
    llvm::interleaveComma(getValueResults(), printer);
    printer << " : ";
    llvm::interleaveComma(getValueResults().getTypes(), printer);
    printer << ")";
  }
}

LogicalResult TaskflowYieldOp::verify() {
  for (Type t : getValueResults().getTypes()) {
    if (isa<BaseMemRefType>(t)) {
      return emitOpError("values must not contain memref types; use "
                         "done_reads or done_writes instead");
    }
  }
  return success();
}
