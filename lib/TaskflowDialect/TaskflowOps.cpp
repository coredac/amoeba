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
  StringAttr task_name;
  if (succeeded(parser.parseOptionalSymbolName(task_name))) {
    result.addAttribute("task_name", task_name);
  }

  // Parses optional ins(%a, %b : type1, type2).
  SmallVector<OpAsmParser::UnresolvedOperand> in_operands;
  SmallVector<Type> in_types;
  if (succeeded(parser.parseOptionalKeyword("ins"))) {
    if (parser.parseLParen() || parser.parseOperandList(in_operands) ||
        parser.parseColonTypeList(in_types) || parser.parseRParen()) {
      return failure();
    }
  }

  // Parses optional outs(%c : memref<...>).
  SmallVector<OpAsmParser::UnresolvedOperand> out_operands;
  SmallVector<Type> out_types;
  if (succeeded(parser.parseOptionalKeyword("outs"))) {
    if (parser.parseLParen() || parser.parseOperandList(out_operands) ||
        parser.parseColonTypeList(out_types) || parser.parseRParen()) {
      return failure();
    }
  }

  if (in_operands.size() != in_types.size() ||
      out_operands.size() != out_types.size()) {
    return parser.emitError(parser.getCurrentLocation(),
                            "operand and type count mismatch");
  }

  if (parser.resolveOperands(in_operands, in_types, parser.getCurrentLocation(),
                             result.operands) ||
      parser.resolveOperands(out_operands, out_types,
                             parser.getCurrentLocation(), result.operands)) {
    return failure();
  }

  if (parser.parseOptionalAttrDict(result.attributes)) {
    return failure();
  }

  FunctionType func_type;
  if (parser.parseColon() || parser.parseType(func_type)) {
    return failure();
  }

  SmallVector<Type> expected_input_types;
  expected_input_types.append(in_types.begin(), in_types.end());
  expected_input_types.append(out_types.begin(), out_types.end());
  if (func_type.getInputs() != ArrayRef<Type>(expected_input_types)) {
    return parser.emitError(parser.getCurrentLocation(),
                            "task function input types do not match operands");
  }

  result.addTypes(func_type.getResults());

  Region *body = result.addRegion();
  if (parser.parseRegion(*body, /*args=*/{}, /*argTypes=*/{})) {
    return failure();
  }

  result.addAttribute("operandSegmentSizes",
                      parser.getBuilder().getDenseI32ArrayAttr(
                          {static_cast<int32_t>(in_operands.size()),
                           static_cast<int32_t>(out_operands.size())}));
  return success();
}

void TaskflowTaskOp::print(OpAsmPrinter &printer) {
  printer << " @" << getTaskName();

  if (!getInputs().empty()) {
    printer << " ins(";
    llvm::interleaveComma(getInputs(), printer);
    printer << " : ";
    llvm::interleaveComma(getInputs().getTypes(), printer);
    printer << ")";
  }

  if (!getOutputs().empty()) {
    printer << " outs(";
    llvm::interleaveComma(getOutputs(), printer);
    printer << " : ";
    llvm::interleaveComma(getOutputs().getTypes(), printer);
    printer << ")";
  }

  SmallVector<StringRef> elided_attrs = {"operandSegmentSizes", "task_name"};
  printer.printOptionalAttrDict((*this)->getAttrs(), elided_attrs);

  printer << " : (";
  llvm::interleaveComma(
      llvm::concat<const Type>(getInputs().getTypes(), getOutputs().getTypes()),
      printer);
  printer << ") -> (";
  llvm::interleaveComma(getResults().getTypes(), printer);
  printer << ") ";
  printer.printRegion(getBody(), /*printEntryBlockArgs=*/true);
}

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

bool TaskflowTaskOp::hasMemRefOperands() {
  if (!getOutputs().empty()) {
    return true;
  }
  return llvm::any_of(getInputs().getTypes(),
                      [](Type t) { return isa<BaseMemRefType>(t); });
}

SmallVector<Value> TaskflowTaskOp::getReadMemRefs() {
  SmallVector<Value> memrefs;
  for (Value v : getInputs()) {
    if (isa<BaseMemRefType>(v.getType())) {
      memrefs.push_back(v);
    }
  }
  return memrefs;
}

OperandRange TaskflowTaskOp::getValueInputs() {
  unsigned start = 0;
  OperandRange inputs = getInputs();
  while (start < inputs.size() && isa<BaseMemRefType>(inputs[start].getType())) {
    ++start;
  }
  return inputs.drop_front(start);
}

BlockArgument TaskflowTaskOp::getInputBlockArg(unsigned idx) {
  return getBody().front().getArgument(idx);
}

// Entry block arguments always appear as `^bb0(ins..., outs...)`.
BlockArgument TaskflowTaskOp::getOutputBlockArg(unsigned idx) {
  return getBody().front().getArgument(getInputs().size() + idx);
}

TaskflowYieldOp TaskflowTaskOp::getYieldOp() {
  if (getBody().empty() || !getBody().front().mightHaveTerminator()) {
    return {};
  }
  return dyn_cast<TaskflowYieldOp>(getBody().front().getTerminator());
}

// Verifies the two-level invariants of `taskflow.task`:
//   1. Task results only carry tensors or scalars, never memrefs (output
//      buffers must be passed through `outs(...)`).
//   2. A single task cannot mix tensor value edges with memref buffer operands.
//   3. Entry block arguments match `(ins..., outs...)` 1-to-1 in count/type.
//   4. `taskflow.yield` operands match task results in count and type.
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

// Peels off pass-through channels, casts, and views to find the underlying
// physical storage buffer.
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

// Extracts direct producer -> consumer edges across tasks in `block` from both
// SSA value edges (tensor/scalar results) and program-order shared-buffer
// RAW, WAW, and sparse WAR dependencies.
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

    // 1. SSA value dependencies (skipping `taskflow.channel` wrappers).
    for (Value operand : task->getOperands()) {
      Value src = operand;
      while (auto ch = src.getDefiningOp<TaskflowChannelOp>()) {
        src = ch.getSource();
      }
      if (auto producer = src.getDefiningOp<TaskflowTaskOp>()) {
        add_edge(producer, task);
      }
    }

    // 2. Shared-memref RAW, WAR, and WAW ordering in program order.
    SetVector<Value> reads, writes;
    for (Value mem : task.getReadMemRefs()) {
      reads.insert(resolveRootMemRef(mem));
    }
    for (Value mem : task.getOutputs()) {
      writes.insert(resolveRootMemRef(mem));
    }

    for (Value mem : reads) {
      if (auto writer = latest_writer.lookup(mem)) {
        add_edge(writer, task);
      }
    }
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
