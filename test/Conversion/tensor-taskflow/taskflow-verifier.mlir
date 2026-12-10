// RUN: mlir-amoeba-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// Valid pre-bufferized tensor-level taskflow.task roundtrip.
func.func @valid_tensor_task(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %0 = taskflow.task @Add value_inputs(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
    %empty = tensor.empty() : tensor<16xf32>
    %r = linalg.add ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%empty : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield values(%r : tensor<16xf32>)
  }
  return %0 : tensor<16xf32>
}

// CHECK:      module {
// CHECK-NEXT:   func.func @valid_tensor_task(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
// CHECK-NEXT:     %value_outputs = taskflow.task @Add value_inputs(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:     ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<16xf32>):
// CHECK-NEXT:       %0 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:       %1 = linalg.add ins(%arg2, %arg3 : tensor<16xf32>, tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:       taskflow.yield values(%1 : tensor<16xf32>)
// CHECK-NEXT:     }
// CHECK-NEXT:     return %value_outputs : tensor<16xf32>
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// Memref must not appear in value_inputs.
func.func @invalid_memref_in_value_inputs(%arg0: memref<4xi32>) {
  // expected-error @below {{value_inputs must not contain memref types}}
  taskflow.task @Bad value_inputs(%arg0 : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%a: memref<4xi32>):
    taskflow.yield
  }
  return
}

// -----

// Tensor value semantics must not be mixed with memref memory-state dependencies.
func.func @invalid_mixed_tensor_and_memref(%t: tensor<4xf32>, %m: memref<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{cannot mix tensor value semantics with memref memory-state dependencies}}
  %0 = taskflow.task @Mixed will_reads(%m : memref<4xf32>) value_inputs(%t : tensor<4xf32>)
      : (memref<4xf32>, tensor<4xf32>) -> (tensor<4xf32>) {
  ^bb0(%mb: memref<4xf32>, %tb: tensor<4xf32>):
    taskflow.yield values(%tb : tensor<4xf32>)
  }
  return %0 : tensor<4xf32>
}

// -----

// Entry block arguments must match task inputs.
func.func @invalid_block_arg_mismatch(%t: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{entry block argument count (0) does not match task input count (1)}}
  %0 = taskflow.task @BadArgs value_inputs(%t : tensor<4xf32>)
      : (tensor<4xf32>) -> (tensor<4xf32>) {
    %e = tensor.empty() : tensor<4xf32>
    taskflow.yield values(%e : tensor<4xf32>)
  }
  return %0 : tensor<4xf32>
}

// -----

// Yield value types must match task value_outputs.
func.func @invalid_yield_type_mismatch(%t: tensor<4xf32>) -> tensor<8xf32> {
  // expected-error @below {{taskflow.yield values types do not match task value_outputs result types}}
  %0 = taskflow.task @BadYield value_inputs(%t : tensor<4xf32>)
      : (tensor<4xf32>) -> (tensor<8xf32>) {
  ^bb0(%a: tensor<4xf32>):
    taskflow.yield values(%a : tensor<4xf32>)
  }
  return %0 : tensor<8xf32>
}

// -----

// Task body lacking a taskflow.yield terminator must emit an error cleanly.
func.func @invalid_missing_yield(%t: tensor<4xf32>) {
  // expected-error @below {{task body must terminate with taskflow.yield}}
  taskflow.task @NoYield value_inputs(%t : tensor<4xf32>)
      : (tensor<4xf32>) -> () {
  ^bb0(%a: tensor<4xf32>):
    %c = arith.constant 0 : i32
  }
  return
}
