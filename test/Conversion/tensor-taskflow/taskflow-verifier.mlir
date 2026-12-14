// RUN: mlir-amoeba-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// Valid pre-bufferized tensor-level taskflow.task roundtrip.
func.func @valid_tensor_task(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %0 = taskflow.task @Add ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
    %empty = tensor.empty() : tensor<16xf32>
    %r = linalg.add ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%empty : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// CHECK:      module {
// CHECK-NEXT:   func.func @valid_tensor_task(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
// CHECK-NEXT:     %0 = taskflow.task @Add ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:     ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<16xf32>):
// CHECK-NEXT:       %1 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:       %2 = linalg.add ins(%arg2, %arg3 : tensor<16xf32>, tensor<16xf32>) outs(%1 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:       taskflow.yield %2 : tensor<16xf32>
// CHECK-NEXT:     }
// CHECK-NEXT:     return %0 : tensor<16xf32>
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// Valid post-bufferized memref-level taskflow.task roundtrip (void and scalar-returning).
func.func @valid_memref_task(%in: memref<4xi32>, %rw: memref<4xi32>, %val: i32) -> i32 {
  taskflow.task @StoreTask ins(%in, %val : memref<4xi32>, i32) outs(%rw : memref<4xi32>)
      : (memref<4xi32>, i32, memref<4xi32>) -> () {
  ^bb0(%a: memref<4xi32>, %v: i32, %b: memref<4xi32>):
    affine.for %i = 0 to 4 {
      %x = affine.load %a[%i] : memref<4xi32>
      %y = arith.addi %x, %v : i32
      affine.store %y, %b[%i] : memref<4xi32>
    }
    taskflow.yield
  }
  %res = taskflow.task @ReadModifyWriteScalar ins(%rw, %val : memref<4xi32>, i32) outs(%rw : memref<4xi32>)
      : (memref<4xi32>, i32, memref<4xi32>) -> (i32) {
  ^bb0(%r: memref<4xi32>, %v: i32, %w: memref<4xi32>):
    %0 = affine.load %w[0] : memref<4xi32>
    %1 = arith.addi %0, %v : i32
    affine.store %1, %w[0] : memref<4xi32>
    taskflow.yield %1 : i32
  }
  return %res : i32
}

// CHECK:      module {
// CHECK-NEXT:   func.func @valid_memref_task(%arg0: memref<4xi32>, %arg1: memref<4xi32>, %arg2: i32) -> i32 {
// CHECK-NEXT:     taskflow.task @StoreTask ins(%arg0, %arg2 : memref<4xi32>, i32) outs(%arg1 : memref<4xi32>) : (memref<4xi32>, i32, memref<4xi32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<4xi32>, %arg4: i32, %arg5: memref<4xi32>):
// CHECK-NEXT:       affine.for %arg6 = 0 to 4 {
// CHECK-NEXT:         %1 = affine.load %arg3[%arg6] : memref<4xi32>
// CHECK-NEXT:         %2 = arith.addi %1, %arg4 : i32
// CHECK-NEXT:         affine.store %2, %arg5[%arg6] : memref<4xi32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %0 = taskflow.task @ReadModifyWriteScalar ins(%arg1, %arg2 : memref<4xi32>, i32) outs(%arg1 : memref<4xi32>) : (memref<4xi32>, i32, memref<4xi32>) -> (i32) {
// CHECK-NEXT:     ^bb0(%arg3: memref<4xi32>, %arg4: i32, %arg5: memref<4xi32>):
// CHECK-NEXT:       %1 = affine.load %arg5[0] : memref<4xi32>
// CHECK-NEXT:       %2 = arith.addi %1, %arg4 : i32
// CHECK-NEXT:       affine.store %2, %arg5[0] : memref<4xi32>
// CHECK-NEXT:       taskflow.yield %2 : i32
// CHECK-NEXT:     }
// CHECK-NEXT:     return %0 : i32
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// Missing @TaskName symbol must emit a parse error instead of crashing.
func.func @invalid_missing_task_name(%t: tensor<4xf32>) {
  // expected-error @below {{custom op 'taskflow.task' expected valid '@'-identifier for symbol name}}
  taskflow.task ins(%t : tensor<4xf32>) : (tensor<4xf32>) -> () {
  ^bb0(%a: tensor<4xf32>):
    taskflow.yield
  }
  return
}

// -----

// Memref must not appear in task results.
func.func @invalid_memref_result(%arg0: memref<4xi32>) {
  // expected-error @below {{results must not contain memref types; use outs(...) instead}}
  %0 = taskflow.task @Bad ins(%arg0 : memref<4xi32>) : (memref<4xi32>) -> (memref<4xi32>) {
  ^bb0(%a: memref<4xi32>):
    taskflow.yield %a : memref<4xi32>
  }
  return
}

// -----

// Tensor value semantics must not be mixed with memref operands.
func.func @invalid_mixed_tensor_and_memref(%t: tensor<4xf32>, %m: memref<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{cannot mix tensor value semantics with memref operands on the same task}}
  %0 = taskflow.task @Mixed ins(%t : tensor<4xf32>) outs(%m : memref<4xf32>)
      : (tensor<4xf32>, memref<4xf32>) -> (tensor<4xf32>) {
  ^bb0(%tb: tensor<4xf32>, %mb: memref<4xf32>):
    taskflow.yield %tb : tensor<4xf32>
  }
  return %0 : tensor<4xf32>
}

// -----

// Entry block arguments must match task inputs and outputs.
func.func @invalid_block_arg_mismatch(%t: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{entry block argument count (0) does not match task operand count (1)}}
  %0 = taskflow.task @BadArgs ins(%t : tensor<4xf32>)
      : (tensor<4xf32>) -> (tensor<4xf32>) {
    %e = tensor.empty() : tensor<4xf32>
    taskflow.yield %e : tensor<4xf32>
  }
  return %0 : tensor<4xf32>
}

// -----

// Yield operand types must match task result types.
func.func @invalid_yield_type_mismatch(%t: tensor<4xf32>) -> tensor<8xf32> {
  // expected-error @below {{taskflow.yield operand types do not match task result types}}
  %0 = taskflow.task @BadYield ins(%t : tensor<4xf32>)
      : (tensor<4xf32>) -> (tensor<8xf32>) {
  ^bb0(%a: tensor<4xf32>):
    taskflow.yield %a : tensor<4xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

// Task body lacking a taskflow.yield terminator must emit an error cleanly.
func.func @invalid_missing_yield(%t: tensor<4xf32>) {
  // expected-error @below {{task body must terminate with taskflow.yield}}
  taskflow.task @NoYield ins(%t : tensor<4xf32>)
      : (tensor<4xf32>) -> () {
  ^bb0(%a: tensor<4xf32>):
    %c = arith.constant 0 : i32
  }
  return
}
