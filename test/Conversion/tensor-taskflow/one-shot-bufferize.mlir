// RUN: mlir-amoeba-opt --one-shot-bufferize='bufferize-function-boundaries=1 function-boundary-type-conversion=identity-layout-map' %s -o %t.buf.mlir
// RUN: FileCheck %s --input-file=%t.buf.mlir
// RUN: mlir-amoeba-opt --tensor-taskflow-bufferization --convert-linalg-to-affine-loops %s -o %t.affine.mlir
// RUN: FileCheck %s --input-file=%t.affine.mlir --check-prefix=AFFINE

// 1. Single tensor task with inner tensor.empty -> hoisted memref.alloc + ins/outs.
// CHECK-LABEL: func.func @single_add(%arg0: memref<16xf32>, %arg1: memref<16xf32>) -> memref<16xf32> {
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       linalg.add ins(%arg2, %arg3 : memref<16xf32>, memref<16xf32>) outs(%arg4 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc : memref<16xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @single_add(%arg0: memref<16xf32>, %arg1: memref<16xf32>) -> memref<16xf32> {
// AFFINE-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// AFFINE-NEXT:     taskflow.task @Task_0 ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// AFFINE-NEXT:       affine.for %arg5 = 0 to 16 {
// AFFINE-NEXT:         %0 = affine.load %arg2[%arg5] : memref<16xf32>
// AFFINE-NEXT:         %1 = affine.load %arg3[%arg5] : memref<16xf32>
// AFFINE-NEXT:         %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:         affine.store %2, %arg4[%arg5] : memref<16xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc : memref<16xf32>
// AFFINE-NEXT:   }
func.func @single_add(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %0 = taskflow.task @Task_0 ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
    %empty = tensor.empty() : tensor<16xf32>
    %r = linalg.add ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%empty : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// 2. Producer-consumer RAW chain: Task_0 -> Task_1 via shared physical buffer.
// CHECK-LABEL: func.func @raw_chain(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) -> memref<16xf32> {
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// CHECK-NEXT:       linalg.add ins(%arg3, %arg4 : memref<16xf32>, memref<16xf32>) outs(%arg5 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc, %arg2 : memref<16xf32>, memref<16xf32>) outs(%alloc_0 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// CHECK-NEXT:       linalg.mul ins(%arg3, %arg4 : memref<16xf32>, memref<16xf32>) outs(%arg5 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0 : memref<16xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @raw_chain(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) -> memref<16xf32> {
// AFFINE-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// AFFINE-NEXT:     taskflow.task @Task_0 ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// AFFINE-NEXT:       affine.for %arg6 = 0 to 16 {
// AFFINE-NEXT:         %0 = affine.load %arg3[%arg6] : memref<16xf32>
// AFFINE-NEXT:         %1 = affine.load %arg4[%arg6] : memref<16xf32>
// AFFINE-NEXT:         %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:         affine.store %2, %arg5[%arg6] : memref<16xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// AFFINE-NEXT:     taskflow.task @Task_1 ins(%alloc, %arg2 : memref<16xf32>, memref<16xf32>) outs(%alloc_0 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// AFFINE-NEXT:       affine.for %arg6 = 0 to 16 {
// AFFINE-NEXT:         %0 = affine.load %arg3[%arg6] : memref<16xf32>
// AFFINE-NEXT:         %1 = affine.load %arg4[%arg6] : memref<16xf32>
// AFFINE-NEXT:         %2 = arith.mulf %0, %1 : f32
// AFFINE-NEXT:         affine.store %2, %arg5[%arg6] : memref<16xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc_0 : memref<16xf32>
// AFFINE-NEXT:   }
func.func @raw_chain(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> tensor<16xf32> {
  %0 = taskflow.task @Task_0 ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.add ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%e : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  %1 = taskflow.task @Task_1 ins(%0, %arg2 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.mul ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%e : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  return %1 : tensor<16xf32>
}

// 3. In-place accumulation (fill -> matmul) reuses the same buffer with no extra copy.
// CHECK-LABEL: func.func @inplace_fill_matmul(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> memref<4x4xf32> {
// CHECK-NEXT:     %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Fill ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Matmul ins(%arg0, %arg1, %alloc : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:       linalg.matmul ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc : memref<4x4xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @inplace_fill_matmul(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> memref<4x4xf32> {
// AFFINE-NEXT:     %cst = arith.constant 0.000000e+00 : f32
// AFFINE-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// AFFINE-NEXT:     taskflow.task @Fill ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// AFFINE-NEXT:       affine.for %arg4 = 0 to 4 {
// AFFINE-NEXT:         affine.for %arg5 = 0 to 4 {
// AFFINE-NEXT:           affine.store %arg2, %arg3[%arg4, %arg5] : memref<4x4xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     taskflow.task @Matmul ins(%arg0, %arg1, %alloc : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// AFFINE-NEXT:       affine.for %arg6 = 0 to 4 {
// AFFINE-NEXT:         affine.for %arg7 = 0 to 4 {
// AFFINE-NEXT:           affine.for %arg8 = 0 to 4 {
// AFFINE-NEXT:             %0 = affine.load %arg2[%arg6, %arg8] : memref<4x4xf32>
// AFFINE-NEXT:             %1 = affine.load %arg3[%arg8, %arg7] : memref<4x4xf32>
// AFFINE-NEXT:             %2 = affine.load %arg5[%arg6, %arg7] : memref<4x4xf32>
// AFFINE-NEXT:             %3 = arith.mulf %0, %1 : f32
// AFFINE-NEXT:             %4 = arith.addf %2, %3 : f32
// AFFINE-NEXT:             affine.store %4, %arg5[%arg6, %arg7] : memref<4x4xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc : memref<4x4xf32>
// AFFINE-NEXT:   }
func.func @inplace_fill_matmul(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = taskflow.task @Fill ins(%cst : f32) : (f32) -> (tensor<4x4xf32>) {
  ^bb0(%zero: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.fill ins(%zero : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %1 = taskflow.task @Matmul ins(%arg0, %arg1, %0 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %c: tensor<4x4xf32>):
    %r = linalg.matmul ins(%a, %b : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  return %1 : tensor<4x4xf32>
}

// 4. Independent readers of the same tensor share %arg0 in ins(...) without serializing each other.
// CHECK-LABEL: func.func @independent_readers(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) -> (memref<16xf32>, memref<16xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Read0 ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// CHECK-NEXT:       linalg.add ins(%arg3, %arg4 : memref<16xf32>, memref<16xf32>) outs(%arg5 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Read1 ins(%arg0, %arg2 : memref<16xf32>, memref<16xf32>) outs(%alloc_0 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// CHECK-NEXT:       linalg.mul ins(%arg3, %arg4 : memref<16xf32>, memref<16xf32>) outs(%arg5 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc, %alloc_0 : memref<16xf32>, memref<16xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @independent_readers(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) -> (memref<16xf32>, memref<16xf32>) {
// AFFINE-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// AFFINE-NEXT:     taskflow.task @Read0 ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// AFFINE-NEXT:       affine.for %arg6 = 0 to 16 {
// AFFINE-NEXT:         %0 = affine.load %arg3[%arg6] : memref<16xf32>
// AFFINE-NEXT:         %1 = affine.load %arg4[%arg6] : memref<16xf32>
// AFFINE-NEXT:         %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:         affine.store %2, %arg5[%arg6] : memref<16xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// AFFINE-NEXT:     taskflow.task @Read1 ins(%arg0, %arg2 : memref<16xf32>, memref<16xf32>) outs(%alloc_0 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// AFFINE-NEXT:       affine.for %arg6 = 0 to 16 {
// AFFINE-NEXT:         %0 = affine.load %arg3[%arg6] : memref<16xf32>
// AFFINE-NEXT:         %1 = affine.load %arg4[%arg6] : memref<16xf32>
// AFFINE-NEXT:         %2 = arith.mulf %0, %1 : f32
// AFFINE-NEXT:         affine.store %2, %arg5[%arg6] : memref<16xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc, %alloc_0 : memref<16xf32>, memref<16xf32>
// AFFINE-NEXT:   }
func.func @independent_readers(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
  %0 = taskflow.task @Read0 ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.add ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%e : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  %1 = taskflow.task @Read1 ins(%arg0, %arg2 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.mul ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%e : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  return %0, %1 : tensor<16xf32>, tensor<16xf32>
}

// 5. Channel op between tensor tasks bufferizes to memref channel.
// CHECK-LABEL: func.func @channel_between_tasks(%arg0: memref<16xf32>, %arg1: memref<16xf32>) -> memref<16xf32> {
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Prod ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       linalg.add ins(%arg2, %arg3 : memref<16xf32>, memref<16xf32>) outs(%arg4 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %0 = taskflow.channel %alloc : memref<16xf32> -> memref<16xf32>
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Cons ins(%0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc_0 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       linalg.mul ins(%arg2, %arg3 : memref<16xf32>, memref<16xf32>) outs(%arg4 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0 : memref<16xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @channel_between_tasks(%arg0: memref<16xf32>, %arg1: memref<16xf32>) -> memref<16xf32> {
// AFFINE-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// AFFINE-NEXT:     taskflow.task @Prod ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// AFFINE-NEXT:       affine.for %arg5 = 0 to 16 {
// AFFINE-NEXT:         %1 = affine.load %arg2[%arg5] : memref<16xf32>
// AFFINE-NEXT:         %2 = affine.load %arg3[%arg5] : memref<16xf32>
// AFFINE-NEXT:         %3 = arith.addf %1, %2 : f32
// AFFINE-NEXT:         affine.store %3, %arg4[%arg5] : memref<16xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %0 = taskflow.channel %alloc : memref<16xf32> -> memref<16xf32>
// AFFINE-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// AFFINE-NEXT:     taskflow.task @Cons ins(%0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc_0 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// AFFINE-NEXT:       affine.for %arg5 = 0 to 16 {
// AFFINE-NEXT:         %1 = affine.load %arg2[%arg5] : memref<16xf32>
// AFFINE-NEXT:         %2 = affine.load %arg3[%arg5] : memref<16xf32>
// AFFINE-NEXT:         %3 = arith.mulf %1, %2 : f32
// AFFINE-NEXT:         affine.store %3, %arg4[%arg5] : memref<16xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc_0 : memref<16xf32>
// AFFINE-NEXT:   }
func.func @channel_between_tasks(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %0 = taskflow.task @Prod ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.add ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%e : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  %ch = taskflow.channel %0 : tensor<16xf32> -> tensor<16xf32>
  %1 = taskflow.task @Cons ins(%ch, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.mul ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%e : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  return %1 : tensor<16xf32>
}

// 6. Dynamic shape allocation hoisting across task boundary.
// CHECK-LABEL: func.func @dynamic_add(%arg0: memref<?xf32>, %arg1: memref<?xf32>) -> memref<?xf32> {
// CHECK-NEXT:     %c0 = arith.constant 0 : index
// CHECK-NEXT:     %dim = memref.dim %arg0, %c0 : memref<?xf32>
// CHECK-NEXT:     %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?xf32>
// CHECK-NEXT:     taskflow.task @DynAdd ins(%arg0, %arg1 : memref<?xf32>, memref<?xf32>) outs(%alloc : memref<?xf32>) : (memref<?xf32>, memref<?xf32>, memref<?xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>):
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %dim_1 = memref.dim %arg2, %c0_0 : memref<?xf32>
// CHECK-NEXT:       linalg.add ins(%arg2, %arg3 : memref<?xf32>, memref<?xf32>) outs(%arg4 : memref<?xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc : memref<?xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @dynamic_add(%arg0: memref<?xf32>, %arg1: memref<?xf32>) -> memref<?xf32> {
// AFFINE-NEXT:     %c0 = arith.constant 0 : index
// AFFINE-NEXT:     %dim = memref.dim %arg0, %c0 : memref<?xf32>
// AFFINE-NEXT:     %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?xf32>
// AFFINE-NEXT:     taskflow.task @DynAdd ins(%arg0, %arg1 : memref<?xf32>, memref<?xf32>) outs(%alloc : memref<?xf32>) : (memref<?xf32>, memref<?xf32>, memref<?xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>):
// AFFINE-NEXT:       %c0_0 = arith.constant 0 : index
// AFFINE-NEXT:       %dim_1 = memref.dim %arg2, %c0_0 : memref<?xf32>
// AFFINE-NEXT:       affine.for %arg5 = 0 to %dim_1 {
// AFFINE-NEXT:         %0 = affine.load %arg2[%arg5] : memref<?xf32>
// AFFINE-NEXT:         %1 = affine.load %arg3[%arg5] : memref<?xf32>
// AFFINE-NEXT:         %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:         affine.store %2, %arg4[%arg5] : memref<?xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc : memref<?xf32>
// AFFINE-NEXT:   }
func.func @dynamic_add(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> tensor<?xf32> {
  %0 = taskflow.task @DynAdd ins(%arg0, %arg1 : tensor<?xf32>, tensor<?xf32>)
      : (tensor<?xf32>, tensor<?xf32>) -> (tensor<?xf32>) {
  ^bb0(%a: tensor<?xf32>, %b: tensor<?xf32>):
    %c0 = arith.constant 0 : index
    %d0 = tensor.dim %a, %c0 : tensor<?xf32>
    %e = tensor.empty(%d0) : tensor<?xf32>
    %r = linalg.add ins(%a, %b : tensor<?xf32>, tensor<?xf32>)
                    outs(%e : tensor<?xf32>) -> tensor<?xf32>
    taskflow.yield %r : tensor<?xf32>
  }
  return %0 : tensor<?xf32>
}

// 7. Read/write hazard on %init triggers an out-of-place hoisted alloc + inner copy.
// CHECK-LABEL: func.func @out_of_place_conflict(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>, %arg2: memref<4x4xf32>) -> (memref<4x4xf32>, memref<4x4xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Matmul ins(%arg0, %arg1, %arg2 : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>, %arg6: memref<4x4xf32>):
// CHECK-NEXT:       memref.copy %arg5, %arg6 : memref<4x4xf32> to memref<4x4xf32>
// CHECK-NEXT:       linalg.matmul ins(%arg3, %arg4 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg6 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @ReadInitLater ins(%arg2, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:       linalg.add ins(%arg3, %arg4 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc, %alloc_0 : memref<4x4xf32>, memref<4x4xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @out_of_place_conflict(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>, %arg2: memref<4x4xf32>) -> (memref<4x4xf32>, memref<4x4xf32>) {
// AFFINE-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// AFFINE-NEXT:     taskflow.task @Matmul ins(%arg0, %arg1, %arg2 : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>, %arg6: memref<4x4xf32>):
// AFFINE-NEXT:       memref.copy %arg5, %arg6 : memref<4x4xf32> to memref<4x4xf32>
// AFFINE-NEXT:       affine.for %arg7 = 0 to 4 {
// AFFINE-NEXT:         affine.for %arg8 = 0 to 4 {
// AFFINE-NEXT:           affine.for %arg9 = 0 to 4 {
// AFFINE-NEXT:             %0 = affine.load %arg3[%arg7, %arg9] : memref<4x4xf32>
// AFFINE-NEXT:             %1 = affine.load %arg4[%arg9, %arg8] : memref<4x4xf32>
// AFFINE-NEXT:             %2 = affine.load %arg6[%arg7, %arg8] : memref<4x4xf32>
// AFFINE-NEXT:             %3 = arith.mulf %0, %1 : f32
// AFFINE-NEXT:             %4 = arith.addf %2, %3 : f32
// AFFINE-NEXT:             affine.store %4, %arg6[%arg7, %arg8] : memref<4x4xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// AFFINE-NEXT:     taskflow.task @ReadInitLater ins(%arg2, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// AFFINE-NEXT:       affine.for %arg6 = 0 to 4 {
// AFFINE-NEXT:         affine.for %arg7 = 0 to 4 {
// AFFINE-NEXT:           %0 = affine.load %arg3[%arg6, %arg7] : memref<4x4xf32>
// AFFINE-NEXT:           %1 = affine.load %arg4[%arg6, %arg7] : memref<4x4xf32>
// AFFINE-NEXT:           %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:           affine.store %2, %arg5[%arg6, %arg7] : memref<4x4xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc, %alloc_0 : memref<4x4xf32>, memref<4x4xf32>
// AFFINE-NEXT:   }
func.func @out_of_place_conflict(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>, %init: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %0 = taskflow.task @Matmul ins(%arg0, %arg1, %init : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %c: tensor<4x4xf32>):
    %r = linalg.matmul ins(%a, %b : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %1 = taskflow.task @ReadInitLater ins(%init, %arg0 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.add ins(%x, %y : tensor<4x4xf32>, tensor<4x4xf32>)
                    outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  return %0, %1 : tensor<4x4xf32>, tensor<4x4xf32>
}

// 8. Mixed tensor and scalar inputs/outputs keep scalars in ins(...) and task results.
// CHECK-LABEL: func.func @mixed_tensor_and_scalar_io(%arg0: memref<16xf32>, %arg1: f32) -> (memref<16xf32>, f32) {
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     %0 = taskflow.task @Mixed ins(%arg0, %arg1 : memref<16xf32>, f32) outs(%alloc : memref<16xf32>) : (memref<16xf32>, f32, memref<16xf32>) -> (f32) {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: f32, %arg4: memref<16xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg3 : f32) outs(%arg4 : memref<16xf32>)
// CHECK-NEXT:       linalg.add ins(%arg2, %arg4 : memref<16xf32>, memref<16xf32>) outs(%arg4 : memref<16xf32>)
// CHECK-NEXT:       %1 = arith.addf %arg3, %arg3 : f32
// CHECK-NEXT:       taskflow.yield %1 : f32
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc, %0 : memref<16xf32>, f32
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @mixed_tensor_and_scalar_io(%arg0: memref<16xf32>, %arg1: f32) -> (memref<16xf32>, f32) {
// AFFINE-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// AFFINE-NEXT:     %0 = taskflow.task @Mixed ins(%arg0, %arg1 : memref<16xf32>, f32) outs(%alloc : memref<16xf32>) : (memref<16xf32>, f32, memref<16xf32>) -> (f32) {
// AFFINE-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: f32, %arg4: memref<16xf32>):
// AFFINE-NEXT:       affine.for %arg5 = 0 to 16 {
// AFFINE-NEXT:         affine.store %arg3, %arg4[%arg5] : memref<16xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       affine.for %arg5 = 0 to 16 {
// AFFINE-NEXT:         %2 = affine.load %arg2[%arg5] : memref<16xf32>
// AFFINE-NEXT:         %3 = affine.load %arg4[%arg5] : memref<16xf32>
// AFFINE-NEXT:         %4 = arith.addf %2, %3 : f32
// AFFINE-NEXT:         affine.store %4, %arg4[%arg5] : memref<16xf32>
// AFFINE-NEXT:       }
// AFFINE-NEXT:       %1 = arith.addf %arg3, %arg3 : f32
// AFFINE-NEXT:       taskflow.yield %1 : f32
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc, %0 : memref<16xf32>, f32
// AFFINE-NEXT:   }
func.func @mixed_tensor_and_scalar_io(%arg0: tensor<16xf32>, %scale: f32) -> (tensor<16xf32>, f32) {
  %t, %s = taskflow.task @Mixed ins(%arg0, %scale : tensor<16xf32>, f32)
      : (tensor<16xf32>, f32) -> (tensor<16xf32>, f32) {
  ^bb0(%a: tensor<16xf32>, %k: f32):
    %e = tensor.empty() : tensor<16xf32>
    %filled = linalg.fill ins(%k : f32) outs(%e : tensor<16xf32>) -> tensor<16xf32>
    %r = linalg.add ins(%a, %filled : tensor<16xf32>, tensor<16xf32>)
                    outs(%e : tensor<16xf32>) -> tensor<16xf32>
    %k2 = arith.addf %k, %k : f32
    taskflow.yield %r, %k2 : tensor<16xf32>, f32
  }
  return %t, %s : tensor<16xf32>, f32
}

// 9. Escaping tensor.extract_slice materializes into a contiguous output buffer + copy.
// CHECK-LABEL: func.func @escaping_slice(%arg0: memref<16xf32>) -> memref<8xf32> {
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// CHECK-NEXT:     taskflow.task @Slice ins(%arg0 : memref<16xf32>) outs(%alloc : memref<8xf32>) : (memref<16xf32>, memref<8xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg1: memref<16xf32>, %arg2: memref<8xf32>):
// CHECK-NEXT:       %subview = memref.subview %arg1[4] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1], offset: 4>>
// CHECK-NEXT:       memref.copy %subview, %arg2 : memref<8xf32, strided<[1], offset: 4>> to memref<8xf32>
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc : memref<8xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @escaping_slice(%arg0: memref<16xf32>) -> memref<8xf32> {
// AFFINE-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// AFFINE-NEXT:     taskflow.task @Slice ins(%arg0 : memref<16xf32>) outs(%alloc : memref<8xf32>) : (memref<16xf32>, memref<8xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg1: memref<16xf32>, %arg2: memref<8xf32>):
// AFFINE-NEXT:       %subview = memref.subview %arg1[4] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1], offset: 4>>
// AFFINE-NEXT:       memref.copy %subview, %arg2 : memref<8xf32, strided<[1], offset: 4>> to memref<8xf32>
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc : memref<8xf32>
// AFFINE-NEXT:   }
func.func @escaping_slice(%arg0: tensor<16xf32>) -> tensor<8xf32> {
  %0 = taskflow.task @Slice ins(%arg0 : tensor<16xf32>)
      : (tensor<16xf32>) -> (tensor<8xf32>) {
  ^bb0(%a: tensor<16xf32>):
    %s = tensor.extract_slice %a[4] [8] [1] : tensor<16xf32> to tensor<8xf32>
    taskflow.yield %s : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}

// 10. Rank-reducing dynamic escaping slice maps result dim across dropped source dims.
// CHECK-LABEL: func.func @rank_reducing_escaping_slice(%arg0: memref<4x?xf32>) -> memref<?xf32> {
// CHECK-NEXT:     %c1 = arith.constant 1 : index
// CHECK-NEXT:     %dim = memref.dim %arg0, %c1 : memref<4x?xf32>
// CHECK-NEXT:     %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?xf32>
// CHECK-NEXT:     taskflow.task @RowSlice ins(%arg0 : memref<4x?xf32>) outs(%alloc : memref<?xf32>) : (memref<4x?xf32>, memref<?xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg1: memref<4x?xf32>, %arg2: memref<?xf32>):
// CHECK-NEXT:       %c1_0 = arith.constant 1 : index
// CHECK-NEXT:       %dim_1 = memref.dim %arg1, %c1_0 : memref<4x?xf32>
// CHECK-NEXT:       %subview = memref.subview %arg1[1, 0] [1, %dim_1] [1, 1] : memref<4x?xf32> to memref<?xf32, strided<[1], offset: ?>>
// CHECK-NEXT:       memref.copy %subview, %arg2 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32>
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc : memref<?xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @rank_reducing_escaping_slice(%arg0: memref<4x?xf32>) -> memref<?xf32> {
// AFFINE-NEXT:     %c1 = arith.constant 1 : index
// AFFINE-NEXT:     %dim = memref.dim %arg0, %c1 : memref<4x?xf32>
// AFFINE-NEXT:     %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?xf32>
// AFFINE-NEXT:     taskflow.task @RowSlice ins(%arg0 : memref<4x?xf32>) outs(%alloc : memref<?xf32>) : (memref<4x?xf32>, memref<?xf32>) -> () {
// AFFINE-NEXT:     ^bb0(%arg1: memref<4x?xf32>, %arg2: memref<?xf32>):
// AFFINE-NEXT:       %c1_0 = arith.constant 1 : index
// AFFINE-NEXT:       %dim_1 = memref.dim %arg1, %c1_0 : memref<4x?xf32>
// AFFINE-NEXT:       %subview = memref.subview %arg1[1, 0] [1, %dim_1] [1, 1] : memref<4x?xf32> to memref<?xf32, strided<[1], offset: ?>>
// AFFINE-NEXT:       memref.copy %subview, %arg2 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32>
// AFFINE-NEXT:       taskflow.yield
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc : memref<?xf32>
// AFFINE-NEXT:   }
func.func @rank_reducing_escaping_slice(%arg0: tensor<4x?xf32>) -> tensor<?xf32> {
  %0 = taskflow.task @RowSlice ins(%arg0 : tensor<4x?xf32>)
      : (tensor<4x?xf32>) -> (tensor<?xf32>) {
  ^bb0(%a: tensor<4x?xf32>):
    %c1 = arith.constant 1 : index
    %d1 = tensor.dim %a, %c1 : tensor<4x?xf32>
    %s = tensor.extract_slice %a[1, 0] [1, %d1] [1, 1] : tensor<4x?xf32> to tensor<?xf32>
    taskflow.yield %s : tensor<?xf32>
  }
  return %0 : tensor<?xf32>
}

// 11. Three-task RMW chain shares a single hoisted buffer with zero copies.
// CHECK-LABEL: func.func @three_stage_rmw_chain(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>, %arg2: memref<4x4xf32>) -> memref<4x4xf32> {
// CHECK-NEXT:       %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:       taskflow.task @Fill ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg3: f32, %arg4: memref<4x4xf32>):
// CHECK-NEXT:         linalg.fill ins(%arg3 : f32) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.task @Accum1 ins(%arg0, %arg1, %alloc : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>, %arg6: memref<4x4xf32>):
// CHECK-NEXT:         linalg.matmul ins(%arg3, %arg4 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg6 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.task @Accum2 ins(%alloc, %arg2 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:         linalg.add ins(%arg5, %arg4 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       return %alloc : memref<4x4xf32>
// CHECK-NEXT:     }
// AFFINE-LABEL: func.func @three_stage_rmw_chain(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>, %arg2: memref<4x4xf32>) -> memref<4x4xf32> {
// AFFINE-NEXT:       %cst = arith.constant 0.000000e+00 : f32
// AFFINE-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// AFFINE-NEXT:       taskflow.task @Fill ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg3: f32, %arg4: memref<4x4xf32>):
// AFFINE-NEXT:         affine.for %arg5 = 0 to 4 {
// AFFINE-NEXT:           affine.for %arg6 = 0 to 4 {
// AFFINE-NEXT:             affine.store %arg3, %arg4[%arg5, %arg6] : memref<4x4xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.task @Accum1 ins(%arg0, %arg1, %alloc : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>, %arg6: memref<4x4xf32>):
// AFFINE-NEXT:         affine.for %arg7 = 0 to 4 {
// AFFINE-NEXT:           affine.for %arg8 = 0 to 4 {
// AFFINE-NEXT:             affine.for %arg9 = 0 to 4 {
// AFFINE-NEXT:               %0 = affine.load %arg3[%arg7, %arg9] : memref<4x4xf32>
// AFFINE-NEXT:               %1 = affine.load %arg4[%arg9, %arg8] : memref<4x4xf32>
// AFFINE-NEXT:               %2 = affine.load %arg6[%arg7, %arg8] : memref<4x4xf32>
// AFFINE-NEXT:               %3 = arith.mulf %0, %1 : f32
// AFFINE-NEXT:               %4 = arith.addf %2, %3 : f32
// AFFINE-NEXT:               affine.store %4, %arg6[%arg7, %arg8] : memref<4x4xf32>
// AFFINE-NEXT:             }
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       taskflow.task @Accum2 ins(%alloc, %arg2 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// AFFINE-NEXT:         affine.for %arg6 = 0 to 4 {
// AFFINE-NEXT:           affine.for %arg7 = 0 to 4 {
// AFFINE-NEXT:             %0 = affine.load %arg5[%arg6, %arg7] : memref<4x4xf32>
// AFFINE-NEXT:             %1 = affine.load %arg4[%arg6, %arg7] : memref<4x4xf32>
// AFFINE-NEXT:             %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:             affine.store %2, %arg5[%arg6, %arg7] : memref<4x4xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       return %alloc : memref<4x4xf32>
// AFFINE-NEXT:     }
func.func @three_stage_rmw_chain(
    %arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>, %arg2: tensor<4x4xf32>)
    -> tensor<4x4xf32> {
  %cst = arith.constant 0.0 : f32
  %init = taskflow.task @Fill ins(%cst : f32) : (f32) -> (tensor<4x4xf32>) {
  ^bb0(%zero: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %f = linalg.fill ins(%zero : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %f : tensor<4x4xf32>
  }
  %acc1 = taskflow.task @Accum1
      ins(%arg0, %arg1, %init : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%lhs: tensor<4x4xf32>, %rhs: tensor<4x4xf32>, %acc: tensor<4x4xf32>):
    %m = linalg.matmul ins(%lhs, %rhs : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%acc : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %m : tensor<4x4xf32>
  }
  %acc2 = taskflow.task @Accum2
      ins(%acc1, %arg2 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%prev: tensor<4x4xf32>, %bias: tensor<4x4xf32>):
    %sum = linalg.add ins(%prev, %bias : tensor<4x4xf32>, tensor<4x4xf32>)
                      outs(%prev : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %sum : tensor<4x4xf32>
  }
  return %acc2 : tensor<4x4xf32>
}

// 12. Destination-style write into an inner extract_slice materializes to
// static-identity layout consistently across getBufferType and bufferize.
// CHECK-LABEL: func.func @written_escaping_slice_to_consumer(%arg0: memref<4x4xf32>, %arg1: memref<2x2xf32>) -> memref<2x2xf32> {
// CHECK-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<2x2xf32>
// CHECK-NEXT:       taskflow.task @WriteSlice ins(%arg0, %arg1 : memref<4x4xf32>, memref<2x2xf32>) outs(%alloc : memref<2x2xf32>) : (memref<4x4xf32>, memref<2x2xf32>, memref<2x2xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<2x2xf32>, %arg4: memref<2x2xf32>):
// CHECK-NEXT:         %subview = memref.subview %arg2[1, 1] [2, 2] [1, 1] : memref<4x4xf32> to memref<2x2xf32, strided<[4, 1], offset: 5>>
// CHECK-NEXT:         linalg.add ins(%subview, %arg3 : memref<2x2xf32, strided<[4, 1], offset: 5>>, memref<2x2xf32>) outs(%arg4 : memref<2x2xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<2x2xf32>
// CHECK-NEXT:       taskflow.task @ConsumeSlice ins(%alloc, %arg1 : memref<2x2xf32>, memref<2x2xf32>) outs(%alloc_0 : memref<2x2xf32>) : (memref<2x2xf32>, memref<2x2xf32>, memref<2x2xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg2: memref<2x2xf32>, %arg3: memref<2x2xf32>, %arg4: memref<2x2xf32>):
// CHECK-NEXT:         linalg.add ins(%arg2, %arg3 : memref<2x2xf32>, memref<2x2xf32>) outs(%arg4 : memref<2x2xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       return %alloc_0 : memref<2x2xf32>
// CHECK-NEXT:     }
// AFFINE-LABEL: func.func @written_escaping_slice_to_consumer(%arg0: memref<4x4xf32>, %arg1: memref<2x2xf32>) -> memref<2x2xf32> {
// AFFINE-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<2x2xf32>
// AFFINE-NEXT:       taskflow.task @WriteSlice ins(%arg0, %arg1 : memref<4x4xf32>, memref<2x2xf32>) outs(%alloc : memref<2x2xf32>) : (memref<4x4xf32>, memref<2x2xf32>, memref<2x2xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<2x2xf32>, %arg4: memref<2x2xf32>):
// AFFINE-NEXT:         %subview = memref.subview %arg2[1, 1] [2, 2] [1, 1] : memref<4x4xf32> to memref<2x2xf32, strided<[4, 1], offset: 5>>
// AFFINE-NEXT:         affine.for %arg5 = 0 to 2 {
// AFFINE-NEXT:           affine.for %arg6 = 0 to 2 {
// AFFINE-NEXT:             %0 = affine.load %subview[%arg5, %arg6] : memref<2x2xf32, strided<[4, 1], offset: 5>>
// AFFINE-NEXT:             %1 = affine.load %arg3[%arg5, %arg6] : memref<2x2xf32>
// AFFINE-NEXT:             %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:             affine.store %2, %arg4[%arg5, %arg6] : memref<2x2xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<2x2xf32>
// AFFINE-NEXT:       taskflow.task @ConsumeSlice ins(%alloc, %arg1 : memref<2x2xf32>, memref<2x2xf32>) outs(%alloc_0 : memref<2x2xf32>) : (memref<2x2xf32>, memref<2x2xf32>, memref<2x2xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg2: memref<2x2xf32>, %arg3: memref<2x2xf32>, %arg4: memref<2x2xf32>):
// AFFINE-NEXT:         affine.for %arg5 = 0 to 2 {
// AFFINE-NEXT:           affine.for %arg6 = 0 to 2 {
// AFFINE-NEXT:             %0 = affine.load %arg2[%arg5, %arg6] : memref<2x2xf32>
// AFFINE-NEXT:             %1 = affine.load %arg3[%arg5, %arg6] : memref<2x2xf32>
// AFFINE-NEXT:             %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:             affine.store %2, %arg4[%arg5, %arg6] : memref<2x2xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       return %alloc_0 : memref<2x2xf32>
// AFFINE-NEXT:     }
func.func @written_escaping_slice_to_consumer(
    %arg0: tensor<4x4xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %tile = taskflow.task @WriteSlice ins(%arg0, %arg1 : tensor<4x4xf32>, tensor<2x2xf32>)
      : (tensor<4x4xf32>, tensor<2x2xf32>) -> (tensor<2x2xf32>) {
  ^bb0(%src: tensor<4x4xf32>, %delta: tensor<2x2xf32>):
    %slice = tensor.extract_slice %src[1, 1] [2, 2] [1, 1]
        : tensor<4x4xf32> to tensor<2x2xf32>
    %updated = linalg.add ins(%slice, %delta : tensor<2x2xf32>, tensor<2x2xf32>)
                          outs(%slice : tensor<2x2xf32>) -> tensor<2x2xf32>
    taskflow.yield %updated : tensor<2x2xf32>
  }
  %out = taskflow.task @ConsumeSlice
      ins(%tile, %arg1 : tensor<2x2xf32>, tensor<2x2xf32>)
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> (tensor<2x2xf32>) {
  ^bb0(%lhs: tensor<2x2xf32>, %rhs: tensor<2x2xf32>):
    %e = tensor.empty() : tensor<2x2xf32>
    %sum = linalg.add ins(%lhs, %rhs : tensor<2x2xf32>, tensor<2x2xf32>)
                      outs(%e : tensor<2x2xf32>) -> tensor<2x2xf32>
    taskflow.yield %sum : tensor<2x2xf32>
  }
  return %out : tensor<2x2xf32>
}

// 13. Multi-output dynamic-shape task where output #1 allocates using
// tensor.dim queried on output #0.
// CHECK-LABEL: func.func @multi_output_chained_dynamic_dim(%arg0: memref<?xf32>) -> (memref<?xf32>, memref<?xf32>) {
// CHECK-NEXT:       %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %dim = memref.dim %arg0, %c0 : memref<?xf32>
// CHECK-NEXT:       %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?xf32>
// CHECK-NEXT:       %dim_0 = memref.dim %alloc, %c0 : memref<?xf32>
// CHECK-NEXT:       %alloc_1 = memref.alloc(%dim_0) {alignment = 64 : i64} : memref<?xf32>
// CHECK-NEXT:       taskflow.task @ChainedDyn ins(%arg0, %cst : memref<?xf32>, f32) outs(%alloc, %alloc_1 : memref<?xf32>, memref<?xf32>) : (memref<?xf32>, f32, memref<?xf32>, memref<?xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg1: memref<?xf32>, %arg2: f32, %arg3: memref<?xf32>, %arg4: memref<?xf32>):
// CHECK-NEXT:         %c0_2 = arith.constant 0 : index
// CHECK-NEXT:         %dim_3 = memref.dim %arg1, %c0_2 : memref<?xf32>
// CHECK-NEXT:         linalg.add ins(%arg1, %arg1 : memref<?xf32>, memref<?xf32>) outs(%arg3 : memref<?xf32>)
// CHECK-NEXT:         %dim_4 = memref.dim %arg3, %c0_2 : memref<?xf32>
// CHECK-NEXT:         linalg.fill ins(%arg2 : f32) outs(%arg4 : memref<?xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       return %alloc, %alloc_1 : memref<?xf32>, memref<?xf32>
// CHECK-NEXT:     }
// AFFINE-LABEL: func.func @multi_output_chained_dynamic_dim(%arg0: memref<?xf32>) -> (memref<?xf32>, memref<?xf32>) {
// AFFINE-NEXT:       %cst = arith.constant 1.000000e+00 : f32
// AFFINE-NEXT:       %c0 = arith.constant 0 : index
// AFFINE-NEXT:       %dim = memref.dim %arg0, %c0 : memref<?xf32>
// AFFINE-NEXT:       %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?xf32>
// AFFINE-NEXT:       %alloc_0 = memref.alloc(%dim) {alignment = 64 : i64} : memref<?xf32>
// AFFINE-NEXT:       taskflow.task @ChainedDyn ins(%arg0, %cst : memref<?xf32>, f32) outs(%alloc, %alloc_0 : memref<?xf32>, memref<?xf32>) : (memref<?xf32>, f32, memref<?xf32>, memref<?xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg1: memref<?xf32>, %arg2: f32, %arg3: memref<?xf32>, %arg4: memref<?xf32>):
// AFFINE-NEXT:         %c0_1 = arith.constant 0 : index
// AFFINE-NEXT:         %dim_2 = memref.dim %arg1, %c0_1 : memref<?xf32>
// AFFINE-NEXT:         affine.for %arg5 = 0 to %dim_2 {
// AFFINE-NEXT:           %0 = affine.load %arg1[%arg5] : memref<?xf32>
// AFFINE-NEXT:           %1 = affine.load %arg1[%arg5] : memref<?xf32>
// AFFINE-NEXT:           %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:           affine.store %2, %arg3[%arg5] : memref<?xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:         %dim_3 = memref.dim %arg4, %c0_1 : memref<?xf32>
// AFFINE-NEXT:         affine.for %arg5 = 0 to %dim_3 {
// AFFINE-NEXT:           affine.store %arg2, %arg4[%arg5] : memref<?xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       return %alloc, %alloc_0 : memref<?xf32>, memref<?xf32>
// AFFINE-NEXT:     }
func.func @multi_output_chained_dynamic_dim(%arg0: tensor<?xf32>)
    -> (tensor<?xf32>, tensor<?xf32>) {
  %cst = arith.constant 1.0 : f32
  %r0, %r1 = taskflow.task @ChainedDyn ins(%arg0, %cst : tensor<?xf32>, f32)
      : (tensor<?xf32>, f32) -> (tensor<?xf32>, tensor<?xf32>) {
  ^bb0(%src: tensor<?xf32>, %one: f32):
    %c0 = arith.constant 0 : index
    %d0 = tensor.dim %src, %c0 : tensor<?xf32>
    %e0 = tensor.empty(%d0) : tensor<?xf32>
    %out0 = linalg.add ins(%src, %src : tensor<?xf32>, tensor<?xf32>)
                       outs(%e0 : tensor<?xf32>) -> tensor<?xf32>
    %d1 = tensor.dim %out0, %c0 : tensor<?xf32>
    %e1 = tensor.empty(%d1) : tensor<?xf32>
    %out1 = linalg.fill ins(%one : f32) outs(%e1 : tensor<?xf32>) -> tensor<?xf32>
    taskflow.yield %out0, %out1 : tensor<?xf32>, tensor<?xf32>
  }
  return %r0, %r1 : tensor<?xf32>, tensor<?xf32>
}

// 14. Nested scf.for iter_args ping-pong and arith.select inside a task body
// propagate write effects back to every mutated entry buffer in outs(...).
// CHECK-LABEL: func.func @inner_scf_for_pingpong_and_select(%arg0: i1) -> f32 {
// CHECK-NEXT:       %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:       %cst_0 = arith.constant 3.000000e+00 : f32
// CHECK-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// CHECK-NEXT:       taskflow.task @InitA ins(%cst : f32) outs(%alloc : memref<8xf32>) : (f32, memref<8xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg1: f32, %arg2: memref<8xf32>):
// CHECK-NEXT:         linalg.fill ins(%arg1 : f32) outs(%arg2 : memref<8xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// CHECK-NEXT:       taskflow.task @InitB ins(%cst : f32) outs(%alloc_1 : memref<8xf32>) : (f32, memref<8xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg1: f32, %arg2: memref<8xf32>):
// CHECK-NEXT:         linalg.fill ins(%arg1 : f32) outs(%arg2 : memref<8xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %0 = taskflow.task @PingPong ins(%alloc, %alloc_1, %arg0, %cst_0 : memref<8xf32>, memref<8xf32>, i1, f32) outs(%alloc, %alloc_1 : memref<8xf32>, memref<8xf32>) : (memref<8xf32>, memref<8xf32>, i1, f32, memref<8xf32>, memref<8xf32>) -> (f32) {
// CHECK-NEXT:       ^bb0(%arg1: memref<8xf32>, %arg2: memref<8xf32>, %arg3: i1, %arg4: f32, %arg5: memref<8xf32>, %arg6: memref<8xf32>):
// CHECK-NEXT:         %c0 = arith.constant 0 : index
// CHECK-NEXT:         %c2 = arith.constant 2 : index
// CHECK-NEXT:         %c1 = arith.constant 1 : index
// CHECK-NEXT:         %1:2 = scf.for %arg7 = %c0 to %c2 step %c1 iter_args(%arg8 = %arg5, %arg9 = %arg6) -> (memref<8xf32>, memref<8xf32>) {
// CHECK-NEXT:           %3 = arith.select %arg3, %arg8, %arg9 : memref<8xf32>
// CHECK-NEXT:           %4 = memref.load %3[%c0] : memref<8xf32>
// CHECK-NEXT:           %5 = arith.addf %4, %arg4 : f32
// CHECK-NEXT:           memref.store %5, %3[%c0] : memref<8xf32>
// CHECK-NEXT:           scf.yield %arg9, %arg8 : memref<8xf32>, memref<8xf32>
// CHECK-NEXT:         }
// CHECK-NEXT:         %2 = memref.load %1#0[%c0] : memref<8xf32>
// CHECK-NEXT:         taskflow.yield %2 : f32
// CHECK-NEXT:       }
// CHECK-NEXT:       return %0 : f32
// CHECK-NEXT:     }
// AFFINE-LABEL: func.func @inner_scf_for_pingpong_and_select(%arg0: i1) -> f32 {
// AFFINE-NEXT:       %cst = arith.constant 0.000000e+00 : f32
// AFFINE-NEXT:       %cst_0 = arith.constant 3.000000e+00 : f32
// AFFINE-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// AFFINE-NEXT:       taskflow.task @InitA ins(%cst : f32) outs(%alloc : memref<8xf32>) : (f32, memref<8xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg1: f32, %arg2: memref<8xf32>):
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.store %arg1, %arg2[%arg3] : memref<8xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// AFFINE-NEXT:       taskflow.task @InitB ins(%cst : f32) outs(%alloc_1 : memref<8xf32>) : (f32, memref<8xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg1: f32, %arg2: memref<8xf32>):
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.store %arg1, %arg2[%arg3] : memref<8xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       %0 = taskflow.task @PingPong ins(%alloc, %alloc_1, %arg0, %cst_0 : memref<8xf32>, memref<8xf32>, i1, f32) outs(%alloc, %alloc_1 : memref<8xf32>, memref<8xf32>) : (memref<8xf32>, memref<8xf32>, i1, f32, memref<8xf32>, memref<8xf32>) -> (f32) {
// AFFINE-NEXT:       ^bb0(%arg1: memref<8xf32>, %arg2: memref<8xf32>, %arg3: i1, %arg4: f32, %arg5: memref<8xf32>, %arg6: memref<8xf32>):
// AFFINE-NEXT:         %c0 = arith.constant 0 : index
// AFFINE-NEXT:         %c2 = arith.constant 2 : index
// AFFINE-NEXT:         %c1 = arith.constant 1 : index
// AFFINE-NEXT:         %1:2 = scf.for %arg7 = %c0 to %c2 step %c1 iter_args(%arg8 = %arg5, %arg9 = %arg6) -> (memref<8xf32>, memref<8xf32>) {
// AFFINE-NEXT:           %3 = arith.select %arg3, %arg8, %arg9 : memref<8xf32>
// AFFINE-NEXT:           %4 = memref.load %3[%c0] : memref<8xf32>
// AFFINE-NEXT:           %5 = arith.addf %4, %arg4 : f32
// AFFINE-NEXT:           memref.store %5, %3[%c0] : memref<8xf32>
// AFFINE-NEXT:           scf.yield %arg9, %arg8 : memref<8xf32>, memref<8xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:         %2 = memref.load %1#0[%c0] : memref<8xf32>
// AFFINE-NEXT:         taskflow.yield %2 : f32
// AFFINE-NEXT:       }
// AFFINE-NEXT:       return %0 : f32
// AFFINE-NEXT:     }
func.func @inner_scf_for_pingpong_and_select(%cond: i1) -> f32 {
  %z = arith.constant 0.0 : f32
  %v = arith.constant 3.0 : f32
  %b0 = taskflow.task @InitA ins(%z : f32) : (f32) -> (tensor<8xf32>) {
  ^bb0(%zero: f32):
    %e = tensor.empty() : tensor<8xf32>
    %f = linalg.fill ins(%zero : f32) outs(%e : tensor<8xf32>) -> tensor<8xf32>
    taskflow.yield %f : tensor<8xf32>
  }
  %b1 = taskflow.task @InitB ins(%z : f32) : (f32) -> (tensor<8xf32>) {
  ^bb0(%zero: f32):
    %e = tensor.empty() : tensor<8xf32>
    %f = linalg.fill ins(%zero : f32) outs(%e : tensor<8xf32>) -> tensor<8xf32>
    taskflow.yield %f : tensor<8xf32>
  }
  %scalar = taskflow.task @PingPong
      ins(%b0, %b1, %cond, %v : tensor<8xf32>, tensor<8xf32>, i1, f32)
      : (tensor<8xf32>, tensor<8xf32>, i1, f32) -> (f32) {
  ^bb0(%in0: tensor<8xf32>, %in1: tensor<8xf32>, %flag: i1, %val: f32):
    %m0 = bufferization.to_memref %in0 : tensor<8xf32> to memref<8xf32>
    %m1 = bufferization.to_memref %in1 : tensor<8xf32> to memref<8xf32>
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %loop:2 = scf.for %iv = %c0 to %c2 step %c1
        iter_args(%cur = %m0, %nxt = %m1) -> (memref<8xf32>, memref<8xf32>) {
      %dst = arith.select %flag, %cur, %nxt : memref<8xf32>
      %prev_elem = memref.load %dst[%c0] : memref<8xf32>
      %next_elem = arith.addf %prev_elem, %val : f32
      memref.store %next_elem, %dst[%c0] : memref<8xf32>
      scf.yield %nxt, %cur : memref<8xf32>, memref<8xf32>
    }
    %out_scalar = memref.load %loop#0[%c0] : memref<8xf32>
    taskflow.yield %out_scalar : f32
  }
  return %scalar : f32
}

// 15. Dynamic-bound scf.for whose body yields a distinct buffer without
// referencing iter_args still propagates post-loop writes back to the initial
// iter_arg along the zero-trip parent-to-parent bypass edge.
// CHECK-LABEL: func.func @inner_zero_trip_scf_for_bypass(%arg0: index) -> f32 {
// CHECK-NEXT:       %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:       %cst_0 = arith.constant 7.000000e+00 : f32
// CHECK-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// CHECK-NEXT:       taskflow.task @InitZeroA ins(%cst : f32) outs(%alloc : memref<8xf32>) : (f32, memref<8xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg1: f32, %arg2: memref<8xf32>):
// CHECK-NEXT:         linalg.fill ins(%arg1 : f32) outs(%arg2 : memref<8xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// CHECK-NEXT:       taskflow.task @InitZeroB ins(%cst : f32) outs(%alloc_1 : memref<8xf32>) : (f32, memref<8xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg1: f32, %arg2: memref<8xf32>):
// CHECK-NEXT:         linalg.fill ins(%arg1 : f32) outs(%arg2 : memref<8xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %0 = taskflow.task @ZeroTripBypass ins(%alloc, %alloc_1, %arg0, %cst_0 : memref<8xf32>, memref<8xf32>, index, f32) outs(%alloc, %alloc_1 : memref<8xf32>, memref<8xf32>) : (memref<8xf32>, memref<8xf32>, index, f32, memref<8xf32>, memref<8xf32>) -> (f32) {
// CHECK-NEXT:       ^bb0(%arg1: memref<8xf32>, %arg2: memref<8xf32>, %arg3: index, %arg4: f32, %arg5: memref<8xf32>, %arg6: memref<8xf32>):
// CHECK-NEXT:         %c0 = arith.constant 0 : index
// CHECK-NEXT:         %c1 = arith.constant 1 : index
// CHECK-NEXT:         %1 = scf.for %arg7 = %c0 to %arg3 step %c1 iter_args(%arg8 = %arg5) -> (memref<8xf32>) {
// CHECK-NEXT:           scf.yield %arg6 : memref<8xf32>
// CHECK-NEXT:         }
// CHECK-NEXT:         memref.store %arg4, %1[%c0] : memref<8xf32>
// CHECK-NEXT:         %2 = memref.load %1[%c0] : memref<8xf32>
// CHECK-NEXT:         taskflow.yield %2 : f32
// CHECK-NEXT:       }
// CHECK-NEXT:       return %0 : f32
// CHECK-NEXT:     }
// AFFINE-LABEL: func.func @inner_zero_trip_scf_for_bypass(%arg0: index) -> f32 {
// AFFINE-NEXT:       %cst = arith.constant 0.000000e+00 : f32
// AFFINE-NEXT:       %cst_0 = arith.constant 7.000000e+00 : f32
// AFFINE-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// AFFINE-NEXT:       taskflow.task @InitZeroA ins(%cst : f32) outs(%alloc : memref<8xf32>) : (f32, memref<8xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg1: f32, %arg2: memref<8xf32>):
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.store %arg1, %arg2[%arg3] : memref<8xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<8xf32>
// AFFINE-NEXT:       taskflow.task @InitZeroB ins(%cst : f32) outs(%alloc_1 : memref<8xf32>) : (f32, memref<8xf32>) -> () {
// AFFINE-NEXT:       ^bb0(%arg1: f32, %arg2: memref<8xf32>):
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.store %arg1, %arg2[%arg3] : memref<8xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:         taskflow.yield
// AFFINE-NEXT:       }
// AFFINE-NEXT:       %0 = taskflow.task @ZeroTripBypass ins(%alloc, %alloc_1, %arg0, %cst_0 : memref<8xf32>, memref<8xf32>, index, f32) outs(%alloc, %alloc_1 : memref<8xf32>, memref<8xf32>) : (memref<8xf32>, memref<8xf32>, index, f32, memref<8xf32>, memref<8xf32>) -> (f32) {
// AFFINE-NEXT:       ^bb0(%arg1: memref<8xf32>, %arg2: memref<8xf32>, %arg3: index, %arg4: f32, %arg5: memref<8xf32>, %arg6: memref<8xf32>):
// AFFINE-NEXT:         %c0 = arith.constant 0 : index
// AFFINE-NEXT:         %c1 = arith.constant 1 : index
// AFFINE-NEXT:         %1 = scf.for %arg7 = %c0 to %arg3 step %c1 iter_args(%arg8 = %arg5) -> (memref<8xf32>) {
// AFFINE-NEXT:           scf.yield %arg6 : memref<8xf32>
// AFFINE-NEXT:         }
// AFFINE-NEXT:         memref.store %arg4, %1[%c0] : memref<8xf32>
// AFFINE-NEXT:         %2 = memref.load %1[%c0] : memref<8xf32>
// AFFINE-NEXT:         taskflow.yield %2 : f32
// AFFINE-NEXT:       }
// AFFINE-NEXT:       return %0 : f32
// AFFINE-NEXT:     }
func.func @inner_zero_trip_scf_for_bypass(%ub: index) -> f32 {
  %z = arith.constant 0.0 : f32
  %v = arith.constant 7.0 : f32
  %b0 = taskflow.task @InitZeroA ins(%z : f32) : (f32) -> (tensor<8xf32>) {
  ^bb0(%zero: f32):
    %e = tensor.empty() : tensor<8xf32>
    %f = linalg.fill ins(%zero : f32) outs(%e : tensor<8xf32>) -> tensor<8xf32>
    taskflow.yield %f : tensor<8xf32>
  }
  %b1 = taskflow.task @InitZeroB ins(%z : f32) : (f32) -> (tensor<8xf32>) {
  ^bb0(%zero: f32):
    %e = tensor.empty() : tensor<8xf32>
    %f = linalg.fill ins(%zero : f32) outs(%e : tensor<8xf32>) -> tensor<8xf32>
    taskflow.yield %f : tensor<8xf32>
  }
  %scalar = taskflow.task @ZeroTripBypass
      ins(%b0, %b1, %ub, %v : tensor<8xf32>, tensor<8xf32>, index, f32)
      : (tensor<8xf32>, tensor<8xf32>, index, f32) -> (f32) {
  ^bb0(%in0: tensor<8xf32>, %in1: tensor<8xf32>, %bound: index, %val: f32):
    %m0 = bufferization.to_memref %in0 : tensor<8xf32> to memref<8xf32>
    %m1 = bufferization.to_memref %in1 : tensor<8xf32> to memref<8xf32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %chosen = scf.for %iv = %c0 to %bound step %c1
        iter_args(%cur = %m0) -> (memref<8xf32>) {
      scf.yield %m1 : memref<8xf32>
    }
    memref.store %val, %chosen[%c0] : memref<8xf32>
    %loaded = memref.load %chosen[%c0] : memref<8xf32>
    taskflow.yield %loaded : f32
  }
  return %scalar : f32
}
