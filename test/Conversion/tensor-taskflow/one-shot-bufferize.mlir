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

// 10. Single-consumer pure-overwrite WAW avoidance: even when @Writer is the
//     sole user of @Init's tensor %x, overwriting %out without reading it must
//     allocate a distinct buffer rather than sharing @Init's outs buffer.
// CHECK-LABEL: func.func @avoid_waw_single_consumer_pure_overwrite(%arg0: memref<16xf32>, %arg1: memref<16xf32>) -> memref<16xf32> {
// CHECK-NEXT:     %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Init ins(%cst : f32) outs(%alloc : memref<16xf32>) : (f32, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: f32, %arg3: memref<16xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Writer ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc_0 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       linalg.mul ins(%arg2, %arg3 : memref<16xf32>, memref<16xf32>) outs(%arg4 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0 : memref<16xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @avoid_waw_single_consumer_pure_overwrite(
func.func @avoid_waw_single_consumer_pure_overwrite(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %cst = arith.constant 1.0 : f32
  %x = taskflow.task @Init ins(%cst : f32) : (f32) -> (tensor<16xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.fill ins(%one : f32) outs(%e : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  %x_updated = taskflow.task @Writer ins(%arg0, %arg1, %x : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>, %out: tensor<16xf32>):
    %r = linalg.mul ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%out : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  return %x_updated : tensor<16xf32>
}

// 11. Parallel WAR avoidance on RMW accumulation: when both @Reader and @Accum
//     consume @Init's tensor, @Accum must allocate a separate output buffer and
//     copy @Init so @Reader and @Accum do not race in parallel dataflow.
// CHECK-LABEL: func.func @avoid_parallel_war_on_rmw(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> (memref<4x4xf32>, memref<4x4xf32>) {
// CHECK-NEXT:     %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Init ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Reader ins(%alloc, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>):
// CHECK-NEXT:       linalg.add ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Accum ins(%arg0, %arg1, %alloc : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_1 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:       memref.copy %arg4, %arg5 : memref<4x4xf32> to memref<4x4xf32>
// CHECK-NEXT:       linalg.matmul ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0, %alloc_1 : memref<4x4xf32>, memref<4x4xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @avoid_parallel_war_on_rmw(
func.func @avoid_parallel_war_on_rmw(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %cst = arith.constant 1.0 : f32
  %x = taskflow.task @Init ins(%cst : f32) : (f32) -> (tensor<4x4xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.fill ins(%one : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %y = taskflow.task @Reader ins(%x, %arg0 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%xv: tensor<4x4xf32>, %a: tensor<4x4xf32>):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.add ins(%xv, %a : tensor<4x4xf32>, tensor<4x4xf32>)
                    outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %acc = taskflow.task @Accum ins(%arg0, %arg1, %x : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %c: tensor<4x4xf32>):
    %r = linalg.matmul ins(%a, %b : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  return %y, %acc : tensor<4x4xf32>, tensor<4x4xf32>
}

// 12. Channel + aliasing op parallel WAR avoidance: when @Init's tensor %x is
//     shared between @Reader and an RMW @Accum reached via tensor.cast and
//     taskflow.channel, @Accum must still allocate a distinct buffer + copy.
// CHECK-LABEL: func.func @avoid_channel_and_cast_parallel_war(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> (memref<4x4xf32>, memref<4x4xf32>) {
// CHECK-NEXT:     %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Init ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Reader ins(%alloc, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>):
// CHECK-NEXT:       linalg.add ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %cast = memref.cast %alloc : memref<4x4xf32> to memref<?x4xf32>
// CHECK-NEXT:     %0 = taskflow.channel %cast : memref<?x4xf32> -> memref<?x4xf32>
// CHECK-NEXT:     %cast_1 = memref.cast %0 : memref<?x4xf32> to memref<4x4xf32>
// CHECK-NEXT:     %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Accum ins(%arg0, %arg1, %cast_1 : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_2 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:       memref.copy %arg4, %arg5 : memref<4x4xf32> to memref<4x4xf32>
// CHECK-NEXT:       linalg.matmul ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0, %alloc_2 : memref<4x4xf32>, memref<4x4xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @avoid_channel_and_cast_parallel_war(
func.func @avoid_channel_and_cast_parallel_war(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %cst = arith.constant 1.0 : f32
  %x = taskflow.task @Init ins(%cst : f32) : (f32) -> (tensor<4x4xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.fill ins(%one : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %y = taskflow.task @Reader ins(%x, %arg0 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%xv: tensor<4x4xf32>, %a: tensor<4x4xf32>):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.add ins(%xv, %a : tensor<4x4xf32>, tensor<4x4xf32>)
                    outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %dyn = tensor.cast %x : tensor<4x4xf32> to tensor<?x4xf32>
  %ch_dyn = taskflow.channel %dyn : tensor<?x4xf32> -> tensor<?x4xf32>
  %ch = tensor.cast %ch_dyn : tensor<?x4xf32> to tensor<4x4xf32>
  %acc = taskflow.task @Accum ins(%arg0, %arg1, %ch : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %c: tensor<4x4xf32>):
    %r = linalg.matmul ins(%a, %b : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  return %y, %acc : tensor<4x4xf32>, tensor<4x4xf32>
}

// 13. Yielded shape-changing tensor.cast hoists static buffer and casts result after task.
// CHECK-LABEL: func.func @yielded_shape_cast() -> memref<?xf32> {
// CHECK-NEXT:     %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @CastOut ins(%cst : f32) outs(%alloc : memref<16xf32>) : (f32, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg0: f32, %arg1: memref<16xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg0 : f32) outs(%arg1 : memref<16xf32>)
// CHECK-NEXT:       %cast_0 = memref.cast %arg1 : memref<16xf32> to memref<?xf32>
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %cast = memref.cast %alloc : memref<16xf32> to memref<?xf32>
// CHECK-NEXT:     return %cast : memref<?xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @yielded_shape_cast(
func.func @yielded_shape_cast() -> tensor<?xf32> {
  %cst = arith.constant 2.0 : f32
  %0 = taskflow.task @CastOut ins(%cst : f32) : (f32) -> (tensor<?xf32>) {
  ^bb0(%two: f32):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.fill ins(%two : f32) outs(%e : tensor<16xf32>) -> tensor<16xf32>
    %c = tensor.cast %r : tensor<16xf32> to tensor<?xf32>
    taskflow.yield %c : tensor<?xf32>
  }
  return %0 : tensor<?xf32>
}

// 14. Multi-output alias WAR avoidance: when @InitTwin yields two aliased tensor
//     results (%r, %r) consumed separately by @Reader and RMW @Accum, @Accum
//     must allocate a distinct buffer + copy instead of racing on @InitTwin's outs.
// CHECK-LABEL: func.func @avoid_multi_output_alias_war(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> (memref<4x4xf32>, memref<4x4xf32>) {
// CHECK-NEXT:     %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @InitTwin ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Reader ins(%alloc, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>):
// CHECK-NEXT:       linalg.add ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Accum ins(%arg0, %arg1, %alloc : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_1 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:       memref.copy %arg4, %arg5 : memref<4x4xf32> to memref<4x4xf32>
// CHECK-NEXT:       linalg.matmul ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0, %alloc_1 : memref<4x4xf32>, memref<4x4xf32>
// CHECK-NEXT:   }
// AFFINE-LABEL: func.func @avoid_multi_output_alias_war(
func.func @avoid_multi_output_alias_war(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %cst = arith.constant 1.0 : f32
  %x0, %x1 = taskflow.task @InitTwin ins(%cst : f32) : (f32) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.fill ins(%one : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r, %r : tensor<4x4xf32>, tensor<4x4xf32>
  }
  %y = taskflow.task @Reader ins(%x0, %arg0 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%xv: tensor<4x4xf32>, %a: tensor<4x4xf32>):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.add ins(%xv, %a : tensor<4x4xf32>, tensor<4x4xf32>)
                    outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %acc = taskflow.task @Accum ins(%arg0, %arg1, %x1 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %c: tensor<4x4xf32>):
    %r = linalg.matmul ins(%a, %b : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  return %y, %acc : tensor<4x4xf32>, tensor<4x4xf32>
}

// 15. Rank-reducing dynamic escaping slice maps result dim across dropped source dims.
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
