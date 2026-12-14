// RUN: mlir-amoeba-opt %s --tosa-to-taskflow-pipeline \
// RUN: -o %t-taskflow.mlir
// RUN: FileCheck %s --input-file=%t-taskflow.mlir

// Verifies the end-to-end lowering from TOSA to Taskflow.
func.func @test_e2e(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %0 = tosa.add %arg0, %arg1 : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
  %1 = tosa.mul %0, %0 : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
  return %1 : tensor<16xf32>
}

// CHECK:      module {
// CHECK-NEXT:   func.func @test_e2e(%arg0: memref<16xf32>, %arg1: memref<16xf32>) -> memref<16xf32> {
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg5 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg5] : memref<16xf32>
// CHECK-NEXT:         %1 = affine.load %arg3[%arg5] : memref<16xf32>
// CHECK-NEXT:         %2 = arith.addf %0, %1 : f32
// CHECK-NEXT:         %3 = arith.addf %0, %1 : f32
// CHECK-NEXT:         %4 = arith.mulf %3, %2 : f32
// CHECK-NEXT:         affine.store %4, %arg4[%arg5] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc : memref<16xf32>
// CHECK-NEXT:   }
// CHECK-NEXT: }
