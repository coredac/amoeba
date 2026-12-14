// RUN: mlir-amoeba-opt --linalg-to-taskflow-pipeline %s -o %t.mlir
// RUN: FileCheck %s --input-file=%t.mlir

// Exercises --linalg-to-taskflow-pipeline end-to-end:
//   linalg-on-tensors -> tensor taskflow -> pre-bufferize fusion
//                     -> one-shot bufferization -> affine loops.

// CHECK-LABEL: func.func @linalg_pipeline_add_mul(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) -> memref<16xf32> {
// CHECK-NEXT:    %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:    taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1, %arg2 : memref<16xf32>, memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:      affine.for %arg7 = 0 to 16 {
// CHECK-NEXT:        %0 = affine.load %arg3[%arg7] : memref<16xf32>
// CHECK-NEXT:        %1 = affine.load %arg4[%arg7] : memref<16xf32>
// CHECK-NEXT:        %2 = affine.load %arg5[%arg7] : memref<16xf32>
// CHECK-NEXT:        %3 = arith.addf %0, %1 : f32
// CHECK-NEXT:        %4 = arith.mulf %3, %2 : f32
// CHECK-NEXT:        affine.store %4, %arg6[%arg7] : memref<16xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return %alloc : memref<16xf32>
// CHECK-NEXT:  }
func.func @linalg_pipeline_add_mul(
    %arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>)
    -> tensor<16xf32> {
  %e0 = tensor.empty() : tensor<16xf32>
  %sum = linalg.add ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
                    outs(%e0 : tensor<16xf32>) -> tensor<16xf32>
  %e1 = tensor.empty() : tensor<16xf32>
  %prod = linalg.mul ins(%sum, %arg2 : tensor<16xf32>, tensor<16xf32>)
                     outs(%e1 : tensor<16xf32>) -> tensor<16xf32>
  return %prod : tensor<16xf32>
}
