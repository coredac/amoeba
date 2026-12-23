// RUN: mlir-amoeba-opt --linalg-to-taskflow-pipeline %s -o %t.mlir
// RUN: FileCheck %s --input-file=%t.mlir
// RUN: mlir-amoeba-opt %t.mlir \
// RUN:   --construct-hyperblock-from-task --cse --classify-task-and-counter \
// RUN:   --convert-taskflow-to-neura -o %t.neura.mlir
// RUN: FileCheck %s --input-file=%t.neura.mlir --check-prefix=NEURA

// Exercises --linalg-to-taskflow-pipeline end-to-end:
//   linalg-on-tensors -> tensor taskflow -> pre-bufferize fusion
//                     -> one-shot bufferization -> affine loops
//                     -> hyperblock/counter classification -> Neura.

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

// Exercises a shared dynamic-shape init tensor consumed by two matmuls:
// 1. Out-of-place bufferization inserts a leading memref.copy that must be
//    split into its own preceding taskflow.task so every task retains a single
//    top-level loop nest for hyperblock construction.
// 2. Dynamic bounds derived from memref.dim on task entry block arguments must
//    be classified as symbol_bound with runtime_managable = true.
//
// CHECK-LABEL: func.func @shared_dynamic_init_copy_split
// CHECK:         taskflow.task @Task_0
// CHECK:         taskflow.task @Task_1_copy ins(%[[INIT:.*]] : memref<?x16xf32>) outs(%[[BUF1:.*]] : memref<?x16xf32>)
// CHECK:           affine.for
// CHECK-NOT:       memref.copy
// CHECK:           taskflow.yield
// CHECK:         taskflow.task @Task_1 ins(%{{.*}}, %{{.*}}, %[[BUF1]] : {{.*}}) outs(%[[BUF1]] : memref<?x16xf32>)
// CHECK:           affine.for
// CHECK-NOT:       memref.copy
// CHECK:           taskflow.yield
// CHECK:         taskflow.task @Task_2_copy ins(%[[INIT]] : memref<?x16xf32>) outs(%[[BUF2:.*]] : memref<?x16xf32>)
// CHECK:         taskflow.task @Task_2 ins(%{{.*}}, %{{.*}}, %[[BUF2]] : {{.*}}) outs(%[[BUF2]] : memref<?x16xf32>)
//
// NEURA-LABEL: func.func @shared_dynamic_init_copy_split
// NEURA:         taskflow.task @Task_0 {{.*}} {dlp_replicable = true, runtime_managable = true}
// NEURA:           counter_dynamism = "symbol_bound"
// NEURA:         taskflow.task @Task_1_copy {{.*}} {dlp_replicable = true, runtime_managable = true}
// NEURA:           counter_dynamism = "symbol_bound"
// NEURA:         taskflow.task @Task_1 {{.*}} {dlp_replicable = true, runtime_managable = true}
// NEURA:           counter_dynamism = "symbol_bound"
// NEURA:         taskflow.task @Task_2_copy {{.*}} {dlp_replicable = true, runtime_managable = true}
// NEURA:         taskflow.task @Task_2 {{.*}} {dlp_replicable = true, runtime_managable = true}
func.func @shared_dynamic_init_copy_split(
    %arg0: tensor<?x8xf32>, %arg1: tensor<8x16xf32>, %arg2: tensor<8x16xf32>)
    -> (tensor<?x16xf32>, tensor<?x16xf32>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %dim = tensor.dim %arg0, %c0 : tensor<?x8xf32>
  %empty = tensor.empty(%dim) : tensor<?x16xf32>
  %init = linalg.fill ins(%cst : f32) outs(%empty : tensor<?x16xf32>) -> tensor<?x16xf32>
  %mm0 = linalg.matmul ins(%arg0, %arg1 : tensor<?x8xf32>, tensor<8x16xf32>)
                       outs(%init : tensor<?x16xf32>) -> tensor<?x16xf32>
  %mm1 = linalg.matmul ins(%arg0, %arg2 : tensor<?x8xf32>, tensor<8x16xf32>)
                       outs(%init : tensor<?x16xf32>) -> tensor<?x16xf32>
  return %mm0, %mm1 : tensor<?x16xf32>, tensor<?x16xf32>
}
