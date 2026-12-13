// RUN: python3 %S/mlp_pipeline.py %t.linalg.mlir

// RUN: mlir-amoeba-opt %t.linalg.mlir \
// RUN:   --linalg-to-taskflow-pipeline \
// RUN:   -o %t.taskflow.mlir
// RUN: FileCheck --input-file=%t.taskflow.mlir %s --check-prefix=TASKFLOW

// TASKFLOW:      %dim = memref.dim %arg0, %c0 : memref<?x64xf32>
// TASKFLOW-NEXT: %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x128xf32>
// TASKFLOW-NEXT: taskflow.task @Task_1 ins(%cst, %dim : f32, index) outs(%alloc : memref<?x128xf32>) : (f32, index, memref<?x128xf32>) -> () {
// TASKFLOW-NEXT: ^bb0(%arg1: f32, %arg2: index, %arg3: memref<?x128xf32>):
// TASKFLOW-NEXT:   %c0_3 = arith.constant 0 : index
// TASKFLOW-NEXT:   %dim_4 = memref.dim %arg3, %c0_3 : memref<?x128xf32>
