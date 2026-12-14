// RUN: python3 %S/transformer_block.py %t.linalg.mlir

// RUN: mlir-amoeba-opt %t.linalg.mlir \
// RUN:   --linalg-to-taskflow-pipeline \
// RUN:   -o %t.taskflow.mlir
// RUN: FileCheck --input-file=%t.taskflow.mlir %s --check-prefix=TASKFLOW

// TASKFLOW:      %dim = memref.dim %arg0, %c0 : memref<?x64xf32>
// TASKFLOW-NEXT: %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x64xf32>
// TASKFLOW-NEXT: taskflow.task @Task_1 ins(%cst_1, %dim : f32, index) outs(%alloc : memref<?x64xf32>) : (f32, index, memref<?x64xf32>) -> () {
// TASKFLOW-NEXT: ^bb0(%arg1: f32, %arg2: index, %arg3: memref<?x64xf32>):
// TASKFLOW-NEXT:   %c0_18 = arith.constant 0 : index
// TASKFLOW-NEXT:   %dim_19 = memref.dim %arg3, %c0_18 : memref<?x64xf32>
