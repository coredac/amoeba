// RUN: python3 %S/conv1d_pipeline.py %t.linalg.mlir

// RUN: mlir-amoeba-opt %t.linalg.mlir \
// RUN:   --linalg-to-taskflow-pipeline \
// RUN:   -o %t.taskflow.mlir
// RUN: FileCheck --input-file=%t.taskflow.mlir %s --check-prefix=TASKFLOW

// RUN: mlir-amoeba-opt %t.taskflow.mlir \
// RUN:   --construct-hyperblock-from-task \
// RUN:   --cse \
// RUN:   --classify-task-and-counter \
// RUN:   --convert-taskflow-to-neura \
// RUN:   -o %t.neura.mlir
// RUN: FileCheck --input-file=%t.neura.mlir %s --check-prefix=NEURA

// TASKFLOW:      %alloc = memref.alloc(%5) {alignment = 64 : i64} : memref<1x16x?xf32>
// TASKFLOW-NEXT: taskflow.task @Task_0 ins(%cst, %5 : f32, index) outs(%alloc : memref<1x16x?xf32>) : (f32, index, memref<1x16x?xf32>) -> () {
// TASKFLOW-NEXT: ^bb0(%arg1: f32, %arg2: index, %arg3: memref<1x16x?xf32>):
// TASKFLOW-NEXT:   %c2_3 = arith.constant 2 : index
// TASKFLOW-NEXT:   %dim_4 = memref.dim %arg3, %c2_3 : memref<1x16x?xf32>
// TASKFLOW-NEXT:   affine.for %arg4 = 0 to 1 {
// TASKFLOW-NEXT:     affine.for %arg5 = 0 to 16 {
// TASKFLOW-NEXT:       affine.for %arg6 = 0 to %dim_4 {
// TASKFLOW-NEXT:         affine.store %arg1, %arg3[%arg4, %arg5, %arg6] : memref<1x16x?xf32>

// NEURA:      taskflow.task @Task_0 ins(%cst, %5 : f32, index) outs(%alloc : memref<1x16x?xf32>) {dlp_replicable = true, runtime_managable = true} : (f32, index, memref<1x16x?xf32>) -> () {
// NEURA:        counter_dynamism = "symbol_bound"
// NEURA:        neura.kernel inputs(
// NEURA:        counter_dynamism = "symbol_bound"
// NEURA:        neura.yield
