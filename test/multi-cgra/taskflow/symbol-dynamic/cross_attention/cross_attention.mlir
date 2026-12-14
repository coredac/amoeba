// RUN: python3 %S/cross_attention.py %t.linalg.mlir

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

// TASKFLOW:      %dim = memref.dim %arg0, %c0 : memref<?x64xf32>
// TASKFLOW-NEXT: %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x64xf32>
// TASKFLOW-NEXT: taskflow.task @Task_1 ins(%cst_1, %dim : f32, index) outs(%alloc : memref<?x64xf32>) : (f32, index, memref<?x64xf32>) -> () {
// TASKFLOW:        %dim_17 = memref.dim %arg4, %c0_16 : memref<?x64xf32>

// NEURA:      taskflow.task @Task_1 ins(%cst_1, %dim : f32, index) outs(%alloc : memref<?x64xf32>) {dlp_replicable = true, runtime_managable = true} : (f32, index, memref<?x64xf32>) -> () {
// NEURA:        counter_dynamism = "symbol_bound"
// NEURA:        neura.kernel inputs(
// NEURA:        counter_dynamism = "symbol_bound"
// NEURA:        neura.yield
