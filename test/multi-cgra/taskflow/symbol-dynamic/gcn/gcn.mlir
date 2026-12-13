// RUN: python3 %S/gcn_dynamic.py %t.linalg.mlir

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

// TASKFLOW:      %dim = memref.dim %arg1, %c0 : memref<?x?xf32>
// TASKFLOW-NEXT: %dim_0 = memref.dim %arg1, %c1 : memref<?x?xf32>
// TASKFLOW-NEXT: %dim_1 = memref.dim %arg0, %c0 : memref<?x8xf32>
// TASKFLOW-NEXT: %1 = arith.cmpi eq, %dim_0, %dim_1 : index
// TASKFLOW-NEXT: cf.assert %1, "mismatching contracting dimension for torch.aten.mm"
// TASKFLOW-NEXT: %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x8xf32>
// TASKFLOW-NEXT: taskflow.task

// NEURA:      {dlp_replicable = true, runtime_managable = true}
// NEURA:        counter_dynamism = "symbol_bound"
// NEURA:        neura.kernel inputs(
// NEURA:        counter_dynamism = "symbol_bound"
// NEURA:        neura.yield
