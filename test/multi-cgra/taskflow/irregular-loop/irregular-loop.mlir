// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: -o %t.serialized.mlir
// RUN: FileCheck %s --input-file=%t.serialized.mlir --check-prefixes=SERIALIZED

// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: --affine-loop-perfection \
// RUN: -o %t.perfect.mlir
// RUN: FileCheck %s --input-file=%t.perfect.mlir --check-prefixes=PERFECT

// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: --convert-affine-to-taskflow \
// RUN: -o %t.taskflow.mlir
// RUN: FileCheck %s --input-file=%t.taskflow.mlir --check-prefixes=TASKFLOW

// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: --convert-affine-to-taskflow \
// RUN: --construct-hyperblock-from-task \
// RUN: --convert-taskflow-to-neura \
// RUN: --architecture-spec=%S/../../../archspec/architecture.yaml \
// RUN: -o %t.kernel.mlir
// RUN: FileCheck %s --input-file=%t.kernel.mlir --check-prefixes=KERNEL

// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: --convert-affine-to-taskflow \
// RUN: --construct-hyperblock-from-task \
// RUN: -o %t.hyperblock.mlir
// RUN: FileCheck %s --input-file=%t.hyperblock.mlir --check-prefixes=HYPERBLOCK


// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: --convert-affine-to-taskflow \
// RUN: --construct-hyperblock-from-task \
// RUN: '--orchestrate-tasks-on-accelerators=scheduling-mode=spatial-temporal' \
// RUN: --architecture-spec=%S/../../../archspec/architecture_4x4.yaml \
// RUN: -o %t.map_4x4_spatial_temporal.mlir
// RUN: FileCheck %s --input-file=%t.map_4x4_spatial_temporal.mlir --check-prefixes=MAP-SPATIAL-TEMPORAL-4x4

// SMALL-GRID-1x1: Tests spatial-temporal mapping on a 1x1 CGRA grid.
// SMALL-GRID-1x1: 3 tasks must time-multiplex on the single CGRA.
// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: --convert-affine-to-taskflow \
// RUN: --construct-hyperblock-from-task \
// RUN: '--orchestrate-tasks-on-accelerators=scheduling-mode=spatial-temporal' \
// RUN: --architecture-spec=%S/../../../archspec/architecture_with_counter.yaml \
// RUN: -o %t.map_1x1_spatial_temporal.mlir
// RUN: FileCheck %s --input-file=%t.map_1x1_spatial_temporal.mlir --check-prefixes=MAP-SPATIAL-TEMPORAL-1x1

// SMALL-GRID-1x2: Tests spatial-temporal mapping on a 1x2 CGRA grid.
// SMALL-GRID-1x2: 2 CGRAs for 3 tasks — forces at least one temporal reuse.
// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: --convert-affine-to-taskflow \
// RUN: --construct-hyperblock-from-task \
// RUN: '--orchestrate-tasks-on-accelerators=scheduling-mode=spatial-temporal' \
// RUN: --architecture-spec=%S/../../../archspec/architecture_1x2.yaml \
// RUN: -o %t.map_1x2_spatial_temporal.mlir
// RUN: FileCheck %s --input-file=%t.map_1x2_spatial_temporal.mlir --check-prefixes=MAP-SPATIAL-TEMPORAL-1x2

// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: --convert-affine-to-taskflow \
// RUN: --construct-hyperblock-from-task \
// RUN: '--orchestrate-tasks-on-accelerators=scheduling-mode=spatial' \
// RUN: --architecture-spec=%S/../../../archspec/architecture_4x4.yaml \
// RUN: -o %t.map_4x4_spatial.mlir
// RUN: FileCheck %s --input-file=%t.map_4x4_spatial.mlir --check-prefixes=MAP-SPATIAL

// RUN: mlir-amoeba-opt %s --affine-loop-tree-serialization \
// RUN: --affine-loop-perfection \
// RUN: --convert-affine-to-taskflow \
// RUN: --construct-hyperblock-from-task \
// RUN: --classify-task-and-counter \
// RUN: --convert-taskflow-to-neura \
// RUN: --lower-affine \
// RUN: --convert-scf-to-cf \
// RUN: --convert-cf-to-llvm \
// RUN: --assign-accelerator \
// RUN: --lower-memref-to-neura \
// RUN: --lower-arith-to-neura \
// RUN: --lower-builtin-to-neura \
// RUN: --lower-llvm-to-neura \
// RUN: --promote-input-arg-to-const \
// RUN: --fold-constant \
// RUN: --canonicalize-return \
// RUN: --canonicalize-live-in \
// RUN: --leverage-predicated-value \
// RUN: --transform-ctrl-to-data-flow \
// RUN: --fold-constant \
// RUN: '--resource-aware-task-optimization=balance-skip-mapper=false' \
// RUN: --architecture-spec=%S/../../../archspec/architecture_with_counter.yaml \
// RUN: -o %t.resopt.mlir
// RUN: FileCheck %s --input-file=%t.resopt.mlir --check-prefixes=RESOPT
#set = affine_set<(d0, d1) : (d0 - 3 == 0, d1 - 7 == 0)>
module attributes {} {
  func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
    %c2_i32 = arith.constant 2 : i32
    %c8_i32 = arith.constant 8 : i32
    %c0_i32 = arith.constant 0 : i32
    %alloca = memref.alloca() : memref<i32>
    %alloca_0 = memref.alloca() : memref<4x8xi32>
    %0 = affine.for %arg0 = 0 to 5 iter_args(%arg1 = %c0_i32) -> (i32) {
      %2 = arith.index_cast %arg0 : index to i32
      %3 = arith.addi %arg1, %2 : i32
      affine.yield %3 : i32
    }
    affine.for %arg0 = 0 to 4 {
      %2 = arith.index_cast %arg0 : index to i32
      %3 = arith.muli %2, %c8_i32 : i32
      affine.for %arg1 = 0 to 8 {
        %4 = arith.index_cast %arg1 : index to i32
        %5 = arith.addi %3, %4 : i32
        affine.store %5, %alloca_0[%arg0, %arg1] : memref<4x8xi32>
      }
      affine.for %arg1 = 0 to 8 {
        %4 = affine.load %alloca_0[%arg0, %arg1] : memref<4x8xi32>
        %5 = arith.addi %4, %0 : i32
        affine.if #set(%arg0, %arg1) {
          affine.store %5, %alloca[] : memref<i32>
          %6 = arith.muli %5, %c2_i32 : i32
          affine.store %6, %alloca[] : memref<i32>
        }
      }
    }
    %1 = affine.load %alloca[] : memref<i32>
    return %1 : i32
  }
}

// SERIALIZED:      #set = affine_set<(d0, d1) : (d0 - 3 == 0, d1 - 7 == 0)>
// SERIALIZED-NEXT: module {
// SERIALIZED-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// SERIALIZED-NEXT:     %c2_i32 = arith.constant 2 : i32
// SERIALIZED-NEXT:     %c8_i32 = arith.constant 8 : i32
// SERIALIZED-NEXT:     %c0_i32 = arith.constant 0 : i32
// SERIALIZED-NEXT:     %alloca = memref.alloca() : memref<i32>
// SERIALIZED-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// SERIALIZED-NEXT:     %0 = affine.for %arg0 = 0 to 5 iter_args(%arg1 = %c0_i32) -> (i32) {
// SERIALIZED-NEXT:       %2 = arith.index_cast %arg0 : index to i32
// SERIALIZED-NEXT:       %3 = arith.addi %arg1, %2 : i32
// SERIALIZED-NEXT:       affine.yield %3 : i32
// SERIALIZED-NEXT:     }
// SERIALIZED-NEXT:     affine.for %arg0 = 0 to 4 {
// SERIALIZED-NEXT:       %2 = arith.index_cast %arg0 : index to i32
// SERIALIZED-NEXT:       %3 = arith.muli %2, %c8_i32 : i32
// SERIALIZED-NEXT:       affine.for %arg1 = 0 to 8 {
// SERIALIZED-NEXT:         %4 = arith.index_cast %arg1 : index to i32
// SERIALIZED-NEXT:         %5 = arith.addi %3, %4 : i32
// SERIALIZED-NEXT:         affine.store %5, %alloca_0[%arg0, %arg1] : memref<4x8xi32>
// SERIALIZED-NEXT:       }
// SERIALIZED-NEXT:     }
// SERIALIZED-NEXT:     affine.for %arg0 = 0 to 4 {
// SERIALIZED-NEXT:       %2 = arith.index_cast %arg0 : index to i32
// SERIALIZED-NEXT:       %3 = arith.muli %2, %c8_i32 : i32
// SERIALIZED-NEXT:       affine.for %arg1 = 0 to 8 {
// SERIALIZED-NEXT:         %4 = affine.load %alloca_0[%arg0, %arg1] : memref<4x8xi32>
// SERIALIZED-NEXT:         %5 = arith.addi %4, %0 : i32
// SERIALIZED-NEXT:         affine.if #set(%arg0, %arg1) {
// SERIALIZED-NEXT:           affine.store %5, %alloca[] : memref<i32>
// SERIALIZED-NEXT:           %6 = arith.muli %5, %c2_i32 : i32
// SERIALIZED-NEXT:           affine.store %6, %alloca[] : memref<i32>
// SERIALIZED-NEXT:         }
// SERIALIZED-NEXT:       }
// SERIALIZED-NEXT:     }
// SERIALIZED-NEXT:     %1 = affine.load %alloca[] : memref<i32>
// SERIALIZED-NEXT:     return %1 : i32
// SERIALIZED-NEXT:   }
// SERIALIZED-NEXT: }

// PERFECT:      #set = affine_set<(d0, d1) : (d0 - 3 == 0, d1 - 7 == 0)>
// PERFECT-NEXT: module {
// PERFECT-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// PERFECT-NEXT:     %c2_i32 = arith.constant 2 : i32
// PERFECT-NEXT:     %c8_i32 = arith.constant 8 : i32
// PERFECT-NEXT:     %c0_i32 = arith.constant 0 : i32
// PERFECT-NEXT:     %alloca = memref.alloca() : memref<i32>
// PERFECT-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// PERFECT-NEXT:     %0 = affine.for %arg0 = 0 to 5 iter_args(%arg1 = %c0_i32) -> (i32) {
// PERFECT-NEXT:       %2 = arith.index_cast %arg0 : index to i32
// PERFECT-NEXT:       %3 = arith.addi %arg1, %2 : i32
// PERFECT-NEXT:       affine.yield %3 : i32
// PERFECT-NEXT:     }
// PERFECT-NEXT:     affine.for %arg0 = 0 to 4 {
// PERFECT-NEXT:       affine.for %arg1 = 0 to 8 {
// PERFECT-NEXT:         %2 = arith.index_cast %arg0 : index to i32
// PERFECT-NEXT:         %3 = arith.muli %2, %c8_i32 : i32
// PERFECT-NEXT:         %4 = arith.index_cast %arg1 : index to i32
// PERFECT-NEXT:         %5 = arith.addi %3, %4 : i32
// PERFECT-NEXT:         affine.store %5, %alloca_0[%arg0, %arg1] : memref<4x8xi32>
// PERFECT-NEXT:       }
// PERFECT-NEXT:     }
// PERFECT-NEXT:     affine.for %arg0 = 0 to 4 {
// PERFECT-NEXT:       affine.for %arg1 = 0 to 8 {
// PERFECT-NEXT:         %2 = arith.index_cast %arg0 : index to i32
// PERFECT-NEXT:         %3 = arith.muli %2, %c8_i32 : i32
// PERFECT-NEXT:         %4 = affine.load %alloca_0[%arg0, %arg1] : memref<4x8xi32>
// PERFECT-NEXT:         %5 = arith.addi %4, %0 : i32
// PERFECT-NEXT:         affine.if #set(%arg0, %arg1) {
// PERFECT-NEXT:           affine.store %5, %alloca[] : memref<i32>
// PERFECT-NEXT:           %6 = arith.muli %5, %c2_i32 : i32
// PERFECT-NEXT:           affine.store %6, %alloca[] : memref<i32>
// PERFECT-NEXT:         }
// PERFECT-NEXT:       }
// PERFECT-NEXT:     }
// PERFECT-NEXT:     %1 = affine.load %alloca[] : memref<i32>
// PERFECT-NEXT:     return %1 : i32
// PERFECT-NEXT:   }
// PERFECT-NEXT: }

// TASKFLOW:      #set = affine_set<(d0, d1) : (d0 - 3 == 0, d1 - 7 == 0)>
// TASKFLOW-NEXT: module {
// TASKFLOW-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// TASKFLOW-NEXT:     %c2_i32 = arith.constant 2 : i32
// TASKFLOW-NEXT:     %c8_i32 = arith.constant 8 : i32
// TASKFLOW-NEXT:     %c0_i32 = arith.constant 0 : i32
// TASKFLOW-NEXT:     %alloca = memref.alloca() : memref<i32>
// TASKFLOW-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// TASKFLOW-NEXT:     %0 = taskflow.task @Task_0 ins(%c0_i32 : i32) : (i32) -> (i32) {
// TASKFLOW-NEXT:     ^bb0(%arg0: i32):
// TASKFLOW-NEXT:       %2 = affine.for %arg1 = 0 to 5 iter_args(%arg2 = %arg0) -> (i32) {
// TASKFLOW-NEXT:         %3 = arith.index_cast %arg1 : index to i32
// TASKFLOW-NEXT:         %4 = arith.addi %arg2, %3 : i32
// TASKFLOW-NEXT:         affine.yield %4 : i32
// TASKFLOW-NEXT:       }
// TASKFLOW-NEXT:       taskflow.yield %2 : i32
// TASKFLOW-NEXT:     }
// TASKFLOW-NEXT:     taskflow.task @Task_1 ins(%c8_i32 : i32) outs(%alloca_0 : memref<4x8xi32>) : (i32, memref<4x8xi32>) -> () {
// TASKFLOW-NEXT:     ^bb0(%arg0: i32, %arg1: memref<4x8xi32>):
// TASKFLOW-NEXT:       affine.for %arg2 = 0 to 4 {
// TASKFLOW-NEXT:         %2 = arith.index_cast %arg2 : index to i32
// TASKFLOW-NEXT:         %3 = arith.muli %2, %arg0 : i32
// TASKFLOW-NEXT:         affine.for %arg3 = 0 to 8 {
// TASKFLOW-NEXT:           %4 = arith.index_cast %arg3 : index to i32
// TASKFLOW-NEXT:           %5 = arith.addi %3, %4 : i32
// TASKFLOW-NEXT:           affine.store %5, %arg1[%arg2, %arg3] : memref<4x8xi32>
// TASKFLOW-NEXT:         }
// TASKFLOW-NEXT:       }
// TASKFLOW-NEXT:       taskflow.yield
// TASKFLOW-NEXT:     }
// TASKFLOW-NEXT:     taskflow.task @Task_2 ins(%alloca_0, %c8_i32, %0, %c2_i32 : memref<4x8xi32>, i32, i32, i32) outs(%alloca : memref<i32>) : (memref<4x8xi32>, i32, i32, i32, memref<i32>) -> () {
// TASKFLOW-NEXT:     ^bb0(%arg0: memref<4x8xi32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<i32>):
// TASKFLOW-NEXT:       affine.for %arg5 = 0 to 4 {
// TASKFLOW-NEXT:         %2 = arith.index_cast %arg5 : index to i32
// TASKFLOW-NEXT:         %3 = arith.muli %2, %arg1 : i32
// TASKFLOW-NEXT:         affine.for %arg6 = 0 to 8 {
// TASKFLOW-NEXT:           %4 = affine.load %arg0[%arg5, %arg6] : memref<4x8xi32>
// TASKFLOW-NEXT:           %5 = arith.addi %4, %arg2 : i32
// TASKFLOW-NEXT:           affine.if #set(%arg5, %arg6) {
// TASKFLOW-NEXT:             affine.store %5, %arg4[] : memref<i32>
// TASKFLOW-NEXT:             %6 = arith.muli %5, %arg3 : i32
// TASKFLOW-NEXT:             affine.store %6, %arg4[] : memref<i32>
// TASKFLOW-NEXT:           }
// TASKFLOW-NEXT:         }
// TASKFLOW-NEXT:       }
// TASKFLOW-NEXT:       taskflow.yield
// TASKFLOW-NEXT:     }
// TASKFLOW-NEXT:     %1 = affine.load %alloca[] : memref<i32>
// TASKFLOW-NEXT:     return %1 : i32
// TASKFLOW-NEXT:   }
// TASKFLOW-NEXT: }

// KERNEL:      module {
// KERNEL-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// KERNEL-NEXT:     %c2_i32 = arith.constant 2 : i32
// KERNEL-NEXT:     %c8_i32 = arith.constant 8 : i32
// KERNEL-NEXT:     %c0_i32 = arith.constant 0 : i32
// KERNEL-NEXT:     %alloca = memref.alloca() : memref<i32>
// KERNEL-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// KERNEL-NEXT:     %0 = taskflow.task @Task_0 ins(%c0_i32 : i32) : (i32) -> (i32) {
// KERNEL-NEXT:     ^bb0(%arg0: i32):
// KERNEL-NEXT:       %2 = neura.kernel inputs(%arg0 : i32) {
// KERNEL-NEXT:       ^bb0(%arg1: i32):
// KERNEL-NEXT:         %c0 = arith.constant 0 : index
// KERNEL-NEXT:         %c5 = arith.constant 5 : index
// KERNEL-NEXT:         %c1 = arith.constant 1 : index
// KERNEL-NEXT:         %3 = scf.for %arg2 = %c0 to %c5 step %c1 iter_args(%arg3 = %arg1) -> (i32) {
// KERNEL-NEXT:           %4 = arith.index_cast %arg2 : index to i32
// KERNEL-NEXT:           %5 = arith.addi %arg3, %4 : i32
// KERNEL-NEXT:           scf.yield %5 : i32
// KERNEL-NEXT:         }
// KERNEL-NEXT:         neura.yield results(%3 : i32)
// KERNEL-NEXT:       } : i32
// KERNEL-NEXT:       taskflow.yield %2 : i32
// KERNEL-NEXT:     }
// KERNEL-NEXT:     taskflow.task @Task_1 ins(%c8_i32 : i32) outs(%alloca_0 : memref<4x8xi32>) : (i32, memref<4x8xi32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg0: i32, %arg1: memref<4x8xi32>):
// KERNEL-NEXT:       affine.for %arg2 = 0 to 4 {
// KERNEL-NEXT:         %2 = arith.index_cast %arg2 : index to i32
// KERNEL-NEXT:         %3 = arith.muli %2, %arg0 : i32
// KERNEL-NEXT:         neura.kernel inputs(%3, %arg1, %arg2 : i32, memref<4x8xi32>, index) {
// KERNEL-NEXT:         ^bb0(%arg3: i32, %arg4: memref<4x8xi32>, %arg5: index):
// KERNEL-NEXT:           %c0 = arith.constant 0 : index
// KERNEL-NEXT:           %c8 = arith.constant 8 : index
// KERNEL-NEXT:           %c1 = arith.constant 1 : index
// KERNEL-NEXT:           scf.for %arg6 = %c0 to %c8 step %c1 {
// KERNEL-NEXT:             %4 = arith.index_cast %arg6 : index to i32
// KERNEL-NEXT:             %5 = arith.addi %arg3, %4 : i32
// KERNEL-NEXT:             memref.store %5, %arg4[%arg5, %arg6] : memref<4x8xi32>
// KERNEL-NEXT:           }
// KERNEL-NEXT:           neura.yield
// KERNEL-NEXT:         }
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     taskflow.task @Task_2 ins(%alloca_0, %c8_i32, %0, %c2_i32 : memref<4x8xi32>, i32, i32, i32) outs(%alloca : memref<i32>) : (memref<4x8xi32>, i32, i32, i32, memref<i32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg0: memref<4x8xi32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<i32>):
// KERNEL-NEXT:       affine.for %arg5 = 0 to 4 {
// KERNEL-NEXT:         neura.kernel inputs(%arg0, %arg5, %arg2, %arg4, %arg3 : memref<4x8xi32>, index, i32, memref<i32>, i32) {
// KERNEL-NEXT:         ^bb0(%arg6: memref<4x8xi32>, %arg7: index, %arg8: i32, %arg9: memref<i32>, %arg10: i32):
// KERNEL-NEXT:           %c-3 = arith.constant -3 : index
// KERNEL-NEXT:           %c-7 = arith.constant -7 : index
// KERNEL-NEXT:           %c0 = arith.constant 0 : index
// KERNEL-NEXT:           %c8 = arith.constant 8 : index
// KERNEL-NEXT:           %c1 = arith.constant 1 : index
// KERNEL-NEXT:           scf.for %arg11 = %c0 to %c8 step %c1 {
// KERNEL-NEXT:             %2 = memref.load %arg6[%arg7, %arg11] : memref<4x8xi32>
// KERNEL-NEXT:             %3 = arith.addi %2, %arg8 : i32
// KERNEL-NEXT:             %4 = arith.addi %arg7, %c-3 : index
// KERNEL-NEXT:             %5 = arith.cmpi eq, %4, %c0 : index
// KERNEL-NEXT:             %6 = arith.addi %arg11, %c-7 : index
// KERNEL-NEXT:             %7 = arith.cmpi eq, %6, %c0 : index
// KERNEL-NEXT:             %8 = arith.andi %5, %7 : i1
// KERNEL-NEXT:             scf.if %8 {
// KERNEL-NEXT:               memref.store %3, %arg9[] : memref<i32>
// KERNEL-NEXT:               %9 = arith.muli %3, %arg10 : i32
// KERNEL-NEXT:               memref.store %9, %arg9[] : memref<i32>
// KERNEL-NEXT:             }
// KERNEL-NEXT:           }
// KERNEL-NEXT:           neura.yield
// KERNEL-NEXT:         }
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %1 = affine.load %alloca[] : memref<i32>
// KERNEL-NEXT:     return %1 : i32
// KERNEL-NEXT:   }
// KERNEL-NEXT: }

// HYPERBLOCK:      module {
// HYPERBLOCK-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// HYPERBLOCK-NEXT:     %c2_i32 = arith.constant 2 : i32
// HYPERBLOCK-NEXT:     %c8_i32 = arith.constant 8 : i32
// HYPERBLOCK-NEXT:     %c0_i32 = arith.constant 0 : i32
// HYPERBLOCK-NEXT:     %alloca = memref.alloca() : memref<i32>
// HYPERBLOCK-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// HYPERBLOCK-NEXT:     %0 = taskflow.task @Task_0 ins(%c0_i32 : i32) : (i32) -> (i32) {
// HYPERBLOCK-NEXT:     ^bb0(%arg0: i32):
// HYPERBLOCK-NEXT:       %c0 = arith.constant 0 : index
// HYPERBLOCK-NEXT:       %c5 = arith.constant 5 : index
// HYPERBLOCK-NEXT:       %c1 = arith.constant 1 : index
// HYPERBLOCK-NEXT:       %2 = taskflow.counter from %c0 to %c5 step %c1 : index
// HYPERBLOCK-NEXT:       %3 = "taskflow.hyperblock"(%2, %arg0) <{operandSegmentSizes = array<i32: 1, 1>}> ({
// HYPERBLOCK-NEXT:       ^bb0(%arg1: index, %arg2: i32):
// HYPERBLOCK-NEXT:         %4 = arith.index_cast %arg1 : index to i32
// HYPERBLOCK-NEXT:         %5 = arith.addi %arg2, %4 : i32
// HYPERBLOCK-NEXT:         taskflow.hyperblock.yield iter_args_next(%5 : i32) results(%5 : i32)
// HYPERBLOCK-NEXT:       }) : (index, i32) -> i32
// HYPERBLOCK-NEXT:       taskflow.yield %3 : i32
// HYPERBLOCK-NEXT:     }
// HYPERBLOCK-NEXT:     taskflow.task @Task_1 ins(%c8_i32 : i32) outs(%alloca_0 : memref<4x8xi32>) : (i32, memref<4x8xi32>) -> () {
// HYPERBLOCK-NEXT:     ^bb0(%arg0: i32, %arg1: memref<4x8xi32>):
// HYPERBLOCK-NEXT:       %c0 = arith.constant 0 : index
// HYPERBLOCK-NEXT:       %c4 = arith.constant 4 : index
// HYPERBLOCK-NEXT:       %c1 = arith.constant 1 : index
// HYPERBLOCK-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// HYPERBLOCK-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// HYPERBLOCK-NEXT:       ^bb0(%arg2: index):
// HYPERBLOCK-NEXT:         %3 = arith.index_cast %arg2 : index to i32
// HYPERBLOCK-NEXT:         %4 = arith.muli %3, %arg0 : i32
// HYPERBLOCK-NEXT:         %c0_1 = arith.constant 0 : index
// HYPERBLOCK-NEXT:         %c8 = arith.constant 8 : index
// HYPERBLOCK-NEXT:         %c1_2 = arith.constant 1 : index
// HYPERBLOCK-NEXT:         scf.for %arg3 = %c0_1 to %c8 step %c1_2 {
// HYPERBLOCK-NEXT:           %5 = arith.index_cast %arg3 : index to i32
// HYPERBLOCK-NEXT:           %6 = arith.addi %4, %5 : i32
// HYPERBLOCK-NEXT:           memref.store %6, %arg1[%arg2, %arg3] : memref<4x8xi32>
// HYPERBLOCK-NEXT:         }
// HYPERBLOCK-NEXT:         taskflow.hyperblock.yield
// HYPERBLOCK-NEXT:       }) : (index) -> ()
// HYPERBLOCK-NEXT:       taskflow.yield
// HYPERBLOCK-NEXT:     }
// HYPERBLOCK-NEXT:     taskflow.task @Task_2 ins(%alloca_0, %c8_i32, %0, %c2_i32 : memref<4x8xi32>, i32, i32, i32) outs(%alloca : memref<i32>) : (memref<4x8xi32>, i32, i32, i32, memref<i32>) -> () {
// HYPERBLOCK-NEXT:     ^bb0(%arg0: memref<4x8xi32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<i32>):
// HYPERBLOCK-NEXT:       %c0 = arith.constant 0 : index
// HYPERBLOCK-NEXT:       %c4 = arith.constant 4 : index
// HYPERBLOCK-NEXT:       %c1 = arith.constant 1 : index
// HYPERBLOCK-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// HYPERBLOCK-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// HYPERBLOCK-NEXT:       ^bb0(%arg5: index):
// HYPERBLOCK-NEXT:         %3 = arith.index_cast %arg5 : index to i32
// HYPERBLOCK-NEXT:         %4 = arith.muli %3, %arg1 : i32
// HYPERBLOCK-NEXT:         %c0_1 = arith.constant 0 : index
// HYPERBLOCK-NEXT:         %c8 = arith.constant 8 : index
// HYPERBLOCK-NEXT:         %c1_2 = arith.constant 1 : index
// HYPERBLOCK-NEXT:         scf.for %arg6 = %c0_1 to %c8 step %c1_2 {
// HYPERBLOCK-NEXT:           %5 = memref.load %arg0[%arg5, %arg6] : memref<4x8xi32>
// HYPERBLOCK-NEXT:           %6 = arith.addi %5, %arg2 : i32
// HYPERBLOCK-NEXT:           %c0_3 = arith.constant 0 : index
// HYPERBLOCK-NEXT:           %c-3 = arith.constant -3 : index
// HYPERBLOCK-NEXT:           %7 = arith.addi %arg5, %c-3 : index
// HYPERBLOCK-NEXT:           %8 = arith.cmpi eq, %7, %c0_3 : index
// HYPERBLOCK-NEXT:           %c-7 = arith.constant -7 : index
// HYPERBLOCK-NEXT:           %9 = arith.addi %arg6, %c-7 : index
// HYPERBLOCK-NEXT:           %10 = arith.cmpi eq, %9, %c0_3 : index
// HYPERBLOCK-NEXT:           %11 = arith.andi %8, %10 : i1
// HYPERBLOCK-NEXT:           scf.if %11 {
// HYPERBLOCK-NEXT:             memref.store %6, %arg4[] : memref<i32>
// HYPERBLOCK-NEXT:             %12 = arith.muli %6, %arg3 : i32
// HYPERBLOCK-NEXT:             memref.store %12, %arg4[] : memref<i32>
// HYPERBLOCK-NEXT:           }
// HYPERBLOCK-NEXT:         }
// HYPERBLOCK-NEXT:         taskflow.hyperblock.yield
// HYPERBLOCK-NEXT:       }) : (index) -> ()
// HYPERBLOCK-NEXT:       taskflow.yield
// HYPERBLOCK-NEXT:     }
// HYPERBLOCK-NEXT:     %1 = affine.load %alloca[] : memref<i32>
// HYPERBLOCK-NEXT:     return %1 : i32
// HYPERBLOCK-NEXT:   }
// HYPERBLOCK-NEXT: }

// MAP-SPATIAL-TEMPORAL-4x4:      module {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %c2_i32 = arith.constant 2 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %c8_i32 = arith.constant 8 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %c0_i32 = arith.constant 0 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %alloca = memref.alloca() : memref<i32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %0 = taskflow.task @Task_0 ins(%c0_i32 : i32) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = []}} : (i32) -> (i32) {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg0: i32):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c5 = arith.constant 5 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %2 = taskflow.counter from %c0 to %c5 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %3 = "taskflow.hyperblock"(%2, %arg0) <{operandSegmentSizes = array<i32: 1, 1>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg1: index, %arg2: i32):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %4 = arith.index_cast %arg1 : index to i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %5 = arith.addi %arg2, %4 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield iter_args_next(%5 : i32) results(%5 : i32)
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index, i32) -> i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield %3 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     taskflow.task @Task_1 ins(%c8_i32 : i32) outs(%alloca_0 : memref<4x8xi32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 2 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = [{col = 2 : i32, row = 0 : i32}]}} : (i32, memref<4x8xi32>) -> () {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg0: i32, %arg1: memref<4x8xi32>):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c4 = arith.constant 4 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg2: index):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %3 = arith.index_cast %arg2 : index to i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %4 = arith.muli %3, %arg0 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %c0_1 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %c1_2 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         scf.for %arg3 = %c0_1 to %c8 step %c1_2 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %5 = arith.index_cast %arg3 : index to i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %6 = arith.addi %4, %5 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           memref.store %6, %arg1[%arg2, %arg3] : memref<4x8xi32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index) -> ()
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     taskflow.task @Task_2 ins(%alloca_0, %c8_i32, %0, %c2_i32 : memref<4x8xi32>, i32, i32, i32) outs(%alloca : memref<i32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 2 : i32, row = 0 : i32}], write_sram_locations = [{col = 1 : i32, row = 0 : i32}]}} : (memref<4x8xi32>, i32, i32, i32, memref<i32>) -> () {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg0: memref<4x8xi32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<i32>):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c4 = arith.constant 4 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg5: index):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %3 = arith.index_cast %arg5 : index to i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %4 = arith.muli %3, %arg1 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %c0_1 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %c1_2 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         scf.for %arg6 = %c0_1 to %c8 step %c1_2 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %5 = memref.load %arg0[%arg5, %arg6] : memref<4x8xi32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %6 = arith.addi %5, %arg2 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %c0_3 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %c-3 = arith.constant -3 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %7 = arith.addi %arg5, %c-3 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %8 = arith.cmpi eq, %7, %c0_3 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %c-7 = arith.constant -7 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %9 = arith.addi %arg6, %c-7 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %10 = arith.cmpi eq, %9, %c0_3 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           %11 = arith.andi %8, %10 : i1
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           scf.if %11 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:             memref.store %6, %arg4[] : memref<i32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:             %12 = arith.muli %6, %arg3 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:             memref.store %12, %arg4[] : memref<i32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index) -> ()
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %1 = affine.load %alloca[] : memref<i32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     return %1 : i32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:   }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT: }

// MAP-SPATIAL-TEMPORAL-1x1:      module {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %c2_i32 = arith.constant 2 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %c8_i32 = arith.constant 8 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %c0_i32 = arith.constant 0 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %alloca = memref.alloca() : memref<i32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %0 = taskflow.task @Task_0 ins(%c0_i32 : i32) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = []}} : (i32) -> (i32) {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg0: i32):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c5 = arith.constant 5 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %2 = taskflow.counter from %c0 to %c5 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %3 = "taskflow.hyperblock"(%2, %arg0) <{operandSegmentSizes = array<i32: 1, 1>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg1: index, %arg2: i32):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %4 = arith.index_cast %arg1 : index to i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %5 = arith.addi %arg2, %4 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield iter_args_next(%5 : i32) results(%5 : i32)
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index, i32) -> i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield %3 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     taskflow.task @Task_1 ins(%c8_i32 : i32) outs(%alloca_0 : memref<4x8xi32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 1 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (i32, memref<4x8xi32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg0: i32, %arg1: memref<4x8xi32>):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c4 = arith.constant 4 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg2: index):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %3 = arith.index_cast %arg2 : index to i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %4 = arith.muli %3, %arg0 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %c0_1 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %c1_2 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         scf.for %arg3 = %c0_1 to %c8 step %c1_2 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %5 = arith.index_cast %arg3 : index to i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %6 = arith.addi %4, %5 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           memref.store %6, %arg1[%arg2, %arg3] : memref<4x8xi32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index) -> ()
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     taskflow.task @Task_2 ins(%alloca_0, %c8_i32, %0, %c2_i32 : memref<4x8xi32>, i32, i32, i32) outs(%alloca : memref<i32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 2 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<4x8xi32>, i32, i32, i32, memref<i32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg0: memref<4x8xi32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<i32>):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c4 = arith.constant 4 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg5: index):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %3 = arith.index_cast %arg5 : index to i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %4 = arith.muli %3, %arg1 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %c0_1 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %c1_2 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         scf.for %arg6 = %c0_1 to %c8 step %c1_2 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %5 = memref.load %arg0[%arg5, %arg6] : memref<4x8xi32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %6 = arith.addi %5, %arg2 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %c0_3 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %c-3 = arith.constant -3 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %7 = arith.addi %arg5, %c-3 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %8 = arith.cmpi eq, %7, %c0_3 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %c-7 = arith.constant -7 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %9 = arith.addi %arg6, %c-7 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %10 = arith.cmpi eq, %9, %c0_3 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           %11 = arith.andi %8, %10 : i1
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           scf.if %11 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:             memref.store %6, %arg4[] : memref<i32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:             %12 = arith.muli %6, %arg3 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:             memref.store %12, %arg4[] : memref<i32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index) -> ()
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %1 = affine.load %alloca[] : memref<i32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     return %1 : i32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:   }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT: }

// MAP-SPATIAL-TEMPORAL-1x2:      module {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %c2_i32 = arith.constant 2 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %c8_i32 = arith.constant 8 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %c0_i32 = arith.constant 0 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %alloca = memref.alloca() : memref<i32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %0 = taskflow.task @Task_0 ins(%c0_i32 : i32) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = []}} : (i32) -> (i32) {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg0: i32):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c5 = arith.constant 5 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %2 = taskflow.counter from %c0 to %c5 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %3 = "taskflow.hyperblock"(%2, %arg0) <{operandSegmentSizes = array<i32: 1, 1>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg1: index, %arg2: i32):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %4 = arith.index_cast %arg1 : index to i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %5 = arith.addi %arg2, %4 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield iter_args_next(%5 : i32) results(%5 : i32)
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index, i32) -> i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield %3 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     taskflow.task @Task_1 ins(%c8_i32 : i32) outs(%alloca_0 : memref<4x8xi32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = [{col = 1 : i32, row = 0 : i32}]}} : (i32, memref<4x8xi32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg0: i32, %arg1: memref<4x8xi32>):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c4 = arith.constant 4 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg2: index):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %3 = arith.index_cast %arg2 : index to i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %4 = arith.muli %3, %arg0 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %c0_1 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %c1_2 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         scf.for %arg3 = %c0_1 to %c8 step %c1_2 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %5 = arith.index_cast %arg3 : index to i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %6 = arith.addi %4, %5 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           memref.store %6, %arg1[%arg2, %arg3] : memref<4x8xi32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index) -> ()
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     taskflow.task @Task_2 ins(%alloca_0, %c8_i32, %0, %c2_i32 : memref<4x8xi32>, i32, i32, i32) outs(%alloca : memref<i32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 1 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<4x8xi32>, i32, i32, i32, memref<i32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg0: memref<4x8xi32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<i32>):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c4 = arith.constant 4 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg5: index):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %3 = arith.index_cast %arg5 : index to i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %4 = arith.muli %3, %arg1 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %c0_1 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %c1_2 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         scf.for %arg6 = %c0_1 to %c8 step %c1_2 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %5 = memref.load %arg0[%arg5, %arg6] : memref<4x8xi32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %6 = arith.addi %5, %arg2 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %c0_3 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %c-3 = arith.constant -3 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %7 = arith.addi %arg5, %c-3 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %8 = arith.cmpi eq, %7, %c0_3 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %c-7 = arith.constant -7 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %9 = arith.addi %arg6, %c-7 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %10 = arith.cmpi eq, %9, %c0_3 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           %11 = arith.andi %8, %10 : i1
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           scf.if %11 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:             memref.store %6, %arg4[] : memref<i32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:             %12 = arith.muli %6, %arg3 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:             memref.store %12, %arg4[] : memref<i32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index) -> ()
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %1 = affine.load %alloca[] : memref<i32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     return %1 : i32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:   }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT: }

// MAP-SPATIAL:      module {
// MAP-SPATIAL-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// MAP-SPATIAL-NEXT:     %c2_i32 = arith.constant 2 : i32
// MAP-SPATIAL-NEXT:     %c8_i32 = arith.constant 8 : i32
// MAP-SPATIAL-NEXT:     %c0_i32 = arith.constant 0 : i32
// MAP-SPATIAL-NEXT:     %alloca = memref.alloca() : memref<i32>
// MAP-SPATIAL-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// MAP-SPATIAL-NEXT:     %0 = taskflow.task @Task_0 ins(%c0_i32 : i32) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = []}} : (i32) -> (i32) {
// MAP-SPATIAL-NEXT:     ^bb0(%arg0: i32):
// MAP-SPATIAL-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-NEXT:       %c5 = arith.constant 5 : index
// MAP-SPATIAL-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-NEXT:       %2 = taskflow.counter from %c0 to %c5 step %c1 : index
// MAP-SPATIAL-NEXT:       %3 = "taskflow.hyperblock"(%2, %arg0) <{operandSegmentSizes = array<i32: 1, 1>}> ({
// MAP-SPATIAL-NEXT:       ^bb0(%arg1: index, %arg2: i32):
// MAP-SPATIAL-NEXT:         %4 = arith.index_cast %arg1 : index to i32
// MAP-SPATIAL-NEXT:         %5 = arith.addi %arg2, %4 : i32
// MAP-SPATIAL-NEXT:         taskflow.hyperblock.yield iter_args_next(%5 : i32) results(%5 : i32)
// MAP-SPATIAL-NEXT:       }) : (index, i32) -> i32
// MAP-SPATIAL-NEXT:       taskflow.yield %3 : i32
// MAP-SPATIAL-NEXT:     }
// MAP-SPATIAL-NEXT:     taskflow.task @Task_1 ins(%c8_i32 : i32) outs(%alloca_0 : memref<4x8xi32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 2 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = [{col = 2 : i32, row = 0 : i32}]}} : (i32, memref<4x8xi32>) -> () {
// MAP-SPATIAL-NEXT:     ^bb0(%arg0: i32, %arg1: memref<4x8xi32>):
// MAP-SPATIAL-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-NEXT:       %c4 = arith.constant 4 : index
// MAP-SPATIAL-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// MAP-SPATIAL-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// MAP-SPATIAL-NEXT:       ^bb0(%arg2: index):
// MAP-SPATIAL-NEXT:         %3 = arith.index_cast %arg2 : index to i32
// MAP-SPATIAL-NEXT:         %4 = arith.muli %3, %arg0 : i32
// MAP-SPATIAL-NEXT:         %c0_1 = arith.constant 0 : index
// MAP-SPATIAL-NEXT:         %c8 = arith.constant 8 : index
// MAP-SPATIAL-NEXT:         %c1_2 = arith.constant 1 : index
// MAP-SPATIAL-NEXT:         scf.for %arg3 = %c0_1 to %c8 step %c1_2 {
// MAP-SPATIAL-NEXT:           %5 = arith.index_cast %arg3 : index to i32
// MAP-SPATIAL-NEXT:           %6 = arith.addi %4, %5 : i32
// MAP-SPATIAL-NEXT:           memref.store %6, %arg1[%arg2, %arg3] : memref<4x8xi32>
// MAP-SPATIAL-NEXT:         }
// MAP-SPATIAL-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-NEXT:       }) : (index) -> ()
// MAP-SPATIAL-NEXT:       taskflow.yield
// MAP-SPATIAL-NEXT:     }
// MAP-SPATIAL-NEXT:     taskflow.task @Task_2 ins(%alloca_0, %c8_i32, %0, %c2_i32 : memref<4x8xi32>, i32, i32, i32) outs(%alloca : memref<i32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 2 : i32, row = 0 : i32}], write_sram_locations = [{col = 1 : i32, row = 0 : i32}]}} : (memref<4x8xi32>, i32, i32, i32, memref<i32>) -> () {
// MAP-SPATIAL-NEXT:     ^bb0(%arg0: memref<4x8xi32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<i32>):
// MAP-SPATIAL-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-NEXT:       %c4 = arith.constant 4 : index
// MAP-SPATIAL-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 : index
// MAP-SPATIAL-NEXT:       "taskflow.hyperblock"(%2) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// MAP-SPATIAL-NEXT:       ^bb0(%arg5: index):
// MAP-SPATIAL-NEXT:         %3 = arith.index_cast %arg5 : index to i32
// MAP-SPATIAL-NEXT:         %4 = arith.muli %3, %arg1 : i32
// MAP-SPATIAL-NEXT:         %c0_1 = arith.constant 0 : index
// MAP-SPATIAL-NEXT:         %c8 = arith.constant 8 : index
// MAP-SPATIAL-NEXT:         %c1_2 = arith.constant 1 : index
// MAP-SPATIAL-NEXT:         scf.for %arg6 = %c0_1 to %c8 step %c1_2 {
// MAP-SPATIAL-NEXT:           %5 = memref.load %arg0[%arg5, %arg6] : memref<4x8xi32>
// MAP-SPATIAL-NEXT:           %6 = arith.addi %5, %arg2 : i32
// MAP-SPATIAL-NEXT:           %c0_3 = arith.constant 0 : index
// MAP-SPATIAL-NEXT:           %c-3 = arith.constant -3 : index
// MAP-SPATIAL-NEXT:           %7 = arith.addi %arg5, %c-3 : index
// MAP-SPATIAL-NEXT:           %8 = arith.cmpi eq, %7, %c0_3 : index
// MAP-SPATIAL-NEXT:           %c-7 = arith.constant -7 : index
// MAP-SPATIAL-NEXT:           %9 = arith.addi %arg6, %c-7 : index
// MAP-SPATIAL-NEXT:           %10 = arith.cmpi eq, %9, %c0_3 : index
// MAP-SPATIAL-NEXT:           %11 = arith.andi %8, %10 : i1
// MAP-SPATIAL-NEXT:           scf.if %11 {
// MAP-SPATIAL-NEXT:             memref.store %6, %arg4[] : memref<i32>
// MAP-SPATIAL-NEXT:             %12 = arith.muli %6, %arg3 : i32
// MAP-SPATIAL-NEXT:             memref.store %12, %arg4[] : memref<i32>
// MAP-SPATIAL-NEXT:           }
// MAP-SPATIAL-NEXT:         }
// MAP-SPATIAL-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-NEXT:       }) : (index) -> ()
// MAP-SPATIAL-NEXT:       taskflow.yield
// MAP-SPATIAL-NEXT:     }
// MAP-SPATIAL-NEXT:     %1 = affine.load %alloca[] : memref<i32>
// MAP-SPATIAL-NEXT:     return %1 : i32
// MAP-SPATIAL-NEXT:   }
// MAP-SPATIAL-NEXT: }

// RESOPT:      module {
// RESOPT-NEXT:   func.func @_Z21irregularLoopExample1v() -> i32 attributes {llvm.linkage = #llvm.linkage<external>} {
// RESOPT-NEXT:     %c2_i32 = arith.constant 2 : i32
// RESOPT-NEXT:     %c8_i32 = arith.constant 8 : i32
// RESOPT-NEXT:     %c0_i32 = arith.constant 0 : i32
// RESOPT-NEXT:     %alloca = memref.alloca() : memref<i32>
// RESOPT-NEXT:     %alloca_0 = memref.alloca() : memref<4x8xi32>
// RESOPT-NEXT:     %0 = taskflow.task @Task_0 ins(%c0_i32 : i32) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 3 : i32, profile_info = {duration = 5 : i32}, trip_count = 5 : i32} : (i32) -> (i32) {
// RESOPT-NEXT:     ^bb0(%arg0: i32):
// RESOPT-NEXT:       %c0 = arith.constant 0 : index
// RESOPT-NEXT:       %c5 = arith.constant 5 : index
// RESOPT-NEXT:       %c1 = arith.constant 1 : index
// RESOPT-NEXT:       %2 = taskflow.counter from %c0 to %c5 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %3 = neura.kernel iter_args_init(%arg0 : i32) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg1: !neura.data<i32, i1>):
// RESOPT-NEXT:         %4 = "neura.grant_once"() <{constant_value = "%iter_arg_init0"}> : () -> !neura.data<i32, i1>
// RESOPT-NEXT:         %5 = neura.reserve : !neura.data<i32, i1>
// RESOPT-NEXT:         %6 = neura.phi_start %4, %5 : !neura.data<i32, i1>, !neura.data<i32, i1> -> !neura.data<i32, i1>
// RESOPT-NEXT:         %7 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 5 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %8 = "neura.cast"(%7) <{cast_type = "index_to_int"}> : (!neura.data<index, i1>) -> !neura.data<i32, i1>
// RESOPT-NEXT:         %9 = "neura.add"(%6, %8) : (!neura.data<i32, i1>, !neura.data<i32, i1>) -> !neura.data<i32, i1>
// RESOPT-NEXT:         neura.ctrl_mov %9 -> %5 : !neura.data<i32, i1> !neura.data<i32, i1>
// RESOPT-NEXT:         %10 = neura.extract_predicate %7 : !neura.data<index, i1> -> !neura.data<i1, i1>
// RESOPT-NEXT:         %11 = "neura.not"(%10) : (!neura.data<i1, i1>) -> !neura.data<i1, i1>
// RESOPT-NEXT:         %12 = neura.grant_predicate %6, %11 : !neura.data<i32, i1>, !neura.data<i1, i1> -> !neura.data<i32, i1>
// RESOPT-NEXT:         neura.return_value %12 : !neura.data<i32, i1>
// RESOPT-NEXT:         neura.yield
// RESOPT-NEXT:       } : i32
// RESOPT-NEXT:       taskflow.yield %3 : i32
// RESOPT-NEXT:     }
// RESOPT-NEXT:     taskflow.task @Task_1 ins(%c8_i32 : i32) outs(%alloca_0 : memref<4x8xi32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 2 : i32, dlp_replicable = true, profile_info = {duration = 5 : i32}, trip_count = 32 : i32} : (i32, memref<4x8xi32>) -> () {
// RESOPT-NEXT:     ^bb0(%arg0: i32, %arg1: memref<4x8xi32>):
// RESOPT-NEXT:       %c8 = arith.constant 8 : index
// RESOPT-NEXT:       %c0 = arith.constant 0 : index
// RESOPT-NEXT:       %c4 = arith.constant 4 : index
// RESOPT-NEXT:       %c1 = arith.constant 1 : index
// RESOPT-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} : index
// RESOPT-NEXT:       neura.kernel inputs(%arg0, %arg1 : i32, memref<4x8xi32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg2: !neura.data<i32, i1>, %arg3: !neura.data<memref<4x8xi32>, i1>):
// RESOPT-NEXT:         %4 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 4 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %5 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %6 = "neura.cast"(%4) <{cast_type = "index_to_int"}> : (!neura.data<index, i1>) -> !neura.data<i32, i1>
// RESOPT-NEXT:         %7 = "neura.mul"(%6) {rhs_value = "%input0"} : (!neura.data<i32, i1>) -> !neura.data<i32, i1>
// RESOPT-NEXT:         %8 = "neura.cast"(%5) <{cast_type = "index_to_int"}> : (!neura.data<index, i1>) -> !neura.data<i32, i1>
// RESOPT-NEXT:         %9 = "neura.add"(%7, %8) : (!neura.data<i32, i1>, !neura.data<i32, i1>) -> !neura.data<i32, i1>
// RESOPT-NEXT:         neura.store_indexed %9 to [%4, %5 : !neura.data<index, i1>, !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<i32, i1>
// RESOPT-NEXT:         neura.yield {yield_type = "void"}
// RESOPT-NEXT:       }
// RESOPT-NEXT:       taskflow.yield
// RESOPT-NEXT:     }
// RESOPT-NEXT:     taskflow.task @Task_2 ins(%alloca_0, %c8_i32, %0, %c2_i32 : memref<4x8xi32>, i32, i32, i32) outs(%alloca : memref<i32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 2 : i32, dlp_replicable = true, profile_info = {duration = 7 : i32}, trip_count = 32 : i32} : (memref<4x8xi32>, i32, i32, i32, memref<i32>) -> () {
// RESOPT-NEXT:     ^bb0(%arg0: memref<4x8xi32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<i32>):
// RESOPT-NEXT:       %c8 = arith.constant 8 : index
// RESOPT-NEXT:       %c0 = arith.constant 0 : index
// RESOPT-NEXT:       %c4 = arith.constant 4 : index
// RESOPT-NEXT:       %c1 = arith.constant 1 : index
// RESOPT-NEXT:       %2 = taskflow.counter from %c0 to %c4 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} : index
// RESOPT-NEXT:       neura.kernel inputs(%arg0, %arg2, %arg4, %arg3 : memref<4x8xi32>, i32, memref<i32>, i32) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg5: !neura.data<memref<4x8xi32>, i1>, %arg6: !neura.data<i32, i1>, %arg7: !neura.data<memref<i32>, i1>, %arg8: !neura.data<i32, i1>):
// RESOPT-NEXT:         %4 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 4 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %5 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %6 = neura.load_indexed [%4, %5 : !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<i32, i1>
// RESOPT-NEXT:         %7 = "neura.add"(%6) {rhs_value = "%input1"} : (!neura.data<i32, i1>) -> !neura.data<i32, i1>
// RESOPT-NEXT:         %8 = "neura.add"(%4) {rhs_value = -3 : index} : (!neura.data<index, i1>) -> !neura.data<index, i1>
// RESOPT-NEXT:         %9 = "neura.icmp"(%8) <{cmpType = "eq"}> {rhs_value = 0 : index} : (!neura.data<index, i1>) -> !neura.data<i1, i1>
// RESOPT-NEXT:         %10 = "neura.add"(%5) {rhs_value = -7 : index} : (!neura.data<index, i1>) -> !neura.data<index, i1>
// RESOPT-NEXT:         %11 = "neura.icmp"(%10) <{cmpType = "eq"}> {rhs_value = 0 : index} : (!neura.data<index, i1>) -> !neura.data<i1, i1>
// RESOPT-NEXT:         %12 = "neura.and"(%9, %11) : (!neura.data<i1, i1>, !neura.data<i1, i1>) -> !neura.data<i1, i1>
// RESOPT-NEXT:         %13 = neura.grant_predicate %7, %12 : !neura.data<i32, i1>, !neura.data<i1, i1> -> !neura.data<i32, i1>
// RESOPT-NEXT:         neura.store_indexed %13 to [ : ]  {rhs_value = "%input2"} : !neura.data<i32, i1>
// RESOPT-NEXT:         %14 = "neura.mul"(%13) {rhs_value = "%input3"} : (!neura.data<i32, i1>) -> !neura.data<i32, i1>
// RESOPT-NEXT:         neura.store_indexed %14 to [ : ]  {rhs_value = "%input2"} : !neura.data<i32, i1>
// RESOPT-NEXT:         neura.yield {yield_type = "void"}
// RESOPT-NEXT:       }
// RESOPT-NEXT:       taskflow.yield
// RESOPT-NEXT:     }
// RESOPT-NEXT:     %1 = memref.load %alloca[] : memref<i32>
// RESOPT-NEXT:     return %1 : i32
// RESOPT-NEXT:   }
// RESOPT-NEXT: }
