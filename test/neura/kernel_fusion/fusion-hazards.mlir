// RUN: mlir-amoeba-opt %s \
// RUN:   --affine-loop-tree-serialization \
// RUN:   --convert-affine-to-taskflow \
// RUN:   --construct-hyperblock-from-task \
// RUN:   --fuse-task \
// RUN:   -o %t-fusion-hazards.mlir
// RUN: FileCheck %s --input-file=%t-fusion-hazards.mlir

module {
  memref.global "private" @G_buf : memref<16xf32>

  // 1. Producer-consumer fusion where both tasks read %A: %A must be
  //    deduplicated in ins(...), and intermediate %C must be dropped from outs.
// CHECK-LABEL: func.func @pc_shared_input_dedup(%arg0: memref<64xf32>, %arg1: memref<64xf32>, %arg2: memref<64xf32>, %arg3: memref<64xf32>) {
// CHECK-NEXT:     taskflow.task @fused_pc ins(%arg0, %arg1 : memref<64xf32>, memref<64xf32>) outs(%arg3 : memref<64xf32>) : (memref<64xf32>, memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg4: memref<64xf32>, %arg5: memref<64xf32>, %arg6: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg7: index):
// CHECK-NEXT:         %1 = memref.load %arg4[%arg7] : memref<64xf32>
// CHECK-NEXT:         %2 = memref.load %arg5[%arg7] : memref<64xf32>
// CHECK-NEXT:         %3 = arith.addf %1, %2 : f32
// CHECK-NEXT:         %4 = memref.load %arg4[%arg7] : memref<64xf32>
// CHECK-NEXT:         %5 = arith.mulf %3, %4 : f32
// CHECK-NEXT:         memref.store %5, %arg6[%arg7] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_shared_input_dedup(%A: memref<64xf32>, %B: memref<64xf32>,
                                   %C: memref<64xf32>, %D: memref<64xf32>) {
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      %vb = affine.load %B[%i] : memref<64xf32>
      %sum = arith.addf %va, %vb : f32
      affine.store %sum, %C[%i] : memref<64xf32>
    }
    affine.for %i = 0 to 64 {
      %vc = affine.load %C[%i] : memref<64xf32>
      %va = affine.load %A[%i] : memref<64xf32>
      %prod = arith.mulf %vc, %va : f32
      affine.store %prod, %D[%i] : memref<64xf32>
    }
    return
  }

  // 2. Producer-consumer fusion over a locally allocated intermediate buffer:
  //    the dead memref.alloc() must be erased after fusion.
// CHECK-LABEL: func.func @pc_dead_alloc_erased(%arg0: memref<64xf32>, %arg1: memref<64xf32>, %arg2: memref<64xf32>) {
// CHECK-NEXT:     %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:     taskflow.task @fused_pc ins(%arg0, %arg1, %cst : memref<64xf32>, memref<64xf32>, f32) outs(%arg2 : memref<64xf32>) : (memref<64xf32>, memref<64xf32>, f32, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<64xf32>, %arg4: memref<64xf32>, %arg5: f32, %arg6: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg7: index):
// CHECK-NEXT:         %1 = memref.load %arg3[%arg7] : memref<64xf32>
// CHECK-NEXT:         %2 = memref.load %arg4[%arg7] : memref<64xf32>
// CHECK-NEXT:         %3 = arith.addf %1, %2 : f32
// CHECK-NEXT:         %4 = arith.mulf %3, %arg5 : f32
// CHECK-NEXT:         memref.store %4, %arg6[%arg7] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_dead_alloc_erased(%A: memref<64xf32>, %B: memref<64xf32>,
                                  %D: memref<64xf32>) {
    %cst = arith.constant 2.000000e+00 : f32
    %tmp = memref.alloc() : memref<64xf32>
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      %vb = affine.load %B[%i] : memref<64xf32>
      %sum = arith.addf %va, %vb : f32
      affine.store %sum, %tmp[%i] : memref<64xf32>
    }
    affine.for %i = 0 to 64 {
      %vt = affine.load %tmp[%i] : memref<64xf32>
      %res = arith.mulf %vt, %cst : f32
      affine.store %res, %D[%i] : memref<64xf32>
    }
    return
  }

  // 3. Sibling fusion where the second task's output buffer is allocated
  //    between the two tasks (standard bufferization layout): the fused task
  //    must be placed after %out1 = memref.alloc() so SSA dominance holds.
// CHECK-LABEL: func.func @sibling_intervening_alloc(%arg0: memref<64xf32>) -> (memref<64xf32>, memref<64xf32>) {
// CHECK-NEXT:     %cst = arith.constant 3.000000e+00 : f32
// CHECK-NEXT:     %cst_0 = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() : memref<64xf32>
// CHECK-NEXT:     %alloc_1 = memref.alloc() : memref<64xf32>
// CHECK-NEXT:     taskflow.task @fused_sibling ins(%arg0, %cst, %cst_0 : memref<64xf32>, f32, f32) outs(%alloc, %alloc_1 : memref<64xf32>, memref<64xf32>) : (memref<64xf32>, f32, f32, memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: f32, %arg3: f32, %arg4: memref<64xf32>, %arg5: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg6: index):
// CHECK-NEXT:         %1 = memref.load %arg1[%arg6] : memref<64xf32>
// CHECK-NEXT:         %2 = arith.mulf %1, %arg2 : f32
// CHECK-NEXT:         memref.store %2, %arg4[%arg6] : memref<64xf32>
// CHECK-NEXT:         %3 = memref.load %arg1[%arg6] : memref<64xf32>
// CHECK-NEXT:         %4 = arith.addf %3, %arg3 : f32
// CHECK-NEXT:         memref.store %4, %arg5[%arg6] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc, %alloc_1 : memref<64xf32>, memref<64xf32>
// CHECK-NEXT:   }
  func.func @sibling_intervening_alloc(%A: memref<64xf32>) -> (memref<64xf32>, memref<64xf32>) {
    %cst3 = arith.constant 3.000000e+00 : f32
    %cst1 = arith.constant 1.000000e+00 : f32
    %out0 = memref.alloc() : memref<64xf32>
    affine.for %i = 0 to 64 {
      %v = affine.load %A[%i] : memref<64xf32>
      %r = arith.mulf %v, %cst3 : f32
      affine.store %r, %out0[%i] : memref<64xf32>
    }
    %out1 = memref.alloc() : memref<64xf32>
    affine.for %i = 0 to 64 {
      %v = affine.load %A[%i] : memref<64xf32>
      %r = arith.addf %v, %cst1 : f32
      affine.store %r, %out1[%i] : memref<64xf32>
    }
    return %out0, %out1 : memref<64xf32>, memref<64xf32>
  }

  // 4. Sibling fusion MUST NOT fuse Task_0 and Task_2 across an intervening
  //    Task_1 (bounds 0..32) that produces %C read by Task_2 (RAW hazard).
// CHECK-LABEL: func.func @sibling_rejected_intervening_raw(%arg0: memref<64xf32>, %arg1: memref<64xf32>, %arg2: memref<64xf32>, %arg3: memref<64xf32>, %arg4: memref<64xf32>) {
// CHECK-NEXT:     %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:     %cst_0 = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0, %cst : memref<64xf32>, f32) outs(%arg2 : memref<64xf32>) : (memref<64xf32>, f32, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg5: memref<64xf32>, %arg6: f32, %arg7: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg8: index):
// CHECK-NEXT:         %1 = memref.load %arg5[%arg8] : memref<64xf32>
// CHECK-NEXT:         %2 = arith.mulf %1, %arg6 : f32
// CHECK-NEXT:         memref.store %2, %arg7[%arg8] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg1, %cst_0 : memref<64xf32>, f32) outs(%arg3 : memref<64xf32>) : (memref<64xf32>, f32, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg5: memref<64xf32>, %arg6: f32, %arg7: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c32 = arith.constant 32 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c32 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg8: index):
// CHECK-NEXT:         %1 = memref.load %arg5[%arg8] : memref<64xf32>
// CHECK-NEXT:         %2 = arith.addf %1, %arg6 : f32
// CHECK-NEXT:         memref.store %2, %arg7[%arg8] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_2 ins(%arg0, %arg3 : memref<64xf32>, memref<64xf32>) outs(%arg4 : memref<64xf32>) : (memref<64xf32>, memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg5: memref<64xf32>, %arg6: memref<64xf32>, %arg7: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg8: index):
// CHECK-NEXT:         %1 = memref.load %arg5[%arg8] : memref<64xf32>
// CHECK-NEXT:         %2 = memref.load %arg6[%arg8] : memref<64xf32>
// CHECK-NEXT:         %3 = arith.addf %1, %2 : f32
// CHECK-NEXT:         memref.store %3, %arg7[%arg8] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @sibling_rejected_intervening_raw(%A: memref<64xf32>, %X: memref<64xf32>,
                                              %B: memref<64xf32>, %C: memref<64xf32>,
                                              %D: memref<64xf32>) {
    %cst2 = arith.constant 2.000000e+00 : f32
    %cst1 = arith.constant 1.000000e+00 : f32
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      %rb = arith.mulf %va, %cst2 : f32
      affine.store %rb, %B[%i] : memref<64xf32>
    }
    affine.for %i = 0 to 32 {
      %vx = affine.load %X[%i] : memref<64xf32>
      %rc = arith.addf %vx, %cst1 : f32
      affine.store %rc, %C[%i] : memref<64xf32>
    }
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      %vc = affine.load %C[%i] : memref<64xf32>
      %rd = arith.addf %va, %vc : f32
      affine.store %rd, %D[%i] : memref<64xf32>
    }
    return
  }

  // 5. Sibling fusion MUST NOT fuse Task_0 and Task_3 across a 2-hop transitive
  //    RAW chain Task_0 -> Task_1 -> Task_2 -> Task_3 (cycle/deadlock hazard).
// CHECK-LABEL: func.func @sibling_rejected_two_hop_transitive(%arg0: memref<64xf32>, %arg1: memref<64xf32>, %arg2: memref<64xf32>, %arg3: memref<64xf32>, %arg4: memref<64xf32>) {
// CHECK-NEXT:     %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:     %cst_0 = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0, %cst : memref<64xf32>, f32) outs(%arg1 : memref<64xf32>) : (memref<64xf32>, f32, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg5: memref<64xf32>, %arg6: f32, %arg7: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg8: index):
// CHECK-NEXT:         %1 = memref.load %arg5[%arg8] : memref<64xf32>
// CHECK-NEXT:         %2 = arith.mulf %1, %arg6 : f32
// CHECK-NEXT:         memref.store %2, %arg7[%arg8] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @fused_pc ins(%arg1, %cst_0, %cst : memref<64xf32>, f32, f32) outs(%arg3 : memref<64xf32>) : (memref<64xf32>, f32, f32, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg5: memref<64xf32>, %arg6: f32, %arg7: f32, %arg8: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c32 = arith.constant 32 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c32 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg9: index):
// CHECK-NEXT:         %1 = memref.load %arg5[%arg9] : memref<64xf32>
// CHECK-NEXT:         %2 = arith.addf %1, %arg6 : f32
// CHECK-NEXT:         %3 = arith.mulf %2, %arg7 : f32
// CHECK-NEXT:         memref.store %3, %arg8[%arg9] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_3 ins(%arg0, %arg3 : memref<64xf32>, memref<64xf32>) outs(%arg4 : memref<64xf32>) : (memref<64xf32>, memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg5: memref<64xf32>, %arg6: memref<64xf32>, %arg7: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg8: index):
// CHECK-NEXT:         %1 = memref.load %arg5[%arg8] : memref<64xf32>
// CHECK-NEXT:         %2 = memref.load %arg6[%arg8] : memref<64xf32>
// CHECK-NEXT:         %3 = arith.addf %1, %2 : f32
// CHECK-NEXT:         memref.store %3, %arg7[%arg8] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @sibling_rejected_two_hop_transitive(%A: memref<64xf32>, %B: memref<64xf32>,
                                                 %C: memref<64xf32>, %E: memref<64xf32>,
                                                 %D: memref<64xf32>) {
    %cst2 = arith.constant 2.000000e+00 : f32
    %cst1 = arith.constant 1.000000e+00 : f32
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      %rb = arith.mulf %va, %cst2 : f32
      affine.store %rb, %B[%i] : memref<64xf32>
    }
    affine.for %i = 0 to 32 {
      %vb = affine.load %B[%i] : memref<64xf32>
      %rc = arith.addf %vb, %cst1 : f32
      affine.store %rc, %C[%i] : memref<64xf32>
    }
    affine.for %i = 0 to 32 {
      %vc = affine.load %C[%i] : memref<64xf32>
      %re = arith.mulf %vc, %cst2 : f32
      affine.store %re, %E[%i] : memref<64xf32>
    }
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      %ve = affine.load %E[%i] : memref<64xf32>
      %rd = arith.addf %va, %ve : f32
      affine.store %rd, %D[%i] : memref<64xf32>
    }
    return
  }

  // 6. Producer returning a single-use scalar SSA result MUST NOT be fused
  //    into Consumer (previously crashed on eraseOp(producer) because fused
  //    task only carried consumer's result types).
// CHECK-LABEL: func.func @pc_rejected_producer_scalar_result(%arg0: memref<64xf32>, %arg1: memref<64xf32>) -> f32 {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<64xf32>
// CHECK-NEXT:     %0 = taskflow.task @Producer ins(%arg0 : memref<64xf32>) outs(%alloc : memref<64xf32>) : (memref<64xf32>, memref<64xf32>) -> (f32) {
// CHECK-NEXT:     ^bb0(%arg2: memref<64xf32>, %arg3: memref<64xf32>):
// CHECK-NEXT:       %cst = arith.constant 7.000000e+00 : f32
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%1) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %2 = memref.load %arg2[%arg4] : memref<64xf32>
// CHECK-NEXT:         memref.store %2, %arg3[%arg4] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield %cst : f32
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Consumer ins(%alloc : memref<64xf32>) outs(%arg1 : memref<64xf32>) : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<64xf32>, %arg3: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%1) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %2 = memref.load %arg2[%arg4] : memref<64xf32>
// CHECK-NEXT:         memref.store %2, %arg3[%arg4] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %0 : f32
// CHECK-NEXT:   }
  func.func @pc_rejected_producer_scalar_result(
      %A: memref<64xf32>, %D: memref<64xf32>) -> f32 {
    %tmp = memref.alloc() : memref<64xf32>
    %tag = taskflow.task @Producer
        ins(%A : memref<64xf32>)
        outs(%tmp : memref<64xf32>)
        : (memref<64xf32>, memref<64xf32>) -> (f32) {
    ^bb0(%a: memref<64xf32>, %t: memref<64xf32>):
      %cst = arith.constant 7.000000e+00 : f32
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c64 step %c1 : index
      "taskflow.hyperblock"(%ctr) <{operandSegmentSizes = array<i32: 1, 0>}> ({
      ^bb0(%iv: index):
        %v = memref.load %a[%iv] : memref<64xf32>
        memref.store %v, %t[%iv] : memref<64xf32>
        taskflow.hyperblock.yield
      }) : (index) -> ()
      taskflow.yield %cst : f32
    }
    taskflow.task @Consumer
        ins(%tmp : memref<64xf32>)
        outs(%D : memref<64xf32>)
        : (memref<64xf32>, memref<64xf32>) -> () {
    ^bb0(%t: memref<64xf32>, %d: memref<64xf32>):
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c64 step %c1 : index
      "taskflow.hyperblock"(%ctr) <{operandSegmentSizes = array<i32: 1, 0>}> ({
      ^bb0(%iv: index):
        %v = memref.load %t[%iv] : memref<64xf32>
        memref.store %v, %d[%iv] : memref<64xf32>
        taskflow.hyperblock.yield
      }) : (index) -> ()
      taskflow.yield
    }
    return %tag : f32
  }

  // 7. Producer-consumer pair with mismatched intermediate access indices
  //    (writer stores %tmp[%i], reader loads reversed %tmp[63 - %i]) MUST NOT
  //    fuse into in-register forwarding.
// CHECK-LABEL: func.func @pc_rejected_mismatched_indices(%arg0: memref<64xf32>, %arg1: memref<64xf32>) {
// CHECK-NEXT:     %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() : memref<64xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0, %cst : memref<64xf32>, f32) outs(%alloc : memref<64xf32>) : (memref<64xf32>, f32, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<64xf32>, %arg3: f32, %arg4: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg5: index):
// CHECK-NEXT:         %1 = memref.load %arg2[%arg5] : memref<64xf32>
// CHECK-NEXT:         %2 = arith.mulf %1, %arg3 : f32
// CHECK-NEXT:         memref.store %2, %arg4[%arg5] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<64xf32>) outs(%arg1 : memref<64xf32>) : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<64xf32>, %arg3: memref<64xf32>):
// CHECK-NEXT:       %c63 = arith.constant 63 : index
// CHECK-NEXT:       %c-1 = arith.constant -1 : index
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %1 = arith.muli %arg4, %c-1 overflow<nsw> : index
// CHECK-NEXT:         %2 = arith.addi %1, %c63 : index
// CHECK-NEXT:         %3 = memref.load %arg2[%2] : memref<64xf32>
// CHECK-NEXT:         memref.store %3, %arg3[%arg4] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_rejected_mismatched_indices(
      %A: memref<64xf32>, %D: memref<64xf32>) {
    %cst = arith.constant 2.000000e+00 : f32
    %tmp = memref.alloc() : memref<64xf32>
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      %scaled = arith.mulf %va, %cst : f32
      affine.store %scaled, %tmp[%i] : memref<64xf32>
    }
    affine.for %i = 0 to 64 {
      %vt = affine.load %tmp[63 - %i] : memref<64xf32>
      affine.store %vt, %D[%i] : memref<64xf32>
    }
    return
  }

  // 8. Escaping intermediate buffer: %tmp is returned by the function after
  //    consumer reads it, so producer's store to %tmp must NOT be eliminated.
// CHECK-LABEL: func.func @pc_rejected_escaping_intermediate(%arg0: memref<64xf32>, %arg1: memref<64xf32>) -> memref<64xf32> {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<64xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<64xf32>) outs(%alloc : memref<64xf32>) : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<64xf32>, %arg3: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %1 = memref.load %arg2[%arg4] : memref<64xf32>
// CHECK-NEXT:         memref.store %1, %arg3[%arg4] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<64xf32>) outs(%arg1 : memref<64xf32>) : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<64xf32>, %arg3: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %1 = memref.load %arg2[%arg4] : memref<64xf32>
// CHECK-NEXT:         memref.store %1, %arg3[%arg4] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc : memref<64xf32>
// CHECK-NEXT:   }
  func.func @pc_rejected_escaping_intermediate(
      %A: memref<64xf32>, %D: memref<64xf32>) -> memref<64xf32> {
    %tmp = memref.alloc() : memref<64xf32>
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      affine.store %va, %tmp[%i] : memref<64xf32>
    }
    affine.for %i = 0 to 64 {
      %vt = affine.load %tmp[%i] : memref<64xf32>
      affine.store %vt, %D[%i] : memref<64xf32>
    }
    return %tmp : memref<64xf32>
  }

  // 9. Intervening nested-region use: an scf.if between producer and consumer
  //    reads %tmp, so sinking producer into consumer is rejected.
// CHECK-LABEL: func.func @pc_rejected_intervening_nested_use(%arg0: memref<64xf32>, %arg1: memref<64xf32>, %arg2: i1) {
// CHECK-NEXT:     %c0 = arith.constant 0 : index
// CHECK-NEXT:     %alloc = memref.alloc() : memref<64xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<64xf32>) outs(%alloc : memref<64xf32>) : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<64xf32>, %arg4: memref<64xf32>):
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0_0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg5: index):
// CHECK-NEXT:         %1 = memref.load %arg3[%arg5] : memref<64xf32>
// CHECK-NEXT:         memref.store %1, %arg4[%arg5] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     scf.if %arg2 {
// CHECK-NEXT:       %0 = memref.load %alloc[%c0] : memref<64xf32>
// CHECK-NEXT:       memref.store %0, %arg1[%c0] : memref<64xf32>
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<64xf32>) outs(%arg1 : memref<64xf32>) : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<64xf32>, %arg4: memref<64xf32>):
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0_0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg5: index):
// CHECK-NEXT:         %1 = memref.load %arg3[%arg5] : memref<64xf32>
// CHECK-NEXT:         memref.store %1, %arg4[%arg5] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_rejected_intervening_nested_use(
      %A: memref<64xf32>, %D: memref<64xf32>, %cond: i1) {
    %c0 = arith.constant 0 : index
    %tmp = memref.alloc() : memref<64xf32>
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      affine.store %va, %tmp[%i] : memref<64xf32>
    }
    scf.if %cond {
      %peek = memref.load %tmp[%c0] : memref<64xf32>
      memref.store %peek, %D[%c0] : memref<64xf32>
    }
    affine.for %i = 0 to 64 {
      %vt = affine.load %tmp[%i] : memref<64xf32>
      affine.store %vt, %D[%i] : memref<64xf32>
    }
    return
  }

  // 10. Non-injective loop-invariant store coordinate (%tmp[0] inside 0..64):
  //     each unfused consumer iteration reads the final i=63 value, so
  //     per-iteration in-register forwarding MUST be rejected.
// CHECK-LABEL: func.func @pc_rejected_non_injective_index(%arg0: memref<64xf32>, %arg1: memref<64xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<1xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<64xf32>) outs(%alloc : memref<1xf32>) : (memref<64xf32>, memref<1xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<64xf32>, %arg3: memref<1xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %1 = memref.load %arg2[%arg4] : memref<64xf32>
// CHECK-NEXT:         memref.store %1, %arg3[%c0] : memref<1xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<1xf32>) outs(%arg1 : memref<64xf32>) : (memref<1xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<1xf32>, %arg3: memref<64xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %1 = memref.load %arg2[%c0] : memref<1xf32>
// CHECK-NEXT:         memref.store %1, %arg3[%arg4] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_rejected_non_injective_index(
      %A: memref<64xf32>, %D: memref<64xf32>) {
    %tmp = memref.alloc() : memref<1xf32>
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      affine.store %va, %tmp[0] : memref<1xf32>
    }
    affine.for %i = 0 to 64 {
      %vt = affine.load %tmp[0] : memref<1xf32>
      affine.store %vt, %D[%i] : memref<64xf32>
    }
    return
  }

  // 11. Forward-motion WAR hazard: an intervening store mutates %A (read by
  //     producer) before consumer runs, so producer MUST NOT sink to consumer.
// CHECK-LABEL: func.func @pc_rejected_intervening_war(%arg0: memref<64xf32>, %arg1: memref<64xf32>) {
// CHECK-NEXT:     %c0 = arith.constant 0 : index
// CHECK-NEXT:     %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() : memref<64xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<64xf32>) outs(%alloc : memref<64xf32>) : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<64xf32>, %arg3: memref<64xf32>):
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0_0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %1 = memref.load %arg2[%arg4] : memref<64xf32>
// CHECK-NEXT:         memref.store %1, %arg3[%arg4] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     memref.store %cst, %arg0[%c0] : memref<64xf32>
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<64xf32>) outs(%arg1 : memref<64xf32>) : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<64xf32>, %arg3: memref<64xf32>):
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %c64 = arith.constant 64 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0_0 to %c64 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %1 = memref.load %arg2[%arg4] : memref<64xf32>
// CHECK-NEXT:         memref.store %1, %arg3[%arg4] : memref<64xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_rejected_intervening_war(
      %A: memref<64xf32>, %D: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f32
    %tmp = memref.alloc() : memref<64xf32>
    affine.for %i = 0 to 64 {
      %va = affine.load %A[%i] : memref<64xf32>
      affine.store %va, %tmp[%i] : memref<64xf32>
    }
    memref.store %zero, %A[%c0] : memref<64xf32>
    affine.for %i = 0 to 64 {
      %vt = affine.load %tmp[%i] : memref<64xf32>
      affine.store %vt, %D[%i] : memref<64xf32>
    }
    return
  }

  // 12. Multi-output producer: only %tmp is forwarded/erased; side output %extra
  //     and its store are preserved in @fused_pc outs(%arg1, %arg2).
// CHECK-LABEL: func.func @pc_multi_output_preserves_extra(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) {
// CHECK-NEXT:     %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:     taskflow.task @fused_pc ins(%arg0, %cst : memref<16xf32>, f32) outs(%arg1, %arg2 : memref<16xf32>, memref<16xf32>) : (memref<16xf32>, f32, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: f32, %arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c16 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg7: index):
// CHECK-NEXT:         %1 = memref.load %arg3[%arg7] : memref<16xf32>
// CHECK-NEXT:         %2 = arith.addf %1, %arg4 : f32
// CHECK-NEXT:         memref.store %1, %arg5[%arg7] : memref<16xf32>
// CHECK-NEXT:         %3 = arith.mulf %2, %arg4 : f32
// CHECK-NEXT:         memref.store %3, %arg6[%arg7] : memref<16xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_multi_output_preserves_extra(
      %A: memref<16xf32>, %extra: memref<16xf32>, %D: memref<16xf32>) {
    %cst = arith.constant 2.000000e+00 : f32
    %tmp = memref.alloc() : memref<16xf32>
    affine.for %i = 0 to 16 {
      %va = affine.load %A[%i] : memref<16xf32>
      %s = arith.addf %va, %cst : f32
      affine.store %s, %tmp[%i] : memref<16xf32>
      affine.store %va, %extra[%i] : memref<16xf32>
    }
    affine.for %i = 0 to 16 {
      %vt = affine.load %tmp[%i] : memref<16xf32>
      %r = arith.mulf %vt, %cst : f32
      affine.store %r, %D[%i] : memref<16xf32>
    }
    return
  }

  // 13. Global vs func entry arg WAR: a caller may pass @G_buf as %A, so an
  //     intervening store to @G_buf must prevent sinking Task_0 to Task_1.
// CHECK-LABEL: func.func @pc_rejected_global_vs_entry_arg_war(%arg0: memref<16xf32>, %arg1: memref<16xf32>) {
// CHECK-NEXT:     %c0 = arith.constant 0 : index
// CHECK-NEXT:     %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0_0 to %c16 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%1) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %2 = memref.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         memref.store %2, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %0 = memref.get_global @G_buf : memref<16xf32>
// CHECK-NEXT:     memref.store %cst, %0[%c0] : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0_0 to %c16 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%1) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %2 = memref.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         memref.store %2, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_rejected_global_vs_entry_arg_war(
      %A: memref<16xf32>, %D: memref<16xf32>) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f32
    %tmp = memref.alloc() : memref<16xf32>
    affine.for %i = 0 to 16 {
      %va = affine.load %A[%i] : memref<16xf32>
      affine.store %va, %tmp[%i] : memref<16xf32>
    }
    %g = memref.get_global @G_buf : memref<16xf32>
    memref.store %zero, %g[%c0] : memref<16xf32>
    affine.for %i = 0 to 16 {
      %vt = affine.load %tmp[%i] : memref<16xf32>
      affine.store %vt, %D[%i] : memref<16xf32>
    }
    return
  }

  // 14. Multi-block CFG phi alias WAR: non-entry BlockArgument %phi may alias
  //     local %src, so an intervening store to %phi must reject fusion.
// CHECK-LABEL: func.func @pc_rejected_cfg_phi_alias_war(%arg0: i1, %arg1: memref<16xf32>) {
// CHECK-NEXT:     %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:     %c0 = arith.constant 0 : index
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     %alloc_0 = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     cf.cond_br %arg0, ^bb1(%alloc : memref<16xf32>), ^bb1(%alloc_0 : memref<16xf32>)
// CHECK-NEXT:   ^bb1(%0: memref<16xf32>):
// CHECK-NEXT:     cf.br ^bb2
// CHECK-NEXT:   ^bb2:
// CHECK-NEXT:     %alloc_1 = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%alloc : memref<16xf32>) outs(%alloc_1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       %c0_2 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0_2 to %c16 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%1) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %2 = memref.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         memref.store %2, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     memref.store %cst, %0[%c0] : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc_1 : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       %c0_2 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0_2 to %c16 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%1) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg4: index):
// CHECK-NEXT:         %2 = memref.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         memref.store %2, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_rejected_cfg_phi_alias_war(%cond: i1, %D: memref<16xf32>) {
    %src = memref.alloc() : memref<16xf32>
    %alt = memref.alloc() : memref<16xf32>
    cf.cond_br %cond, ^bb1(%src : memref<16xf32>), ^bb2(%alt : memref<16xf32>)
  ^bb1(%p1: memref<16xf32>):
    cf.br ^bb3(%p1 : memref<16xf32>)
  ^bb2(%p2: memref<16xf32>):
    cf.br ^bb3(%p2 : memref<16xf32>)
  ^bb3(%phi: memref<16xf32>):
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f32
    %tmp = memref.alloc() : memref<16xf32>
    affine.for %i = 0 to 16 {
      %va = affine.load %src[%i] : memref<16xf32>
      affine.store %va, %tmp[%i] : memref<16xf32>
    }
    memref.store %zero, %phi[%c0] : memref<16xf32>
    affine.for %i = 0 to 16 {
      %vt = affine.load %tmp[%i] : memref<16xf32>
      affine.store %vt, %D[%i] : memref<16xf32>
    }
    return
  }

  // 15. Entry scratch arg %C MUST NOT be eliminated when consumer also reads a
  //     hoisted memref.get_global @G_buf (caller could pass @G_buf as %C).
// CHECK-LABEL: func.func @pc_rejected_entry_scratch_vs_global_input(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) {
// CHECK-NEXT:     %0 = memref.get_global @G_buf : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0 to %c16 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%1) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg5: index):
// CHECK-NEXT:         %2 = memref.load %arg3[%arg5] : memref<16xf32>
// CHECK-NEXT:         memref.store %2, %arg4[%arg5] : memref<16xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg1, %0 : memref<16xf32>, memref<16xf32>) outs(%arg2 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0 to %c16 step %c1 : index
// CHECK-NEXT:       "taskflow.hyperblock"(%1) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:       ^bb0(%arg6: index):
// CHECK-NEXT:         %2 = memref.load %arg3[%arg6] : memref<16xf32>
// CHECK-NEXT:         %3 = memref.load %arg4[%arg6] : memref<16xf32>
// CHECK-NEXT:         %4 = arith.addf %2, %3 : f32
// CHECK-NEXT:         memref.store %4, %arg5[%arg6] : memref<16xf32>
// CHECK-NEXT:         taskflow.hyperblock.yield
// CHECK-NEXT:       }) : (index) -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @pc_rejected_entry_scratch_vs_global_input(
      %A: memref<16xf32>, %C: memref<16xf32>, %D: memref<16xf32>) {
    %g = memref.get_global @G_buf : memref<16xf32>
    affine.for %i = 0 to 16 {
      %va = affine.load %A[%i] : memref<16xf32>
      affine.store %va, %C[%i] : memref<16xf32>
    }
    affine.for %i = 0 to 16 {
      %vc = affine.load %C[%i] : memref<16xf32>
      %vg = affine.load %g[%i] : memref<16xf32>
      %s = arith.addf %vc, %vg : f32
      affine.store %s, %D[%i] : memref<16xf32>
    }
    return
  }
}
