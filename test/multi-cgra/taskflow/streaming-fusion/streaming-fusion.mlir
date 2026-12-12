// RUN: mlir-amoeba-opt %s --memory-access-streaming-fusion -o %t-streaming-fusion.mlir
// RUN: FileCheck %s --input-file=%t-streaming-fusion.mlir

module {
  memref.global "private" @G_stream : memref<16xf32>
  func.func private @opaque_hook()

  // 1. Multi-output writer: Task_0 writes BOTH %tmp (intermediate consumed only
  //    by Task_1) and %side (live output). Streaming fusion must forward %tmp
  //    in registers, erase %tmp's memref.alloc, and preserve the store to %side.
// CHECK-LABEL: func.func @multi_output_writer_preserves_side_store(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>, %arg3: memref<16xf32>) {
// CHECK-NEXT:     taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%arg3, %arg2 : memref<16xf32>, memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg4: memref<16xf32>, %arg5: memref<16xf32>, %arg6: memref<16xf32>, %arg7: memref<16xf32>):
// CHECK-NEXT:       %cst = arith.constant 3.000000e+00 : f32
// CHECK-NEXT:       %cst_0 = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:       affine.for %arg8 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg4[%arg8] : memref<16xf32>
// CHECK-NEXT:         %1 = affine.load %arg5[%arg8] : memref<16xf32>
// CHECK-NEXT:         %2 = arith.addf %0, %1 : f32
// CHECK-NEXT:         %3 = arith.mulf %0, %cst : f32
// CHECK-NEXT:         affine.store %3, %arg7[%arg8] : memref<16xf32>
// CHECK-NEXT:         %4 = arith.addf %2, %cst_0 : f32
// CHECK-NEXT:         affine.store %4, %arg6[%arg8] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @multi_output_writer_preserves_side_store(
      %A: memref<16xf32>, %B: memref<16xf32>,
      %side: memref<16xf32>, %out: memref<16xf32>) {
    %tmp = memref.alloc() : memref<16xf32>
    taskflow.task @Task_0
        ins(%A, %B : memref<16xf32>, memref<16xf32>)
        outs(%tmp, %side : memref<16xf32>, memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %b: memref<16xf32>, %t: memref<16xf32>, %s: memref<16xf32>):
      %cst = arith.constant 3.000000e+00 : f32
      affine.for %i = 0 to 16 {
        %va = affine.load %a[%i] : memref<16xf32>
        %vb = affine.load %b[%i] : memref<16xf32>
        %sum = arith.addf %va, %vb : f32
        %scaled = arith.mulf %va, %cst : f32
        affine.store %sum, %t[%i] : memref<16xf32>
        affine.store %scaled, %s[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @Task_1
        ins(%tmp : memref<16xf32>)
        outs(%out : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o: memref<16xf32>):
      %bias = arith.constant 1.000000e+00 : f32
      affine.for %i = 0 to 16 {
        %vt = affine.load %t[%i] : memref<16xf32>
        %res = arith.addf %vt, %bias : f32
        affine.store %res, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 2. Multi-reader fanout hazard: %tmp is read by BOTH Task_1 and Task_2.
  //    Task_0 must NOT be fused into only one reader (which would drop %tmp).
// CHECK-LABEL: func.func @reject_multi_reader_fanout(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg5 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg3[%arg5] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg4[%arg5] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg5 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg3[%arg5] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg4[%arg5] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_2 ins(%alloc : memref<16xf32>) outs(%arg2 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg5 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg3[%arg5] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg4[%arg5] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_multi_reader_fanout(
      %A: memref<16xf32>, %out0: memref<16xf32>, %out1: memref<16xf32>) {
    %tmp = memref.alloc() : memref<16xf32>
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%tmp : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @Task_1
        ins(%tmp : memref<16xf32>)
        outs(%out0 : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o0: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %o0[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @Task_2
        ins(%tmp : memref<16xf32>)
        outs(%out1 : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o1: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %o1[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 3. Escaping returned buffer hazard: %tmp is read by Task_1 AND returned by
  //    the function, so %tmp must NOT be eliminated.
// CHECK-LABEL: func.func @reject_returned_intermediate(%arg0: memref<16xf32>, %arg1: memref<16xf32>) -> memref<16xf32> {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc : memref<16xf32>
// CHECK-NEXT:   }
  func.func @reject_returned_intermediate(
      %A: memref<16xf32>, %out: memref<16xf32>) -> memref<16xf32> {
    %tmp = memref.alloc() : memref<16xf32>
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%tmp : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @Task_1
        ins(%tmp : memref<16xf32>)
        outs(%out : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return %tmp : memref<16xf32>
  }

  // 4. Three-stage streaming chain with shared input %A:
  //    T0 -> %tmp0 -> T1 -> %tmp1 -> T2 -> %out.
  //    All 3 tasks fuse iteratively into one task, %A is deduplicated in ins,
  //    and both %tmp0 and %tmp1 allocations are erased.
// CHECK-LABEL: func.func @three_stage_chain_with_shared_input(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: f32, %arg3: memref<16xf32>) {
// CHECK-NEXT:     taskflow.task @T0_T1_T2_fused_fused ins(%arg0, %arg1, %arg2 : memref<16xf32>, memref<16xf32>, f32) outs(%arg3 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, f32, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg4: memref<16xf32>, %arg5: memref<16xf32>, %arg6: f32, %arg7: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg8 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg4[%arg8] : memref<16xf32>
// CHECK-NEXT:         %1 = affine.load %arg5[%arg8] : memref<16xf32>
// CHECK-NEXT:         %2 = arith.addf %0, %1 : f32
// CHECK-NEXT:         %3 = affine.load %arg4[%arg8] : memref<16xf32>
// CHECK-NEXT:         %4 = arith.mulf %2, %3 : f32
// CHECK-NEXT:         %5 = arith.mulf %4, %arg6 : f32
// CHECK-NEXT:         affine.store %5, %arg7[%arg8] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @three_stage_chain_with_shared_input(
      %A: memref<16xf32>, %B: memref<16xf32>, %scale: f32,
      %out: memref<16xf32>) {
    %tmp0 = memref.alloc() : memref<16xf32>
    %tmp1 = memref.alloc() : memref<16xf32>
    taskflow.task @T0
        ins(%A, %B : memref<16xf32>, memref<16xf32>)
        outs(%tmp0 : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %b: memref<16xf32>, %t0: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %va = affine.load %a[%i] : memref<16xf32>
        %vb = affine.load %b[%i] : memref<16xf32>
        %s = arith.addf %va, %vb : f32
        affine.store %s, %t0[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @T1
        ins(%tmp0, %A : memref<16xf32>, memref<16xf32>)
        outs(%tmp1 : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t0: memref<16xf32>, %a: memref<16xf32>, %t1: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v0 = affine.load %t0[%i] : memref<16xf32>
        %va = affine.load %a[%i] : memref<16xf32>
        %p = arith.mulf %v0, %va : f32
        affine.store %p, %t1[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @T2
        ins(%tmp1, %scale : memref<16xf32>, f32)
        outs(%out : memref<16xf32>)
        : (memref<16xf32>, f32, memref<16xf32>) -> () {
    ^bb0(%t1: memref<16xf32>, %sc: f32, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v1 = affine.load %t1[%i] : memref<16xf32>
        %r = arith.mulf %v1, %sc : f32
        affine.store %r, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 5. Chain feeding an iter_args reduction reader: T0 and T1 fuse (erasing
  //    %tmp0), while T2 (carrying loop iter_args) is safely left unfused.
// CHECK-LABEL: func.func @chain_into_iter_args_reader_stays_safe(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: f32) -> f32 {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @T0_T1_fused ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// CHECK-NEXT:       %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:       affine.for %arg6 = 0 to 16 {
// CHECK-NEXT:         %1 = affine.load %arg3[%arg6] : memref<16xf32>
// CHECK-NEXT:         %2 = affine.load %arg4[%arg6] : memref<16xf32>
// CHECK-NEXT:         %3 = arith.addf %1, %2 : f32
// CHECK-NEXT:         %4 = arith.mulf %3, %cst : f32
// CHECK-NEXT:         affine.store %4, %arg5[%arg6] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %0 = taskflow.task @T2 ins(%alloc, %arg2 : memref<16xf32>, f32) : (memref<16xf32>, f32) -> (f32) {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: f32):
// CHECK-NEXT:       %1 = affine.for %arg5 = 0 to 16 iter_args(%arg6 = %arg4) -> (f32) {
// CHECK-NEXT:         %2 = affine.load %arg3[%arg5] : memref<16xf32>
// CHECK-NEXT:         %3 = arith.addf %arg6, %2 : f32
// CHECK-NEXT:         affine.yield %3 : f32
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield %1 : f32
// CHECK-NEXT:     }
// CHECK-NEXT:     return %0 : f32
// CHECK-NEXT:   }
  func.func @chain_into_iter_args_reader_stays_safe(
      %A: memref<16xf32>, %B: memref<16xf32>, %init: f32) -> f32 {
    %tmp0 = memref.alloc() : memref<16xf32>
    %tmp1 = memref.alloc() : memref<16xf32>
    taskflow.task @T0
        ins(%A, %B : memref<16xf32>, memref<16xf32>)
        outs(%tmp0 : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %b: memref<16xf32>, %t0: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %va = affine.load %a[%i] : memref<16xf32>
        %vb = affine.load %b[%i] : memref<16xf32>
        %s = arith.addf %va, %vb : f32
        affine.store %s, %t0[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @T1
        ins(%tmp0 : memref<16xf32>)
        outs(%tmp1 : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t0: memref<16xf32>, %t1: memref<16xf32>):
      %two = arith.constant 2.000000e+00 : f32
      affine.for %i = 0 to 16 {
        %v0 = affine.load %t0[%i] : memref<16xf32>
        %p = arith.mulf %v0, %two : f32
        affine.store %p, %t1[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    %sum = taskflow.task @T2
        ins(%tmp1, %init : memref<16xf32>, f32)
        : (memref<16xf32>, f32) -> (f32) {
    ^bb0(%t1: memref<16xf32>, %acc0: f32):
      %res = affine.for %i = 0 to 16 iter_args(%acc = %acc0) -> (f32) {
        %v1 = affine.load %t1[%i] : memref<16xf32>
        %next = arith.addf %acc, %v1 : f32
        affine.yield %next : f32
      }
      taskflow.yield %res : f32
    }
    return %sum : f32
  }

  // 6. Transposed 2D intermediate coordinates (%tmp[%i, %j] vs %tmp[%j, %i]):
  //    MUST NOT fuse into direct elementwise register streaming.
// CHECK-LABEL: func.func @reject_transposed_2d_coords(%arg0: memref<8x8xf32>, %arg1: memref<8x8xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<8x8xf32>
// CHECK-NEXT:     taskflow.task @Writer ins(%arg0 : memref<8x8xf32>) outs(%alloc : memref<8x8xf32>) : (memref<8x8xf32>, memref<8x8xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<8x8xf32>, %arg3: memref<8x8xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 8 {
// CHECK-NEXT:         affine.for %arg5 = 0 to 8 {
// CHECK-NEXT:           %0 = affine.load %arg2[%arg4, %arg5] : memref<8x8xf32>
// CHECK-NEXT:           affine.store %0, %arg3[%arg4, %arg5] : memref<8x8xf32>
// CHECK-NEXT:         }
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Reader ins(%alloc : memref<8x8xf32>) outs(%arg1 : memref<8x8xf32>) : (memref<8x8xf32>, memref<8x8xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<8x8xf32>, %arg3: memref<8x8xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 8 {
// CHECK-NEXT:         affine.for %arg5 = 0 to 8 {
// CHECK-NEXT:           %0 = affine.load %arg2[%arg5, %arg4] : memref<8x8xf32>
// CHECK-NEXT:           affine.store %0, %arg3[%arg4, %arg5] : memref<8x8xf32>
// CHECK-NEXT:         }
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_transposed_2d_coords(
      %A: memref<8x8xf32>, %out: memref<8x8xf32>) {
    %tmp = memref.alloc() : memref<8x8xf32>
    taskflow.task @Writer
        ins(%A : memref<8x8xf32>)
        outs(%tmp : memref<8x8xf32>)
        : (memref<8x8xf32>, memref<8x8xf32>) -> () {
    ^bb0(%a: memref<8x8xf32>, %t: memref<8x8xf32>):
      affine.for %i = 0 to 8 {
        affine.for %j = 0 to 8 {
          %v = affine.load %a[%i, %j] : memref<8x8xf32>
          affine.store %v, %t[%i, %j] : memref<8x8xf32>
        }
      }
      taskflow.yield
    }
    taskflow.task @Reader
        ins(%tmp : memref<8x8xf32>)
        outs(%out : memref<8x8xf32>)
        : (memref<8x8xf32>, memref<8x8xf32>) -> () {
    ^bb0(%t: memref<8x8xf32>, %o: memref<8x8xf32>):
      affine.for %i = 0 to 8 {
        affine.for %j = 0 to 8 {
          %v = affine.load %t[%j, %i] : memref<8x8xf32>
          affine.store %v, %o[%i, %j] : memref<8x8xf32>
        }
      }
      taskflow.yield
    }
    return
  }

  // 7. Reversed 1D affine index map (%tmp[%i] vs %tmp[15 - %i]):
  //    MUST NOT fuse into direct elementwise register streaming.
// CHECK-LABEL: func.func @reject_reversed_1d_coords(%arg0: memref<16xf32>, %arg1: memref<16xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Writer1D ins(%arg0 : memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Reader1D ins(%alloc : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[-%arg4 + 15] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_reversed_1d_coords(
      %A: memref<16xf32>, %out: memref<16xf32>) {
    %tmp = memref.alloc() : memref<16xf32>
    taskflow.task @Writer1D
        ins(%A : memref<16xf32>)
        outs(%tmp : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @Reader1D
        ins(%tmp : memref<16xf32>)
        outs(%out : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[15 - %i] : memref<16xf32>
        affine.store %v, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 8. Non-alloc intermediate buffer: %tmp is a caller-visible func.func
  //    argument rather than a private memref.alloc, so its store MUST NOT be
  //    dropped.
// CHECK-LABEL: func.func @reject_func_arg_intermediate(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) {
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg5 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg3[%arg5] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg4[%arg5] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg1 : memref<16xf32>) outs(%arg2 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg5 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg3[%arg5] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg4[%arg5] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_func_arg_intermediate(
      %A: memref<16xf32>, %tmp: memref<16xf32>, %out: memref<16xf32>) {
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%tmp : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @Task_1
        ins(%tmp : memref<16xf32>)
        outs(%out : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 9. Non-injective loop-invariant store coordinate (%tmp[0] inside 0..16):
  //    unfused reader observes the final i=15 write on every iteration, so
  //    per-iteration streaming MUST be rejected.
// CHECK-LABEL: func.func @reject_non_injective_coords(%arg0: memref<16xf32>, %arg1: memref<16xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<1xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%alloc : memref<1xf32>) : (memref<16xf32>, memref<1xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<1xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[0] : memref<1xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<1xf32>) outs(%arg1 : memref<16xf32>) : (memref<1xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<1xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[0] : memref<1xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_non_injective_coords(
      %A: memref<16xf32>, %out: memref<16xf32>) {
    %tmp = memref.alloc() : memref<1xf32>
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%tmp : memref<1xf32>)
        : (memref<16xf32>, memref<1xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<1xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[0] : memref<1xf32>
      }
      taskflow.yield
    }
    taskflow.task @Task_1
        ins(%tmp : memref<1xf32>)
        outs(%out : memref<16xf32>)
        : (memref<1xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<1xf32>, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[0] : memref<1xf32>
        affine.store %v, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 10. Shared output WAW conflict: writer and reader both write %side, so
  //     interleaving their loop bodies MUST be rejected.
// CHECK-LABEL: func.func @reject_shared_output_waw(%arg0: memref<16xf32>, %arg1: memref<16xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%alloc, %arg1 : memref<16xf32>, memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg5 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg5] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg5] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg4[-%arg5 + 15] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_shared_output_waw(
      %A: memref<16xf32>, %side: memref<16xf32>) {
    %tmp = memref.alloc() : memref<16xf32>
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%tmp, %side : memref<16xf32>, memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>, %s: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[%i] : memref<16xf32>
        affine.store %v, %s[15 - %i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @Task_1
        ins(%tmp : memref<16xf32>)
        outs(%side : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %s: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %s[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 11. Forward-motion WAR hazard: an intervening store mutates %A (read by
  //     Task_0) before Task_1 runs, so Task_0 MUST NOT sink to Task_1.
// CHECK-LABEL: func.func @reject_intervening_war_hazard(%arg0: memref<16xf32>, %arg1: memref<16xf32>) {
// CHECK-NEXT:     %c0 = arith.constant 0 : index
// CHECK-NEXT:     %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     memref.store %cst, %arg0[%c0] : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_intervening_war_hazard(
      %A: memref<16xf32>, %out: memref<16xf32>) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f32
    %tmp = memref.alloc() : memref<16xf32>
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%tmp : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    memref.store %zero, %A[%c0] : memref<16xf32>
    taskflow.task @Task_1
        ins(%tmp : memref<16xf32>)
        outs(%out : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 12. Writer returning a scalar SSA result MUST NOT be fused into reader.
// CHECK-LABEL: func.func @reject_writer_scalar_result(%arg0: memref<16xf32>, %arg1: memref<16xf32>) -> f32 {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     %0 = taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> (f32) {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       %cst = arith.constant 5.000000e+00 : f32
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %1 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %1, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield %cst : f32
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %1 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %1, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %0 : f32
// CHECK-NEXT:   }
  func.func @reject_writer_scalar_result(
      %A: memref<16xf32>, %out: memref<16xf32>) -> f32 {
    %tmp = memref.alloc() : memref<16xf32>
    %tag = taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%tmp : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> (f32) {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>):
      %cst = arith.constant 5.000000e+00 : f32
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[%i] : memref<16xf32>
      }
      taskflow.yield %cst : f32
    }
    taskflow.task @Task_1
        ins(%tmp : memref<16xf32>)
        outs(%out : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return %tag : f32
  }

  // 13. Task body accessing symbol global memory MUST NOT be streaming-fused.
// CHECK-LABEL: func.func @reject_internal_global_body_effect(%arg0: memref<16xf32>, %arg1: memref<16xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       %0 = memref.get_global @G_stream : memref<16xf32>
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %1 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         %2 = affine.load %0[%arg4] : memref<16xf32>
// CHECK-NEXT:         %3 = arith.addf %1, %2 : f32
// CHECK-NEXT:         affine.store %3, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_internal_global_body_effect(
      %A: memref<16xf32>, %out: memref<16xf32>) {
    %tmp = memref.alloc() : memref<16xf32>
    taskflow.task @Task_0 ins(%A : memref<16xf32>) outs(%tmp : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>):
      %g = memref.get_global @G_stream : memref<16xf32>
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        %gv = affine.load %g[%i] : memref<16xf32>
        %s = arith.addf %v, %gv : f32
        affine.store %s, %t[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @Task_1 ins(%tmp : memref<16xf32>) outs(%out : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 14. Intervening task executing an opaque call MUST prevent sinking Task_0.
// CHECK-LABEL: func.func @reject_intervening_mid_task_call(%arg0: memref<16xf32>, %arg1: memref<16xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_Mid : () -> () {
// CHECK-NEXT:       func.call @opaque_hook() : () -> ()
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %0 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %0, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_intervening_mid_task_call(
      %A: memref<16xf32>, %out: memref<16xf32>) {
    %tmp = memref.alloc() : memref<16xf32>
    taskflow.task @Task_0 ins(%A : memref<16xf32>) outs(%tmp : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    taskflow.task @Task_Mid : () -> () {
    ^bb0:
      func.call @opaque_hook() : () -> ()
      taskflow.yield
    }
    taskflow.task @Task_1 ins(%tmp : memref<16xf32>) outs(%out : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }

  // 15. Multi-block CFG phi BlockArgument may alias %src; intervening store to
  //     %phi MUST reject streaming fusion (forward-motion WAR hazard).
// CHECK-LABEL: func.func @reject_cfg_phi_alias_war(%arg0: i1, %arg1: memref<16xf32>) {
// CHECK-NEXT:     %alloc = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     %alloc_0 = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     cf.cond_br %arg0, ^bb1(%alloc : memref<16xf32>), ^bb1(%alloc_0 : memref<16xf32>)
// CHECK-NEXT:   ^bb1(%0: memref<16xf32>):
// CHECK-NEXT:     %c0 = arith.constant 0 : index
// CHECK-NEXT:     %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:     %alloc_1 = memref.alloc() : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_0 ins(%alloc : memref<16xf32>) outs(%alloc_1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %1 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %1, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     memref.store %cst, %0[%c0] : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_1 ins(%alloc_1 : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>):
// CHECK-NEXT:       affine.for %arg4 = 0 to 16 {
// CHECK-NEXT:         %1 = affine.load %arg2[%arg4] : memref<16xf32>
// CHECK-NEXT:         affine.store %1, %arg3[%arg4] : memref<16xf32>
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_cfg_phi_alias_war(%cond: i1, %out: memref<16xf32>) {
    %src = memref.alloc() : memref<16xf32>
    %alt = memref.alloc() : memref<16xf32>
    cf.cond_br %cond, ^bb1(%src : memref<16xf32>), ^bb1(%alt : memref<16xf32>)
  ^bb1(%phi: memref<16xf32>):
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f32
    %tmp = memref.alloc() : memref<16xf32>
    taskflow.task @Task_0 ins(%src : memref<16xf32>) outs(%tmp : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%a: memref<16xf32>, %t: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %a[%i] : memref<16xf32>
        affine.store %v, %t[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    memref.store %zero, %phi[%c0] : memref<16xf32>
    taskflow.task @Task_1 ins(%tmp : memref<16xf32>) outs(%out : memref<16xf32>)
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%t: memref<16xf32>, %o: memref<16xf32>):
      affine.for %i = 0 to 16 {
        %v = affine.load %t[%i] : memref<16xf32>
        affine.store %v, %o[%i] : memref<16xf32>
      }
      taskflow.yield
    }
    return
  }
}
