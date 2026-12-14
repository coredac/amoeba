// RUN: mlir-amoeba-opt --one-shot-bufferize='bufferize-function-boundaries=1 function-boundary-type-conversion=identity-layout-map' %s -o %t.buf.mlir
// RUN: FileCheck %s --input-file=%t.buf.mlir

// 1. Single-consumer pure-overwrite WAW avoidance: even when @Writer is the
//     sole user of @Init's tensor %x, overwriting %out without reading it must
//     allocate a distinct buffer rather than sharing @Init's outs buffer.
// CHECK-LABEL: func.func @avoid_waw_single_consumer_pure_overwrite(%arg0: memref<16xf32>, %arg1: memref<16xf32>) -> memref<16xf32> {
// CHECK-NEXT:     %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Init ins(%cst : f32) outs(%alloc : memref<16xf32>) : (f32, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: f32, %arg3: memref<16xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Writer ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc_0 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       linalg.mul ins(%arg2, %arg3 : memref<16xf32>, memref<16xf32>) outs(%arg4 : memref<16xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0 : memref<16xf32>
// CHECK-NEXT:   }
func.func @avoid_waw_single_consumer_pure_overwrite(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %cst = arith.constant 1.0 : f32
  %x = taskflow.task @Init ins(%cst : f32) : (f32) -> (tensor<16xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.fill ins(%one : f32) outs(%e : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  %x_updated = taskflow.task @Writer ins(%arg0, %arg1, %x : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>, %b: tensor<16xf32>, %out: tensor<16xf32>):
    %r = linalg.mul ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
                    outs(%out : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %r : tensor<16xf32>
  }
  return %x_updated : tensor<16xf32>
}

// 2. Parallel WAR avoidance on RMW accumulation: when both @Reader and @Accum
//     consume @Init's tensor, @Accum must allocate a separate output buffer and
//     copy @Init so @Reader and @Accum do not race in parallel dataflow.
// CHECK-LABEL: func.func @avoid_parallel_war_on_rmw(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> (memref<4x4xf32>, memref<4x4xf32>) {
// CHECK-NEXT:     %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Init ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Reader ins(%alloc, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>):
// CHECK-NEXT:       linalg.add ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Accum ins(%arg0, %arg1, %alloc : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_1 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:       memref.copy %arg4, %arg5 : memref<4x4xf32> to memref<4x4xf32>
// CHECK-NEXT:       linalg.matmul ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0, %alloc_1 : memref<4x4xf32>, memref<4x4xf32>
// CHECK-NEXT:   }
func.func @avoid_parallel_war_on_rmw(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %cst = arith.constant 1.0 : f32
  %x = taskflow.task @Init ins(%cst : f32) : (f32) -> (tensor<4x4xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.fill ins(%one : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %y = taskflow.task @Reader ins(%x, %arg0 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%xv: tensor<4x4xf32>, %a: tensor<4x4xf32>):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.add ins(%xv, %a : tensor<4x4xf32>, tensor<4x4xf32>)
                    outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %acc = taskflow.task @Accum ins(%arg0, %arg1, %x : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %c: tensor<4x4xf32>):
    %r = linalg.matmul ins(%a, %b : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  return %y, %acc : tensor<4x4xf32>, tensor<4x4xf32>
}

// 3. Channel + aliasing op parallel WAR avoidance: when @Init's tensor %x is
//     shared between @Reader and an RMW @Accum reached via tensor.cast and
//     taskflow.channel, @Accum must still allocate a distinct buffer + copy.
// CHECK-LABEL: func.func @avoid_channel_and_cast_parallel_war(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> (memref<4x4xf32>, memref<4x4xf32>) {
// CHECK-NEXT:     %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Init ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Reader ins(%alloc, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>):
// CHECK-NEXT:       linalg.add ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %cast = memref.cast %alloc : memref<4x4xf32> to memref<?x4xf32>
// CHECK-NEXT:     %0 = taskflow.channel %cast : memref<?x4xf32> -> memref<?x4xf32>
// CHECK-NEXT:     %cast_1 = memref.cast %0 : memref<?x4xf32> to memref<4x4xf32>
// CHECK-NEXT:     %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Accum ins(%arg0, %arg1, %cast_1 : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_2 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:       memref.copy %arg4, %arg5 : memref<4x4xf32> to memref<4x4xf32>
// CHECK-NEXT:       linalg.matmul ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0, %alloc_2 : memref<4x4xf32>, memref<4x4xf32>
// CHECK-NEXT:   }
func.func @avoid_channel_and_cast_parallel_war(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %cst = arith.constant 1.0 : f32
  %x = taskflow.task @Init ins(%cst : f32) : (f32) -> (tensor<4x4xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.fill ins(%one : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %y = taskflow.task @Reader ins(%x, %arg0 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%xv: tensor<4x4xf32>, %a: tensor<4x4xf32>):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.add ins(%xv, %a : tensor<4x4xf32>, tensor<4x4xf32>)
                    outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %dyn = tensor.cast %x : tensor<4x4xf32> to tensor<?x4xf32>
  %ch_dyn = taskflow.channel %dyn : tensor<?x4xf32> -> tensor<?x4xf32>
  %ch = tensor.cast %ch_dyn : tensor<?x4xf32> to tensor<4x4xf32>
  %acc = taskflow.task @Accum ins(%arg0, %arg1, %ch : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %c: tensor<4x4xf32>):
    %r = linalg.matmul ins(%a, %b : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  return %y, %acc : tensor<4x4xf32>, tensor<4x4xf32>
}

// 4. Yielded shape-changing tensor.cast hoists static buffer and casts result after task.
// CHECK-LABEL: func.func @yielded_shape_cast() -> memref<?xf32> {
// CHECK-NEXT:     %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:     taskflow.task @CastOut ins(%cst : f32) outs(%alloc : memref<16xf32>) : (f32, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg0: f32, %arg1: memref<16xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg0 : f32) outs(%arg1 : memref<16xf32>)
// CHECK-NEXT:       %cast_0 = memref.cast %arg1 : memref<16xf32> to memref<?xf32>
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %cast = memref.cast %alloc : memref<16xf32> to memref<?xf32>
// CHECK-NEXT:     return %cast : memref<?xf32>
// CHECK-NEXT:   }
func.func @yielded_shape_cast() -> tensor<?xf32> {
  %cst = arith.constant 2.0 : f32
  %0 = taskflow.task @CastOut ins(%cst : f32) : (f32) -> (tensor<?xf32>) {
  ^bb0(%two: f32):
    %e = tensor.empty() : tensor<16xf32>
    %r = linalg.fill ins(%two : f32) outs(%e : tensor<16xf32>) -> tensor<16xf32>
    %c = tensor.cast %r : tensor<16xf32> to tensor<?xf32>
    taskflow.yield %c : tensor<?xf32>
  }
  return %0 : tensor<?xf32>
}

// 5. Multi-output alias WAR avoidance: when @InitTwin yields two aliased tensor
//     results (%r, %r) consumed separately by @Reader and RMW @Accum, @Accum
//     must allocate a distinct buffer + copy instead of racing on @InitTwin's outs.
// CHECK-LABEL: func.func @avoid_multi_output_alias_war(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> (memref<4x4xf32>, memref<4x4xf32>) {
// CHECK-NEXT:     %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @InitTwin ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// CHECK-NEXT:       linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Reader ins(%alloc, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>):
// CHECK-NEXT:       linalg.add ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:     taskflow.task @Accum ins(%arg0, %arg1, %alloc : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_1 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:       memref.copy %arg4, %arg5 : memref<4x4xf32> to memref<4x4xf32>
// CHECK-NEXT:       linalg.matmul ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc_0, %alloc_1 : memref<4x4xf32>, memref<4x4xf32>
// CHECK-NEXT:   }
func.func @avoid_multi_output_alias_war(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %cst = arith.constant 1.0 : f32
  %x0, %x1 = taskflow.task @InitTwin ins(%cst : f32) : (f32) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.fill ins(%one : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r, %r : tensor<4x4xf32>, tensor<4x4xf32>
  }
  %y = taskflow.task @Reader ins(%x0, %arg0 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%xv: tensor<4x4xf32>, %a: tensor<4x4xf32>):
    %e = tensor.empty() : tensor<4x4xf32>
    %r = linalg.add ins(%xv, %a : tensor<4x4xf32>, tensor<4x4xf32>)
                    outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  %acc = taskflow.task @Accum ins(%arg0, %arg1, %x1 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %c: tensor<4x4xf32>):
    %r = linalg.matmul ins(%a, %b : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %r : tensor<4x4xf32>
  }
  return %y, %acc : tensor<4x4xf32>, tensor<4x4xf32>
}

// 6. Pass-through producer without write (`saw_write == false`) emits no outs
//    edge, so downstream RMW @Accum must allocate a fresh buffer + copy.
// CHECK-LABEL: func.func @avoid_passthrough_unwritten_rmw(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> memref<4x4xf32> {
// CHECK-NEXT:       %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:       taskflow.task @Init ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// CHECK-NEXT:         linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.task @PassThrough ins(%alloc : memref<4x4xf32>) : (memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg2: memref<4x4xf32>):
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:       taskflow.task @Accum ins(%arg0, %arg1, %alloc : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>, %arg5: memref<4x4xf32>):
// CHECK-NEXT:         memref.copy %arg4, %arg5 : memref<4x4xf32> to memref<4x4xf32>
// CHECK-NEXT:         linalg.matmul ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg5 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       return %alloc_0 : memref<4x4xf32>
// CHECK-NEXT:     }
func.func @avoid_passthrough_unwritten_rmw(
    %arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %cst = arith.constant 1.0 : f32
  %init = taskflow.task @Init ins(%cst : f32) : (f32) -> (tensor<4x4xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %f = linalg.fill ins(%one : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %f : tensor<4x4xf32>
  }
  %pass = taskflow.task @PassThrough ins(%init : tensor<4x4xf32>)
      : (tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%x: tensor<4x4xf32>):
    taskflow.yield %x : tensor<4x4xf32>
  }
  %acc = taskflow.task @Accum
      ins(%arg0, %arg1, %pass : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%lhs: tensor<4x4xf32>, %rhs: tensor<4x4xf32>, %dst: tensor<4x4xf32>):
    %m = linalg.matmul ins(%lhs, %rhs : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%dst : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %m : tensor<4x4xf32>
  }
  return %acc : tensor<4x4xf32>
}

// 7. Two-hop upstream fan-out WAR avoidance: @Init is read by @Reader and also
//    flows through @Accum1 -> @Accum2; neither @Accum1 nor @Accum2 may mutate
//    @Init's buffer while @Reader reads it concurrently.
// CHECK-LABEL: func.func @avoid_two_hop_fanout_war(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>) -> (memref<4x4xf32>, memref<4x4xf32>) {
// CHECK-NEXT:       %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:       taskflow.task @Init ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg2: f32, %arg3: memref<4x4xf32>):
// CHECK-NEXT:         linalg.fill ins(%arg2 : f32) outs(%arg3 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:       taskflow.task @Reader ins(%alloc, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_0 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>):
// CHECK-NEXT:         linalg.add ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:       taskflow.task @Accum1 ins(%alloc, %arg1 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_1 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>):
// CHECK-NEXT:         linalg.add ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:       taskflow.task @Accum2 ins(%alloc_1, %arg0 : memref<4x4xf32>, memref<4x4xf32>) outs(%alloc_2 : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg2: memref<4x4xf32>, %arg3: memref<4x4xf32>, %arg4: memref<4x4xf32>):
// CHECK-NEXT:         linalg.add ins(%arg2, %arg3 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg4 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       return %alloc_0, %alloc_2 : memref<4x4xf32>, memref<4x4xf32>
// CHECK-NEXT:     }
func.func @avoid_two_hop_fanout_war(
    %arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %cst = arith.constant 1.0 : f32
  %init = taskflow.task @Init ins(%cst : f32) : (f32) -> (tensor<4x4xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %f = linalg.fill ins(%one : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %f : tensor<4x4xf32>
  }
  %read_out = taskflow.task @Reader
      ins(%init, %arg0 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%src: tensor<4x4xf32>, %rhs: tensor<4x4xf32>):
    %e = tensor.empty() : tensor<4x4xf32>
    %sum = linalg.add ins(%src, %rhs : tensor<4x4xf32>, tensor<4x4xf32>)
                      outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %sum : tensor<4x4xf32>
  }
  %acc1 = taskflow.task @Accum1
      ins(%init, %arg1 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%dst1: tensor<4x4xf32>, %rhs1: tensor<4x4xf32>):
    %s1 = linalg.add ins(%dst1, %rhs1 : tensor<4x4xf32>, tensor<4x4xf32>)
                     outs(%dst1 : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %s1 : tensor<4x4xf32>
  }
  %acc2 = taskflow.task @Accum2
      ins(%acc1, %arg0 : tensor<4x4xf32>, tensor<4x4xf32>)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
  ^bb0(%dst2: tensor<4x4xf32>, %rhs2: tensor<4x4xf32>):
    %s2 = linalg.add ins(%dst2, %rhs2 : tensor<4x4xf32>, tensor<4x4xf32>)
                     outs(%dst2 : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %s2 : tensor<4x4xf32>
  }
  return %read_out, %acc2 : tensor<4x4xf32>, tensor<4x4xf32>
}

// 8. External tensor.extract_slice passed into RMW @Accum must materialize a
//    whole output buffer in outs(...) rather than binding a strided subview.
// CHECK-LABEL: func.func @avoid_external_slice_rmw_subview_outs(%arg0: memref<2x2xf32>) -> memref<2x2xf32> {
// CHECK-NEXT:       %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:       %alloc = memref.alloc() {alignment = 64 : i64} : memref<4x4xf32>
// CHECK-NEXT:       taskflow.task @InitFull ins(%cst : f32) outs(%alloc : memref<4x4xf32>) : (f32, memref<4x4xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg1: f32, %arg2: memref<4x4xf32>):
// CHECK-NEXT:         linalg.fill ins(%arg1 : f32) outs(%arg2 : memref<4x4xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       %subview = memref.subview %alloc[1, 1] [2, 2] [1, 1] : memref<4x4xf32> to memref<2x2xf32, strided<[4, 1], offset: 5>>
// CHECK-NEXT:       %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<2x2xf32>
// CHECK-NEXT:       taskflow.task @AccumSlice ins(%subview, %arg0 : memref<2x2xf32, strided<[4, 1], offset: 5>>, memref<2x2xf32>) outs(%alloc_0 : memref<2x2xf32>) : (memref<2x2xf32, strided<[4, 1], offset: 5>>, memref<2x2xf32>, memref<2x2xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg1: memref<2x2xf32, strided<[4, 1], offset: 5>>, %arg2: memref<2x2xf32>, %arg3: memref<2x2xf32>):
// CHECK-NEXT:         linalg.add ins(%arg1, %arg2 : memref<2x2xf32, strided<[4, 1], offset: 5>>, memref<2x2xf32>) outs(%arg3 : memref<2x2xf32>)
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:       return %alloc_0 : memref<2x2xf32>
// CHECK-NEXT:     }
func.func @avoid_external_slice_rmw_subview_outs(%arg0: tensor<2x2xf32>)
    -> tensor<2x2xf32> {
  %cst = arith.constant 1.0 : f32
  %full = taskflow.task @InitFull ins(%cst : f32) : (f32) -> (tensor<4x4xf32>) {
  ^bb0(%one: f32):
    %e = tensor.empty() : tensor<4x4xf32>
    %f = linalg.fill ins(%one : f32) outs(%e : tensor<4x4xf32>) -> tensor<4x4xf32>
    taskflow.yield %f : tensor<4x4xf32>
  }
  %slice = tensor.extract_slice %full[1, 1] [2, 2] [1, 1]
      : tensor<4x4xf32> to tensor<2x2xf32>
  %acc = taskflow.task @AccumSlice
      ins(%slice, %arg0 : tensor<2x2xf32>, tensor<2x2xf32>)
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> (tensor<2x2xf32>) {
  ^bb0(%dst: tensor<2x2xf32>, %rhs: tensor<2x2xf32>):
    %sum = linalg.add ins(%dst, %rhs : tensor<2x2xf32>, tensor<2x2xf32>)
                      outs(%dst : tensor<2x2xf32>) -> tensor<2x2xf32>
    taskflow.yield %sum : tensor<2x2xf32>
  }
  return %acc : tensor<2x2xf32>
}
