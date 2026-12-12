// RUN: mlir-amoeba-opt %s \
// RUN:   --one-shot-bufferize="bufferize-function-boundaries=1 function-boundary-type-conversion=identity-layout-map" \
// RUN:   -split-input-file -verify-diagnostics

func.func @unhoistable_region_dynamic_size(%cond: i1) -> tensor<?xf32> {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant 0.0 : f32
  // expected-error @+2 {{'taskflow.task' op cannot hoist dynamic allocation size}}
  // expected-error @+1 {{failed to bufferize op}}
  %0 = taskflow.task @DynRegion ins(%cond, %c4, %c8, %cst : i1, index, index, f32)
      : (i1, index, index, f32) -> (tensor<?xf32>) {
  ^bb0(%p: i1, %n0: index, %n1: index, %zero: f32):
    %sz = scf.if %p -> (index) {
      scf.yield %n0 : index
    } else {
      scf.yield %n1 : index
    }
    %e = tensor.empty(%sz) : tensor<?xf32>
    %r = linalg.fill ins(%zero : f32) outs(%e : tensor<?xf32>) -> tensor<?xf32>
    taskflow.yield %r : tensor<?xf32>
  }
  return %0 : tensor<?xf32>
}
