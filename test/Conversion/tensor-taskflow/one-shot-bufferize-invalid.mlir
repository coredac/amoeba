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

// -----

func.func @yielded_nested_region_tensor(%cond: i1, %arg0: tensor<8xf32>) -> tensor<8xf32> {
  %cst = arith.constant 1.0 : f32
  // expected-error @+2 {{'taskflow.task' op cannot bufferize yielded tensor}}
  // expected-error @+1 {{failed to bufferize op}}
  %0 = taskflow.task @NestedIfYield ins(%cond, %arg0, %cst : i1, tensor<8xf32>, f32)
      : (i1, tensor<8xf32>, f32) -> (tensor<8xf32>) {
  ^bb0(%p: i1, %in0: tensor<8xf32>, %one: f32):
    %res = scf.if %p -> (tensor<8xf32>) {
      %e = tensor.empty() : tensor<8xf32>
      %f = linalg.fill ins(%one : f32) outs(%e : tensor<8xf32>) -> tensor<8xf32>
      scf.yield %f : tensor<8xf32>
    } else {
      scf.yield %in0 : tensor<8xf32>
    }
    taskflow.yield %res : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

func.func @unhoistable_escaping_slice_size(%cond: i1, %arg0: tensor<16xf32>) -> tensor<?xf32> {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  // expected-error @+2 {{'taskflow.task' op cannot hoist dynamic size for escaping view}}
  // expected-error @+1 {{failed to bufferize op}}
  %0 = taskflow.task @BadSliceSize ins(%cond, %c4, %c8, %arg0 : i1, index, index, tensor<16xf32>)
      : (i1, index, index, tensor<16xf32>) -> (tensor<?xf32>) {
  ^bb0(%p: i1, %n0: index, %n1: index, %src: tensor<16xf32>):
    %sz = scf.if %p -> (index) {
      scf.yield %n0 : index
    } else {
      scf.yield %n1 : index
    }
    %slice = tensor.extract_slice %src[0] [%sz] [1] : tensor<16xf32> to tensor<?xf32>
    taskflow.yield %slice : tensor<?xf32>
  }
  return %0 : tensor<?xf32>
}
