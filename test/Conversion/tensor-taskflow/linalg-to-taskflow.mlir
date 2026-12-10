// RUN: mlir-amoeba-opt --convert-linalg-to-taskflow %s | FileCheck %s

#map = affine_map<(d0) -> (d0)>
#map0 = affine_map<() -> ()>

func.func @single_linalg_add(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %empty = tensor.empty() : tensor<16xf32>
  %0 = linalg.add ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
                  outs(%empty : tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

func.func @producer_consumer_chain(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> tensor<16xf32> {
  %e0 = tensor.empty() : tensor<16xf32>
  %0 = linalg.add ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
                  outs(%e0 : tensor<16xf32>) -> tensor<16xf32>
  %e1 = tensor.empty() : tensor<16xf32>
  %1 = linalg.mul ins(%0, %arg2 : tensor<16xf32>, tensor<16xf32>)
                  outs(%e1 : tensor<16xf32>) -> tensor<16xf32>
  return %1 : tensor<16xf32>
}

func.func @dynamic_shape_add(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> tensor<?xf32> {
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?xf32>
  %e = tensor.empty(%d0) : tensor<?xf32>
  %0 = linalg.add ins(%arg0, %arg1 : tensor<?xf32>, tensor<?xf32>)
                  outs(%e : tensor<?xf32>) -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

func.func @shared_empty_and_captured_scalar(%arg0: tensor<16xf32>, %scale: f32) -> (tensor<16xf32>, tensor<16xf32>) {
  %shared = tensor.empty() : tensor<16xf32>
  %0 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%arg0 : tensor<16xf32>) outs(%shared : tensor<16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %scaled = arith.mulf %in, %scale : f32
    linalg.yield %scaled : f32
  } -> tensor<16xf32>
  %1 = linalg.exp ins(%0 : tensor<16xf32>) outs(%shared : tensor<16xf32>) -> tensor<16xf32>
  return %0, %1 : tensor<16xf32>, tensor<16xf32>
}

func.func @zero_d_scalar_not_wrapped(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<f32> {
  %e = tensor.empty() : tensor<f32>
  %0 = linalg.generic {indexing_maps = [#map0, #map0, #map0], iterator_types = []}
      ins(%arg0, %arg1 : tensor<f32>, tensor<f32>) outs(%e : tensor<f32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %s = arith.addf %a, %b : f32
    linalg.yield %s : f32
  } -> tensor<f32>
  return %0 : tensor<f32>
}

// CHECK:      #map = affine_map<(d0) -> (d0)>
// CHECK-NEXT: #map1 = affine_map<() -> ()>
// CHECK-NEXT: module {
// CHECK-NEXT:   func.func @single_linalg_add(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
// CHECK-NEXT:     %value_outputs = taskflow.task @Task_0 value_inputs(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:     ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<16xf32>):
// CHECK-NEXT:       %0 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:       %1 = linalg.add ins(%arg2, %arg3 : tensor<16xf32>, tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:       taskflow.yield values(%1 : tensor<16xf32>)
// CHECK-NEXT:     }
// CHECK-NEXT:     return %value_outputs : tensor<16xf32>
// CHECK-NEXT:   }
// CHECK-NEXT:   func.func @producer_consumer_chain(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> tensor<16xf32> {
// CHECK-NEXT:     %value_outputs = taskflow.task @Task_0 value_inputs(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:     ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// CHECK-NEXT:       %0 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:       %1 = linalg.add ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:       taskflow.yield values(%1 : tensor<16xf32>)
// CHECK-NEXT:     }
// CHECK-NEXT:     %value_outputs_0 = taskflow.task @Task_1 value_inputs(%value_outputs, %arg2 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:     ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// CHECK-NEXT:       %0 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:       %1 = linalg.mul ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:       taskflow.yield values(%1 : tensor<16xf32>)
// CHECK-NEXT:     }
// CHECK-NEXT:     return %value_outputs_0 : tensor<16xf32>
// CHECK-NEXT:   }
// CHECK-NEXT:   func.func @dynamic_shape_add(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> tensor<?xf32> {
// CHECK-NEXT:     %c0 = arith.constant 0 : index
// CHECK-NEXT:     %dim = tensor.dim %arg0, %c0 : tensor<?xf32>
// CHECK-NEXT:     %value_outputs = taskflow.task @Task_0 value_inputs(%arg0, %arg1, %dim : tensor<?xf32>, tensor<?xf32>, index) : (tensor<?xf32>, tensor<?xf32>, index) -> (tensor<?xf32>) {
// CHECK-NEXT:     ^bb0(%arg2: tensor<?xf32>, %arg3: tensor<?xf32>, %arg4: index):
// CHECK-NEXT:       %0 = tensor.empty(%arg4) : tensor<?xf32>
// CHECK-NEXT:       %1 = linalg.add ins(%arg2, %arg3 : tensor<?xf32>, tensor<?xf32>) outs(%0 : tensor<?xf32>) -> tensor<?xf32>
// CHECK-NEXT:       taskflow.yield values(%1 : tensor<?xf32>)
// CHECK-NEXT:     }
// CHECK-NEXT:     return %value_outputs : tensor<?xf32>
// CHECK-NEXT:   }
// CHECK-NEXT:   func.func @shared_empty_and_captured_scalar(%arg0: tensor<16xf32>, %arg1: f32) -> (tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:     %value_outputs = taskflow.task @Task_0 value_inputs(%arg0, %arg1 : tensor<16xf32>, f32) : (tensor<16xf32>, f32) -> (tensor<16xf32>) {
// CHECK-NEXT:     ^bb0(%arg2: tensor<16xf32>, %arg3: f32):
// CHECK-NEXT:       %0 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:       %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<16xf32>) outs(%0 : tensor<16xf32>) {
// CHECK-NEXT:       ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:         %2 = arith.mulf %in, %arg3 : f32
// CHECK-NEXT:         linalg.yield %2 : f32
// CHECK-NEXT:       } -> tensor<16xf32>
// CHECK-NEXT:       taskflow.yield values(%1 : tensor<16xf32>)
// CHECK-NEXT:     }
// CHECK-NEXT:     %value_outputs_0 = taskflow.task @Task_1 value_inputs(%value_outputs : tensor<16xf32>) : (tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:     ^bb0(%arg2: tensor<16xf32>):
// CHECK-NEXT:       %0 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:       %1 = linalg.exp ins(%arg2 : tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:       taskflow.yield values(%1 : tensor<16xf32>)
// CHECK-NEXT:     }
// CHECK-NEXT:     return %value_outputs, %value_outputs_0 : tensor<16xf32>, tensor<16xf32>
// CHECK-NEXT:   }
// CHECK-NEXT:   func.func @zero_d_scalar_not_wrapped(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<f32> {
// CHECK-NEXT:     %0 = tensor.empty() : tensor<f32>
// CHECK-NEXT:     %1 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = []} ins(%arg0, %arg1 : tensor<f32>, tensor<f32>) outs(%0 : tensor<f32>) {
// CHECK-NEXT:     ^bb0(%in: f32, %in_0: f32, %out: f32):
// CHECK-NEXT:       %2 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:       linalg.yield %2 : f32
// CHECK-NEXT:     } -> tensor<f32>
// CHECK-NEXT:     return %1 : tensor<f32>
// CHECK-NEXT:   }
// CHECK-NEXT: }
