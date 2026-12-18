// RUN: mlir-amoeba-opt --fuse-tensor-taskflow %s -o %t.default.mlir
// RUN: FileCheck %s --input-file=%t.default.mlir --check-prefix=CHECK
// RUN: mlir-amoeba-opt --pass-pipeline='builtin.module(func.func(fuse-tensor-taskflow{enable-utilization-fusion=true}))' %s -o %t.util.mlir
// RUN: FileCheck %s --input-file=%t.util.mlir --check-prefix=UTIL
// RUN: mlir-amoeba-opt --pass-pipeline='builtin.module(func.func(fuse-tensor-taskflow{enable-producer-consumer=false}))' %s -o %t.nopc.mlir
// RUN: FileCheck %s --input-file=%t.nopc.mlir --check-prefix=NOPC
// RUN: mlir-amoeba-opt --pass-pipeline='builtin.module(func.func(fuse-tensor-taskflow{enable-sibling-fusion=false}))' %s -o %t.nosib.mlir
// RUN: FileCheck %s --input-file=%t.nosib.mlir --check-prefix=NOSIB

// CHECK-DAG: #map = affine_map<(d0) -> (d0)>
// CHECK-DAG: #map1 = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #map2 = affine_map<(d0, d1) -> (d1)>
// CHECK-DAG: #map3 = affine_map<(d0, d1) -> (d0)>
// CHECK-DAG: #map4 = affine_map<(d0, d1) -> (d1, d0)>

#map_id1 = affine_map<(d0) -> (d0)>
#map_id2 = affine_map<(d0, d1) -> (d0, d1)>
#map_bcast_row = affine_map<(d0, d1) -> (d1)>
#map_red_row = affine_map<(d0, d1) -> (d0)>

// 1. Positive: 2-stage named linalg producer-consumer fusion.
// CHECK-LABEL: func.func @producer_consumer_named_add_mul(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> tensor<16xf32> {
// CHECK-NEXT:    %0 = taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1, %arg2 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>, %arg5: tensor<16xf32>):
// CHECK-NEXT:      %1 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg3, %arg4, %arg5 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) outs(%1 : tensor<16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        %4 = arith.mulf %3, %in_1 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<16xf32>
// CHECK-NEXT:  }
// NOPC-LABEL: func.func @producer_consumer_named_add_mul(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> tensor<16xf32> {
// NOPC-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// NOPC-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// NOPC-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// NOPC-NEXT:      %3 = linalg.add ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// NOPC-NEXT:      taskflow.yield %3 : tensor<16xf32>
// NOPC-NEXT:    }
// NOPC-NEXT:    %1 = taskflow.task @Task_1 ins(%0, %arg2 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// NOPC-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// NOPC-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// NOPC-NEXT:      %3 = linalg.mul ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// NOPC-NEXT:      taskflow.yield %3 : tensor<16xf32>
// NOPC-NEXT:    }
// NOPC-NEXT:    return %1 : tensor<16xf32>
// NOPC-NEXT:  }
func.func @producer_consumer_named_add_mul(
    %arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>)
    -> tensor<16xf32> {
  %0 = taskflow.task @Task_0 ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%in0: tensor<16xf32>, %in1: tensor<16xf32>):
    %empty0 = tensor.empty() : tensor<16xf32>
    %sum = linalg.add ins(%in0, %in1 : tensor<16xf32>, tensor<16xf32>)
                      outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %sum : tensor<16xf32>
  }
  %1 = taskflow.task @Task_1 ins(%0, %arg2 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%mid: tensor<16xf32>, %in2: tensor<16xf32>):
    %empty1 = tensor.empty() : tensor<16xf32>
    %prod = linalg.mul ins(%mid, %in2 : tensor<16xf32>, tensor<16xf32>)
                       outs(%empty1 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %prod : tensor<16xf32>
  }
  return %1 : tensor<16xf32>
}

// 2. Positive: 3-stage chain with shared outer input deduplication.
// CHECK-LABEL: func.func @three_stage_chain_shared_input_dedup(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> tensor<16xf32> {
// CHECK-NEXT:    %0 = taskflow.task @Stage0_Stage1_fused_Stage2_fused ins(%arg0, %arg1, %arg2 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>, %arg5: tensor<16xf32>):
// CHECK-NEXT:      %1 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg3, %arg4, %arg5 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) outs(%1 : tensor<16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        %4 = arith.mulf %3, %in : f32
// CHECK-NEXT:        %5 = arith.subf %4, %in_1 : f32
// CHECK-NEXT:        linalg.yield %5 : f32
// CHECK-NEXT:      } -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<16xf32>
// CHECK-NEXT:  }
func.func @three_stage_chain_shared_input_dedup(
    %arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>)
    -> tensor<16xf32> {
  %0 = taskflow.task @Stage0 ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%in0: tensor<16xf32>, %in1: tensor<16xf32>):
    %empty0 = tensor.empty() : tensor<16xf32>
    %sum = linalg.add ins(%in0, %in1 : tensor<16xf32>, tensor<16xf32>)
                      outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %sum : tensor<16xf32>
  }
  %1 = taskflow.task @Stage1 ins(%0, %arg0 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%mid0: tensor<16xf32>, %in0_again: tensor<16xf32>):
    %empty1 = tensor.empty() : tensor<16xf32>
    %prod = linalg.mul ins(%mid0, %in0_again : tensor<16xf32>, tensor<16xf32>)
                       outs(%empty1 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %prod : tensor<16xf32>
  }
  %2 = taskflow.task @Stage2 ins(%1, %arg2 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%mid1: tensor<16xf32>, %in2: tensor<16xf32>):
    %empty2 = tensor.empty() : tensor<16xf32>
    %diff = linalg.sub ins(%mid1, %in2 : tensor<16xf32>, tensor<16xf32>)
                       outs(%empty2 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %diff : tensor<16xf32>
  }
  return %2 : tensor<16xf32>
}

// 3. Positive: multi-output producer eliminates sole-use intermediate while
// preserving escaping side output.
// CHECK-LABEL: func.func @multi_output_producer_preserves_side_result(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:    %0:2 = taskflow.task @ProdMulti_ConsMain_fused ins(%arg0, %arg1, %arg2 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>, %arg5: tensor<16xf32>):
// CHECK-NEXT:      %1 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3:2 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg3, %arg4, %arg5 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) outs(%1, %2 : tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32, %out_2: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        %5 = arith.subf %in, %in_0 : f32
// CHECK-NEXT:        %6 = arith.mulf %4, %in_1 : f32
// CHECK-NEXT:        linalg.yield %5, %6 : f32, f32
// CHECK-NEXT:      } -> (tensor<16xf32>, tensor<16xf32>)
// CHECK-NEXT:      taskflow.yield %3#0, %3#1 : tensor<16xf32>, tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0#1, %0#0 : tensor<16xf32>, tensor<16xf32>
// CHECK-NEXT:  }
func.func @multi_output_producer_preserves_side_result(
    %arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>)
    -> (tensor<16xf32>, tensor<16xf32>) {
  %main, %side = taskflow.task @ProdMulti
      ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
  ^bb0(%in0: tensor<16xf32>, %in1: tensor<16xf32>):
    %e0 = tensor.empty() : tensor<16xf32>
    %e1 = tensor.empty() : tensor<16xf32>
    %res:2 = linalg.generic {
        indexing_maps = [#map_id1, #map_id1, #map_id1, #map_id1],
        iterator_types = ["parallel"]}
        ins(%in0, %in1 : tensor<16xf32>, tensor<16xf32>)
        outs(%e0, %e1 : tensor<16xf32>, tensor<16xf32>) {
    ^bb0(%lhs: f32, %rhs: f32, %out0: f32, %out1: f32):
      %sum = arith.addf %lhs, %rhs : f32
      %diff = arith.subf %lhs, %rhs : f32
      linalg.yield %sum, %diff : f32, f32
    } -> (tensor<16xf32>, tensor<16xf32>)
    taskflow.yield %res#0, %res#1 : tensor<16xf32>, tensor<16xf32>
  }
  %scaled = taskflow.task @ConsMain
      ins(%main, %arg2 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%mid: tensor<16xf32>, %scale: tensor<16xf32>):
    %e2 = tensor.empty() : tensor<16xf32>
    %prod = linalg.mul ins(%mid, %scale : tensor<16xf32>, tensor<16xf32>)
                       outs(%e2 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %prod : tensor<16xf32>
  }
  return %scaled, %side : tensor<16xf32>, tensor<16xf32>
}

// 4. Positive: 1D producer broadcast into 2D consumer.
// CHECK-LABEL: func.func @broadcast_1d_into_2d_consumer(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<8x16xf32>) -> tensor<8x16xf32> {
// CHECK-NEXT:    %0 = taskflow.task @BiasAdd_MatBias_fused ins(%arg0, %arg1, %arg2 : tensor<16xf32>, tensor<16xf32>, tensor<8x16xf32>) : (tensor<16xf32>, tensor<16xf32>, tensor<8x16xf32>) -> (tensor<8x16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>, %arg5: tensor<8x16xf32>):
// CHECK-NEXT:      %1 = tensor.empty() : tensor<8x16xf32>
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map1, #map2, #map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg5, %arg3, %arg4 : tensor<8x16xf32>, tensor<16xf32>, tensor<16xf32>) outs(%1 : tensor<8x16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.addf %in_0, %in_1 : f32
// CHECK-NEXT:        %4 = arith.addf %in, %3 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<8x16xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<8x16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<8x16xf32>
// CHECK-NEXT:  }
func.func @broadcast_1d_into_2d_consumer(
    %bias0: tensor<16xf32>, %bias1: tensor<16xf32>, %mat: tensor<8x16xf32>)
    -> tensor<8x16xf32> {
  %bias = taskflow.task @BiasAdd
      ins(%bias0, %bias1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%b0: tensor<16xf32>, %b1: tensor<16xf32>):
    %e0 = tensor.empty() : tensor<16xf32>
    %sum = linalg.add ins(%b0, %b1 : tensor<16xf32>, tensor<16xf32>)
                      outs(%e0 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %sum : tensor<16xf32>
  }
  %out = taskflow.task @MatBias
      ins(%mat, %bias : tensor<8x16xf32>, tensor<16xf32>)
      : (tensor<8x16xf32>, tensor<16xf32>) -> (tensor<8x16xf32>) {
  ^bb0(%m: tensor<8x16xf32>, %b: tensor<16xf32>):
    %e1 = tensor.empty() : tensor<8x16xf32>
    %res = linalg.generic {
        indexing_maps = [#map_id2, #map_bcast_row, #map_id2],
        iterator_types = ["parallel", "parallel"]}
        ins(%m, %b : tensor<8x16xf32>, tensor<16xf32>)
        outs(%e1 : tensor<8x16xf32>) {
    ^bb0(%m_elem: f32, %b_elem: f32, %o_elem: f32):
      %add = arith.addf %m_elem, %b_elem : f32
      linalg.yield %add : f32
    } -> tensor<8x16xf32>
    taskflow.yield %res : tensor<8x16xf32>
  }
  return %out : tensor<8x16xf32>
}

// 5. Positive: dynamic-shape producer-consumer prunes dead producer dim input.
// CHECK-LABEL: func.func @dynamic_shape_producer_consumer(%arg0: tensor<?x16xf32>, %arg1: tensor<?x16xf32>, %arg2: tensor<?x16xf32>) -> tensor<?x16xf32> {
// CHECK-NEXT:    %c0 = arith.constant 0 : index
// CHECK-NEXT:    %dim = tensor.dim %arg0, %c0 : tensor<?x16xf32>
// CHECK-NEXT:    %dim_0 = tensor.dim %arg2, %c0 : tensor<?x16xf32>
// CHECK-NEXT:    %0 = taskflow.task @DynProd_DynCons_fused ins(%arg0, %arg1, %arg2, %dim_0 : tensor<?x16xf32>, tensor<?x16xf32>, tensor<?x16xf32>, index) : (tensor<?x16xf32>, tensor<?x16xf32>, tensor<?x16xf32>, index) -> (tensor<?x16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<?x16xf32>, %arg4: tensor<?x16xf32>, %arg5: tensor<?x16xf32>, %arg6: index):
// CHECK-NEXT:      %1 = tensor.empty(%arg6) : tensor<?x16xf32>
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3, %arg4, %arg5 : tensor<?x16xf32>, tensor<?x16xf32>, tensor<?x16xf32>) outs(%1 : tensor<?x16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.addf %in, %in_1 : f32
// CHECK-NEXT:        %4 = arith.mulf %3, %in_2 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<?x16xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<?x16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<?x16xf32>
// CHECK-NEXT:  }
func.func @dynamic_shape_producer_consumer(
    %arg0: tensor<?x16xf32>, %arg1: tensor<?x16xf32>, %arg2: tensor<?x16xf32>)
    -> tensor<?x16xf32> {
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?x16xf32>
  %d2 = tensor.dim %arg2, %c0 : tensor<?x16xf32>
  %0 = taskflow.task @DynProd
      ins(%arg0, %arg1, %d0 : tensor<?x16xf32>, tensor<?x16xf32>, index)
      : (tensor<?x16xf32>, tensor<?x16xf32>, index) -> (tensor<?x16xf32>) {
  ^bb0(%in0: tensor<?x16xf32>, %in1: tensor<?x16xf32>, %sz0: index):
    %e0 = tensor.empty(%sz0) : tensor<?x16xf32>
    %sum = linalg.add ins(%in0, %in1 : tensor<?x16xf32>, tensor<?x16xf32>)
                      outs(%e0 : tensor<?x16xf32>) -> tensor<?x16xf32>
    taskflow.yield %sum : tensor<?x16xf32>
  }
  %1 = taskflow.task @DynCons
      ins(%0, %arg2, %d2 : tensor<?x16xf32>, tensor<?x16xf32>, index)
      : (tensor<?x16xf32>, tensor<?x16xf32>, index) -> (tensor<?x16xf32>) {
  ^bb0(%mid: tensor<?x16xf32>, %in2: tensor<?x16xf32>, %sz2: index):
    %e1 = tensor.empty(%sz2) : tensor<?x16xf32>
    %prod = linalg.mul ins(%mid, %in2 : tensor<?x16xf32>, tensor<?x16xf32>)
                       outs(%e1 : tensor<?x16xf32>) -> tensor<?x16xf32>
    taskflow.yield %prod : tensor<?x16xf32>
  }
  return %1 : tensor<?x16xf32>
}

// 6. Positive: shared-input sibling fusion deduplicates shared tensor load.
// CHECK-LABEL: func.func @shared_input_sibling_fusion(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:    %0:2 = taskflow.task @Sib0_Sib1_fused ins(%arg0, %arg1, %arg2 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>, %arg5: tensor<16xf32>):
// CHECK-NEXT:      %1 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3:2 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg3, %arg4, %arg5 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) outs(%1, %2 : tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32, %out_2: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        %5 = arith.mulf %in, %in_1 : f32
// CHECK-NEXT:        linalg.yield %4, %5 : f32, f32
// CHECK-NEXT:      } -> (tensor<16xf32>, tensor<16xf32>)
// CHECK-NEXT:      taskflow.yield %3#0, %3#1 : tensor<16xf32>, tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0#0, %0#1 : tensor<16xf32>, tensor<16xf32>
// CHECK-NEXT:  }
// NOSIB-LABEL: func.func @shared_input_sibling_fusion(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
// NOSIB-NEXT:    %0 = taskflow.task @Sib0 ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// NOSIB-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// NOSIB-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// NOSIB-NEXT:      %3 = linalg.add ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// NOSIB-NEXT:      taskflow.yield %3 : tensor<16xf32>
// NOSIB-NEXT:    }
// NOSIB-NEXT:    %1 = taskflow.task @Sib1 ins(%arg0, %arg2 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// NOSIB-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// NOSIB-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// NOSIB-NEXT:      %3 = linalg.mul ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// NOSIB-NEXT:      taskflow.yield %3 : tensor<16xf32>
// NOSIB-NEXT:    }
// NOSIB-NEXT:    return %0, %1 : tensor<16xf32>, tensor<16xf32>
// NOSIB-NEXT:  }
func.func @shared_input_sibling_fusion(
    %shared: tensor<16xf32>, %rhs0: tensor<16xf32>, %rhs1: tensor<16xf32>)
    -> (tensor<16xf32>, tensor<16xf32>) {
  %0 = taskflow.task @Sib0
      ins(%shared, %rhs0 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%s0: tensor<16xf32>, %r0: tensor<16xf32>):
    %e0 = tensor.empty() : tensor<16xf32>
    %sum = linalg.add ins(%s0, %r0 : tensor<16xf32>, tensor<16xf32>)
                      outs(%e0 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %sum : tensor<16xf32>
  }
  %1 = taskflow.task @Sib1
      ins(%shared, %rhs1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%s1: tensor<16xf32>, %r1: tensor<16xf32>):
    %e1 = tensor.empty() : tensor<16xf32>
    %prod = linalg.mul ins(%s1, %r1 : tensor<16xf32>, tensor<16xf32>)
                       outs(%e1 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %prod : tensor<16xf32>
  }
  return %0, %1 : tensor<16xf32>, tensor<16xf32>
}

// 7. Positive under enable-utilization-fusion (negative under default):
// independent parallel tasks with disjoint inputs.
// CHECK-LABEL: func.func @independent_utilization_coexecution(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>, %arg3: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:    %0 = taskflow.task @Indep0 ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg4: tensor<16xf32>, %arg5: tensor<16xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3 = linalg.add ins(%arg4, %arg5 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @Indep1 ins(%arg2, %arg3 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg4: tensor<16xf32>, %arg5: tensor<16xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3 = linalg.mul ins(%arg4, %arg5 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0, %1 : tensor<16xf32>, tensor<16xf32>
// CHECK-NEXT:  }
func.func @independent_utilization_coexecution(
    %a: tensor<16xf32>, %b: tensor<16xf32>,
    %c: tensor<16xf32>, %d: tensor<16xf32>)
    -> (tensor<16xf32>, tensor<16xf32>) {
  %0 = taskflow.task @Indep0 ins(%a, %b : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%in0: tensor<16xf32>, %in1: tensor<16xf32>):
    %e0 = tensor.empty() : tensor<16xf32>
    %sum = linalg.add ins(%in0, %in1 : tensor<16xf32>, tensor<16xf32>)
                      outs(%e0 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %sum : tensor<16xf32>
  }
  %1 = taskflow.task @Indep1 ins(%c, %d : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%in2: tensor<16xf32>, %in3: tensor<16xf32>):
    %e1 = tensor.empty() : tensor<16xf32>
    %prod = linalg.mul ins(%in2, %in3 : tensor<16xf32>, tensor<16xf32>)
                       outs(%e1 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %prod : tensor<16xf32>
  }
  return %0, %1 : tensor<16xf32>, tensor<16xf32>
}

// 8. Negative: single-output producer whose result escapes to return (0 tensors
// eliminated, so producer-consumer fusion is rejected).
// CHECK-LABEL: func.func @negative_single_output_fanout_escapes(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:    %0 = taskflow.task @FanoutProd ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3 = linalg.add ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @FanoutCons ins(%0, %arg2 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3 = linalg.mul ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0, %1 : tensor<16xf32>, tensor<16xf32>
// CHECK-NEXT:  }
func.func @negative_single_output_fanout_escapes(
    %arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>)
    -> (tensor<16xf32>, tensor<16xf32>) {
  %0 = taskflow.task @FanoutProd
      ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%in0: tensor<16xf32>, %in1: tensor<16xf32>):
    %e0 = tensor.empty() : tensor<16xf32>
    %sum = linalg.add ins(%in0, %in1 : tensor<16xf32>, tensor<16xf32>)
                      outs(%e0 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %sum : tensor<16xf32>
  }
  %1 = taskflow.task @FanoutCons
      ins(%0, %arg2 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%mid: tensor<16xf32>, %in2: tensor<16xf32>):
    %e1 = tensor.empty() : tensor<16xf32>
    %prod = linalg.mul ins(%mid, %in2 : tensor<16xf32>, tensor<16xf32>)
                       outs(%e1 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %prod : tensor<16xf32>
  }
  return %0, %1 : tensor<16xf32>, tensor<16xf32>
}

// 9. Negative: intervening operation consumes producer result, blocking sinking
// of producer to consumer.
// CHECK-LABEL: func.func @negative_intervening_consumer_blocks_dominance(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> (tensor<16xf32>, f32) {
// CHECK-NEXT:    %c0 = arith.constant 0 : index
// CHECK-NEXT:    %0:2 = taskflow.task @EarlyProd ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %4:2 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2, %3 : tensor<16xf32>, tensor<16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
// CHECK-NEXT:        %5 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        %6 = arith.subf %in, %in_0 : f32
// CHECK-NEXT:        linalg.yield %5, %6 : f32, f32
// CHECK-NEXT:      } -> (tensor<16xf32>, tensor<16xf32>)
// CHECK-NEXT:      taskflow.yield %4#0, %4#1 : tensor<16xf32>, tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %extracted = tensor.extract %0#1[%c0] : tensor<16xf32>
// CHECK-NEXT:    %1 = taskflow.task @LateCons ins(%0#0, %arg2 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3 = linalg.mul ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %1, %extracted : tensor<16xf32>, f32
// CHECK-NEXT:  }
func.func @negative_intervening_consumer_blocks_dominance(
    %arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>)
    -> (tensor<16xf32>, f32) {
  %c0 = arith.constant 0 : index
  %main, %side = taskflow.task @EarlyProd
      ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
  ^bb0(%in0: tensor<16xf32>, %in1: tensor<16xf32>):
    %e0 = tensor.empty() : tensor<16xf32>
    %e1 = tensor.empty() : tensor<16xf32>
    %res:2 = linalg.generic {
        indexing_maps = [#map_id1, #map_id1, #map_id1, #map_id1],
        iterator_types = ["parallel"]}
        ins(%in0, %in1 : tensor<16xf32>, tensor<16xf32>)
        outs(%e0, %e1 : tensor<16xf32>, tensor<16xf32>) {
    ^bb0(%lhs: f32, %rhs: f32, %out0: f32, %out1: f32):
      %sum = arith.addf %lhs, %rhs : f32
      %diff = arith.subf %lhs, %rhs : f32
      linalg.yield %sum, %diff : f32, f32
    } -> (tensor<16xf32>, tensor<16xf32>)
    taskflow.yield %res#0, %res#1 : tensor<16xf32>, tensor<16xf32>
  }
  %extracted = tensor.extract %side[%c0] : tensor<16xf32>
  %late = taskflow.task @LateCons
      ins(%main, %arg2 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%mid: tensor<16xf32>, %in2: tensor<16xf32>):
    %e2 = tensor.empty() : tensor<16xf32>
    %prod = linalg.mul ins(%mid, %in2 : tensor<16xf32>, tensor<16xf32>)
                       outs(%e2 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %prod : tensor<16xf32>
  }
  return %late, %extracted : tensor<16xf32>, f32
}

// 10. Negative: reduction producer cannot elementwise-fuse into consumer.
// CHECK-LABEL: func.func @negative_reduction_producer(%arg0: tensor<8x16xf32>, %arg1: tensor<8xf32>, %arg2: tensor<8xf32>) -> tensor<8xf32> {
// CHECK-NEXT:    %0 = taskflow.task @RedProd ins(%arg0, %arg1 : tensor<8x16xf32>, tensor<8xf32>) : (tensor<8x16xf32>, tensor<8xf32>) -> (tensor<8xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<8x16xf32>, %arg4: tensor<8xf32>):
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map1, #map3], iterator_types = ["parallel", "reduction"]} ins(%arg3 : tensor<8x16xf32>) outs(%arg4 : tensor<8xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.addf %in, %out : f32
// CHECK-NEXT:        linalg.yield %3 : f32
// CHECK-NEXT:      } -> tensor<8xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<8xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @AfterRed ins(%0, %arg2 : tensor<8xf32>, tensor<8xf32>) : (tensor<8xf32>, tensor<8xf32>) -> (tensor<8xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<8xf32>, %arg4: tensor<8xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<8xf32>
// CHECK-NEXT:      %3 = linalg.mul ins(%arg3, %arg4 : tensor<8xf32>, tensor<8xf32>) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<8xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %1 : tensor<8xf32>
// CHECK-NEXT:  }
func.func @negative_reduction_producer(
    %mat: tensor<8x16xf32>, %init: tensor<8xf32>, %scale: tensor<8xf32>)
    -> tensor<8xf32> {
  %red = taskflow.task @RedProd
      ins(%mat, %init : tensor<8x16xf32>, tensor<8xf32>)
      : (tensor<8x16xf32>, tensor<8xf32>) -> (tensor<8xf32>) {
  ^bb0(%m: tensor<8x16xf32>, %acc_init: tensor<8xf32>):
    %r = linalg.generic {
        indexing_maps = [#map_id2, #map_red_row],
        iterator_types = ["parallel", "reduction"]}
        ins(%m : tensor<8x16xf32>)
        outs(%acc_init : tensor<8xf32>) {
    ^bb0(%elem: f32, %acc: f32):
      %next = arith.addf %elem, %acc : f32
      linalg.yield %next : f32
    } -> tensor<8xf32>
    taskflow.yield %r : tensor<8xf32>
  }
  %out = taskflow.task @AfterRed
      ins(%red, %scale : tensor<8xf32>, tensor<8xf32>)
      : (tensor<8xf32>, tensor<8xf32>) -> (tensor<8xf32>) {
  ^bb0(%r_in: tensor<8xf32>, %s_in: tensor<8xf32>):
    %e = tensor.empty() : tensor<8xf32>
    %prod = linalg.mul ins(%r_in, %s_in : tensor<8xf32>, tensor<8xf32>)
                       outs(%e : tensor<8xf32>) -> tensor<8xf32>
    taskflow.yield %prod : tensor<8xf32>
  }
  return %out : tensor<8xf32>
}

// 11. Negative: independent dynamic-shape tasks with unlinked runtime extents
// must not merge even when utilization fusion is enabled.
// CHECK-LABEL: func.func @negative_unlinked_dynamic_shapes(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>) {
// CHECK-NEXT:    %c0 = arith.constant 0 : index
// CHECK-NEXT:    %dim = tensor.dim %arg0, %c0 : tensor<?xf32>
// CHECK-NEXT:    %dim_0 = tensor.dim %arg1, %c0 : tensor<?xf32>
// CHECK-NEXT:    %0 = taskflow.task @DynA ins(%arg0, %dim : tensor<?xf32>, index) : (tensor<?xf32>, index) -> (tensor<?xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<?xf32>, %arg3: index):
// CHECK-NEXT:      %2 = tensor.empty(%arg3) : tensor<?xf32>
// CHECK-NEXT:      %3 = linalg.add ins(%arg2, %arg2 : tensor<?xf32>, tensor<?xf32>) outs(%2 : tensor<?xf32>) -> tensor<?xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<?xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @DynB ins(%arg1, %dim_0 : tensor<?xf32>, index) : (tensor<?xf32>, index) -> (tensor<?xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<?xf32>, %arg3: index):
// CHECK-NEXT:      %2 = tensor.empty(%arg3) : tensor<?xf32>
// CHECK-NEXT:      %3 = linalg.mul ins(%arg2, %arg2 : tensor<?xf32>, tensor<?xf32>) outs(%2 : tensor<?xf32>) -> tensor<?xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<?xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0, %1 : tensor<?xf32>, tensor<?xf32>
// CHECK-NEXT:  }
// UTIL-LABEL: func.func @negative_unlinked_dynamic_shapes(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>) {
// UTIL-NEXT:    %c0 = arith.constant 0 : index
// UTIL-NEXT:    %dim = tensor.dim %arg0, %c0 : tensor<?xf32>
// UTIL-NEXT:    %dim_0 = tensor.dim %arg1, %c0 : tensor<?xf32>
// UTIL-NEXT:    %0 = taskflow.task @DynA ins(%arg0, %dim : tensor<?xf32>, index) : (tensor<?xf32>, index) -> (tensor<?xf32>) {
// UTIL-NEXT:    ^bb0(%arg2: tensor<?xf32>, %arg3: index):
// UTIL-NEXT:      %2 = tensor.empty(%arg3) : tensor<?xf32>
// UTIL-NEXT:      %3 = linalg.add ins(%arg2, %arg2 : tensor<?xf32>, tensor<?xf32>) outs(%2 : tensor<?xf32>) -> tensor<?xf32>
// UTIL-NEXT:      taskflow.yield %3 : tensor<?xf32>
// UTIL-NEXT:    }
// UTIL-NEXT:    %1 = taskflow.task @DynB ins(%arg1, %dim_0 : tensor<?xf32>, index) : (tensor<?xf32>, index) -> (tensor<?xf32>) {
// UTIL-NEXT:    ^bb0(%arg2: tensor<?xf32>, %arg3: index):
// UTIL-NEXT:      %2 = tensor.empty(%arg3) : tensor<?xf32>
// UTIL-NEXT:      %3 = linalg.mul ins(%arg2, %arg2 : tensor<?xf32>, tensor<?xf32>) outs(%2 : tensor<?xf32>) -> tensor<?xf32>
// UTIL-NEXT:      taskflow.yield %3 : tensor<?xf32>
// UTIL-NEXT:    }
// UTIL-NEXT:    return %0, %1 : tensor<?xf32>, tensor<?xf32>
// UTIL-NEXT:  }
func.func @negative_unlinked_dynamic_shapes(
    %a: tensor<?xf32>, %b: tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>) {
  %c0 = arith.constant 0 : index
  %da = tensor.dim %a, %c0 : tensor<?xf32>
  %db = tensor.dim %b, %c0 : tensor<?xf32>
  %0 = taskflow.task @DynA ins(%a, %da : tensor<?xf32>, index)
      : (tensor<?xf32>, index) -> (tensor<?xf32>) {
  ^bb0(%in_a: tensor<?xf32>, %sz_a: index):
    %ea = tensor.empty(%sz_a) : tensor<?xf32>
    %ra = linalg.add ins(%in_a, %in_a : tensor<?xf32>, tensor<?xf32>)
                     outs(%ea : tensor<?xf32>) -> tensor<?xf32>
    taskflow.yield %ra : tensor<?xf32>
  }
  %1 = taskflow.task @DynB ins(%b, %db : tensor<?xf32>, index)
      : (tensor<?xf32>, index) -> (tensor<?xf32>) {
  ^bb0(%in_b: tensor<?xf32>, %sz_b: index):
    %eb = tensor.empty(%sz_b) : tensor<?xf32>
    %rb = linalg.mul ins(%in_b, %in_b : tensor<?xf32>, tensor<?xf32>)
                     outs(%eb : tensor<?xf32>) -> tensor<?xf32>
    taskflow.yield %rb : tensor<?xf32>
  }
  return %0, %1 : tensor<?xf32>, tensor<?xf32>
}

// 12. Negative: already-bufferized memref tasks are ignored untouched.
// CHECK-LABEL: func.func @negative_already_bufferized_memref_tasks(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) {
// CHECK-NEXT:    taskflow.task @Buf0 ins(%arg0 : memref<16xf32>) outs(%arg1 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:      linalg.copy ins(%arg3 : memref<16xf32>) outs(%arg4 : memref<16xf32>)
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Buf1 ins(%arg1 : memref<16xf32>) outs(%arg2 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:      linalg.copy ins(%arg3 : memref<16xf32>) outs(%arg4 : memref<16xf32>)
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @negative_already_bufferized_memref_tasks(
    %in: memref<16xf32>, %mid: memref<16xf32>, %out: memref<16xf32>) {
  taskflow.task @Buf0 ins(%in : memref<16xf32>) outs(%mid : memref<16xf32>)
      : (memref<16xf32>, memref<16xf32>) -> () {
  ^bb0(%arg0: memref<16xf32>, %arg1: memref<16xf32>):
    linalg.copy ins(%arg0 : memref<16xf32>) outs(%arg1 : memref<16xf32>)
    taskflow.yield
  }
  taskflow.task @Buf1 ins(%mid : memref<16xf32>) outs(%out : memref<16xf32>)
      : (memref<16xf32>, memref<16xf32>) -> () {
  ^bb0(%arg0: memref<16xf32>, %arg1: memref<16xf32>):
    linalg.copy ins(%arg0 : memref<16xf32>) outs(%arg1 : memref<16xf32>)
    taskflow.yield
  }
  return
}

// 13. Adversarial positive: consumer queries tensor.dim on producer's tensor
// inside its own body (verifying dominance-safe replacement + dim folding).
// CHECK-LABEL: func.func @dynamic_consumer_queries_mid_dim(%arg0: tensor<?x16xf32>, %arg1: tensor<?x16xf32>, %arg2: tensor<?x16xf32>) -> tensor<?x16xf32> {
// CHECK-NEXT:    %c0 = arith.constant 0 : index
// CHECK-NEXT:    %dim = tensor.dim %arg0, %c0 : tensor<?x16xf32>
// CHECK-NEXT:    %0 = taskflow.task @DynMidProd_DynMidCons_fused ins(%arg0, %arg1, %arg2 : tensor<?x16xf32>, tensor<?x16xf32>, tensor<?x16xf32>) : (tensor<?x16xf32>, tensor<?x16xf32>, tensor<?x16xf32>) -> (tensor<?x16xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<?x16xf32>, %arg4: tensor<?x16xf32>, %arg5: tensor<?x16xf32>):
// CHECK-NEXT:      %c0_0 = arith.constant 0 : index
// CHECK-NEXT:      %dim_1 = tensor.dim %arg3, %c0_0 : tensor<?x16xf32>
// CHECK-NEXT:      %1 = tensor.empty(%dim_1) : tensor<?x16xf32>
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3, %arg4, %arg5 : tensor<?x16xf32>, tensor<?x16xf32>, tensor<?x16xf32>) outs(%1 : tensor<?x16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_2: f32, %in_3: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.addf %in, %in_2 : f32
// CHECK-NEXT:        %4 = arith.mulf %3, %in_3 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<?x16xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<?x16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<?x16xf32>
// CHECK-NEXT:  }
func.func @dynamic_consumer_queries_mid_dim(
    %arg0: tensor<?x16xf32>, %arg1: tensor<?x16xf32>, %arg2: tensor<?x16xf32>)
    -> tensor<?x16xf32> {
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?x16xf32>
  %0 = taskflow.task @DynMidProd
      ins(%arg0, %arg1, %d0 : tensor<?x16xf32>, tensor<?x16xf32>, index)
      : (tensor<?x16xf32>, tensor<?x16xf32>, index) -> (tensor<?x16xf32>) {
  ^bb0(%in0: tensor<?x16xf32>, %in1: tensor<?x16xf32>, %sz0: index):
    %e0 = tensor.empty(%sz0) : tensor<?x16xf32>
    %sum = linalg.add ins(%in0, %in1 : tensor<?x16xf32>, tensor<?x16xf32>)
                      outs(%e0 : tensor<?x16xf32>) -> tensor<?x16xf32>
    taskflow.yield %sum : tensor<?x16xf32>
  }
  %1 = taskflow.task @DynMidCons
      ins(%0, %arg2 : tensor<?x16xf32>, tensor<?x16xf32>)
      : (tensor<?x16xf32>, tensor<?x16xf32>) -> (tensor<?x16xf32>) {
  ^bb0(%mid: tensor<?x16xf32>, %in2: tensor<?x16xf32>):
    %c0_inner = arith.constant 0 : index
    %d_mid = tensor.dim %mid, %c0_inner : tensor<?x16xf32>
    %e1 = tensor.empty(%d_mid) : tensor<?x16xf32>
    %prod = linalg.mul ins(%mid, %in2 : tensor<?x16xf32>, tensor<?x16xf32>)
                       outs(%e1 : tensor<?x16xf32>) -> tensor<?x16xf32>
    taskflow.yield %prod : tensor<?x16xf32>
  }
  return %1 : tensor<?x16xf32>
}

// 14. Positive: dynamic-shape shared-input sibling fusion exercising
// resolveOuterDynamicLoopSource (paired with @negative_unlinked_dynamic_shapes).
// CHECK-LABEL: func.func @dynamic_shared_input_sibling_fusion(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>, %arg2: tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>) {
// CHECK-NEXT:    %c0 = arith.constant 0 : index
// CHECK-NEXT:    %dim = tensor.dim %arg0, %c0 : tensor<?xf32>
// CHECK-NEXT:    %0:2 = taskflow.task @DynSib0_DynSib1_fused ins(%arg0, %arg1, %arg2, %dim : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, index) : (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, index) -> (tensor<?xf32>, tensor<?xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<?xf32>, %arg4: tensor<?xf32>, %arg5: tensor<?xf32>, %arg6: index):
// CHECK-NEXT:      %1 = tensor.empty(%arg6) : tensor<?xf32>
// CHECK-NEXT:      %2 = tensor.empty(%arg6) : tensor<?xf32>
// CHECK-NEXT:      %3:2 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg3, %arg4, %arg5 : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>) outs(%1, %2 : tensor<?xf32>, tensor<?xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32, %out_2: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        %5 = arith.mulf %in, %in_1 : f32
// CHECK-NEXT:        linalg.yield %4, %5 : f32, f32
// CHECK-NEXT:      } -> (tensor<?xf32>, tensor<?xf32>)
// CHECK-NEXT:      taskflow.yield %3#0, %3#1 : tensor<?xf32>, tensor<?xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0#0, %0#1 : tensor<?xf32>, tensor<?xf32>
// CHECK-NEXT:  }
func.func @dynamic_shared_input_sibling_fusion(
    %shared: tensor<?xf32>, %rhs0: tensor<?xf32>, %rhs1: tensor<?xf32>)
    -> (tensor<?xf32>, tensor<?xf32>) {
  %c0 = arith.constant 0 : index
  %dim = tensor.dim %shared, %c0 : tensor<?xf32>
  %0 = taskflow.task @DynSib0
      ins(%shared, %rhs0, %dim : tensor<?xf32>, tensor<?xf32>, index)
      : (tensor<?xf32>, tensor<?xf32>, index) -> (tensor<?xf32>) {
  ^bb0(%s0: tensor<?xf32>, %r0: tensor<?xf32>, %sz0: index):
    %e0 = tensor.empty(%sz0) : tensor<?xf32>
    %sum = linalg.add ins(%s0, %r0 : tensor<?xf32>, tensor<?xf32>)
                      outs(%e0 : tensor<?xf32>) -> tensor<?xf32>
    taskflow.yield %sum : tensor<?xf32>
  }
  %1 = taskflow.task @DynSib1
      ins(%shared, %rhs1, %dim : tensor<?xf32>, tensor<?xf32>, index)
      : (tensor<?xf32>, tensor<?xf32>, index) -> (tensor<?xf32>) {
  ^bb0(%s1: tensor<?xf32>, %r1: tensor<?xf32>, %sz1: index):
    %e1 = tensor.empty(%sz1) : tensor<?xf32>
    %prod = linalg.mul ins(%s1, %r1 : tensor<?xf32>, tensor<?xf32>)
                       outs(%e1 : tensor<?xf32>) -> tensor<?xf32>
    taskflow.yield %prod : tensor<?xf32>
  }
  return %0, %1 : tensor<?xf32>, tensor<?xf32>
}

// 15. Positive: task body with inner arith.constant setup op captured by
// linalg.generic payload.
// CHECK-LABEL: func.func @inner_constant_setup_fusion(%arg0: tensor<16xf32>) -> tensor<16xf32> {
// CHECK-NEXT:    %0 = taskflow.task @ConstProd_ConstCons_fused ins(%arg0 : tensor<16xf32>) : (tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg1: tensor<16xf32>):
// CHECK-NEXT:      %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:      %cst_0 = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:      %1 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<16xf32>) outs(%1 : tensor<16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.mulf %in, %cst_0 : f32
// CHECK-NEXT:        %4 = arith.addf %3, %cst : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<16xf32>
// CHECK-NEXT:  }
func.func @inner_constant_setup_fusion(%arg0: tensor<16xf32>)
    -> tensor<16xf32> {
  %0 = taskflow.task @ConstProd ins(%arg0 : tensor<16xf32>)
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%in0: tensor<16xf32>):
    %cst = arith.constant 2.000000e+00 : f32
    %e0 = tensor.empty() : tensor<16xf32>
    %res0 = linalg.generic {
        indexing_maps = [#map_id1, #map_id1],
        iterator_types = ["parallel"]}
        ins(%in0 : tensor<16xf32>)
        outs(%e0 : tensor<16xf32>) {
    ^bb0(%elem: f32, %out: f32):
      %scaled = arith.mulf %elem, %cst : f32
      linalg.yield %scaled : f32
    } -> tensor<16xf32>
    taskflow.yield %res0 : tensor<16xf32>
  }
  %1 = taskflow.task @ConstCons ins(%0 : tensor<16xf32>)
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%mid: tensor<16xf32>):
    %bias = arith.constant 1.000000e+00 : f32
    %e1 = tensor.empty() : tensor<16xf32>
    %res1 = linalg.generic {
        indexing_maps = [#map_id1, #map_id1],
        iterator_types = ["parallel"]}
        ins(%mid : tensor<16xf32>)
        outs(%e1 : tensor<16xf32>) {
    ^bb0(%elem: f32, %out: f32):
      %shifted = arith.addf %elem, %bias : f32
      linalg.yield %shifted : f32
    } -> tensor<16xf32>
    taskflow.yield %res1 : tensor<16xf32>
  }
  return %1 : tensor<16xf32>
}

// 16. Negative: shared outer tensor under incompatible indexing maps (identity
// vs transpose) where second task self-duplicates %rhs1 (0 cross-task loads
// deduplicated, so SharedInputSibling fusion must be rejected).
// CHECK-LABEL: func.func @negative_incompatible_map_self_dup_sibling(%arg0: tensor<8x8xf32>, %arg1: tensor<8x8xf32>, %arg2: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
// CHECK-NEXT:    %0 = taskflow.task @MapSib0 ins(%arg0, %arg1 : tensor<8x8xf32>, tensor<8x8xf32>) : (tensor<8x8xf32>, tensor<8x8xf32>) -> (tensor<8x8xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<8x8xf32>, %arg4: tensor<8x8xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<8x8xf32>
// CHECK-NEXT:      %3 = linalg.add ins(%arg3, %arg4 : tensor<8x8xf32>, tensor<8x8xf32>) outs(%2 : tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<8x8xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @MapSib1 ins(%arg0, %arg2 : tensor<8x8xf32>, tensor<8x8xf32>) : (tensor<8x8xf32>, tensor<8x8xf32>) -> (tensor<8x8xf32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<8x8xf32>, %arg4: tensor<8x8xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<8x8xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map4, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3, %arg4, %arg4 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) outs(%2 : tensor<8x8xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.mulf %in_0, %in_1 : f32
// CHECK-NEXT:        %5 = arith.addf %in, %4 : f32
// CHECK-NEXT:        linalg.yield %5 : f32
// CHECK-NEXT:      } -> tensor<8x8xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<8x8xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0, %1 : tensor<8x8xf32>, tensor<8x8xf32>
// CHECK-NEXT:  }
func.func @negative_incompatible_map_self_dup_sibling(
    %shared: tensor<8x8xf32>, %rhs0: tensor<8x8xf32>, %rhs1: tensor<8x8xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %0 = taskflow.task @MapSib0
      ins(%shared, %rhs0 : tensor<8x8xf32>, tensor<8x8xf32>)
      : (tensor<8x8xf32>, tensor<8x8xf32>) -> (tensor<8x8xf32>) {
  ^bb0(%s0: tensor<8x8xf32>, %r0: tensor<8x8xf32>):
    %e0 = tensor.empty() : tensor<8x8xf32>
    %sum = linalg.add ins(%s0, %r0 : tensor<8x8xf32>, tensor<8x8xf32>)
                      outs(%e0 : tensor<8x8xf32>) -> tensor<8x8xf32>
    taskflow.yield %sum : tensor<8x8xf32>
  }
  %1 = taskflow.task @MapSib1
      ins(%shared, %rhs1 : tensor<8x8xf32>, tensor<8x8xf32>)
      : (tensor<8x8xf32>, tensor<8x8xf32>) -> (tensor<8x8xf32>) {
  ^bb0(%s1: tensor<8x8xf32>, %r1: tensor<8x8xf32>):
    %e1 = tensor.empty() : tensor<8x8xf32>
    %res = linalg.generic {
        indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, #map_id2, #map_id2, #map_id2],
        iterator_types = ["parallel", "parallel"]}
        ins(%s1, %r1, %r1 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>)
        outs(%e1 : tensor<8x8xf32>) {
    ^bb0(%st: f32, %lhs_elem: f32, %rhs_elem: f32, %out: f32):
      %sq = arith.mulf %lhs_elem, %rhs_elem : f32
      %add = arith.addf %st, %sq : f32
      linalg.yield %add : f32
    } -> tensor<8x8xf32>
    taskflow.yield %res : tensor<8x8xf32>
  }
  return %0, %1 : tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func.func private @impure_hook(f32) -> f32
func.func private @impure_hook(f32) -> f32

// 17. Negative: tensor linalg.generic containing a side-effecting func.call
// inside its payload region must be rejected untouched.
// CHECK-LABEL: func.func @negative_impure_linalg_payload(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
// CHECK-NEXT:    %0 = taskflow.task @ImpureProd ins(%arg0 : tensor<16xf32>) : (tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<16xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<16xf32>) outs(%2 : tensor<16xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = func.call @impure_hook(%in) : (f32) -> f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @PureCons ins(%0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<16xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<16xf32>
// CHECK-NEXT:      %3 = linalg.mul ins(%arg2, %arg3 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %1 : tensor<16xf32>
// CHECK-NEXT:  }
func.func @negative_impure_linalg_payload(
    %arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %0 = taskflow.task @ImpureProd ins(%arg0 : tensor<16xf32>)
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%in0: tensor<16xf32>):
    %e0 = tensor.empty() : tensor<16xf32>
    %res0 = linalg.generic {
        indexing_maps = [#map_id1, #map_id1],
        iterator_types = ["parallel"]}
        ins(%in0 : tensor<16xf32>)
        outs(%e0 : tensor<16xf32>) {
    ^bb0(%elem: f32, %out: f32):
      %called = func.call @impure_hook(%elem) : (f32) -> f32
      linalg.yield %called : f32
    } -> tensor<16xf32>
    taskflow.yield %res0 : tensor<16xf32>
  }
  %1 = taskflow.task @PureCons ins(%0, %arg1 : tensor<16xf32>, tensor<16xf32>)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%mid: tensor<16xf32>, %in1: tensor<16xf32>):
    %e1 = tensor.empty() : tensor<16xf32>
    %prod = linalg.mul ins(%mid, %in1 : tensor<16xf32>, tensor<16xf32>)
                       outs(%e1 : tensor<16xf32>) -> tensor<16xf32>
    taskflow.yield %prod : tensor<16xf32>
  }
  return %1 : tensor<16xf32>
}
