// RUN: mlir-amoeba-opt %s --convert-linalg-to-taskflow --fuse-task -o %t.default.mlir 2> %t.default.err
// RUN: FileCheck %s --input-file=%t.default.mlir --check-prefix=CHECK
// RUN: FileCheck %s --input-file=%t.default.err --check-prefix=NOERR --allow-empty
// RUN: mlir-amoeba-opt %s --convert-linalg-to-taskflow '--fuse-task=enable-utilization-fusion=true' -o %t.util.mlir
// RUN: FileCheck %s --input-file=%t.util.mlir --check-prefix=UTIL
// RUN: mlir-amoeba-opt %s --convert-linalg-to-taskflow '--fuse-task=enable-producer-consumer=false' -o %t.nopc.mlir
// RUN: FileCheck %s --input-file=%t.nopc.mlir --check-prefix=NOPC
// RUN: mlir-amoeba-opt %s --convert-linalg-to-taskflow '--fuse-task=enable-sibling-fusion=false' -o %t.nosib.mlir
// RUN: FileCheck %s --input-file=%t.nosib.mlir --check-prefix=NOSIB

// NOERR-NOT: error:

// CHECK-DAG: #map = affine_map<(d0) -> (d0)>
// CHECK-DAG: #map1 = affine_map<(d0) -> ()>
// CHECK-DAG: #map2 = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #map3 = affine_map<(d0, d1) -> (d0)>
// CHECK-DAG: #map4 = affine_map<(d0, d1) -> (d1)>

#map = affine_map<(d0) -> (d0)>
#map_rev = affine_map<(d0) -> (-d0 + 63)>
#map_scalar = affine_map<(d0) -> ()>
#map2 = affine_map<(d0, d1) -> (d0, d1)>
#map_row = affine_map<(d0, d1) -> (d0)>
#map_col = affine_map<(d0, d1) -> (d1)>

// 0. External function declaration skipped cleanly by ModuleOp-level FuseTaskPass.
// CHECK-LABEL: func.func private @external_helper_decl(tensor<64xf32>) -> tensor<64xf32>
func.func private @external_helper_decl(tensor<64xf32>) -> tensor<64xf32>

// 1. Positive: Producer-Consumer Fusion (and NOPC option disable check).
// CHECK-LABEL: func.func @test_producer_consumer(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32> {
// CHECK-NEXT:    %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:    %0 = taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1, %cst : tensor<64xf32>, tensor<64xf32>, f32) : (tensor<64xf32>, tensor<64xf32>, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: tensor<64xf32>, %arg4: f32):
// CHECK-NEXT:      %1 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg2, %arg3 : tensor<64xf32>, tensor<64xf32>) outs(%1 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        %4 = arith.mulf %3, %arg4 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<64xf32>
// CHECK-NEXT:  }
// NOPC-LABEL: func.func @test_producer_consumer(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32> {
// NOPC-NEXT:    %cst = arith.constant 2.000000e+00 : f32
// NOPC-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>) : (tensor<64xf32>, tensor<64xf32>) -> (tensor<64xf32>) {
// NOPC-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: tensor<64xf32>):
// NOPC-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// NOPC-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg2, %arg3 : tensor<64xf32>, tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// NOPC-NEXT:      ^bb0(%in: f32, %in_0: f32, %out: f32):
// NOPC-NEXT:        %4 = arith.addf %in, %in_0 : f32
// NOPC-NEXT:        linalg.yield %4 : f32
// NOPC-NEXT:      } -> tensor<64xf32>
// NOPC-NEXT:      taskflow.yield %3 : tensor<64xf32>
// NOPC-NEXT:    }
// NOPC-NEXT:    %1 = taskflow.task @Task_1 ins(%0, %cst : tensor<64xf32>, f32) : (tensor<64xf32>, f32) -> (tensor<64xf32>) {
// NOPC-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: f32):
// NOPC-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// NOPC-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// NOPC-NEXT:      ^bb0(%in: f32, %out: f32):
// NOPC-NEXT:        %4 = arith.mulf %in, %arg3 : f32
// NOPC-NEXT:        linalg.yield %4 : f32
// NOPC-NEXT:      } -> tensor<64xf32>
// NOPC-NEXT:      taskflow.yield %3 : tensor<64xf32>
// NOPC-NEXT:    }
// NOPC-NEXT:    return %1 : tensor<64xf32>
// NOPC-NEXT:  }
func.func @test_producer_consumer(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32> {
  %cst2 = arith.constant 2.000000e+00 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %mid = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%lhs: f32, %rhs: f32, %out: f32):
    %sum = arith.addf %lhs, %rhs : f32
    linalg.yield %sum : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %res = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%mid : tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %prod = arith.mulf %in_elem, %cst2 : f32
    linalg.yield %prod : f32
  } -> tensor<64xf32>
  return %res : tensor<64xf32>
}

// 2. Multiple Consumers: producer cannot fuse with a single consumer alone
// (num_eliminated_tensors == 0), so the two consumers first fuse as shared-input
// siblings and then absorb the sole-use producer into one 2-output kernel.
// CHECK-LABEL: func.func @test_multiple_consumers(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:    %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:    %cst_0 = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:    %0:2 = taskflow.task @Task_0_Task_1_Task_2_fused_fused ins(%arg0, %arg1, %cst, %cst_0 : tensor<64xf32>, tensor<64xf32>, f32, f32) : (tensor<64xf32>, tensor<64xf32>, f32, f32) -> (tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: tensor<64xf32>, %arg4: f32, %arg5: f32):
// CHECK-NEXT:      %1 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3:2 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg2, %arg3 : tensor<64xf32>, tensor<64xf32>) outs(%1, %2 : tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_1: f32, %out: f32, %out_2: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in_1 : f32
// CHECK-NEXT:        %5 = arith.mulf %4, %arg4 : f32
// CHECK-NEXT:        %6 = arith.addf %4, %arg5 : f32
// CHECK-NEXT:        linalg.yield %5, %6 : f32, f32
// CHECK-NEXT:      } -> (tensor<64xf32>, tensor<64xf32>)
// CHECK-NEXT:      taskflow.yield %3#0, %3#1 : tensor<64xf32>, tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0#0, %0#1 : tensor<64xf32>, tensor<64xf32>
// CHECK-NEXT:  }
func.func @test_multiple_consumers(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>)
    -> (tensor<64xf32>, tensor<64xf32>) {
  %cst2 = arith.constant 2.000000e+00 : f32
  %cst1 = arith.constant 1.000000e+00 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %mid = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%lhs: f32, %rhs: f32, %out: f32):
    %sum = arith.addf %lhs, %rhs : f32
    linalg.yield %sum : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %res0 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%mid : tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %prod = arith.mulf %in_elem, %cst2 : f32
    linalg.yield %prod : f32
  } -> tensor<64xf32>
  %e2 = tensor.empty() : tensor<64xf32>
  %res1 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%mid : tensor<64xf32>)
      outs(%e2 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %plus = arith.addf %in_elem, %cst1 : f32
    linalg.yield %plus : f32
  } -> tensor<64xf32>
  return %res0, %res1 : tensor<64xf32>, tensor<64xf32>
}

// 3. Negative: Live-Out Producer Rejected (returned intermediate tensor keeps
// num_eliminated_tensors == 0, so producer-consumer fusion is rejected).
// CHECK-LABEL: func.func @test_live_out_producer_rejected(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:    %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>) : (tensor<64xf32>, tensor<64xf32>) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: tensor<64xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg2, %arg3 : tensor<64xf32>, tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @Task_1 ins(%0, %cst : tensor<64xf32>, f32) : (tensor<64xf32>, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: f32):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.mulf %in, %arg3 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0, %1 : tensor<64xf32>, tensor<64xf32>
// CHECK-NEXT:  }
func.func @test_live_out_producer_rejected(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>)
    -> (tensor<64xf32>, tensor<64xf32>) {
  %cst2 = arith.constant 2.000000e+00 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %mid = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%lhs: f32, %rhs: f32, %out: f32):
    %sum = arith.addf %lhs, %rhs : f32
    linalg.yield %sum : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %res = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%mid : tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %prod = arith.mulf %in_elem, %cst2 : f32
    linalg.yield %prod : f32
  } -> tensor<64xf32>
  return %mid, %res : tensor<64xf32>, tensor<64xf32>
}

// 4. Positive: Shared-Input Sibling Fusion (MII = 1 <= max(1, 1), plus NOSIB check).
// CHECK-LABEL: func.func @test_sibling(%arg0: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:    %cst = arith.constant 3.000000e+00 : f32
// CHECK-NEXT:    %cst_0 = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:    %0:2 = taskflow.task @Task_0_Task_1_fused ins(%arg0, %cst, %cst_0 : tensor<64xf32>, f32, f32) : (tensor<64xf32>, f32, f32) -> (tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg1: tensor<64xf32>, %arg2: f32, %arg3: f32):
// CHECK-NEXT:      %1 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3:2 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<64xf32>) outs(%1, %2 : tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32, %out_1: f32):
// CHECK-NEXT:        %4 = arith.mulf %in, %arg2 : f32
// CHECK-NEXT:        %5 = arith.addf %in, %arg3 : f32
// CHECK-NEXT:        linalg.yield %4, %5 : f32, f32
// CHECK-NEXT:      } -> (tensor<64xf32>, tensor<64xf32>)
// CHECK-NEXT:      taskflow.yield %3#0, %3#1 : tensor<64xf32>, tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0#0, %0#1 : tensor<64xf32>, tensor<64xf32>
// CHECK-NEXT:  }
// NOSIB-LABEL: func.func @test_sibling(%arg0: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// NOSIB-NEXT:    %cst = arith.constant 3.000000e+00 : f32
// NOSIB-NEXT:    %cst_0 = arith.constant 1.000000e+00 : f32
// NOSIB-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %cst : tensor<64xf32>, f32) : (tensor<64xf32>, f32) -> (tensor<64xf32>) {
// NOSIB-NEXT:    ^bb0(%arg1: tensor<64xf32>, %arg2: f32):
// NOSIB-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// NOSIB-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// NOSIB-NEXT:      ^bb0(%in: f32, %out: f32):
// NOSIB-NEXT:        %4 = arith.mulf %in, %arg2 : f32
// NOSIB-NEXT:        linalg.yield %4 : f32
// NOSIB-NEXT:      } -> tensor<64xf32>
// NOSIB-NEXT:      taskflow.yield %3 : tensor<64xf32>
// NOSIB-NEXT:    }
// NOSIB-NEXT:    %1 = taskflow.task @Task_1 ins(%arg0, %cst_0 : tensor<64xf32>, f32) : (tensor<64xf32>, f32) -> (tensor<64xf32>) {
// NOSIB-NEXT:    ^bb0(%arg1: tensor<64xf32>, %arg2: f32):
// NOSIB-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// NOSIB-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// NOSIB-NEXT:      ^bb0(%in: f32, %out: f32):
// NOSIB-NEXT:        %4 = arith.addf %in, %arg2 : f32
// NOSIB-NEXT:        linalg.yield %4 : f32
// NOSIB-NEXT:      } -> tensor<64xf32>
// NOSIB-NEXT:      taskflow.yield %3 : tensor<64xf32>
// NOSIB-NEXT:    }
// NOSIB-NEXT:    return %0, %1 : tensor<64xf32>, tensor<64xf32>
// NOSIB-NEXT:  }
func.func @test_sibling(%arg0: tensor<64xf32>)
    -> (tensor<64xf32>, tensor<64xf32>) {
  %cst3 = arith.constant 3.000000e+00 : f32
  %cst1 = arith.constant 1.000000e+00 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %res0 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %prod = arith.mulf %in_elem, %cst3 : f32
    linalg.yield %prod : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %res1 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %sum = arith.addf %in_elem, %cst1 : f32
    linalg.yield %sum : f32
  } -> tensor<64xf32>
  return %res0, %res1 : tensor<64xf32>, tensor<64xf32>
}

// 5. No Shared Input: unfused by default, fused when enable-utilization-fusion
// is true since combined DFG fits in MII = 1 on a single CGRA.
// CHECK-LABEL: func.func @test_no_shared_input(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:    %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:    %cst_0 = arith.constant 3.000000e+00 : f32
// CHECK-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %cst : tensor<64xf32>, f32) : (tensor<64xf32>, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: f32):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.mulf %in, %arg3 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @Task_1 ins(%arg1, %cst_0 : tensor<64xf32>, f32) : (tensor<64xf32>, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: f32):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %arg3 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0, %1 : tensor<64xf32>, tensor<64xf32>
// CHECK-NEXT:  }
// UTIL-LABEL: func.func @test_no_shared_input(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// UTIL-NEXT:    %cst = arith.constant 2.000000e+00 : f32
// UTIL-NEXT:    %cst_0 = arith.constant 3.000000e+00 : f32
// UTIL-NEXT:    %0:2 = taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1, %cst, %cst_0 : tensor<64xf32>, tensor<64xf32>, f32, f32) : (tensor<64xf32>, tensor<64xf32>, f32, f32) -> (tensor<64xf32>, tensor<64xf32>) {
// UTIL-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: tensor<64xf32>, %arg4: f32, %arg5: f32):
// UTIL-NEXT:      %1 = tensor.empty() : tensor<64xf32>
// UTIL-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// UTIL-NEXT:      %3:2 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg2, %arg3 : tensor<64xf32>, tensor<64xf32>) outs(%1, %2 : tensor<64xf32>, tensor<64xf32>) {
// UTIL-NEXT:      ^bb0(%in: f32, %in_1: f32, %out: f32, %out_2: f32):
// UTIL-NEXT:        %4 = arith.mulf %in, %arg4 : f32
// UTIL-NEXT:        %5 = arith.addf %in_1, %arg5 : f32
// UTIL-NEXT:        linalg.yield %4, %5 : f32, f32
// UTIL-NEXT:      } -> (tensor<64xf32>, tensor<64xf32>)
// UTIL-NEXT:      taskflow.yield %3#0, %3#1 : tensor<64xf32>, tensor<64xf32>
// UTIL-NEXT:    }
// UTIL-NEXT:    return %0#0, %0#1 : tensor<64xf32>, tensor<64xf32>
// UTIL-NEXT:  }
func.func @test_no_shared_input(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>)
    -> (tensor<64xf32>, tensor<64xf32>) {
  %cst2 = arith.constant 2.000000e+00 : f32
  %cst3 = arith.constant 3.000000e+00 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %res0 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %prod = arith.mulf %in_elem, %cst2 : f32
    linalg.yield %prod : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %res1 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg1 : tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %sum = arith.addf %in_elem, %cst3 : f32
    linalg.yield %sum : f32
  } -> tensor<64xf32>
  return %res0, %res1 : tensor<64xf32>, tensor<64xf32>
}

// 6. Positive: 3-Stage Producer-Consumer Chain Fusion.
// CHECK-LABEL: func.func @test_chain(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32> {
// CHECK-NEXT:    %cst = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:    %cst_0 = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:    %0 = taskflow.task @Task_0_Task_1_fused_Task_2_fused ins(%arg0, %arg1, %cst, %cst_0 : tensor<64xf32>, tensor<64xf32>, f32, f32) : (tensor<64xf32>, tensor<64xf32>, f32, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: tensor<64xf32>, %arg4: f32, %arg5: f32):
// CHECK-NEXT:      %1 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg2, %arg3 : tensor<64xf32>, tensor<64xf32>) outs(%1 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_1: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.addf %in, %in_1 : f32
// CHECK-NEXT:        %4 = arith.mulf %3, %arg4 : f32
// CHECK-NEXT:        %5 = arith.addf %4, %arg5 : f32
// CHECK-NEXT:        linalg.yield %5 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<64xf32>
// CHECK-NEXT:  }
func.func @test_chain(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32> {
  %cst2 = arith.constant 2.000000e+00 : f32
  %cst1 = arith.constant 1.000000e+00 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %mid0 = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%lhs: f32, %rhs: f32, %out: f32):
    %sum = arith.addf %lhs, %rhs : f32
    linalg.yield %sum : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %mid1 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%mid0 : tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %prod = arith.mulf %in_elem, %cst2 : f32
    linalg.yield %prod : f32
  } -> tensor<64xf32>
  %e2 = tensor.empty() : tensor<64xf32>
  %res = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%mid1 : tensor<64xf32>)
      outs(%e2 : tensor<64xf32>) {
  ^bb0(%in_elem: f32, %out: f32):
    %sum2 = arith.addf %in_elem, %cst1 : f32
    linalg.yield %sum2 : f32
  } -> tensor<64xf32>
  return %res : tensor<64xf32>
}

// 7. Positive: Elementwise producer fused into loop-carried reduction consumer
// (exercising collectRecurrenceCycles / RecMII evaluation).
// CHECK-LABEL: func.func @test_elementwise_into_reduction_recmii(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<f32>) -> tensor<f32> {
// CHECK-NEXT:    %cst = arith.constant 5.000000e-01 : f32
// CHECK-NEXT:    %0 = taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1, %arg2, %cst : tensor<64xf32>, tensor<64xf32>, tensor<f32>, f32) : (tensor<64xf32>, tensor<64xf32>, tensor<f32>, f32) -> (tensor<f32>) {
// CHECK-NEXT:    ^bb0(%arg3: tensor<64xf32>, %arg4: tensor<64xf32>, %arg5: tensor<f32>, %arg6: f32):
// CHECK-NEXT:      %1 = linalg.generic {indexing_maps = [#map, #map, #map1], iterator_types = ["reduction"]} ins(%arg3, %arg4 : tensor<64xf32>, tensor<64xf32>) outs(%arg5 : tensor<f32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %out: f32):
// CHECK-NEXT:        %2 = arith.mulf %in, %in_0 : f32
// CHECK-NEXT:        %3 = arith.addf %out, %2 : f32
// CHECK-NEXT:        %4 = arith.mulf %3, %arg6 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<f32>
// CHECK-NEXT:      taskflow.yield %1 : tensor<f32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<f32>
// CHECK-NEXT:  }
func.func @test_elementwise_into_reduction_recmii(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>, %init: tensor<f32>)
    -> tensor<f32> {
  %cst_half = arith.constant 5.000000e-01 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %mid = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%lhs: f32, %rhs: f32, %out: f32):
    %prod = arith.mulf %lhs, %rhs : f32
    linalg.yield %prod : f32
  } -> tensor<64xf32>
  %red = linalg.generic {
      indexing_maps = [#map, #map_scalar],
      iterator_types = ["reduction"]}
      ins(%mid : tensor<64xf32>)
      outs(%init : tensor<f32>) {
  ^bb0(%val: f32, %acc: f32):
    %next1 = arith.addf %acc, %val : f32
    %next2 = arith.mulf %next1, %cst_half : f32
    linalg.yield %next2 : f32
  } -> tensor<f32>
  return %red : tensor<f32>
}

// 8. Negative: Producer-Consumer Fusion Rejected due to MII Inflation
// (first_mii = 1, second_mii = 1, but 2D row+col broadcast duplicates the 13-op
// producer body inside the consumer, raising fused_mii = 3 > 1 + 1 = 2).
// CHECK-LABEL: func.func @test_pc_rejected_mii(%arg0: tensor<64xf32>, %arg1: tensor<64x64xf32>) -> tensor<64x64xf32> {
// CHECK-NEXT:    %cst = arith.constant 1.500000e+00 : f32
// CHECK-NEXT:    %cst_0 = arith.constant 2.500000e+00 : f32
// CHECK-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %cst, %cst_0 : tensor<64xf32>, f32, f32) : (tensor<64xf32>, f32, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: f32, %arg4: f32):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.mulf %in, %arg3 : f32
// CHECK-NEXT:        %5 = arith.addf %4, %arg4 : f32
// CHECK-NEXT:        %6 = arith.mulf %5, %arg3 : f32
// CHECK-NEXT:        %7 = arith.addf %6, %arg4 : f32
// CHECK-NEXT:        %8 = arith.mulf %7, %arg3 : f32
// CHECK-NEXT:        %9 = arith.addf %8, %arg4 : f32
// CHECK-NEXT:        %10 = arith.mulf %9, %arg3 : f32
// CHECK-NEXT:        %11 = arith.addf %10, %arg4 : f32
// CHECK-NEXT:        %12 = arith.mulf %11, %arg3 : f32
// CHECK-NEXT:        %13 = arith.addf %12, %arg4 : f32
// CHECK-NEXT:        %14 = arith.mulf %13, %arg3 : f32
// CHECK-NEXT:        %15 = arith.addf %14, %arg4 : f32
// CHECK-NEXT:        %16 = arith.mulf %15, %arg3 : f32
// CHECK-NEXT:        linalg.yield %16 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @Task_1 ins(%arg1, %0 : tensor<64x64xf32>, tensor<64xf32>) : (tensor<64x64xf32>, tensor<64xf32>) -> (tensor<64x64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64x64xf32>, %arg3: tensor<64xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64x64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map2, #map3, #map4, #map2], iterator_types = ["parallel", "parallel"]} ins(%arg2, %arg3, %arg3 : tensor<64x64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%2 : tensor<64x64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in_1 : f32
// CHECK-NEXT:        %5 = arith.mulf %4, %in_2 : f32
// CHECK-NEXT:        %6 = arith.addf %5, %in : f32
// CHECK-NEXT:        linalg.yield %6 : f32
// CHECK-NEXT:      } -> tensor<64x64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64x64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %1 : tensor<64x64xf32>
// CHECK-NEXT:  }
func.func @test_pc_rejected_mii(
    %arg0: tensor<64xf32>, %mat: tensor<64x64xf32>) -> tensor<64x64xf32> {
  %cst1 = arith.constant 1.500000e+00 : f32
  %cst2 = arith.constant 2.500000e+00 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %mid = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%val: f32, %out: f32):
    %s1 = arith.mulf %val, %cst1 : f32
    %s2 = arith.addf %s1, %cst2 : f32
    %s3 = arith.mulf %s2, %cst1 : f32
    %s4 = arith.addf %s3, %cst2 : f32
    %s5 = arith.mulf %s4, %cst1 : f32
    %s6 = arith.addf %s5, %cst2 : f32
    %s7 = arith.mulf %s6, %cst1 : f32
    %s8 = arith.addf %s7, %cst2 : f32
    %s9 = arith.mulf %s8, %cst1 : f32
    %s10 = arith.addf %s9, %cst2 : f32
    %s11 = arith.mulf %s10, %cst1 : f32
    %s12 = arith.addf %s11, %cst2 : f32
    %s13 = arith.mulf %s12, %cst1 : f32
    linalg.yield %s13 : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64x64xf32>
  %out = linalg.generic {
      indexing_maps = [#map2, #map_row, #map_col, #map2],
      iterator_types = ["parallel", "parallel"]}
      ins(%mat, %mid, %mid : tensor<64x64xf32>, tensor<64xf32>, tensor<64xf32>)
      outs(%e1 : tensor<64x64xf32>) {
  ^bb0(%m_elem: f32, %row_elem: f32, %col_elem: f32, %out_elem: f32):
    %a = arith.addf %m_elem, %row_elem : f32
    %b = arith.mulf %a, %col_elem : f32
    %d = arith.addf %b, %m_elem : f32
    linalg.yield %d : f32
  } -> tensor<64x64xf32>
  return %out : tensor<64x64xf32>
}

// 9. Negative: Sibling Fusion Rejected due to CGRA Compute Tile Pressure.
// CHECK-LABEL: func.func @test_sibling_rejected_compute(%arg0: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:    %cst = arith.constant 1.500000e+00 : f32
// CHECK-NEXT:    %cst_0 = arith.constant 2.500000e+00 : f32
// CHECK-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %cst, %cst_0 : tensor<64xf32>, f32, f32) : (tensor<64xf32>, f32, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg1: tensor<64xf32>, %arg2: f32, %arg3: f32):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.mulf %in, %arg2 : f32
// CHECK-NEXT:        %5 = arith.mulf %4, %arg3 : f32
// CHECK-NEXT:        %6 = arith.mulf %5, %arg2 : f32
// CHECK-NEXT:        %7 = arith.mulf %6, %arg3 : f32
// CHECK-NEXT:        %8 = arith.mulf %7, %arg2 : f32
// CHECK-NEXT:        %9 = arith.mulf %8, %arg3 : f32
// CHECK-NEXT:        %10 = arith.addf %9, %in : f32
// CHECK-NEXT:        linalg.yield %10 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @Task_1 ins(%arg0, %cst_0, %cst : tensor<64xf32>, f32, f32) : (tensor<64xf32>, f32, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg1: tensor<64xf32>, %arg2: f32, %arg3: f32):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.mulf %in, %arg2 : f32
// CHECK-NEXT:        %5 = arith.mulf %4, %arg3 : f32
// CHECK-NEXT:        %6 = arith.mulf %5, %arg2 : f32
// CHECK-NEXT:        %7 = arith.mulf %6, %arg3 : f32
// CHECK-NEXT:        %8 = arith.mulf %7, %arg2 : f32
// CHECK-NEXT:        %9 = arith.mulf %8, %arg3 : f32
// CHECK-NEXT:        %10 = arith.addf %9, %in : f32
// CHECK-NEXT:        linalg.yield %10 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0, %1 : tensor<64xf32>, tensor<64xf32>
// CHECK-NEXT:  }
func.func @test_sibling_rejected_compute(%arg0: tensor<64xf32>)
    -> (tensor<64xf32>, tensor<64xf32>) {
  %cst1 = arith.constant 1.500000e+00 : f32
  %cst2 = arith.constant 2.500000e+00 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %res0 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%val: f32, %out: f32):
    %step1 = arith.mulf %val, %cst1 : f32
    %step2 = arith.mulf %step1, %cst2 : f32
    %step3 = arith.mulf %step2, %cst1 : f32
    %step4 = arith.mulf %step3, %cst2 : f32
    %step5 = arith.mulf %step4, %cst1 : f32
    %step6 = arith.mulf %step5, %cst2 : f32
    %step7 = arith.addf %step6, %val : f32
    linalg.yield %step7 : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %res1 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%val: f32, %out: f32):
    %step1 = arith.mulf %val, %cst2 : f32
    %step2 = arith.mulf %step1, %cst1 : f32
    %step3 = arith.mulf %step2, %cst2 : f32
    %step4 = arith.mulf %step3, %cst1 : f32
    %step5 = arith.mulf %step4, %cst2 : f32
    %step6 = arith.mulf %step5, %cst1 : f32
    %step7 = arith.addf %step6, %val : f32
    linalg.yield %step7 : f32
  } -> tensor<64xf32>
  return %res0, %res1 : tensor<64xf32>, tensor<64xf32>
}

// 10. Negative: Sibling Fusion Rejected due to CGRA Memory/Tile Pressure.
// CHECK-LABEL: func.func @test_sibling_rejected_memory(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64xf32>, %arg3: tensor<64xf32>, %arg4: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %arg1, %arg2 : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) : (tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg5: tensor<64xf32>, %arg6: tensor<64xf32>, %arg7: tensor<64xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg5, %arg6, %arg7 : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        %5 = arith.mulf %4, %in_1 : f32
// CHECK-NEXT:        %6 = arith.mulf %5, %in : f32
// CHECK-NEXT:        %7 = arith.addf %6, %in_0 : f32
// CHECK-NEXT:        %8 = arith.mulf %7, %in_1 : f32
// CHECK-NEXT:        %9 = arith.addf %8, %in : f32
// CHECK-NEXT:        linalg.yield %9 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @Task_1 ins(%arg0, %arg3, %arg4 : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) : (tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg5: tensor<64xf32>, %arg6: tensor<64xf32>, %arg7: tensor<64xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%arg5, %arg6, %arg7 : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        %5 = arith.mulf %4, %in_1 : f32
// CHECK-NEXT:        %6 = arith.mulf %5, %in : f32
// CHECK-NEXT:        %7 = arith.addf %6, %in_0 : f32
// CHECK-NEXT:        %8 = arith.mulf %7, %in_1 : f32
// CHECK-NEXT:        %9 = arith.addf %8, %in : f32
// CHECK-NEXT:        linalg.yield %9 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0, %1 : tensor<64xf32>, tensor<64xf32>
// CHECK-NEXT:  }
func.func @test_sibling_rejected_memory(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64xf32>,
    %arg3: tensor<64xf32>, %arg4: tensor<64xf32>)
    -> (tensor<64xf32>, tensor<64xf32>) {
  %e0 = tensor.empty() : tensor<64xf32>
  %res0 = linalg.generic {
      indexing_maps = [#map, #map, #map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0, %arg1, %arg2 : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%va: f32, %vb: f32, %vc: f32, %out: f32):
    %s1 = arith.addf %va, %vb : f32
    %s2 = arith.mulf %s1, %vc : f32
    %s3 = arith.mulf %s2, %va : f32
    %s4 = arith.addf %s3, %vb : f32
    %s5 = arith.mulf %s4, %vc : f32
    %s6 = arith.addf %s5, %va : f32
    linalg.yield %s6 : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %res1 = linalg.generic {
      indexing_maps = [#map, #map, #map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0, %arg3, %arg4 : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%va: f32, %ve: f32, %vf: f32, %out: f32):
    %s1 = arith.addf %va, %ve : f32
    %s2 = arith.mulf %s1, %vf : f32
    %s3 = arith.mulf %s2, %va : f32
    %s4 = arith.addf %s3, %ve : f32
    %s5 = arith.mulf %s4, %vf : f32
    %s6 = arith.addf %s5, %va : f32
    linalg.yield %s6 : f32
  } -> tensor<64xf32>
  return %res0, %res1 : tensor<64xf32>, tensor<64xf32>
}

// 11. Negative even with enable-utilization-fusion: disjoint heavy kernels
// whose combined DFG raises ResMII from 1 to 2.
// CHECK-LABEL: func.func @test_independent_utilization_rejected_mii(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// CHECK-NEXT:    %cst = arith.constant 1.500000e+00 : f32
// CHECK-NEXT:    %cst_0 = arith.constant 2.500000e+00 : f32
// CHECK-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %cst, %cst_0 : tensor<64xf32>, f32, f32) : (tensor<64xf32>, f32, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: f32, %arg4: f32):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.mulf %in, %arg3 : f32
// CHECK-NEXT:        %5 = arith.mulf %4, %arg4 : f32
// CHECK-NEXT:        %6 = arith.mulf %5, %arg3 : f32
// CHECK-NEXT:        %7 = arith.mulf %6, %arg4 : f32
// CHECK-NEXT:        %8 = arith.mulf %7, %arg3 : f32
// CHECK-NEXT:        %9 = arith.mulf %8, %arg4 : f32
// CHECK-NEXT:        %10 = arith.addf %9, %in : f32
// CHECK-NEXT:        linalg.yield %10 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @Task_1 ins(%arg1, %cst_0, %cst : tensor<64xf32>, f32, f32) : (tensor<64xf32>, f32, f32) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: f32, %arg4: f32):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.mulf %in, %arg3 : f32
// CHECK-NEXT:        %5 = arith.mulf %4, %arg4 : f32
// CHECK-NEXT:        %6 = arith.mulf %5, %arg3 : f32
// CHECK-NEXT:        %7 = arith.mulf %6, %arg4 : f32
// CHECK-NEXT:        %8 = arith.mulf %7, %arg3 : f32
// CHECK-NEXT:        %9 = arith.mulf %8, %arg4 : f32
// CHECK-NEXT:        %10 = arith.addf %9, %in : f32
// CHECK-NEXT:        linalg.yield %10 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0, %1 : tensor<64xf32>, tensor<64xf32>
// CHECK-NEXT:  }
// UTIL-LABEL: func.func @test_independent_utilization_rejected_mii(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>) {
// UTIL-NEXT:    %cst = arith.constant 1.500000e+00 : f32
// UTIL-NEXT:    %cst_0 = arith.constant 2.500000e+00 : f32
// UTIL-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0, %cst, %cst_0 : tensor<64xf32>, f32, f32) : (tensor<64xf32>, f32, f32) -> (tensor<64xf32>) {
// UTIL-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: f32, %arg4: f32):
// UTIL-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// UTIL-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// UTIL-NEXT:      ^bb0(%in: f32, %out: f32):
// UTIL-NEXT:        %4 = arith.mulf %in, %arg3 : f32
// UTIL-NEXT:        %5 = arith.mulf %4, %arg4 : f32
// UTIL-NEXT:        %6 = arith.mulf %5, %arg3 : f32
// UTIL-NEXT:        %7 = arith.mulf %6, %arg4 : f32
// UTIL-NEXT:        %8 = arith.mulf %7, %arg3 : f32
// UTIL-NEXT:        %9 = arith.mulf %8, %arg4 : f32
// UTIL-NEXT:        %10 = arith.addf %9, %in : f32
// UTIL-NEXT:        linalg.yield %10 : f32
// UTIL-NEXT:      } -> tensor<64xf32>
// UTIL-NEXT:      taskflow.yield %3 : tensor<64xf32>
// UTIL-NEXT:    }
// UTIL-NEXT:    %1 = taskflow.task @Task_1 ins(%arg1, %cst_0, %cst : tensor<64xf32>, f32, f32) : (tensor<64xf32>, f32, f32) -> (tensor<64xf32>) {
// UTIL-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: f32, %arg4: f32):
// UTIL-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// UTIL-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// UTIL-NEXT:      ^bb0(%in: f32, %out: f32):
// UTIL-NEXT:        %4 = arith.mulf %in, %arg3 : f32
// UTIL-NEXT:        %5 = arith.mulf %4, %arg4 : f32
// UTIL-NEXT:        %6 = arith.mulf %5, %arg3 : f32
// UTIL-NEXT:        %7 = arith.mulf %6, %arg4 : f32
// UTIL-NEXT:        %8 = arith.mulf %7, %arg3 : f32
// UTIL-NEXT:        %9 = arith.mulf %8, %arg4 : f32
// UTIL-NEXT:        %10 = arith.addf %9, %in : f32
// UTIL-NEXT:        linalg.yield %10 : f32
// UTIL-NEXT:      } -> tensor<64xf32>
// UTIL-NEXT:      taskflow.yield %3 : tensor<64xf32>
// UTIL-NEXT:    }
// UTIL-NEXT:    return %0, %1 : tensor<64xf32>, tensor<64xf32>
// UTIL-NEXT:  }
func.func @test_independent_utilization_rejected_mii(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>)
    -> (tensor<64xf32>, tensor<64xf32>) {
  %cst1 = arith.constant 1.500000e+00 : f32
  %cst2 = arith.constant 2.500000e+00 : f32
  %e0 = tensor.empty() : tensor<64xf32>
  %res0 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%val: f32, %out: f32):
    %step1 = arith.mulf %val, %cst1 : f32
    %step2 = arith.mulf %step1, %cst2 : f32
    %step3 = arith.mulf %step2, %cst1 : f32
    %step4 = arith.mulf %step3, %cst2 : f32
    %step5 = arith.mulf %step4, %cst1 : f32
    %step6 = arith.mulf %step5, %cst2 : f32
    %step7 = arith.addf %step6, %val : f32
    linalg.yield %step7 : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %res1 = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg1 : tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%val: f32, %out: f32):
    %step1 = arith.mulf %val, %cst2 : f32
    %step2 = arith.mulf %step1, %cst1 : f32
    %step3 = arith.mulf %step2, %cst2 : f32
    %step4 = arith.mulf %step3, %cst1 : f32
    %step5 = arith.mulf %step4, %cst2 : f32
    %step6 = arith.mulf %step5, %cst1 : f32
    %step7 = arith.addf %step6, %val : f32
    linalg.yield %step7 : f32
  } -> tensor<64xf32>
  return %res0, %res1 : tensor<64xf32>, tensor<64xf32>
}

// 12a. Cache-Key Disambiguation (Positive half): writable function-arg outs(%arg1)
// bufferizes in-place to a single loop and fuses cleanly.
// CHECK-LABEL: func.func @test_cache_disambig_writable_outs(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32> {
// CHECK-NEXT:    %0 = taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>) : (tensor<64xf32>, tensor<64xf32>) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: tensor<64xf32>):
// CHECK-NEXT:      %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%arg3 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %2 = arith.addf %in, %in : f32
// CHECK-NEXT:        %3 = arith.mulf %2, %out : f32
// CHECK-NEXT:        linalg.yield %3 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %1 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0 : tensor<64xf32>
// CHECK-NEXT:  }
func.func @test_cache_disambig_writable_outs(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32> {
  %e0 = tensor.empty() : tensor<64xf32>
  %mid = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%val: f32, %out: f32):
    %sum = arith.addf %val, %val : f32
    linalg.yield %sum : f32
  } -> tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%mid : tensor<64xf32>)
      outs(%arg1 : tensor<64xf32>) {
  ^bb0(%val: f32, %acc: f32):
    %prod = arith.mulf %val, %acc : f32
    linalg.yield %prod : f32
  } -> tensor<64xf32>
  return %out : tensor<64xf32>
}

// 12b. Cache-Key Disambiguation (Negative half): identical standalone task text,
// but outer read-only constant tensor outs(%ro) requires a bufferization copy
// loop and must NOT reuse 12a's cached metrics.
// CHECK-LABEL: func.func @test_cache_disambig_readonly_const_outs(%arg0: tensor<64xf32>) -> tensor<64xf32> {
// CHECK-NEXT:    %cst = arith.constant dense<2.000000e+00> : tensor<64xf32>
// CHECK-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0 : tensor<64xf32>) : (tensor<64xf32>) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg1: tensor<64xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @Task_1 ins(%0, %cst : tensor<64xf32>, tensor<64xf32>) : (tensor<64xf32>, tensor<64xf32>) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg1: tensor<64xf32>, %arg2: tensor<64xf32>):
// CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<64xf32>) outs(%arg2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %3 = arith.mulf %in, %out : f32
// CHECK-NEXT:        linalg.yield %3 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %2 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %1 : tensor<64xf32>
// CHECK-NEXT:  }
func.func @test_cache_disambig_readonly_const_outs(
    %arg0: tensor<64xf32>) -> tensor<64xf32> {
  %ro = arith.constant dense<2.000000e+00> : tensor<64xf32>
  %e0 = tensor.empty() : tensor<64xf32>
  %mid = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%val: f32, %out: f32):
    %sum = arith.addf %val, %val : f32
    linalg.yield %sum : f32
  } -> tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%mid : tensor<64xf32>)
      outs(%ro : tensor<64xf32>) {
  ^bb0(%val: f32, %acc: f32):
    %prod = arith.mulf %val, %acc : f32
    linalg.yield %prod : f32
  } -> tensor<64xf32>
  return %out : tensor<64xf32>
}

// 13. Negative: Unsupported speculative op (math.erf) gracefully aborts
// speculative lowering with zero leaked error diagnostics and leaves tasks unfused.
// CHECK-LABEL: func.func @test_unsupported_speculative_op_no_leak(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32> {
// CHECK-NEXT:    %0 = taskflow.task @Task_0 ins(%arg0 : tensor<64xf32>) : (tensor<64xf32>) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg2 : tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:        %4 = math.erf %in : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1 = taskflow.task @Task_1 ins(%0, %arg1 : tensor<64xf32>, tensor<64xf32>) : (tensor<64xf32>, tensor<64xf32>) -> (tensor<64xf32>) {
// CHECK-NEXT:    ^bb0(%arg2: tensor<64xf32>, %arg3: tensor<64xf32>):
// CHECK-NEXT:      %2 = tensor.empty() : tensor<64xf32>
// CHECK-NEXT:      %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg2, %arg3 : tensor<64xf32>, tensor<64xf32>) outs(%2 : tensor<64xf32>) {
// CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %out: f32):
// CHECK-NEXT:        %4 = arith.addf %in, %in_0 : f32
// CHECK-NEXT:        linalg.yield %4 : f32
// CHECK-NEXT:      } -> tensor<64xf32>
// CHECK-NEXT:      taskflow.yield %3 : tensor<64xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %1 : tensor<64xf32>
// CHECK-NEXT:  }
func.func @test_unsupported_speculative_op_no_leak(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32> {
  %e0 = tensor.empty() : tensor<64xf32>
  %mid = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<64xf32>)
      outs(%e0 : tensor<64xf32>) {
  ^bb0(%val: f32, %out: f32):
    %erf_val = math.erf %val : f32
    linalg.yield %erf_val : f32
  } -> tensor<64xf32>
  %e1 = tensor.empty() : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel"]}
      ins(%mid, %arg1 : tensor<64xf32>, tensor<64xf32>)
      outs(%e1 : tensor<64xf32>) {
  ^bb0(%lhs: f32, %rhs: f32, %out_elem: f32):
    %sum = arith.addf %lhs, %rhs : f32
    linalg.yield %sum : f32
  } -> tensor<64xf32>
  return %out : tensor<64xf32>
}
