// RUN: mlir-amoeba-opt %s \
// RUN:   --linalg-to-taskflow-pipeline \
// RUN:   --construct-hyperblock-from-task \
// RUN:   --classify-task-and-counter \
// RUN:   --convert-taskflow-to-neura \
// RUN:   --lower-affine \
// RUN:   --convert-scf-to-cf \
// RUN:   --convert-cf-to-llvm \
// RUN:   --assign-accelerator \
// RUN:   --lower-memref-to-neura \
// RUN:   --lower-arith-to-neura \
// RUN:   --lower-builtin-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --fold-constant \
// RUN:   '--resource-aware-task-optimization=estimation-mode=analytical' \
// RUN:   --architecture-spec=%S/../../archspec/architecture_with_counter.yaml \
// RUN:   -o %t.resopt.mlir
// RUN: FileCheck %s --input-file=%t.resopt.mlir

#map = affine_map<(d0) -> (d0)>

// Positive E2E Linalg-on-Tensors -> Taskflow -> Neura -> CGRA balancing:
// lightweight 64-trip task stays 1x1 while heavy 256-trip bottleneck expands
// from 1x1 (II=2) to 1x2 (II=1).
// CHECK-LABEL: func.func @bottleneck_gets_extra_cgras(%arg0: memref<64xf32>, %arg1: memref<256xf32>) -> (memref<64xf32>, memref<256xf32>) {
// CHECK-NEXT:    %cst = arith.constant 2.500000e+00 : f32
// CHECK-NEXT:    %cst_0 = arith.constant 1.500000e+00 : f32
// CHECK-NEXT:    %alloc = memref.alloc() {alignment = 64 : i64} : memref<64xf32>
// CHECK-NEXT:    taskflow.task @Task_0 ins(%arg0, %cst_0 : memref<64xf32>, f32) outs(%alloc : memref<64xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 4 : i32}, trip_count = 64 : i32} : (memref<64xf32>, f32, memref<64xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<64xf32>, %arg3: f32, %arg4: memref<64xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c64 = arith.constant 64 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg2, %arg3, %arg4 : memref<64xf32>, f32, memref<64xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg5: !neura.data<memref<64xf32>, i1>, %arg6: !neura.data<f32, i1>, %arg7: !neura.data<memref<64xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fadd"(%2) {rhs_value = "%input1"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %3 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input2"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32>
// CHECK-NEXT:    taskflow.task @Task_1 ins(%arg1, %cst_0, %cst : memref<256xf32>, f32, f32) outs(%alloc_1 : memref<256xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 18 : i32}, trip_count = 256 : i32} : (memref<256xf32>, f32, f32, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<256xf32>, %arg3: f32, %arg4: f32, %arg5: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c256 = arith.constant 256 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c256 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg2, %arg3, %arg4, %arg5 : memref<256xf32>, f32, f32, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg6: !neura.data<memref<256xf32>, i1>, %arg7: !neura.data<f32, i1>, %arg8: !neura.data<f32, i1>, %arg9: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fmul"(%2) {rhs_value = "%input1"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fadd"(%3) {rhs_value = "%input2"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fmul"(%4) {rhs_value = "%input1"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fadd"(%5) {rhs_value = "%input2"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fmul"(%6) {rhs_value = "%input1"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fadd"(%7) {rhs_value = "%input2"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fmul"(%8) {rhs_value = "%input1"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fadd"(%9) {rhs_value = "%input2"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fmul"(%10) {rhs_value = "%input1"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fadd"(%11) {rhs_value = "%input2"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fmul"(%12) {rhs_value = "%input1"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fadd"(%13) {rhs_value = "%input2"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fmul"(%14) {rhs_value = "%input1"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fadd"(%15) {rhs_value = "%input2"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fmul"(%16) {rhs_value = "%input1"} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %17 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input3"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return %alloc, %alloc_1 : memref<64xf32>, memref<256xf32>
// CHECK-NEXT:  }
func.func @bottleneck_gets_extra_cgras(
    %in_short: tensor<64xf32>, %in_heavy: tensor<256xf32>)
    -> (tensor<64xf32>, tensor<256xf32>) {
  %e_short = tensor.empty() : tensor<64xf32>
  %out_short = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%in_short : tensor<64xf32>)
      outs(%e_short : tensor<64xf32>) {
  ^bb0(%v: f32, %o: f32):
    %cst1 = arith.constant 1.500000e+00 : f32
    %r = arith.addf %v, %cst1 : f32
    linalg.yield %r : f32
  } -> tensor<64xf32>
  %e_heavy = tensor.empty() : tensor<256xf32>
  %out_heavy = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%in_heavy : tensor<256xf32>)
      outs(%e_heavy : tensor<256xf32>) {
  ^bb0(%v: f32, %o: f32):
    %cst1 = arith.constant 1.500000e+00 : f32
    %cst2 = arith.constant 2.500000e+00 : f32
    %s1 = arith.mulf %v, %cst1 : f32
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
    %s14 = arith.addf %s13, %cst2 : f32
    %s15 = arith.mulf %s14, %cst1 : f32
    linalg.yield %s15 : f32
  } -> tensor<256xf32>
  return %out_short, %out_heavy : tensor<64xf32>, tensor<256xf32>
}
