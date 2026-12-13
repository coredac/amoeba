// RUN: mlir-amoeba-opt %s \
// RUN:   --convert-affine-to-taskflow \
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

// Positive E2E lowering + spatial CGRA balancing: lightweight 64-trip task
// stays 1x1 while heavy 256-trip bottleneck expands from 1x1 (II=2) to 1x2 (II=1)
// over disjoint local memref.alloc buffers with constants materialized inside
// each loop body.
// CHECK-LABEL: func.func @bottleneck_gets_extra_cgras() -> (memref<64xf32>, memref<256xf32>) {
// CHECK-NEXT:    %alloc = memref.alloc() : memref<64xf32>
// CHECK-NEXT:    %alloc_0 = memref.alloc() : memref<64xf32>
// CHECK-NEXT:    %alloc_1 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_2 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    taskflow.task @Task_0 ins(%alloc : memref<64xf32>) outs(%alloc_0 : memref<64xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 4 : i32}, trip_count = 64 : i32} : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<64xf32>, %arg1: memref<64xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c64 = arith.constant 64 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<64xf32>, memref<64xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<64xf32>, i1>, %arg3: !neura.data<memref<64xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fadd"(%2) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %3 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Task_1 ins(%alloc_1 : memref<256xf32>) outs(%alloc_2 : memref<256xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 18 : i32}, trip_count = 256 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c256 = arith.constant 256 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c256 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fmul"(%2) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fadd"(%3) {rhs_value = 2.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fmul"(%4) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fadd"(%5) {rhs_value = 2.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fmul"(%6) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fadd"(%7) {rhs_value = 2.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fmul"(%8) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fadd"(%9) {rhs_value = 2.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fmul"(%10) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fadd"(%11) {rhs_value = 2.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fmul"(%12) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fadd"(%13) {rhs_value = 2.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fmul"(%14) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fadd"(%15) {rhs_value = 2.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fmul"(%16) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %17 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return %alloc_0, %alloc_2 : memref<64xf32>, memref<256xf32>
// CHECK-NEXT:  }
func.func @bottleneck_gets_extra_cgras() -> (memref<64xf32>, memref<256xf32>) {
  %in_short = memref.alloc() : memref<64xf32>
  %out_short = memref.alloc() : memref<64xf32>
  %in_heavy = memref.alloc() : memref<256xf32>
  %out_heavy = memref.alloc() : memref<256xf32>
  affine.for %i = 0 to 64 {
    %cst1 = arith.constant 1.500000e+00 : f32
    %v = affine.load %in_short[%i] : memref<64xf32>
    %r = arith.addf %v, %cst1 : f32
    affine.store %r, %out_short[%i] : memref<64xf32>
  }
  affine.for %i = 0 to 256 {
    %cst1 = arith.constant 1.500000e+00 : f32
    %cst2 = arith.constant 2.500000e+00 : f32
    %v = affine.load %in_heavy[%i] : memref<256xf32>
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
    affine.store %s15, %out_heavy[%i] : memref<256xf32>
  }
  return %out_short, %out_heavy : memref<64xf32>, memref<256xf32>
}
