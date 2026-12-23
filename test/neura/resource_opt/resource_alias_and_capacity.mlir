// RUN: mlir-amoeba-opt %s \
// RUN:   '--resource-aware-task-optimization=estimation-mode=analytical' \
// RUN:   --architecture-spec=%S/../../archspec/architecture_with_counter.yaml \
// RUN:   -o %t.alias.mlir
// RUN: FileCheck %s --input-file=%t.alias.mlir

// CHECK: memref.global "private" @g_shared : memref<256xf32>
// CHECK: memref.global "private" @g_other : memref<256xf32>
memref.global "private" @g_shared : memref<256xf32>
memref.global "private" @g_other : memref<256xf32>

// 1. Positive aliased memref.subview RAW edge: 15 baseline CGRAs leave 1 spare
// CGRA; the SubViewWriter (203) -> BaseReader (216) RAW chain (419 > 316) flips
// BaseReader to 1x2 while IndependentMedium stays 1x1.
// CHECK-LABEL: func.func @aliased_subview_raw_flips_critical_path() {
// CHECK-NEXT:    %alloc = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_0 = memref.alloc() : memref<128xf32>
// CHECK-NEXT:    %alloc_1 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_2 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %subview = memref.subview %alloc[0] [128] [1] : memref<256xf32> to memref<128xf32>
// CHECK-NEXT:    taskflow.task @Anchor0 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor1 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor2 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @SubViewWriter outs(%subview : memref<128xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<128xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<128xf32>):
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @BaseReader ins(%alloc : memref<256xf32>) outs(%alloc_0 : memref<128xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 18 : i32}, trip_count = 100 : i32} : (memref<256xf32>, memref<128xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<128xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c100 = arith.constant 100 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c100 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<128xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<128xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fadd"(%2, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fmul"(%3, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %17 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @IndependentMedium ins(%alloc_1 : memref<256xf32>) outs(%alloc_2 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 18 : i32}, trip_count = 150 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c150 = arith.constant 150 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c150 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fadd"(%2, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fmul"(%3, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %17 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @aliased_subview_raw_flips_critical_path() {
  %base = memref.alloc() : memref<256xf32>
  %out_chain = memref.alloc() : memref<128xf32>
  %in_comp = memref.alloc() : memref<256xf32>
  %out_comp = memref.alloc() : memref<256xf32>
  %sub = memref.subview %base[0] [128] [1] : memref<256xf32> to memref<128xf32>
  taskflow.task @Anchor0 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor1 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor2 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @SubViewWriter outs(%sub : memref<128xf32>) {compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<128xf32>) -> () {
  ^bb0(%dst: memref<128xf32>):
    taskflow.yield
  }
  taskflow.task @BaseReader ins(%base : memref<256xf32>) outs(%out_chain : memref<128xf32>) : (memref<256xf32>, memref<128xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<128xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 100 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<128xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<128xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  taskflow.task @IndependentMedium ins(%in_comp : memref<256xf32>) outs(%out_comp : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 150 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  return
}

// 2. Paired negative disjoint memref.alloc buffers: identical task latencies,
// but DisjointReader reads a separate alloc so IndependentMedium (316 > 216)
// wins the sole spare CGRA (1x2) instead.
// CHECK-LABEL: func.func @disjoint_alloc_gives_cgra_to_independent() {
// CHECK-NEXT:    %alloc = memref.alloc() : memref<128xf32>
// CHECK-NEXT:    %alloc_0 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_1 = memref.alloc() : memref<128xf32>
// CHECK-NEXT:    %alloc_2 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_3 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    taskflow.task @Anchor0 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor1 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor2 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @EarlyWriter outs(%alloc : memref<128xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<128xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<128xf32>):
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @DisjointReader ins(%alloc_0 : memref<256xf32>) outs(%alloc_1 : memref<128xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 18 : i32}, trip_count = 100 : i32} : (memref<256xf32>, memref<128xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<128xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c100 = arith.constant 100 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c100 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<128xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<128xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fadd"(%2, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fmul"(%3, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %17 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @IndependentMedium ins(%alloc_2 : memref<256xf32>) outs(%alloc_3 : memref<256xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 18 : i32}, trip_count = 150 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c150 = arith.constant 150 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c150 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fadd"(%2, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fmul"(%3, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %17 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @disjoint_alloc_gives_cgra_to_independent() {
  %written_buf = memref.alloc() : memref<128xf32>
  %separate_buf = memref.alloc() : memref<256xf32>
  %out_chain = memref.alloc() : memref<128xf32>
  %in_comp = memref.alloc() : memref<256xf32>
  %out_comp = memref.alloc() : memref<256xf32>
  taskflow.task @Anchor0 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor1 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor2 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @EarlyWriter outs(%written_buf : memref<128xf32>) {compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<128xf32>) -> () {
  ^bb0(%dst: memref<128xf32>):
    taskflow.yield
  }
  taskflow.task @DisjointReader ins(%separate_buf : memref<256xf32>) outs(%out_chain : memref<128xf32>) : (memref<256xf32>, memref<128xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<128xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 100 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<128xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<128xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  taskflow.task @IndependentMedium ins(%in_comp : memref<256xf32>) outs(%out_comp : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 150 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  return
}

// 3. Positive aliased memref.cast + memref.reinterpret_cast WAR edge: earlier
// reader of reinterpreted view chains into later writer of %base (419 > 316),
// flipping LaterBaseWriter to 1x2.
// CHECK-LABEL: func.func @aliased_reinterpret_cast_war_flips_critical_path() {
// CHECK-NEXT:    %alloc = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_0 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_1 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_2 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %cast = memref.cast %alloc : memref<256xf32> to memref<?xf32>
// CHECK-NEXT:    %reinterpret_cast = memref.reinterpret_cast %cast to offset: [0], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32>
// CHECK-NEXT:    taskflow.task @Anchor0 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor1 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor2 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @EarlyViewReader ins(%reinterpret_cast : memref<128xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<128xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<128xf32>):
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @LaterBaseWriter ins(%alloc_0 : memref<256xf32>) outs(%alloc : memref<256xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 18 : i32}, trip_count = 100 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c100 = arith.constant 100 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c100 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fadd"(%2, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fmul"(%3, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %17 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @IndependentMedium ins(%alloc_1 : memref<256xf32>) outs(%alloc_2 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 18 : i32}, trip_count = 150 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c150 = arith.constant 150 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c150 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fadd"(%2, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fmul"(%3, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %17 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @aliased_reinterpret_cast_war_flips_critical_path() {
  %base = memref.alloc() : memref<256xf32>
  %in_chain = memref.alloc() : memref<256xf32>
  %in_comp = memref.alloc() : memref<256xf32>
  %out_comp = memref.alloc() : memref<256xf32>
  %dyn_view = memref.cast %base : memref<256xf32> to memref<?xf32>
  %reinterp = memref.reinterpret_cast %dyn_view to offset: [0], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32>
  taskflow.task @Anchor0 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor1 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor2 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @EarlyViewReader ins(%reinterp : memref<128xf32>) {compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<128xf32>) -> () {
  ^bb0(%src: memref<128xf32>):
    taskflow.yield
  }
  taskflow.task @LaterBaseWriter ins(%in_chain : memref<256xf32>) outs(%base : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 100 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  taskflow.task @IndependentMedium ins(%in_comp : memref<256xf32>) outs(%out_comp : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 150 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  return
}

// 4. Positive WAW edge across two separate memref.get_global ops referencing
// the same @g_shared symbol: flips SecondGlobalWriter to 1x2.
// CHECK-LABEL: func.func @same_global_waw_flips_critical_path() {
// CHECK-NEXT:    %0 = memref.get_global @g_shared : memref<256xf32>
// CHECK-NEXT:    %1 = memref.get_global @g_shared : memref<256xf32>
// CHECK-NEXT:    %alloc = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_0 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_1 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    taskflow.task @Anchor0 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor1 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor2 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @FirstGlobalWriter outs(%0 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>):
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @SecondGlobalWriter ins(%alloc : memref<256xf32>) outs(%1 : memref<256xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 18 : i32}, trip_count = 100 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c100 = arith.constant 100 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %2 = taskflow.counter from %c0 to %c100 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %3 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %4 = neura.load_indexed [%3 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %18 = "neura.fmul"(%17, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %19 = "neura.fadd"(%18, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %19 to [%3 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @IndependentMedium ins(%alloc_0 : memref<256xf32>) outs(%alloc_1 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 18 : i32}, trip_count = 150 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c150 = arith.constant 150 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %2 = taskflow.counter from %c0 to %c150 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %3 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %4 = neura.load_indexed [%3 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %18 = "neura.fmul"(%17, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %19 = "neura.fadd"(%18, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %19 to [%3 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @same_global_waw_flips_critical_path() {
  %g0 = memref.get_global @g_shared : memref<256xf32>
  %g1 = memref.get_global @g_shared : memref<256xf32>
  %in_chain = memref.alloc() : memref<256xf32>
  %in_comp = memref.alloc() : memref<256xf32>
  %out_comp = memref.alloc() : memref<256xf32>
  taskflow.task @Anchor0 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor1 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor2 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @FirstGlobalWriter outs(%g0 : memref<256xf32>) {compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<256xf32>) -> () {
  ^bb0(%dst: memref<256xf32>):
    taskflow.yield
  }
  taskflow.task @SecondGlobalWriter ins(%in_chain : memref<256xf32>) outs(%g1 : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 100 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  taskflow.task @IndependentMedium ins(%in_comp : memref<256xf32>) outs(%out_comp : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 150 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  return
}

// 5. Paired negative distinct globals (@g_shared vs @g_other): provably
// disjoint symbols add no WAW edge, so IndependentMedium wins 1x2.
// CHECK-LABEL: func.func @distinct_globals_do_not_alias() {
// CHECK-NEXT:    %0 = memref.get_global @g_shared : memref<256xf32>
// CHECK-NEXT:    %1 = memref.get_global @g_other : memref<256xf32>
// CHECK-NEXT:    %alloc = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_0 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_1 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    taskflow.task @Anchor0 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor1 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor2 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @SharedGlobalWriter outs(%0 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>):
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @OtherGlobalWriter ins(%alloc : memref<256xf32>) outs(%1 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 18 : i32}, trip_count = 100 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c100 = arith.constant 100 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %2 = taskflow.counter from %c0 to %c100 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %3 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %4 = neura.load_indexed [%3 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %18 = "neura.fmul"(%17, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %19 = "neura.fadd"(%18, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %19 to [%3 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @IndependentMedium ins(%alloc_0 : memref<256xf32>) outs(%alloc_1 : memref<256xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 18 : i32}, trip_count = 150 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c150 = arith.constant 150 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %2 = taskflow.counter from %c0 to %c150 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %3 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %4 = neura.load_indexed [%3 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %18 = "neura.fmul"(%17, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %19 = "neura.fadd"(%18, %4) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %19 to [%3 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @distinct_globals_do_not_alias() {
  %g0 = memref.get_global @g_shared : memref<256xf32>
  %g1 = memref.get_global @g_other : memref<256xf32>
  %in_chain = memref.alloc() : memref<256xf32>
  %in_comp = memref.alloc() : memref<256xf32>
  %out_comp = memref.alloc() : memref<256xf32>
  taskflow.task @Anchor0 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor1 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor2 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @SharedGlobalWriter outs(%g0 : memref<256xf32>) {compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<256xf32>) -> () {
  ^bb0(%dst: memref<256xf32>):
    taskflow.yield
  }
  taskflow.task @OtherGlobalWriter ins(%in_chain : memref<256xf32>) outs(%g1 : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 100 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  taskflow.task @IndependentMedium ins(%in_comp : memref<256xf32>) outs(%out_comp : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 150 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  return
}

// 6. Soundness check: memref.get_global @g_shared MUST conservatively alias a
// function entry BlockArgument (%caller_buf, which a caller could pass as
// @g_shared), whereas local memref.alloc buffers remain disjoint from both.
// CHECK-LABEL: func.func @global_vs_func_arg_must_conservatively_alias(%arg0: memref<256xf32>) {
// CHECK-NEXT:    %0 = memref.get_global @g_shared : memref<256xf32>
// CHECK-NEXT:    %alloc = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_0 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_1 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    taskflow.task @Anchor0 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor1 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Anchor2 {cgra_count = 4 : i32, cgra_shape = "2x2", compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @GlobalWriter outs(%0 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg1: memref<256xf32>):
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @CallerArgReader ins(%arg0 : memref<256xf32>) outs(%alloc : memref<256xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 18 : i32}, trip_count = 100 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg1: memref<256xf32>, %arg2: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c100 = arith.constant 100 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %1 = taskflow.counter from %c0 to %c100 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg1, %arg2 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg3: !neura.data<memref<256xf32>, i1>, %arg4: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %2 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %3 = neura.load_indexed [%2 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fadd"(%3, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fmul"(%4, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fadd"(%5, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fmul"(%6, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fadd"(%7, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fmul"(%8, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fadd"(%9, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fmul"(%10, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fadd"(%11, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fmul"(%12, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fadd"(%13, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fmul"(%14, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fadd"(%15, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fmul"(%16, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %18 = "neura.fadd"(%17, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %18 to [%2 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @IndependentMedium ins(%alloc_0 : memref<256xf32>) outs(%alloc_1 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 18 : i32}, trip_count = 150 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg1: memref<256xf32>, %arg2: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c150 = arith.constant 150 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %1 = taskflow.counter from %c0 to %c150 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg1, %arg2 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg3: !neura.data<memref<256xf32>, i1>, %arg4: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %2 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %3 = neura.load_indexed [%2 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fadd"(%3, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fmul"(%4, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fadd"(%5, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fmul"(%6, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fadd"(%7, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fmul"(%8, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fadd"(%9, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fmul"(%10, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fadd"(%11, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fmul"(%12, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fadd"(%13, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fmul"(%14, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fadd"(%15, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fmul"(%16, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %18 = "neura.fadd"(%17, %3) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %18 to [%2 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @global_vs_func_arg_must_conservatively_alias(%caller_buf: memref<256xf32>) {
  %g0 = memref.get_global @g_shared : memref<256xf32>
  %out_chain = memref.alloc() : memref<256xf32>
  %in_comp = memref.alloc() : memref<256xf32>
  %out_comp = memref.alloc() : memref<256xf32>
  taskflow.task @Anchor0 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor1 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Anchor2 {cgra_count = 4 : i32, compiled_ii = 1 : i32, profile_info = {duration = 2 : i32}, trip_count = 4 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @GlobalWriter outs(%g0 : memref<256xf32>) {compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 200 : i32} : (memref<256xf32>) -> () {
  ^bb0(%dst: memref<256xf32>):
    taskflow.yield
  }
  taskflow.task @CallerArgReader ins(%caller_buf : memref<256xf32>) outs(%out_chain : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 100 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  taskflow.task @IndependentMedium ins(%in_comp : memref<256xf32>) outs(%out_comp : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 150 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 150 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  return
}

// 7. Standalone >16 tasks capacity test (PIPE-02): 17 tasks skip spatial
// expansion without asserting and retain baseline 1x1 profiles for
// downstream spatial-temporal time-multiplexing.
// CHECK-LABEL: func.func @exceeding_16_cgra_capacity_skips_expansion_cleanly() {
// CHECK-NEXT:    %alloc = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    %alloc_0 = memref.alloc() : memref<256xf32>
// CHECK-NEXT:    taskflow.task @Light_0 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_1 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_2 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_3 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_4 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_5 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_6 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_7 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_8 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_9 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_10 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_11 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_12 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_13 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_14 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Light_15 {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Heavy_16 ins(%alloc : memref<256xf32>) outs(%alloc_0 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 18 : i32}, trip_count = 100 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg0: memref<256xf32>, %arg1: memref<256xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c100 = arith.constant 100 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0 to %c100 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      neura.kernel inputs(%arg0, %arg1 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:      ^bb0(%arg2: !neura.data<memref<256xf32>, i1>, %arg3: !neura.data<memref<256xf32>, i1>):
// CHECK-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
// CHECK-NEXT:        %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:        %3 = "neura.fadd"(%2, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %4 = "neura.fmul"(%3, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %5 = "neura.fadd"(%4, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %6 = "neura.fmul"(%5, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %7 = "neura.fadd"(%6, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %8 = "neura.fmul"(%7, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %9 = "neura.fadd"(%8, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %10 = "neura.fmul"(%9, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %11 = "neura.fadd"(%10, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %12 = "neura.fmul"(%11, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %13 = "neura.fadd"(%12, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %14 = "neura.fmul"(%13, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %15 = "neura.fadd"(%14, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %16 = "neura.fmul"(%15, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        %17 = "neura.fadd"(%16, %2) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// CHECK-NEXT:        neura.store_indexed %17 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:        neura.yield {yield_type = "void"}
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @exceeding_16_cgra_capacity_skips_expansion_cleanly() {
  %in_buf = memref.alloc() : memref<256xf32>
  %out_buf = memref.alloc() : memref<256xf32>
  taskflow.task @Light_0 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_1 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_2 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_3 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_4 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_5 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_6 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_7 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_8 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_9 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_10 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_11 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_12 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_13 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_14 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Light_15 {compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 32 : i32} : () -> () {
    taskflow.yield
  }
  taskflow.task @Heavy_16 ins(%in_buf : memref<256xf32>) outs(%out_buf : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%src: memref<256xf32>, %dst: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %cub = arith.constant 100 : index
    %c1 = arith.constant 1 : index
    %cnt = taskflow.counter from %c0 to %cub step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%src, %dst : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k_src: !neura.data<memref<256xf32>, i1>, %k_dst: !neura.data<memref<256xf32>, i1>):
      %k_cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 100 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%k_cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = "neura.fadd"(%v0, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v2 = "neura.fmul"(%v1, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v3 = "neura.fadd"(%v2, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v4 = "neura.fmul"(%v3, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v5 = "neura.fadd"(%v4, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v6 = "neura.fmul"(%v5, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v7 = "neura.fadd"(%v6, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v8 = "neura.fmul"(%v7, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v9 = "neura.fadd"(%v8, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v10 = "neura.fmul"(%v9, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v11 = "neura.fadd"(%v10, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v12 = "neura.fmul"(%v11, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v13 = "neura.fadd"(%v12, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v14 = "neura.fmul"(%v13, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      %v15 = "neura.fadd"(%v14, %v0) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %v15 to [%k_cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  return
}
