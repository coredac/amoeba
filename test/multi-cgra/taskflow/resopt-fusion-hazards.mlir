// RUN: mlir-amoeba-opt %s '--resource-aware-task-optimization=estimation-mode=analytical' -o %t-resopt-hazards.mlir
// RUN: FileCheck %s --input-file=%t-resopt-hazards.mlir

module {
  // 1. Positive control: two independent tasks on disjoint buffers fuse into
  //    @Task_0_Task_1_utilfused.
// CHECK-LABEL: func.func @positive_independent_tasks_fuse(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>, %arg3: memref<16xf32>) {
// CHECK-NEXT:     taskflow.task @Task_0_Task_1_utilfused ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%arg2, %arg3 : memref<16xf32>, memref<16xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg4: memref<16xf32>, %arg5: memref<16xf32>, %arg6: memref<16xf32>, %arg7: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg4, %arg6, %arg5, %arg7 : memref<16xf32>, memref<16xf32>, memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg8: memref<16xf32>, %arg9: memref<16xf32>, %arg10: memref<16xf32>, %arg11: memref<16xf32>):
// CHECK-NEXT:         %2 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %3 = neura.load_indexed [%2 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %3 to [%2 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         %4 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %5 = neura.load_indexed [%4 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %5 to [%4 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %c16_1 = arith.constant 16 : index
// CHECK-NEXT:       %c1_2 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0_0 to %c16_1 step %c1_2 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @positive_independent_tasks_fuse(
      %A: memref<16xf32>, %B: memref<16xf32>,
      %C: memref<16xf32>, %D: memref<16xf32>) {
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%C : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    taskflow.task @Task_1
        ins(%B : memref<16xf32>)
        outs(%D : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    return
  }

  // 2. Direct WAR hazard: Task_0 reads %A (ins) and Task_1 overwrites %A
  //    (outs); they MUST NOT fuse side-by-side.
// CHECK-LABEL: func.func @reject_direct_war(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) {
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%arg2 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg3, %arg4 : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:         %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %2 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg1 : memref<16xf32>) outs(%arg0 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg3, %arg4 : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:         %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %2 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_direct_war(
      %A: memref<16xf32>, %B: memref<16xf32>, %C: memref<16xf32>) {
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%C : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    taskflow.task @Task_1
        ins(%B : memref<16xf32>)
        outs(%A : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    return
  }

  // 3. Direct WAW hazard: Task_0 and Task_1 both write %C (outs); they MUST
  //    NOT fuse side-by-side.
// CHECK-LABEL: func.func @reject_direct_waw(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) {
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%arg2 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg3, %arg4 : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:         %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %2 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg1 : memref<16xf32>) outs(%arg2 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg3, %arg4 : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:         %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %2 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_direct_waw(
      %A: memref<16xf32>, %B: memref<16xf32>, %C: memref<16xf32>) {
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%C : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    taskflow.task @Task_1
        ins(%B : memref<16xf32>)
        outs(%C : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    return
  }

  // 4. Intervening non-task store hazard: a host memref.store between Task_0
  //    and Task_1 mutates %B (read by Task_1), so Task_0 and Task_1 MUST NOT
  //    fuse across the intervening store.
// CHECK-LABEL: func.func @reject_intervening_nontask_store(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>, %arg3: memref<16xf32>) {
// CHECK-NEXT:     %c0 = arith.constant 0 : index
// CHECK-NEXT:     %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) outs(%arg2 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg4: memref<16xf32>, %arg5: memref<16xf32>):
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0_0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg4, %arg5 : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg6: memref<16xf32>, %arg7: memref<16xf32>):
// CHECK-NEXT:         %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %2 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     memref.store %cst, %arg1[%c0] : memref<16xf32>
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg1 : memref<16xf32>) outs(%arg3 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg4: memref<16xf32>, %arg5: memref<16xf32>):
// CHECK-NEXT:       %c0_0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0_0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg4, %arg5 : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg6: memref<16xf32>, %arg7: memref<16xf32>):
// CHECK-NEXT:         %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %2 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_intervening_nontask_store(
      %A: memref<16xf32>, %B: memref<16xf32>,
      %C: memref<16xf32>, %D: memref<16xf32>) {
    %c0_host = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f32
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%C : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    memref.store %zero, %B[%c0_host] : memref<16xf32>
    taskflow.task @Task_1
        ins(%B : memref<16xf32>)
        outs(%D : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    return
  }

  // 5. Intervening non-task SSA result consumer: an intervening arith.addf
  //    consumes Task_0's scalar result before Task_1, so Task_0 MUST NOT move
  //    past the consumer.
// CHECK-LABEL: func.func @reject_intervening_ssa_consumer(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) -> f32 {
// CHECK-NEXT:     %0 = taskflow.task @Task_0 ins(%arg0 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>) -> (f32) {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %2 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       %3 = neura.kernel inputs(%arg3 : memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg4: memref<16xf32>):
// CHECK-NEXT:         %4 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %5 = neura.load_indexed [%4 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield results(%5 : !neura.data<f32, i1>) {yield_type = "value"}
// CHECK-NEXT:       } : f32
// CHECK-NEXT:       taskflow.yield %3 : f32
// CHECK-NEXT:     }
// CHECK-NEXT:     %1 = arith.addf %0, %0 : f32
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg1 : memref<16xf32>) outs(%arg2 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %2 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg3, %arg4 : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:         %3 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %4 = neura.load_indexed [%3 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %4 to [%3 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %1 : f32
// CHECK-NEXT:   }
  func.func @reject_intervening_ssa_consumer(
      %A: memref<16xf32>, %B: memref<16xf32>, %D: memref<16xf32>) -> f32 {
    %s0 = taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>) -> (f32) {
    ^bb0(%in: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      %kres = neura.kernel inputs(%in : memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.yield results(%val : !neura.data<f32, i1>) {yield_type = "value"}
      } : f32
      taskflow.yield %kres : f32
    }
    %doubled = arith.addf %s0, %s0 : f32
    taskflow.task @Task_1
        ins(%B : memref<16xf32>)
        outs(%D : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    return %doubled : f32
  }

  // 6. Intervening dynamic memref.alloc(%n) consuming Task_0's scalar index
  //    result and feeding Task_1 MUST prevent fusing Task_0 and Task_1.
// CHECK-LABEL: func.func @reject_intervening_dynamic_alloc_ssa(%arg0: memref<16xindex>, %arg1: memref<16xf32>) -> memref<?xf32> {
// CHECK-NEXT:     %0 = taskflow.task @Task_0 ins(%arg0 : memref<16xindex>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xindex>) -> (index) {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xindex>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       %2 = neura.kernel inputs(%arg2 : memref<16xindex>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg3: memref<16xindex>):
// CHECK-NEXT:         %3 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %4 = neura.load_indexed [%3 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<index, i1>
// CHECK-NEXT:         neura.yield results(%4 : !neura.data<index, i1>) {yield_type = "value"}
// CHECK-NEXT:       } : index
// CHECK-NEXT:       taskflow.yield %2 : index
// CHECK-NEXT:     }
// CHECK-NEXT:     %alloc = memref.alloc(%0) : memref<?xf32>
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg1 : memref<16xf32>) outs(%alloc : memref<?xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<?xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg2: memref<16xf32>, %arg3: memref<?xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %1 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg2, %arg3 : memref<16xf32>, memref<?xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg4: memref<16xf32>, %arg5: memref<?xf32>):
// CHECK-NEXT:         %2 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %3 = neura.load_indexed [%2 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %3 to [%2 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return %alloc : memref<?xf32>
// CHECK-NEXT:   }
  func.func @reject_intervening_dynamic_alloc_ssa(
      %A: memref<16xindex>, %B: memref<16xf32>) -> memref<?xf32> {
    %n = taskflow.task @Task_0
        ins(%A : memref<16xindex>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xindex>) -> (index) {
    ^bb0(%in: memref<16xindex>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      %kres = neura.kernel inputs(%in : memref<16xindex>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xindex>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<index, i1>
        neura.yield results(%val : !neura.data<index, i1>) {yield_type = "value"}
      } : index
      taskflow.yield %kres : index
    }
    %dyn = memref.alloc(%n) : memref<?xf32>
    taskflow.task @Task_1
        ins(%B : memref<16xf32>)
        outs(%dyn : memref<?xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<?xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<?xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<?xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<?xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    return %dyn : memref<?xf32>
  }

  // 7. Intervening scf.if containing a nested taskflow.task MUST prevent
  //    fusing top-level Task_0 and Task_1 across it.
// CHECK-LABEL: func.func @reject_intervening_nested_task(%arg0: i1, %arg1: memref<16xf32>, %arg2: memref<16xf32>, %arg3: memref<16xf32>, %arg4: memref<16xf32>) {
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg1 : memref<16xf32>) outs(%arg3 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg5, %arg6 : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg7: memref<16xf32>, %arg8: memref<16xf32>):
// CHECK-NEXT:         %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %2 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     scf.if %arg0 {
// CHECK-NEXT:       taskflow.task @Nested_Reader ins(%arg3 : memref<16xf32>) outs(%arg4 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:       ^bb0(%arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:         taskflow.yield
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg2 : memref<16xf32>) outs(%arg4 : memref<16xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 1 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32} : (memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:       %c0 = arith.constant 0 : index
// CHECK-NEXT:       %c16 = arith.constant 16 : index
// CHECK-NEXT:       %c1 = arith.constant 1 : index
// CHECK-NEXT:       %0 = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:       neura.kernel inputs(%arg5, %arg6 : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// CHECK-NEXT:       ^bb0(%arg7: memref<16xf32>, %arg8: memref<16xf32>):
// CHECK-NEXT:         %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
// CHECK-NEXT:         %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.store_indexed %2 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// CHECK-NEXT:         neura.yield {yield_type = "void"}
// CHECK-NEXT:       }
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
  func.func @reject_intervening_nested_task(
      %cond: i1, %A: memref<16xf32>, %B: memref<16xf32>, %C: memref<16xf32>,
      %D: memref<16xf32>) {
    taskflow.task @Task_0
        ins(%A : memref<16xf32>)
        outs(%C : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    scf.if %cond {
      taskflow.task @Nested_Reader ins(%C : memref<16xf32>) outs(%D : memref<16xf32>) : (memref<16xf32>, memref<16xf32>) -> () {
      ^bb0(%ni: memref<16xf32>, %no: memref<16xf32>):
        taskflow.yield
      }
    }
    taskflow.task @Task_1
        ins(%B : memref<16xf32>)
        outs(%D : memref<16xf32>)
        {compiled_ii = 2 : i32, profile_info = {duration = 3 : i32}, trip_count = 16 : i32}
        : (memref<16xf32>, memref<16xf32>) -> () {
    ^bb0(%in: memref<16xf32>, %out: memref<16xf32>):
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %ctr = taskflow.counter from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%in, %out : memref<16xf32>, memref<16xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%kin: memref<16xf32>, %kout: memref<16xf32>):
        %kctr = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 16 : index} -> !neura.data<index, i1>
        %val = neura.load_indexed [%kctr : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        neura.store_indexed %val to [%kctr : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
    return
  }
}
