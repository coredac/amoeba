// Tests that orchestrate-tasks-on-accelerators correctly handles pre-annotated
// resource-binding attributes (cgra_count, cgra_shape) and produces
// task_mapping_info while removing the consumed attributes.
//
// The input is a task graph where:
//   Task_0 (cgra_count=2, cgra_shape="1x2") reads and writes %A.
//   Task_1 (cgra_count=1) reads %A, writes %B — RAW-dependent on Task_0.
//   Task_2 (cgra_count=1) reads %B, writes %C — RAW-dependent on Task_1.
// The three tasks form a linear chain: Task_0 -> Task_1 -> Task_2.

// RUN: mlir-amoeba-opt %s --orchestrate-tasks-on-accelerators \
// RUN:   --architecture-spec=%S/../../../archspec/architecture_4x4.yaml \
// RUN:   -o %t.allocated_4x4.mlir
// RUN: FileCheck %s --input-file=%t.allocated_4x4.mlir

module {
  func.func @resource_binding_chain(
      %A: memref<64xf32>, %B: memref<64xf32>, %C: memref<64xf32>,
      %val: f32) {

    // Task_0: reads and writes %A. Allocated to 2 CGRAs with shape 1x2.
    taskflow.task @Task_0
        ins(%A, %val : memref<64xf32>, f32)
        outs(%A : memref<64xf32>)
        {cgra_count = 2 : i32, cgra_shape = "1x2"}
        : (memref<64xf32>, f32, memref<64xf32>) -> () {
    ^bb0(%a0: memref<64xf32>, %v: f32, %a1: memref<64xf32>):
      taskflow.yield
    }

    // Task_1: reads %A, writes %B. Single CGRA.
    taskflow.task @Task_1
        ins(%A : memref<64xf32>)
        outs(%B : memref<64xf32>)
        {cgra_count = 1 : i32}
        : (memref<64xf32>, memref<64xf32>) -> () {
    ^bb0(%a0: memref<64xf32>, %b0: memref<64xf32>):
      taskflow.yield
    }

    // Task_2: reads %B, writes %C. Single CGRA.
    taskflow.task @Task_2
        ins(%B : memref<64xf32>)
        outs(%C : memref<64xf32>)
        {cgra_count = 1 : i32}
        : (memref<64xf32>, memref<64xf32>) -> () {
    ^bb0(%b0: memref<64xf32>, %c0: memref<64xf32>):
      taskflow.yield
    }

    return
  }
}

// CHECK: module {
// CHECK-NEXT:   func.func @resource_binding_chain(%arg0: memref<64xf32>, %arg1: memref<64xf32>, %arg2: memref<64xf32>, %arg3: f32) {
// CHECK-NEXT:     taskflow.task @Task_0 ins(%arg0, %arg3 : memref<64xf32>, f32) outs(%arg0 : memref<64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}, {col = 1 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 1 : i32, row = 0 : i32}]}} : (memref<64xf32>, f32, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg4: memref<64xf32>, %arg5: f32, %arg6: memref<64xf32>):
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_1 ins(%arg0 : memref<64xf32>) outs(%arg1 : memref<64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 2 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 3 : i32, row = 0 : i32}]}} : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg4: memref<64xf32>, %arg5: memref<64xf32>):
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     taskflow.task @Task_2 ins(%arg1 : memref<64xf32>) outs(%arg2 : memref<64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 3 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 3 : i32, row = 0 : i32}], write_sram_locations = [{col = 3 : i32, row = 0 : i32}]}} : (memref<64xf32>, memref<64xf32>) -> () {
// CHECK-NEXT:     ^bb0(%arg4: memref<64xf32>, %arg5: memref<64xf32>):
// CHECK-NEXT:       taskflow.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     return
// CHECK-NEXT:   }
// CHECK-NEXT: }
