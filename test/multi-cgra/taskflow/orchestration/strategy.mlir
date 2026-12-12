// RUN: mlir-amoeba-opt %s --orchestrate-tasks-on-accelerators --neura-architecture-spec=%S/../../../archspec/architecture_1x2.yaml -o %t.default
// RUN: mlir-amoeba-opt %s --orchestrate-tasks-on-accelerators="orchestration-strategy=routing-critical-path" --neura-architecture-spec=%S/../../../archspec/architecture_1x2.yaml -o %t.explicit
// RUN: diff %t.default %t.explicit
// RUN: FileCheck %s --input-file=%t.explicit

// Each task occupies the entire grid. Their original durations exceed the
// signed 32-bit temporal search horizon, so placement must scale its internal
// time axis while retaining the duration metadata and dependency order.
func.func @large_duration_chain(%seed: i32) -> i32 {
  // CHECK: taskflow.task @producer
  // CHECK-SAME: profile_info = {duration = 2000000000 : i32}
  // CHECK-SAME: cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}, {col = 1 : i32, context_id = 0 : i32, row = 0 : i32}]
  %a = taskflow.task @producer ins(%seed : i32)
      {cgra_count = 2 : i32, profile_info = {duration = 2000000000 : i32}}
      : (i32) -> (i32) {
    ^bb0(%x: i32):
      taskflow.yield %x : i32
  }
  // CHECK: taskflow.task @consumer
  // CHECK-SAME: profile_info = {duration = 2000000000 : i32}
  // CHECK-SAME: cgra_positions = [{col = 0 : i32, context_id = 1 : i32, row = 0 : i32}, {col = 1 : i32, context_id = 1 : i32, row = 0 : i32}]
  %b = taskflow.task @consumer ins(%a : i32)
      {cgra_count = 2 : i32, profile_info = {duration = 2000000000 : i32}}
      : (i32) -> (i32) {
    ^bb0(%x: i32):
      taskflow.yield %x : i32
  }
  return %b : i32
}

// Partial subview writes must NOT clobber earlier active writers on the same
// base buffer: @short_writer_sv1 finishes at t=10 on col=1, but @reader_sv0
// still depends on @long_writer_sv0 (t=100 on col=0) and must wait for col=0.
// CHECK-LABEL: func.func @subview_partial_write_raw_order(%arg0: memref<16xf32>, %arg1: memref<8xf32>) {
// CHECK-NEXT:    %subview = memref.subview %arg0[0] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1]>>
// CHECK-NEXT:    %subview_0 = memref.subview %arg0[8] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1], offset: 8>>
// CHECK-NEXT:    taskflow.task @long_writer_sv0 outs(%subview : memref<8xf32, strided<[1]>>) {profile_info = {duration = 100 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<8xf32, strided<[1]>>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<8xf32, strided<[1]>>):
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @short_writer_sv1 outs(%subview_0 : memref<8xf32, strided<[1], offset: 8>>) {profile_info = {duration = 10 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [], write_sram_locations = [{col = 1 : i32, row = 0 : i32}]}} : (memref<8xf32, strided<[1], offset: 8>>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<8xf32, strided<[1], offset: 8>>):
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @reader_sv0 ins(%subview : memref<8xf32, strided<[1]>>) outs(%arg1 : memref<8xf32>) {profile_info = {duration = 20 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 1 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<8xf32, strided<[1]>>, memref<8xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<8xf32, strided<[1]>>, %arg3: memref<8xf32>):
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @subview_partial_write_raw_order(%buf: memref<16xf32>, %out: memref<8xf32>) {
  %sv0 = memref.subview %buf[0] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1]>>
  %sv1 = memref.subview %buf[8] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1], offset: 8>>
  taskflow.task @long_writer_sv0 outs(%sv0 : memref<8xf32, strided<[1]>>)
      {cgra_count = 1 : i32, profile_info = {duration = 100 : i32}}
      : (memref<8xf32, strided<[1]>>) -> () {
  ^bb0(%o: memref<8xf32, strided<[1]>>):
    taskflow.yield
  }
  taskflow.task @short_writer_sv1 outs(%sv1 : memref<8xf32, strided<[1], offset: 8>>)
      {cgra_count = 1 : i32, profile_info = {duration = 10 : i32}}
      : (memref<8xf32, strided<[1], offset: 8>>) -> () {
  ^bb0(%o: memref<8xf32, strided<[1], offset: 8>>):
    taskflow.yield
  }
  taskflow.task @reader_sv0 ins(%sv0 : memref<8xf32, strided<[1]>>) outs(%out : memref<8xf32>)
      {cgra_count = 1 : i32, profile_info = {duration = 20 : i32}}
      : (memref<8xf32, strided<[1]>>, memref<8xf32>) -> () {
  ^bb0(%i: memref<8xf32, strided<[1]>>, %o: memref<8xf32>):
    taskflow.yield
  }
  return
}
