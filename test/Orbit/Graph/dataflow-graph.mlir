// RUN: mlir-amoeba-opt %s --dump-taskflow-dataflow-graph -o /dev/null 2>&1 | FileCheck %s

// Tests channel skipping, fanout, duplicate operand edges, and buffer
// resolution across read/write tasks.
func.func @fanout(%seed: i32, %buffer: memref<4xi32>) -> i32 {
  %a = taskflow.task @Task_0 value_inputs(%seed : i32) : (i32) -> i32 {
  ^bb0(%x: i32):
    taskflow.yield values(%x : i32)
  }
  %forward = taskflow.channel %a : i32 -> i32
  %b = taskflow.task @Task_1 value_inputs(%forward, %a : i32, i32) : (i32, i32) -> i32 {
  ^bb0(%x: i32, %y: i32):
    %sum = arith.addi %x, %y : i32
    taskflow.yield values(%sum : i32)
  }
  %c = taskflow.task @Task_2 value_inputs(%a : i32) : (i32) -> i32 {
  ^bb0(%x: i32):
    taskflow.yield values(%x : i32)
  }
  %read = taskflow.task @Task_3 will_reads(%buffer : memref<4xi32>)
      [original_read_memrefs(%buffer : memref<4xi32>)]
      : (memref<4xi32>) -> memref<4xi32> {
  ^bb0(%in: memref<4xi32>):
    taskflow.yield done_reads(%in : memref<4xi32>)
  }
  %written = taskflow.task @Task_4 will_writes(%read : memref<4xi32>)
      [original_write_memrefs(%buffer : memref<4xi32>)]
      : (memref<4xi32>) -> memref<4xi32> {
  ^bb0(%out: memref<4xi32>):
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : i32
    memref.store %one, %out[%zero] : memref<4xi32>
    taskflow.yield done_writes(%out : memref<4xi32>)
  }
  return %b : i32
}
// CHECK-LABEL: dataflow_graph @fanout
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   task 2: @Task_2
// CHECK-NEXT:   task 3: @Task_3
// CHECK-NEXT:   task 4: @Task_4
// CHECK-NEXT:   data 0: type=i32 bytes=4 producer=0
// CHECK-NEXT:   data 1: type=i32 bytes=4 producer=1
// CHECK-NEXT:   data 2: type=i32 bytes=4 producer=2
// CHECK-NEXT:   data 3: type=memref<4xi32> bytes=16 producer=3 buffer=arg1
// CHECK-NEXT:   data 4: type=memref<4xi32> bytes=16 producer=4 buffer=arg1
// CHECK-NEXT:   data 5: type=i32 bytes=4 producer=external
// CHECK-NEXT:   data 6: type=memref<4xi32> bytes=16 producer=external buffer=arg1
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=5 carries_data=1
// CHECK-NEXT:   comm 1: producer=0 -> consumer=1 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 2: producer=0 -> consumer=1 operand=1 data=0 carries_data=1
// CHECK-NEXT:   comm 3: producer=0 -> consumer=2 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 4: producer=external -> consumer=3 operand=0 data=6 carries_data=1
// CHECK-NEXT:   comm 5: producer=3 -> consumer=4 operand=0 data=3 carries_data=1

// Tests whole-tensor Data object byte size (2 * 3 * 4 = 24 bytes).
func.func @whole_tensor(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %result = taskflow.task @Task_0 value_inputs(%input : tensor<2x3xf32>)
      : (tensor<2x3xf32>) -> tensor<2x3xf32> {
  ^bb0(%x: tensor<2x3xf32>):
    taskflow.yield values(%x : tensor<2x3xf32>)
  }
  return %result : tensor<2x3xf32>
}
// CHECK-LABEL: dataflow_graph @whole_tensor
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   data 0: type=tensor<2x3xf32> bytes=24 producer=0
// CHECK-NEXT:   data 1: type=tensor<2x3xf32> bytes=24 producer=external
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=1 carries_data=1

// Tests dynamic tensor shape reports unknown static byte size.
func.func @dynamic_tensor(%input: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %result = taskflow.task @Task_0 value_inputs(%input : tensor<?x3xf32>)
      : (tensor<?x3xf32>) -> tensor<?x3xf32> {
  ^bb0(%x: tensor<?x3xf32>):
    taskflow.yield values(%x : tensor<?x3xf32>)
  }
  return %result : tensor<?x3xf32>
}
// CHECK-LABEL: dataflow_graph @dynamic_tensor
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   data 0: type=tensor<?x3xf32> bytes=unknown producer=0
// CHECK-NEXT:   data 1: type=tensor<?x3xf32> bytes=unknown producer=external
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=1 carries_data=1

// Tests ordering-only memref token in `value_inputs` (carries_data=0) and
// local `memref.alloc` buffer resolution.
func.func @ordering_token_and_alloc() {
  %buf = memref.alloc() : memref<4xi32>
  %read = taskflow.task @Task_0 will_reads(%buf : memref<4xi32>)
      [original_read_memrefs(%buf : memref<4xi32>)]
      : (memref<4xi32>) -> memref<4xi32> {
  ^bb0(%in: memref<4xi32>):
    taskflow.yield done_reads(%in : memref<4xi32>)
  }
  taskflow.task @Task_1 value_inputs(%read : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%unused: memref<4xi32>):
    taskflow.yield
  }
  return
}
// CHECK-LABEL: dataflow_graph @ordering_token_and_alloc
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   data 0: type=memref<4xi32> bytes=16 producer=0 buffer=memref.alloc
// CHECK-NEXT:   data 1: type=memref<4xi32> bytes=16 producer=external buffer=memref.alloc
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=1 carries_data=1
// CHECK-NEXT:   comm 1: producer=0 -> consumer=1 operand=0 data=0 carries_data=0
