// RUN: mlir-amoeba-opt --pass-pipeline='builtin.module(func.func(tosa-infer-shapes,tosa-make-broadcastable,tosa-to-linalg-named,tosa-to-linalg,tosa-to-arith,tosa-to-tensor),convert-linalg-to-taskflow)' %s -o %t.tensor.mlir
// RUN: FileCheck %s --input-file=%t.tensor.mlir --check-prefix=TENSOR
// RUN: mlir-amoeba-opt --pass-pipeline='builtin.module(func.func(tosa-infer-shapes,tosa-make-broadcastable,tosa-to-linalg-named,tosa-to-linalg,tosa-to-arith,tosa-to-tensor),convert-linalg-to-taskflow,tensor-taskflow-bufferization,func.func(convert-linalg-to-affine-loops))' %s -o %t.memref.mlir
// RUN: FileCheck %s --input-file=%t.memref.mlir --check-prefix=MEMREF
// RUN: mlir-amoeba-opt --pass-pipeline='builtin.module(func.func(tosa-infer-shapes,tosa-make-broadcastable,tosa-to-linalg-named,tosa-to-linalg,tosa-to-arith,tosa-to-tensor),convert-linalg-to-taskflow,tensor-taskflow-bufferization,func.func(convert-linalg-to-affine-loops,memory-access-streaming-fusion),canonicalize)' %s -o %t.fused.mlir
// RUN: FileCheck %s --input-file=%t.fused.mlir --check-prefix=FUSED

// End-to-end flow from neura#335:
//   tosa -> linalg-on-tensors -> tensor-level taskflow
//        -> bufferization -> memref-level taskflow -> affine loops -> streaming fusion

func.func @tosa_add_mul(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> tensor<16xf32> {
  %0 = tosa.add %arg0, %arg1 : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
  %1 = tosa.mul %0, %arg2 {shift = 0 : i8} : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
  return %1 : tensor<16xf32>
}

// TENSOR:      #map = affine_map<(d0) -> (d0)>
// TENSOR-NEXT: module {
// TENSOR-NEXT:   func.func @tosa_add_mul(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>) -> tensor<16xf32> {
// TENSOR-NEXT:     %0 = taskflow.task @Task_0 ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// TENSOR-NEXT:     ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// TENSOR-NEXT:       %2 = tensor.empty() : tensor<16xf32>
// TENSOR-NEXT:       %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) {
// TENSOR-NEXT:       ^bb0(%in: f32, %in_0: f32, %out: f32):
// TENSOR-NEXT:         %4 = arith.addf %in, %in_0 : f32
// TENSOR-NEXT:         linalg.yield %4 : f32
// TENSOR-NEXT:       } -> tensor<16xf32>
// TENSOR-NEXT:       taskflow.yield %3 : tensor<16xf32>
// TENSOR-NEXT:     }
// TENSOR-NEXT:     %1 = taskflow.task @Task_1 ins(%0, %arg2 : tensor<16xf32>, tensor<16xf32>) : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>) {
// TENSOR-NEXT:     ^bb0(%arg3: tensor<16xf32>, %arg4: tensor<16xf32>):
// TENSOR-NEXT:       %2 = tensor.empty() : tensor<16xf32>
// TENSOR-NEXT:       %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg3, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) {
// TENSOR-NEXT:       ^bb0(%in: f32, %in_0: f32, %out: f32):
// TENSOR-NEXT:         %4 = arith.mulf %in, %in_0 : f32
// TENSOR-NEXT:         linalg.yield %4 : f32
// TENSOR-NEXT:       } -> tensor<16xf32>
// TENSOR-NEXT:       taskflow.yield %3 : tensor<16xf32>
// TENSOR-NEXT:     }
// TENSOR-NEXT:     return %1 : tensor<16xf32>
// TENSOR-NEXT:   }
// TENSOR-NEXT: }

// MEMREF:      module {
// MEMREF-NEXT:   func.func @tosa_add_mul(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) -> memref<16xf32> {
// MEMREF-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// MEMREF-NEXT:     taskflow.task @Task_0 ins(%arg0, %arg1 : memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// MEMREF-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// MEMREF-NEXT:       affine.for %arg6 = 0 to 16 {
// MEMREF-NEXT:         %0 = affine.load %arg3[%arg6] : memref<16xf32>
// MEMREF-NEXT:         %1 = affine.load %arg4[%arg6] : memref<16xf32>
// MEMREF-NEXT:         %2 = arith.addf %0, %1 : f32
// MEMREF-NEXT:         affine.store %2, %arg5[%arg6] : memref<16xf32>
// MEMREF-NEXT:       }
// MEMREF-NEXT:       taskflow.yield
// MEMREF-NEXT:     }
// MEMREF-NEXT:     %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// MEMREF-NEXT:     taskflow.task @Task_1 ins(%alloc, %arg2 : memref<16xf32>, memref<16xf32>) outs(%alloc_0 : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// MEMREF-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>):
// MEMREF-NEXT:       affine.for %arg6 = 0 to 16 {
// MEMREF-NEXT:         %0 = affine.load %arg3[%arg6] : memref<16xf32>
// MEMREF-NEXT:         %1 = affine.load %arg4[%arg6] : memref<16xf32>
// MEMREF-NEXT:         %2 = arith.mulf %0, %1 : f32
// MEMREF-NEXT:         affine.store %2, %arg5[%arg6] : memref<16xf32>
// MEMREF-NEXT:       }
// MEMREF-NEXT:       taskflow.yield
// MEMREF-NEXT:     }
// MEMREF-NEXT:     return %alloc_0 : memref<16xf32>
// MEMREF-NEXT:   }
// MEMREF-NEXT: }

// FUSED:      module {
// FUSED-NEXT:   func.func @tosa_add_mul(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) -> memref<16xf32> {
// FUSED-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// FUSED-NEXT:     taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1, %arg2 : memref<16xf32>, memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// FUSED-NEXT:     ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>, %arg6: memref<16xf32>):
// FUSED-NEXT:       affine.for %arg7 = 0 to 16 {
// FUSED-NEXT:         %0 = affine.load %arg3[%arg7] : memref<16xf32>
// FUSED-NEXT:         %1 = affine.load %arg4[%arg7] : memref<16xf32>
// FUSED-NEXT:         %2 = arith.addf %0, %1 : f32
// FUSED-NEXT:         %3 = affine.load %arg5[%arg7] : memref<16xf32>
// FUSED-NEXT:         %4 = arith.mulf %2, %3 : f32
// FUSED-NEXT:         affine.store %4, %arg6[%arg7] : memref<16xf32>
// FUSED-NEXT:       }
// FUSED-NEXT:       taskflow.yield
// FUSED-NEXT:     }
// FUSED-NEXT:     return %alloc : memref<16xf32>
// FUSED-NEXT:   }
// FUSED-NEXT: }
