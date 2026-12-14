// RUN: mlir-amoeba-opt %s --tosa-to-affine-conversion \
// RUN: -o %t.affine.mlir
// RUN: FileCheck %s --input-file=%t.affine.mlir --check-prefixes=AFFINE

// RUN: mlir-amoeba-opt %s --tosa-to-affine-conversion \
// RUN: --taskflow-conversion \
// RUN: -o %t.kernel.mlir
// RUN: FileCheck %s --input-file=%t.kernel.mlir --check-prefixes=KERNEL

// RUN: mlir-amoeba-opt %s --tosa-to-taskflow-pipeline \
// RUN: -o %t.fused.mlir
// RUN: FileCheck %s --input-file=%t.fused.mlir --check-prefixes=FUSED

// RUN: mlir-amoeba-opt %t.fused.mlir \
// RUN: --construct-hyperblock-from-task \
// RUN: '--orchestrate-tasks-on-accelerators=scheduling-mode=spatial-temporal' \
// RUN: --architecture-spec=%S/../../../archspec/architecture_4x4.yaml \
// RUN: -o %t.map_4x4_spatial_temporal.mlir
// RUN: FileCheck %s --input-file=%t.map_4x4_spatial_temporal.mlir --check-prefixes=MAP-SPATIAL-TEMPORAL-4x4

// RUN: mlir-amoeba-opt %t.fused.mlir \
// RUN: --construct-hyperblock-from-task \
// RUN: '--orchestrate-tasks-on-accelerators=scheduling-mode=spatial-temporal' \
// RUN: --architecture-spec=%S/../../../archspec/architecture_with_counter.yaml \
// RUN: -o %t.map_1x1_spatial_temporal.mlir
// RUN: FileCheck %s --input-file=%t.map_1x1_spatial_temporal.mlir --check-prefixes=MAP-SPATIAL-TEMPORAL-1x1

// RUN: mlir-amoeba-opt %t.fused.mlir \
// RUN: --construct-hyperblock-from-task \
// RUN: '--orchestrate-tasks-on-accelerators=scheduling-mode=spatial-temporal' \
// RUN: --architecture-spec=%S/../../../archspec/architecture_1x2.yaml \
// RUN: -o %t.map_1x2_spatial_temporal.mlir
// RUN: FileCheck %s --input-file=%t.map_1x2_spatial_temporal.mlir --check-prefixes=MAP-SPATIAL-TEMPORAL-1x2

// RUN: mlir-amoeba-opt %t.fused.mlir \
// RUN: --construct-hyperblock-from-task \
// RUN: --classify-task-and-counter \
// RUN: --convert-taskflow-to-neura \
// RUN: --cse \
// RUN: --lower-affine \
// RUN: --convert-scf-to-cf \
// RUN: --convert-cf-to-llvm \
// RUN: --assign-accelerator \
// RUN: --lower-memref-to-neura \
// RUN: --lower-arith-to-neura \
// RUN: --lower-builtin-to-neura \
// RUN: --lower-llvm-to-neura \
// RUN: --promote-input-arg-to-const \
// RUN: --fold-constant \
// RUN: --canonicalize-return \
// RUN: --canonicalize-live-in \
// RUN: --leverage-predicated-value \
// RUN: --transform-ctrl-to-data-flow \
// RUN: --fold-constant \
// RUN: '--resource-aware-task-optimization=estimation-mode=analytical' \
// RUN: --architecture-spec=%S/../../../archspec/architecture_with_counter.yaml \
// RUN: -o %t.resopt.mlir
// RUN: FileCheck %s --input-file=%t.resopt.mlir --check-prefixes=RESOPT

module attributes {torch.debug_module_name = "SimpleResNetBlock"} {
  func.func @forward(%arg0: tensor<1x64x8x8xf32>) -> tensor<1x64x8x8xf32> {
    %0 = "tosa.const"() <{value = dense<"0x7BEEA13C"> : tensor<64x64x3x3xf32>}> : () -> tensor<64x64x3x3xf32>
    %1 = "tosa.const"() <{value = dense<"0x8B9878BC"> : tensor<64x64x3x3xf32>}> : () -> tensor<64x64x3x3xf32>
    %2 = "tosa.const"() <{value = dense<0.000000e+00> : tensor<64xf32>}> : () -> tensor<64xf32>
    %3 = "tosa.const"() <{value = dense<[0, 2, 3, 1]> : tensor<4xi32>}> : () -> tensor<4xi32>
    %4 = "tosa.const"() <{value = dense<[0, 3, 1, 2]> : tensor<4xi32>}> : () -> tensor<4xi32>
    %5 = tosa.transpose %arg0, %3 : (tensor<1x64x8x8xf32>, tensor<4xi32>) -> tensor<1x8x8x64xf32>
    %6 = tosa.transpose %1, %3 : (tensor<64x64x3x3xf32>, tensor<4xi32>) -> tensor<64x3x3x64xf32>
    %7 = tosa.conv2d %5, %6, %2 {acc_type = f32, dilation = array<i64: 1, 1>, pad = array<i64: 1, 1, 1, 1>, stride = array<i64: 1, 1>} : (tensor<1x8x8x64xf32>, tensor<64x3x3x64xf32>, tensor<64xf32>) -> tensor<1x8x8x64xf32>
    %8 = tosa.transpose %7, %4 : (tensor<1x8x8x64xf32>, tensor<4xi32>) -> tensor<1x64x8x8xf32>
    %9 = tosa.clamp %8 {max_fp = 3.40282347E+38 : f32, max_int = 2147483647 : i64, min_fp = 0.000000e+00 : f32, min_int = 0 : i64} : (tensor<1x64x8x8xf32>) -> tensor<1x64x8x8xf32>
    %10 = tosa.transpose %9, %3 : (tensor<1x64x8x8xf32>, tensor<4xi32>) -> tensor<1x8x8x64xf32>
    %11 = tosa.transpose %0, %3 : (tensor<64x64x3x3xf32>, tensor<4xi32>) -> tensor<64x3x3x64xf32>
    %12 = tosa.conv2d %10, %11, %2 {acc_type = f32, dilation = array<i64: 1, 1>, pad = array<i64: 1, 1, 1, 1>, stride = array<i64: 1, 1>} : (tensor<1x8x8x64xf32>, tensor<64x3x3x64xf32>, tensor<64xf32>) -> tensor<1x8x8x64xf32>
    %13 = tosa.transpose %12, %4 : (tensor<1x8x8x64xf32>, tensor<4xi32>) -> tensor<1x64x8x8xf32>
    %14 = tosa.add %13, %arg0 : (tensor<1x64x8x8xf32>, tensor<1x64x8x8xf32>) -> tensor<1x64x8x8xf32>
    %15 = tosa.clamp %14 {max_fp = 3.40282347E+38 : f32, max_int = 2147483647 : i64, min_fp = 0.000000e+00 : f32, min_int = 0 : i64} : (tensor<1x64x8x8xf32>) -> tensor<1x64x8x8xf32>
    return %15 : tensor<1x64x8x8xf32>
  }
}

// AFFINE:      module attributes {torch.debug_module_name = "SimpleResNetBlock"} {
// AFFINE-NEXT:   memref.global "private" constant @__constant_64xf32 : memref<64xf32> = dense<0.000000e+00> {alignment = 64 : i64}
// AFFINE-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32> = dense<-0.0151730878> {alignment = 64 : i64}
// AFFINE-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32> = dense<0.0197670367> {alignment = 64 : i64}
// AFFINE-NEXT:   func.func @forward(%arg0: memref<1x64x8x8xf32>) -> memref<1x64x8x8xf32> {
// AFFINE-NEXT:     %cst = arith.constant 0.0197670367 : f32
// AFFINE-NEXT:     %cst_0 = arith.constant -0.0151730878 : f32
// AFFINE-NEXT:     %cst_1 = arith.constant 3.40282347E+38 : f32
// AFFINE-NEXT:     %cst_2 = arith.constant 0.000000e+00 : f32
// AFFINE-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 8 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 64 {
// AFFINE-NEXT:             %0 = affine.load %arg0[%arg1, %arg4, %arg2, %arg3] : memref<1x64x8x8xf32>
// AFFINE-NEXT:             affine.store %0, %alloc[%arg1, %arg2, %arg3, %arg4] : memref<1x8x8x64xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 10 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 10 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 64 {
// AFFINE-NEXT:             affine.store %cst_2, %alloc_3[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_4 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 8 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 64 {
// AFFINE-NEXT:             affine.store %cst_2, %alloc_4[%arg1, %arg2, %arg3, %arg4] : memref<1x8x8x64xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 8 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 64 {
// AFFINE-NEXT:             affine.for %arg5 = 0 to 3 {
// AFFINE-NEXT:               affine.for %arg6 = 0 to 3 {
// AFFINE-NEXT:                 affine.for %arg7 = 0 to 64 {
// AFFINE-NEXT:                   %0 = affine.load %alloc_3[%arg1, %arg2 + %arg5, %arg3 + %arg6, %arg7] : memref<1x10x10x64xf32>
// AFFINE-NEXT:                   %1 = affine.load %alloc_4[%arg1, %arg2, %arg3, %arg4] : memref<1x8x8x64xf32>
// AFFINE-NEXT:                   %2 = arith.mulf %0, %cst_0 : f32
// AFFINE-NEXT:                   %3 = arith.addf %1, %2 : f32
// AFFINE-NEXT:                   affine.store %3, %alloc_4[%arg1, %arg2, %arg3, %arg4] : memref<1x8x8x64xf32>
// AFFINE-NEXT:                 }
// AFFINE-NEXT:               }
// AFFINE-NEXT:             }
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_5 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 64 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 8 {
// AFFINE-NEXT:             %0 = affine.load %alloc_4[%arg1, %arg3, %arg4, %arg2] : memref<1x8x8x64xf32>
// AFFINE-NEXT:             affine.store %0, %alloc_5[%arg1, %arg2, %arg3, %arg4] : memref<1x64x8x8xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_6 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 64 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 8 {
// AFFINE-NEXT:             %0 = affine.load %alloc_5[%arg1, %arg2, %arg3, %arg4] : memref<1x64x8x8xf32>
// AFFINE-NEXT:             %1 = arith.minimumf %0, %cst_1 : f32
// AFFINE-NEXT:             %2 = arith.maximumf %1, %cst_2 : f32
// AFFINE-NEXT:             affine.store %2, %alloc_6[%arg1, %arg2, %arg3, %arg4] : memref<1x64x8x8xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_7 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 8 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 64 {
// AFFINE-NEXT:             %0 = affine.load %alloc_6[%arg1, %arg4, %arg2, %arg3] : memref<1x64x8x8xf32>
// AFFINE-NEXT:             affine.store %0, %alloc_7[%arg1, %arg2, %arg3, %arg4] : memref<1x8x8x64xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_8 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 10 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 10 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 64 {
// AFFINE-NEXT:             affine.store %cst_2, %alloc_8[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_9 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 8 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 64 {
// AFFINE-NEXT:             affine.store %cst_2, %alloc_9[%arg1, %arg2, %arg3, %arg4] : memref<1x8x8x64xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 8 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 64 {
// AFFINE-NEXT:             affine.for %arg5 = 0 to 3 {
// AFFINE-NEXT:               affine.for %arg6 = 0 to 3 {
// AFFINE-NEXT:                 affine.for %arg7 = 0 to 64 {
// AFFINE-NEXT:                   %0 = affine.load %alloc_8[%arg1, %arg2 + %arg5, %arg3 + %arg6, %arg7] : memref<1x10x10x64xf32>
// AFFINE-NEXT:                   %1 = affine.load %alloc_9[%arg1, %arg2, %arg3, %arg4] : memref<1x8x8x64xf32>
// AFFINE-NEXT:                   %2 = arith.mulf %0, %cst : f32
// AFFINE-NEXT:                   %3 = arith.addf %1, %2 : f32
// AFFINE-NEXT:                   affine.store %3, %alloc_9[%arg1, %arg2, %arg3, %arg4] : memref<1x8x8x64xf32>
// AFFINE-NEXT:                 }
// AFFINE-NEXT:               }
// AFFINE-NEXT:             }
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_10 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 64 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 8 {
// AFFINE-NEXT:             %0 = affine.load %alloc_9[%arg1, %arg3, %arg4, %arg2] : memref<1x8x8x64xf32>
// AFFINE-NEXT:             affine.store %0, %alloc_10[%arg1, %arg2, %arg3, %arg4] : memref<1x64x8x8xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_11 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 64 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 8 {
// AFFINE-NEXT:             %0 = affine.load %alloc_10[%arg1, %arg2, %arg3, %arg4] : memref<1x64x8x8xf32>
// AFFINE-NEXT:             %1 = affine.load %arg0[%arg1, %arg2, %arg3, %arg4] : memref<1x64x8x8xf32>
// AFFINE-NEXT:             %2 = arith.addf %0, %1 : f32
// AFFINE-NEXT:             affine.store %2, %alloc_11[%arg1, %arg2, %arg3, %arg4] : memref<1x64x8x8xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     %alloc_12 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// AFFINE-NEXT:     affine.for %arg1 = 0 to 1 {
// AFFINE-NEXT:       affine.for %arg2 = 0 to 64 {
// AFFINE-NEXT:         affine.for %arg3 = 0 to 8 {
// AFFINE-NEXT:           affine.for %arg4 = 0 to 8 {
// AFFINE-NEXT:             %0 = affine.load %alloc_11[%arg1, %arg2, %arg3, %arg4] : memref<1x64x8x8xf32>
// AFFINE-NEXT:             %1 = arith.minimumf %0, %cst_1 : f32
// AFFINE-NEXT:             %2 = arith.maximumf %1, %cst_2 : f32
// AFFINE-NEXT:             affine.store %2, %alloc_12[%arg1, %arg2, %arg3, %arg4] : memref<1x64x8x8xf32>
// AFFINE-NEXT:           }
// AFFINE-NEXT:         }
// AFFINE-NEXT:       }
// AFFINE-NEXT:     }
// AFFINE-NEXT:     return %alloc_12 : memref<1x64x8x8xf32>
// AFFINE-NEXT:   }
// AFFINE-NEXT: }

// KERNEL:      module attributes {torch.debug_module_name = "SimpleResNetBlock"} {
// KERNEL-NEXT:   memref.global "private" constant @__constant_64xf32 : memref<64xf32> = dense<0.000000e+00> {alignment = 64 : i64}
// KERNEL-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32> = dense<-0.0151730878> {alignment = 64 : i64}
// KERNEL-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32> = dense<0.0197670367> {alignment = 64 : i64}
// KERNEL-NEXT:   func.func @forward(%arg0: memref<1x64x8x8xf32>) -> memref<1x64x8x8xf32> {
// KERNEL-NEXT:     %cst = arith.constant 0.0197670367 : f32
// KERNEL-NEXT:     %cst_0 = arith.constant -0.0151730878 : f32
// KERNEL-NEXT:     %cst_1 = arith.constant 3.40282347E+38 : f32
// KERNEL-NEXT:     %cst_2 = arith.constant 0.000000e+00 : f32
// KERNEL-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// KERNEL-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<1x64x8x8xf32>) outs(%alloc : memref<1x8x8x64xf32>) {dlp_replicable = true} : (memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: memref<1x8x8x64xf32>):
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2 : memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) {
// KERNEL-NEXT:       ^bb0(%arg3: memref<1x64x8x8xf32>, %arg4: memref<1x8x8x64xf32>):
// KERNEL-NEXT:         %c64_13 = arith.constant 64 : index
// KERNEL-NEXT:         %c8_14 = arith.constant 8 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c8_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c8_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c64_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         %8 = memref.load %arg3[%4, %7, %5, %6] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         memref.store %8, %arg4[%4, %5, %6, %7] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// KERNEL-NEXT:     taskflow.task @Task_1 ins(%cst_2 : f32) outs(%alloc_3 : memref<1x10x10x64xf32>) {dlp_replicable = true} : (f32, memref<1x10x10x64xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: f32, %arg2: memref<1x10x10x64xf32>):
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c10 = arith.constant 10 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c10 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c10 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2 : f32, memref<1x10x10x64xf32>) {
// KERNEL-NEXT:       ^bb0(%arg3: f32, %arg4: memref<1x10x10x64xf32>):
// KERNEL-NEXT:         %c64_13 = arith.constant 64 : index
// KERNEL-NEXT:         %c10_14 = arith.constant 10 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c10_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c10_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c64_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         memref.store %arg3, %arg4[%4, %5, %6, %7] : memref<1x10x10x64xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_4 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// KERNEL-NEXT:     taskflow.task @Task_2 ins(%cst_2 : f32) outs(%alloc_4 : memref<1x8x8x64xf32>) {dlp_replicable = true} : (f32, memref<1x8x8x64xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: f32, %arg2: memref<1x8x8x64xf32>):
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2 : f32, memref<1x8x8x64xf32>) {
// KERNEL-NEXT:       ^bb0(%arg3: f32, %arg4: memref<1x8x8x64xf32>):
// KERNEL-NEXT:         %c64_13 = arith.constant 64 : index
// KERNEL-NEXT:         %c8_14 = arith.constant 8 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c8_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c8_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c64_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         memref.store %arg3, %arg4[%4, %5, %6, %7] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     taskflow.task @Task_3 ins(%alloc_3, %alloc_4, %cst_0 : memref<1x10x10x64xf32>, memref<1x8x8x64xf32>, f32) outs(%alloc_4 : memref<1x8x8x64xf32>) {dlp_replicable = true} : (memref<1x10x10x64xf32>, memref<1x8x8x64xf32>, f32, memref<1x8x8x64xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<1x8x8x64xf32>, %arg3: f32, %arg4: memref<1x8x8x64xf32>):
// KERNEL-NEXT:       %c3 = arith.constant 3 : index
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32} : index
// KERNEL-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c3 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 4 : i32} : index
// KERNEL-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c3 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 5 : i32} : index
// KERNEL-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 6 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg4, %arg3 : memref<1x10x10x64xf32>, memref<1x8x8x64xf32>, f32) {
// KERNEL-NEXT:       ^bb0(%arg5: memref<1x10x10x64xf32>, %arg6: memref<1x8x8x64xf32>, %arg7: f32):
// KERNEL-NEXT:         %c3_13 = arith.constant 3 : index
// KERNEL-NEXT:         %c64_14 = arith.constant 64 : index
// KERNEL-NEXT:         %c8_15 = arith.constant 8 : index
// KERNEL-NEXT:         %c0_16 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_17 = arith.constant 1 : index
// KERNEL-NEXT:         %7 = neura.counter from %c0_16 : index to %c1_17 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %8 = neura.counter from %c0_16 : index to %c8_15 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %9 = neura.counter from %c0_16 : index to %c8_15 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %10 = neura.counter from %c0_16 : index to %c64_14 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         %11 = neura.counter from %c0_16 : index to %c3_13 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 4 : i32} -> index
// KERNEL-NEXT:         %12 = neura.counter from %c0_16 : index to %c3_13 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 5 : i32} -> index
// KERNEL-NEXT:         %13 = neura.counter from %c0_16 : index to %c64_14 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 6 : i32} -> index
// KERNEL-NEXT:         %14 = arith.addi %8, %11 : index
// KERNEL-NEXT:         %15 = arith.addi %9, %12 : index
// KERNEL-NEXT:         %16 = memref.load %arg5[%7, %14, %15, %13] : memref<1x10x10x64xf32>
// KERNEL-NEXT:         %17 = memref.load %arg6[%7, %8, %9, %10] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         %18 = arith.mulf %16, %arg7 : f32
// KERNEL-NEXT:         %19 = arith.addf %17, %18 : f32
// KERNEL-NEXT:         memref.store %19, %arg6[%7, %8, %9, %10] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_5 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// KERNEL-NEXT:     taskflow.task @Task_4 ins(%alloc_4 : memref<1x8x8x64xf32>) outs(%alloc_5 : memref<1x64x8x8xf32>) {dlp_replicable = true} : (memref<1x8x8x64xf32>, memref<1x64x8x8xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: memref<1x64x8x8xf32>):
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2 : memref<1x8x8x64xf32>, memref<1x64x8x8xf32>) {
// KERNEL-NEXT:       ^bb0(%arg3: memref<1x8x8x64xf32>, %arg4: memref<1x64x8x8xf32>):
// KERNEL-NEXT:         %c8_13 = arith.constant 8 : index
// KERNEL-NEXT:         %c64_14 = arith.constant 64 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c64_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         %8 = memref.load %arg3[%4, %6, %7, %5] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         memref.store %8, %arg4[%4, %5, %6, %7] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_6 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// KERNEL-NEXT:     taskflow.task @Task_5 ins(%alloc_5, %cst_1, %cst_2 : memref<1x64x8x8xf32>, f32, f32) outs(%alloc_6 : memref<1x64x8x8xf32>) {dlp_replicable = true} : (memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: f32, %arg3: f32, %arg4: memref<1x64x8x8xf32>):
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2, %arg3, %arg4 : memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) {
// KERNEL-NEXT:       ^bb0(%arg5: memref<1x64x8x8xf32>, %arg6: f32, %arg7: f32, %arg8: memref<1x64x8x8xf32>):
// KERNEL-NEXT:         %c8_13 = arith.constant 8 : index
// KERNEL-NEXT:         %c64_14 = arith.constant 64 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c64_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         %8 = memref.load %arg5[%4, %5, %6, %7] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         %9 = arith.minimumf %8, %arg6 : f32
// KERNEL-NEXT:         %10 = arith.maximumf %9, %arg7 : f32
// KERNEL-NEXT:         memref.store %10, %arg8[%4, %5, %6, %7] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_7 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// KERNEL-NEXT:     taskflow.task @Task_6 ins(%alloc_6 : memref<1x64x8x8xf32>) outs(%alloc_7 : memref<1x8x8x64xf32>) {dlp_replicable = true} : (memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: memref<1x8x8x64xf32>):
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2 : memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) {
// KERNEL-NEXT:       ^bb0(%arg3: memref<1x64x8x8xf32>, %arg4: memref<1x8x8x64xf32>):
// KERNEL-NEXT:         %c64_13 = arith.constant 64 : index
// KERNEL-NEXT:         %c8_14 = arith.constant 8 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c8_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c8_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c64_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         %8 = memref.load %arg3[%4, %7, %5, %6] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         memref.store %8, %arg4[%4, %5, %6, %7] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_8 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// KERNEL-NEXT:     taskflow.task @Task_7 ins(%cst_2 : f32) outs(%alloc_8 : memref<1x10x10x64xf32>) {dlp_replicable = true} : (f32, memref<1x10x10x64xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: f32, %arg2: memref<1x10x10x64xf32>):
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c10 = arith.constant 10 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c10 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c10 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2 : f32, memref<1x10x10x64xf32>) {
// KERNEL-NEXT:       ^bb0(%arg3: f32, %arg4: memref<1x10x10x64xf32>):
// KERNEL-NEXT:         %c64_13 = arith.constant 64 : index
// KERNEL-NEXT:         %c10_14 = arith.constant 10 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c10_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c10_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c64_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         memref.store %arg3, %arg4[%4, %5, %6, %7] : memref<1x10x10x64xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_9 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// KERNEL-NEXT:     taskflow.task @Task_8 ins(%cst_2 : f32) outs(%alloc_9 : memref<1x8x8x64xf32>) {dlp_replicable = true} : (f32, memref<1x8x8x64xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: f32, %arg2: memref<1x8x8x64xf32>):
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2 : f32, memref<1x8x8x64xf32>) {
// KERNEL-NEXT:       ^bb0(%arg3: f32, %arg4: memref<1x8x8x64xf32>):
// KERNEL-NEXT:         %c64_13 = arith.constant 64 : index
// KERNEL-NEXT:         %c8_14 = arith.constant 8 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c8_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c8_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c64_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         memref.store %arg3, %arg4[%4, %5, %6, %7] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     taskflow.task @Task_9 ins(%alloc_8, %alloc_9, %cst : memref<1x10x10x64xf32>, memref<1x8x8x64xf32>, f32) outs(%alloc_9 : memref<1x8x8x64xf32>) {dlp_replicable = true} : (memref<1x10x10x64xf32>, memref<1x8x8x64xf32>, f32, memref<1x8x8x64xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<1x8x8x64xf32>, %arg3: f32, %arg4: memref<1x8x8x64xf32>):
// KERNEL-NEXT:       %c3 = arith.constant 3 : index
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32} : index
// KERNEL-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c3 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 4 : i32} : index
// KERNEL-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c3 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 5 : i32} : index
// KERNEL-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 6 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg4, %arg3 : memref<1x10x10x64xf32>, memref<1x8x8x64xf32>, f32) {
// KERNEL-NEXT:       ^bb0(%arg5: memref<1x10x10x64xf32>, %arg6: memref<1x8x8x64xf32>, %arg7: f32):
// KERNEL-NEXT:         %c3_13 = arith.constant 3 : index
// KERNEL-NEXT:         %c64_14 = arith.constant 64 : index
// KERNEL-NEXT:         %c8_15 = arith.constant 8 : index
// KERNEL-NEXT:         %c0_16 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_17 = arith.constant 1 : index
// KERNEL-NEXT:         %7 = neura.counter from %c0_16 : index to %c1_17 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %8 = neura.counter from %c0_16 : index to %c8_15 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %9 = neura.counter from %c0_16 : index to %c8_15 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %10 = neura.counter from %c0_16 : index to %c64_14 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         %11 = neura.counter from %c0_16 : index to %c3_13 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 4 : i32} -> index
// KERNEL-NEXT:         %12 = neura.counter from %c0_16 : index to %c3_13 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 5 : i32} -> index
// KERNEL-NEXT:         %13 = neura.counter from %c0_16 : index to %c64_14 : index step %c1_17 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 6 : i32} -> index
// KERNEL-NEXT:         %14 = arith.addi %8, %11 : index
// KERNEL-NEXT:         %15 = arith.addi %9, %12 : index
// KERNEL-NEXT:         %16 = memref.load %arg5[%7, %14, %15, %13] : memref<1x10x10x64xf32>
// KERNEL-NEXT:         %17 = memref.load %arg6[%7, %8, %9, %10] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         %18 = arith.mulf %16, %arg7 : f32
// KERNEL-NEXT:         %19 = arith.addf %17, %18 : f32
// KERNEL-NEXT:         memref.store %19, %arg6[%7, %8, %9, %10] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_10 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// KERNEL-NEXT:     taskflow.task @Task_10 ins(%alloc_9 : memref<1x8x8x64xf32>) outs(%alloc_10 : memref<1x64x8x8xf32>) {dlp_replicable = true} : (memref<1x8x8x64xf32>, memref<1x64x8x8xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: memref<1x64x8x8xf32>):
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2 : memref<1x8x8x64xf32>, memref<1x64x8x8xf32>) {
// KERNEL-NEXT:       ^bb0(%arg3: memref<1x8x8x64xf32>, %arg4: memref<1x64x8x8xf32>):
// KERNEL-NEXT:         %c8_13 = arith.constant 8 : index
// KERNEL-NEXT:         %c64_14 = arith.constant 64 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c64_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         %8 = memref.load %arg3[%4, %6, %7, %5] : memref<1x8x8x64xf32>
// KERNEL-NEXT:         memref.store %8, %arg4[%4, %5, %6, %7] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_11 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// KERNEL-NEXT:     taskflow.task @Task_11 ins(%alloc_10, %arg0 : memref<1x64x8x8xf32>, memref<1x64x8x8xf32>) outs(%alloc_11 : memref<1x64x8x8xf32>) {dlp_replicable = true} : (memref<1x64x8x8xf32>, memref<1x64x8x8xf32>, memref<1x64x8x8xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: memref<1x64x8x8xf32>, %arg3: memref<1x64x8x8xf32>):
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2, %arg3 : memref<1x64x8x8xf32>, memref<1x64x8x8xf32>, memref<1x64x8x8xf32>) {
// KERNEL-NEXT:       ^bb0(%arg4: memref<1x64x8x8xf32>, %arg5: memref<1x64x8x8xf32>, %arg6: memref<1x64x8x8xf32>):
// KERNEL-NEXT:         %c8_13 = arith.constant 8 : index
// KERNEL-NEXT:         %c64_14 = arith.constant 64 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c64_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         %8 = memref.load %arg4[%4, %5, %6, %7] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         %9 = memref.load %arg5[%4, %5, %6, %7] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         %10 = arith.addf %8, %9 : f32
// KERNEL-NEXT:         memref.store %10, %arg6[%4, %5, %6, %7] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     %alloc_12 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// KERNEL-NEXT:     taskflow.task @Task_12 ins(%alloc_11, %cst_1, %cst_2 : memref<1x64x8x8xf32>, f32, f32) outs(%alloc_12 : memref<1x64x8x8xf32>) {dlp_replicable = true} : (memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) -> () {
// KERNEL-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: f32, %arg3: f32, %arg4: memref<1x64x8x8xf32>):
// KERNEL-NEXT:       %c8 = arith.constant 8 : index
// KERNEL-NEXT:       %c64 = arith.constant 64 : index
// KERNEL-NEXT:       %c0 = arith.constant 0 : index
// KERNEL-NEXT:       %c1 = arith.constant 1 : index
// KERNEL-NEXT:       %0 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// KERNEL-NEXT:       %1 = taskflow.counter parent(%0 : index) from %c0 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// KERNEL-NEXT:       %2 = taskflow.counter parent(%1 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// KERNEL-NEXT:       %3 = taskflow.counter parent(%2 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// KERNEL-NEXT:       neura.kernel inputs(%arg1, %arg2, %arg3, %arg4 : memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) {
// KERNEL-NEXT:       ^bb0(%arg5: memref<1x64x8x8xf32>, %arg6: f32, %arg7: f32, %arg8: memref<1x64x8x8xf32>):
// KERNEL-NEXT:         %c8_13 = arith.constant 8 : index
// KERNEL-NEXT:         %c64_14 = arith.constant 64 : index
// KERNEL-NEXT:         %c0_15 = arith.constant 0 : index
// KERNEL-NEXT:         %c1_16 = arith.constant 1 : index
// KERNEL-NEXT:         %4 = neura.counter from %c0_15 : index to %c1_16 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// KERNEL-NEXT:         %5 = neura.counter from %c0_15 : index to %c64_14 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// KERNEL-NEXT:         %6 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// KERNEL-NEXT:         %7 = neura.counter from %c0_15 : index to %c8_13 : index step %c1_16 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} -> index
// KERNEL-NEXT:         %8 = memref.load %arg5[%4, %5, %6, %7] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         %9 = arith.minimumf %8, %arg6 : f32
// KERNEL-NEXT:         %10 = arith.maximumf %9, %arg7 : f32
// KERNEL-NEXT:         memref.store %10, %arg8[%4, %5, %6, %7] : memref<1x64x8x8xf32>
// KERNEL-NEXT:         neura.yield
// KERNEL-NEXT:       }
// KERNEL-NEXT:       taskflow.yield
// KERNEL-NEXT:     }
// KERNEL-NEXT:     return %alloc_12 : memref<1x64x8x8xf32>
// KERNEL-NEXT:   }
// KERNEL-NEXT: }

// FUSED:      module attributes {torch.debug_module_name = "SimpleResNetBlock"} {
// FUSED-NEXT:   memref.global "private" constant @__constant_64xf32 : memref<64xf32> = dense<0.000000e+00> {alignment = 64 : i64}
// FUSED-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32> = dense<-0.0151730878> {alignment = 64 : i64}
// FUSED-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32> = dense<0.0197670367> {alignment = 64 : i64}
// FUSED-NEXT:   func.func @forward(%arg0: memref<1x64x8x8xf32>) -> memref<1x64x8x8xf32> {
// FUSED-NEXT:     %cst = arith.constant 3.40282347E+38 : f32
// FUSED-NEXT:     %cst_0 = arith.constant 0.000000e+00 : f32
// FUSED-NEXT:     %0 = memref.get_global @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32>
// FUSED-NEXT:     %1 = memref.get_global @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32>
// FUSED-NEXT:     %2 = memref.get_global @__constant_64xf32 : memref<64xf32>
// FUSED-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// FUSED-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<1x64x8x8xf32>) outs(%alloc : memref<1x8x8x64xf32>) : (memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) -> () {
// FUSED-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: memref<1x8x8x64xf32>):
// FUSED-NEXT:       affine.for %arg3 = 0 to 1 {
// FUSED-NEXT:         affine.for %arg4 = 0 to 8 {
// FUSED-NEXT:           affine.for %arg5 = 0 to 8 {
// FUSED-NEXT:             affine.for %arg6 = 0 to 64 {
// FUSED-NEXT:               %3 = affine.load %arg1[%arg3, %arg6, %arg4, %arg5] : memref<1x64x8x8xf32>
// FUSED-NEXT:               affine.store %3, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// FUSED-NEXT:             }
// FUSED-NEXT:           }
// FUSED-NEXT:         }
// FUSED-NEXT:       }
// FUSED-NEXT:       taskflow.yield
// FUSED-NEXT:     }
// FUSED-NEXT:     %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// FUSED-NEXT:     affine.for %arg1 = 0 to 1 {
// FUSED-NEXT:       affine.for %arg2 = 0 to 10 {
// FUSED-NEXT:         affine.for %arg3 = 0 to 10 {
// FUSED-NEXT:           affine.for %arg4 = 0 to 64 {
// FUSED-NEXT:             affine.store %cst_0, %alloc_1[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// FUSED-NEXT:           }
// FUSED-NEXT:         }
// FUSED-NEXT:       }
// FUSED-NEXT:     }
// FUSED-NEXT:     %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// FUSED-NEXT:     taskflow.task @Task_1 ins(%2 : memref<64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// FUSED-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// FUSED-NEXT:       affine.for %arg3 = 0 to 1 {
// FUSED-NEXT:         affine.for %arg4 = 0 to 8 {
// FUSED-NEXT:           affine.for %arg5 = 0 to 8 {
// FUSED-NEXT:             affine.for %arg6 = 0 to 64 {
// FUSED-NEXT:               %3 = affine.load %arg1[%arg6] : memref<64xf32>
// FUSED-NEXT:               affine.store %3, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// FUSED-NEXT:             }
// FUSED-NEXT:           }
// FUSED-NEXT:         }
// FUSED-NEXT:       }
// FUSED-NEXT:       taskflow.yield
// FUSED-NEXT:     }
// FUSED-NEXT:     taskflow.task @Task_2 ins(%alloc_1, %1, %alloc_2 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// FUSED-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// FUSED-NEXT:       affine.for %arg5 = 0 to 1 {
// FUSED-NEXT:         affine.for %arg6 = 0 to 8 {
// FUSED-NEXT:           affine.for %arg7 = 0 to 8 {
// FUSED-NEXT:             affine.for %arg8 = 0 to 64 {
// FUSED-NEXT:               affine.for %arg9 = 0 to 3 {
// FUSED-NEXT:                 affine.for %arg10 = 0 to 3 {
// FUSED-NEXT:                   affine.for %arg11 = 0 to 64 {
// FUSED-NEXT:                     %3 = affine.load %arg1[%arg5, %arg6 + %arg9, %arg7 + %arg10, %arg11] : memref<1x10x10x64xf32>
// FUSED-NEXT:                     %4 = affine.load %arg2[%arg8, %arg9, %arg10, %arg11] : memref<64x3x3x64xf32>
// FUSED-NEXT:                     %5 = affine.load %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// FUSED-NEXT:                     %6 = arith.mulf %3, %4 : f32
// FUSED-NEXT:                     %7 = arith.addf %5, %6 : f32
// FUSED-NEXT:                     affine.store %7, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// FUSED-NEXT:                   }
// FUSED-NEXT:                 }
// FUSED-NEXT:               }
// FUSED-NEXT:             }
// FUSED-NEXT:           }
// FUSED-NEXT:         }
// FUSED-NEXT:       }
// FUSED-NEXT:       taskflow.yield
// FUSED-NEXT:     }
// FUSED-NEXT:     %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// FUSED-NEXT:     taskflow.task @Task_3_Task_4_fused_Task_5_fused ins(%alloc_2, %cst, %cst_0 : memref<1x8x8x64xf32>, f32, f32) outs(%alloc_3 : memref<1x8x8x64xf32>) : (memref<1x8x8x64xf32>, f32, f32, memref<1x8x8x64xf32>) -> () {
// FUSED-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: f32, %arg3: f32, %arg4: memref<1x8x8x64xf32>):
// FUSED-NEXT:       affine.for %arg5 = 0 to 1 {
// FUSED-NEXT:         affine.for %arg6 = 0 to 8 {
// FUSED-NEXT:           affine.for %arg7 = 0 to 8 {
// FUSED-NEXT:             affine.for %arg8 = 0 to 64 {
// FUSED-NEXT:               %3 = affine.load %arg1[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// FUSED-NEXT:               %4 = arith.minimumf %3, %arg2 : f32
// FUSED-NEXT:               %5 = arith.maximumf %4, %arg3 : f32
// FUSED-NEXT:               affine.store %5, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// FUSED-NEXT:             }
// FUSED-NEXT:           }
// FUSED-NEXT:         }
// FUSED-NEXT:       }
// FUSED-NEXT:       taskflow.yield
// FUSED-NEXT:     }
// FUSED-NEXT:     %alloc_4 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// FUSED-NEXT:     affine.for %arg1 = 0 to 1 {
// FUSED-NEXT:       affine.for %arg2 = 0 to 10 {
// FUSED-NEXT:         affine.for %arg3 = 0 to 10 {
// FUSED-NEXT:           affine.for %arg4 = 0 to 64 {
// FUSED-NEXT:             affine.store %cst_0, %alloc_4[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// FUSED-NEXT:           }
// FUSED-NEXT:         }
// FUSED-NEXT:       }
// FUSED-NEXT:     }
// FUSED-NEXT:     %alloc_5 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// FUSED-NEXT:     taskflow.task @Task_6 ins(%2 : memref<64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// FUSED-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// FUSED-NEXT:       affine.for %arg3 = 0 to 1 {
// FUSED-NEXT:         affine.for %arg4 = 0 to 8 {
// FUSED-NEXT:           affine.for %arg5 = 0 to 8 {
// FUSED-NEXT:             affine.for %arg6 = 0 to 64 {
// FUSED-NEXT:               %3 = affine.load %arg1[%arg6] : memref<64xf32>
// FUSED-NEXT:               affine.store %3, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// FUSED-NEXT:             }
// FUSED-NEXT:           }
// FUSED-NEXT:         }
// FUSED-NEXT:       }
// FUSED-NEXT:       taskflow.yield
// FUSED-NEXT:     }
// FUSED-NEXT:     taskflow.task @Task_7 ins(%alloc_4, %0, %alloc_5 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// FUSED-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// FUSED-NEXT:       affine.for %arg5 = 0 to 1 {
// FUSED-NEXT:         affine.for %arg6 = 0 to 8 {
// FUSED-NEXT:           affine.for %arg7 = 0 to 8 {
// FUSED-NEXT:             affine.for %arg8 = 0 to 64 {
// FUSED-NEXT:               affine.for %arg9 = 0 to 3 {
// FUSED-NEXT:                 affine.for %arg10 = 0 to 3 {
// FUSED-NEXT:                   affine.for %arg11 = 0 to 64 {
// FUSED-NEXT:                     %3 = affine.load %arg1[%arg5, %arg6 + %arg9, %arg7 + %arg10, %arg11] : memref<1x10x10x64xf32>
// FUSED-NEXT:                     %4 = affine.load %arg2[%arg8, %arg9, %arg10, %arg11] : memref<64x3x3x64xf32>
// FUSED-NEXT:                     %5 = affine.load %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// FUSED-NEXT:                     %6 = arith.mulf %3, %4 : f32
// FUSED-NEXT:                     %7 = arith.addf %5, %6 : f32
// FUSED-NEXT:                     affine.store %7, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// FUSED-NEXT:                   }
// FUSED-NEXT:                 }
// FUSED-NEXT:               }
// FUSED-NEXT:             }
// FUSED-NEXT:           }
// FUSED-NEXT:         }
// FUSED-NEXT:       }
// FUSED-NEXT:       taskflow.yield
// FUSED-NEXT:     }
// FUSED-NEXT:     %alloc_6 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// FUSED-NEXT:     taskflow.task @Task_8_Task_9_fused_Task_10_fused ins(%alloc_5, %arg0, %cst, %cst_0 : memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32) outs(%alloc_6 : memref<1x64x8x8xf32>) : (memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) -> () {
// FUSED-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: memref<1x64x8x8xf32>, %arg3: f32, %arg4: f32, %arg5: memref<1x64x8x8xf32>):
// FUSED-NEXT:       affine.for %arg6 = 0 to 1 {
// FUSED-NEXT:         affine.for %arg7 = 0 to 64 {
// FUSED-NEXT:           affine.for %arg8 = 0 to 8 {
// FUSED-NEXT:             affine.for %arg9 = 0 to 8 {
// FUSED-NEXT:               %3 = affine.load %arg1[%arg6, %arg8, %arg9, %arg7] : memref<1x8x8x64xf32>
// FUSED-NEXT:               %4 = affine.load %arg2[%arg6, %arg7, %arg8, %arg9] : memref<1x64x8x8xf32>
// FUSED-NEXT:               %5 = arith.addf %3, %4 : f32
// FUSED-NEXT:               %6 = arith.minimumf %5, %arg3 : f32
// FUSED-NEXT:               %7 = arith.maximumf %6, %arg4 : f32
// FUSED-NEXT:               affine.store %7, %arg5[%arg6, %arg7, %arg8, %arg9] : memref<1x64x8x8xf32>
// FUSED-NEXT:             }
// FUSED-NEXT:           }
// FUSED-NEXT:         }
// FUSED-NEXT:       }
// FUSED-NEXT:       taskflow.yield
// FUSED-NEXT:     }
// FUSED-NEXT:     return %alloc_6 : memref<1x64x8x8xf32>
// FUSED-NEXT:   }
// FUSED-NEXT: }

// MAP-SPATIAL-TEMPORAL-4x4:      module attributes {torch.debug_module_name = "SimpleResNetBlock"} {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:   memref.global "private" constant @__constant_64xf32 : memref<64xf32> = dense<0.000000e+00> {alignment = 64 : i64}
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32> = dense<-0.0151730878> {alignment = 64 : i64}
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32> = dense<0.0197670367> {alignment = 64 : i64}
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:   func.func @forward(%arg0: memref<1x64x8x8xf32>) -> memref<1x64x8x8xf32> {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %cst = arith.constant 3.40282347E+38 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %cst_0 = arith.constant 0.000000e+00 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %0 = memref.get_global @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %1 = memref.get_global @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %2 = memref.get_global @__constant_64xf32 : memref<64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<1x64x8x8xf32>) outs(%alloc : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 3 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 3 : i32, row = 1 : i32}], write_sram_locations = [{col = 3 : i32, row = 0 : i32}]}} : (memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %7 = memref.load %arg1[%arg3, %arg6, %arg4, %arg5] : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         memref.store %7, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     affine.for %arg1 = 0 to 1 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       affine.for %arg2 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         affine.for %arg3 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           affine.for %arg4 = 0 to 64 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:             affine.store %cst_0, %alloc_1[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     taskflow.task @Task_1 ins(%2 : memref<64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 1 : i32}]}} : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %7 = memref.load %arg1[%arg6] : memref<64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         memref.store %7, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     taskflow.task @Task_2 ins(%alloc_1, %1, %alloc_2 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 1 : i32}], read_sram_locations = [{col = 0 : i32, row = 1 : i32}, {col = 0 : i32, row = 1 : i32}, {col = 0 : i32, row = 1 : i32}], write_sram_locations = [{col = 0 : i32, row = 1 : i32}]}} : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c3 = arith.constant 3 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %7 = taskflow.counter parent(%6 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %8 = taskflow.counter parent(%7 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %9 = taskflow.counter parent(%8 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6, %7, %8, %9) <{operandSegmentSizes = array<i32: 7, 0>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index, %arg9: index, %arg10: index, %arg11: index):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %10 = arith.addi %arg6, %arg9 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %11 = arith.addi %arg7, %arg10 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %12 = memref.load %arg1[%arg5, %10, %11, %arg11] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %13 = memref.load %arg2[%arg8, %arg9, %arg10, %arg11] : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %14 = memref.load %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %15 = arith.mulf %12, %13 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %16 = arith.addf %14, %15 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         memref.store %16, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index, index, index, index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     taskflow.task @Task_3_Task_4_fused_Task_5_fused ins(%alloc_2, %cst, %cst_0 : memref<1x8x8x64xf32>, f32, f32) outs(%alloc_3 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 0 : i32, row = 1 : i32}], read_sram_locations = [{col = 0 : i32, row = 1 : i32}], write_sram_locations = [{col = 1 : i32, row = 1 : i32}]}} : (memref<1x8x8x64xf32>, f32, f32, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: f32, %arg3: f32, %arg4: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %7 = memref.load %arg1[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %8 = arith.minimumf %7, %arg2 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %9 = arith.maximumf %8, %arg3 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         memref.store %9, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %alloc_4 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     affine.for %arg1 = 0 to 1 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       affine.for %arg2 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         affine.for %arg3 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           affine.for %arg4 = 0 to 64 {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:             affine.store %cst_0, %alloc_4[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:           }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %alloc_5 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     taskflow.task @Task_6 ins(%2 : memref<64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 2 : i32, row = 0 : i32}]}} : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %7 = memref.load %arg1[%arg6] : memref<64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         memref.store %7, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     taskflow.task @Task_7 ins(%alloc_4, %0, %alloc_5 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 2 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 2 : i32, row = 0 : i32}, {col = 2 : i32, row = 0 : i32}, {col = 2 : i32, row = 0 : i32}], write_sram_locations = [{col = 2 : i32, row = 0 : i32}]}} : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c3 = arith.constant 3 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %7 = taskflow.counter parent(%6 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %8 = taskflow.counter parent(%7 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %9 = taskflow.counter parent(%8 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6, %7, %8, %9) <{operandSegmentSizes = array<i32: 7, 0>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index, %arg9: index, %arg10: index, %arg11: index):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %10 = arith.addi %arg6, %arg9 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %11 = arith.addi %arg7, %arg10 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %12 = memref.load %arg1[%arg5, %10, %11, %arg11] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %13 = memref.load %arg2[%arg8, %arg9, %arg10, %arg11] : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %14 = memref.load %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %15 = arith.mulf %12, %13 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %16 = arith.addf %14, %15 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         memref.store %16, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index, index, index, index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     %alloc_6 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     taskflow.task @Task_8_Task_9_fused_Task_10_fused ins(%alloc_5, %arg0, %cst, %cst_0 : memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32) outs(%alloc_6 : memref<1x64x8x8xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 2 : i32, context_id = 0 : i32, row = 1 : i32}], read_sram_locations = [{col = 2 : i32, row = 0 : i32}, {col = 3 : i32, row = 1 : i32}], write_sram_locations = [{col = 2 : i32, row = 1 : i32}]}} : (memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: memref<1x64x8x8xf32>, %arg3: f32, %arg4: f32, %arg5: memref<1x64x8x8xf32>):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       ^bb0(%arg6: index, %arg7: index, %arg8: index, %arg9: index):
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %7 = memref.load %arg1[%arg6, %arg8, %arg9, %arg7] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %8 = memref.load %arg2[%arg6, %arg7, %arg8, %arg9] : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %9 = arith.addf %7, %8 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %10 = arith.minimumf %9, %arg3 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         %11 = arith.maximumf %10, %arg4 : f32
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         memref.store %11, %arg5[%arg6, %arg7, %arg8, %arg9] : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:     return %alloc_6 : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-4x4-NEXT:   }
// MAP-SPATIAL-TEMPORAL-4x4-NEXT: }

// MAP-SPATIAL-TEMPORAL-1x1:      module attributes {torch.debug_module_name = "SimpleResNetBlock"} {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:   memref.global "private" constant @__constant_64xf32 : memref<64xf32> = dense<0.000000e+00> {alignment = 64 : i64}
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32> = dense<-0.0151730878> {alignment = 64 : i64}
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32> = dense<0.0197670367> {alignment = 64 : i64}
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:   func.func @forward(%arg0: memref<1x64x8x8xf32>) -> memref<1x64x8x8xf32> {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %cst = arith.constant 3.40282347E+38 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %cst_0 = arith.constant 0.000000e+00 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %0 = memref.get_global @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %1 = memref.get_global @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %2 = memref.get_global @__constant_64xf32 : memref<64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<1x64x8x8xf32>) outs(%alloc : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 4 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %7 = memref.load %arg1[%arg3, %arg6, %arg4, %arg5] : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         memref.store %7, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     affine.for %arg1 = 0 to 1 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       affine.for %arg2 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         affine.for %arg3 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           affine.for %arg4 = 0 to 64 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:             affine.store %cst_0, %alloc_1[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     taskflow.task @Task_1 ins(%2 : memref<64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %7 = memref.load %arg1[%arg6] : memref<64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         memref.store %7, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     taskflow.task @Task_2 ins(%alloc_1, %1, %alloc_2 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 2 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}, {col = 0 : i32, row = 0 : i32}, {col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c3 = arith.constant 3 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %7 = taskflow.counter parent(%6 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %8 = taskflow.counter parent(%7 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %9 = taskflow.counter parent(%8 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6, %7, %8, %9) <{operandSegmentSizes = array<i32: 7, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index, %arg9: index, %arg10: index, %arg11: index):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %10 = arith.addi %arg6, %arg9 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %11 = arith.addi %arg7, %arg10 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %12 = memref.load %arg1[%arg5, %10, %11, %arg11] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %13 = memref.load %arg2[%arg8, %arg9, %arg10, %arg11] : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %14 = memref.load %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %15 = arith.mulf %12, %13 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %16 = arith.addf %14, %15 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         memref.store %16, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index, index, index, index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     taskflow.task @Task_3_Task_4_fused_Task_5_fused ins(%alloc_2, %cst, %cst_0 : memref<1x8x8x64xf32>, f32, f32) outs(%alloc_3 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 5 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<1x8x8x64xf32>, f32, f32, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: f32, %arg3: f32, %arg4: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %7 = memref.load %arg1[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %8 = arith.minimumf %7, %arg2 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %9 = arith.maximumf %8, %arg3 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         memref.store %9, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %alloc_4 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     affine.for %arg1 = 0 to 1 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       affine.for %arg2 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         affine.for %arg3 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           affine.for %arg4 = 0 to 64 {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:             affine.store %cst_0, %alloc_4[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:           }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %alloc_5 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     taskflow.task @Task_6 ins(%2 : memref<64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 1 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %7 = memref.load %arg1[%arg6] : memref<64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         memref.store %7, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     taskflow.task @Task_7 ins(%alloc_4, %0, %alloc_5 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 3 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}, {col = 0 : i32, row = 0 : i32}, {col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c3 = arith.constant 3 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %7 = taskflow.counter parent(%6 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %8 = taskflow.counter parent(%7 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %9 = taskflow.counter parent(%8 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6, %7, %8, %9) <{operandSegmentSizes = array<i32: 7, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index, %arg9: index, %arg10: index, %arg11: index):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %10 = arith.addi %arg6, %arg9 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %11 = arith.addi %arg7, %arg10 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %12 = memref.load %arg1[%arg5, %10, %11, %arg11] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %13 = memref.load %arg2[%arg8, %arg9, %arg10, %arg11] : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %14 = memref.load %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %15 = arith.mulf %12, %13 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %16 = arith.addf %14, %15 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         memref.store %16, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index, index, index, index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     %alloc_6 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     taskflow.task @Task_8_Task_9_fused_Task_10_fused ins(%alloc_5, %arg0, %cst, %cst_0 : memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32) outs(%alloc_6 : memref<1x64x8x8xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 6 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}, {col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: memref<1x64x8x8xf32>, %arg3: f32, %arg4: f32, %arg5: memref<1x64x8x8xf32>):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       ^bb0(%arg6: index, %arg7: index, %arg8: index, %arg9: index):
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %7 = memref.load %arg1[%arg6, %arg8, %arg9, %arg7] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %8 = memref.load %arg2[%arg6, %arg7, %arg8, %arg9] : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %9 = arith.addf %7, %8 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %10 = arith.minimumf %9, %arg3 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         %11 = arith.maximumf %10, %arg4 : f32
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         memref.store %11, %arg5[%arg6, %arg7, %arg8, %arg9] : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:     return %alloc_6 : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x1-NEXT:   }
// MAP-SPATIAL-TEMPORAL-1x1-NEXT: }

// MAP-SPATIAL-TEMPORAL-1x2:      module attributes {torch.debug_module_name = "SimpleResNetBlock"} {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:   memref.global "private" constant @__constant_64xf32 : memref<64xf32> = dense<0.000000e+00> {alignment = 64 : i64}
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32> = dense<-0.0151730878> {alignment = 64 : i64}
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32> = dense<0.0197670367> {alignment = 64 : i64}
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:   func.func @forward(%arg0: memref<1x64x8x8xf32>) -> memref<1x64x8x8xf32> {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %cst = arith.constant 3.40282347E+38 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %cst_0 = arith.constant 0.000000e+00 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %0 = memref.get_global @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %1 = memref.get_global @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %2 = memref.get_global @__constant_64xf32 : memref<64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<1x64x8x8xf32>) outs(%alloc : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 2 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %7 = memref.load %arg1[%arg3, %arg6, %arg4, %arg5] : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         memref.store %7, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     affine.for %arg1 = 0 to 1 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       affine.for %arg2 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         affine.for %arg3 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           affine.for %arg4 = 0 to 64 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:             affine.store %cst_0, %alloc_1[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     taskflow.task @Task_1 ins(%2 : memref<64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %7 = memref.load %arg1[%arg6] : memref<64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         memref.store %7, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     taskflow.task @Task_2 ins(%alloc_1, %1, %alloc_2 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 0 : i32, context_id = 1 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}, {col = 0 : i32, row = 0 : i32}, {col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 0 : i32, row = 0 : i32}]}} : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c3 = arith.constant 3 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %7 = taskflow.counter parent(%6 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %8 = taskflow.counter parent(%7 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %9 = taskflow.counter parent(%8 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6, %7, %8, %9) <{operandSegmentSizes = array<i32: 7, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index, %arg9: index, %arg10: index, %arg11: index):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %10 = arith.addi %arg6, %arg9 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %11 = arith.addi %arg7, %arg10 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %12 = memref.load %arg1[%arg5, %10, %11, %arg11] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %13 = memref.load %arg2[%arg8, %arg9, %arg10, %arg11] : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %14 = memref.load %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %15 = arith.mulf %12, %13 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %16 = arith.addf %14, %15 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         memref.store %16, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index, index, index, index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     taskflow.task @Task_3_Task_4_fused_Task_5_fused ins(%alloc_2, %cst, %cst_0 : memref<1x8x8x64xf32>, f32, f32) outs(%alloc_3 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 2 : i32, row = 0 : i32}], read_sram_locations = [{col = 0 : i32, row = 0 : i32}], write_sram_locations = [{col = 1 : i32, row = 0 : i32}]}} : (memref<1x8x8x64xf32>, f32, f32, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: f32, %arg3: f32, %arg4: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %7 = memref.load %arg1[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %8 = arith.minimumf %7, %arg2 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %9 = arith.maximumf %8, %arg3 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         memref.store %9, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %alloc_4 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     affine.for %arg1 = 0 to 1 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       affine.for %arg2 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         affine.for %arg3 = 0 to 10 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           affine.for %arg4 = 0 to 64 {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:             affine.store %cst_0, %alloc_4[%arg1, %arg2, %arg3, %arg4] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:           }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %alloc_5 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     taskflow.task @Task_6 ins(%2 : memref<64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 0 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 1 : i32, row = 0 : i32}]}} : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %7 = memref.load %arg1[%arg6] : memref<64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         memref.store %7, %arg2[%arg3, %arg4, %arg5, %arg6] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     taskflow.task @Task_7 ins(%alloc_4, %0, %alloc_5 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 1 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}, {col = 1 : i32, row = 0 : i32}, {col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 1 : i32, row = 0 : i32}]}} : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c3 = arith.constant 3 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %7 = taskflow.counter parent(%6 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %8 = taskflow.counter parent(%7 : index) from %c0 to %c3 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %9 = taskflow.counter parent(%8 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6, %7, %8, %9) <{operandSegmentSizes = array<i32: 7, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index, %arg9: index, %arg10: index, %arg11: index):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %10 = arith.addi %arg6, %arg9 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %11 = arith.addi %arg7, %arg10 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %12 = memref.load %arg1[%arg5, %10, %11, %arg11] : memref<1x10x10x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %13 = memref.load %arg2[%arg8, %arg9, %arg10, %arg11] : memref<64x3x3x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %14 = memref.load %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %15 = arith.mulf %12, %13 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %16 = arith.addf %14, %15 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         memref.store %16, %arg4[%arg5, %arg6, %arg7, %arg8] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index, index, index, index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     %alloc_6 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     taskflow.task @Task_8_Task_9_fused_Task_10_fused ins(%alloc_5, %arg0, %cst, %cst_0 : memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32) outs(%alloc_6 : memref<1x64x8x8xf32>) {profile_info = {duration = 1 : i32}, task_orchestration_info = {cgra_positions = [{col = 1 : i32, context_id = 3 : i32, row = 0 : i32}], read_sram_locations = [{col = 1 : i32, row = 0 : i32}, {col = 1 : i32, row = 0 : i32}], write_sram_locations = [{col = 1 : i32, row = 0 : i32}]}} : (memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) -> () {
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: memref<1x64x8x8xf32>, %arg3: f32, %arg4: f32, %arg5: memref<1x64x8x8xf32>):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c0 = arith.constant 0 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c1 = arith.constant 1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %3 = taskflow.counter from %c0 to %c1 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c64 = arith.constant 64 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %4 = taskflow.counter parent(%3 : index) from %c0 to %c64 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %c8 = arith.constant 8 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %5 = taskflow.counter parent(%4 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       %6 = taskflow.counter parent(%5 : index) from %c0 to %c8 step %c1 : index
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       "taskflow.hyperblock"(%3, %4, %5, %6) <{operandSegmentSizes = array<i32: 4, 0>}> ({
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       ^bb0(%arg6: index, %arg7: index, %arg8: index, %arg9: index):
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %7 = memref.load %arg1[%arg6, %arg8, %arg9, %arg7] : memref<1x8x8x64xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %8 = memref.load %arg2[%arg6, %arg7, %arg8, %arg9] : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %9 = arith.addf %7, %8 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %10 = arith.minimumf %9, %arg3 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         %11 = arith.maximumf %10, %arg4 : f32
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         memref.store %11, %arg5[%arg6, %arg7, %arg8, %arg9] : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:         taskflow.hyperblock.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       }) : (index, index, index, index) -> ()
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:       taskflow.yield
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:     return %alloc_6 : memref<1x64x8x8xf32>
// MAP-SPATIAL-TEMPORAL-1x2-NEXT:   }
// MAP-SPATIAL-TEMPORAL-1x2-NEXT: }

// RESOPT:      module attributes {torch.debug_module_name = "SimpleResNetBlock"} {
// RESOPT-NEXT:   memref.global "private" constant @__constant_64xf32 : memref<64xf32> = dense<0.000000e+00> {alignment = 64 : i64}
// RESOPT-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32> = dense<-0.0151730878> {alignment = 64 : i64}
// RESOPT-NEXT:   memref.global "private" constant @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32> = dense<0.0197670367> {alignment = 64 : i64}
// RESOPT-NEXT:   func.func @forward(%arg0: memref<1x64x8x8xf32>) -> memref<1x64x8x8xf32> {
// RESOPT-NEXT:     %c64 = arith.constant 64 : index
// RESOPT-NEXT:     %c10 = arith.constant 10 : index
// RESOPT-NEXT:     %c1 = arith.constant 1 : index
// RESOPT-NEXT:     %c0 = arith.constant 0 : index
// RESOPT-NEXT:     %cst = arith.constant 3.40282347E+38 : f32
// RESOPT-NEXT:     %cst_0 = arith.constant 0.000000e+00 : f32
// RESOPT-NEXT:     %0 = memref.get_global @__constant_64x3x3x64xf32 : memref<64x3x3x64xf32>
// RESOPT-NEXT:     %1 = memref.get_global @__constant_64x3x3x64xf32_0 : memref<64x3x3x64xf32>
// RESOPT-NEXT:     %2 = memref.get_global @__constant_64xf32 : memref<64xf32>
// RESOPT-NEXT:     %alloc = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// RESOPT-NEXT:     taskflow.task @Task_0 ins(%arg0 : memref<1x64x8x8xf32>) outs(%alloc : memref<1x8x8x64xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 3 : i32}, trip_count = 4096 : i32} : (memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) -> () {
// RESOPT-NEXT:     ^bb0(%arg1: memref<1x64x8x8xf32>, %arg2: memref<1x8x8x64xf32>):
// RESOPT-NEXT:       %c64_7 = arith.constant 64 : index
// RESOPT-NEXT:       %c8 = arith.constant 8 : index
// RESOPT-NEXT:       %c0_8 = arith.constant 0 : index
// RESOPT-NEXT:       %c1_9 = arith.constant 1 : index
// RESOPT-NEXT:       %51 = taskflow.counter from %c0_8 to %c1_9 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %52 = taskflow.counter parent(%51 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// RESOPT-NEXT:       %53 = taskflow.counter parent(%52 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// RESOPT-NEXT:       %54 = taskflow.counter parent(%53 : index) from %c0_8 to %c64_7 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// RESOPT-NEXT:       neura.kernel inputs(%arg1, %arg2 : memref<1x64x8x8xf32>, memref<1x8x8x64xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg3: !neura.data<memref<1x64x8x8xf32>, i1>, %arg4: !neura.data<memref<1x8x8x64xf32>, i1>):
// RESOPT-NEXT:         %55 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 1 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %56 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %57 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %58 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %59 = neura.load_indexed [%55, %58, %56, %57 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.store_indexed %59 to [%55, %56, %57, %58 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.yield {yield_type = "void"}
// RESOPT-NEXT:       }
// RESOPT-NEXT:       taskflow.yield
// RESOPT-NEXT:     }
// RESOPT-NEXT:     %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// RESOPT-NEXT:     %3 = builtin.unrealized_conversion_cast %c0 : index to i64
// RESOPT-NEXT:     llvm.br ^bb1(%3 : i64)
// RESOPT-NEXT:   ^bb1(%4: i64):  // 2 preds: ^bb0, ^bb11
// RESOPT-NEXT:     %5 = builtin.unrealized_conversion_cast %4 : i64 to index
// RESOPT-NEXT:     %6 = arith.cmpi slt, %5, %c1 : index
// RESOPT-NEXT:     llvm.cond_br %6, ^bb2, ^bb12
// RESOPT-NEXT:   ^bb2:  // pred: ^bb1
// RESOPT-NEXT:     %7 = builtin.unrealized_conversion_cast %c0 : index to i64
// RESOPT-NEXT:     llvm.br ^bb3(%7 : i64)
// RESOPT-NEXT:   ^bb3(%8: i64):  // 2 preds: ^bb2, ^bb10
// RESOPT-NEXT:     %9 = builtin.unrealized_conversion_cast %8 : i64 to index
// RESOPT-NEXT:     %10 = arith.cmpi slt, %9, %c10 : index
// RESOPT-NEXT:     llvm.cond_br %10, ^bb4, ^bb11
// RESOPT-NEXT:   ^bb4:  // pred: ^bb3
// RESOPT-NEXT:     %11 = builtin.unrealized_conversion_cast %c0 : index to i64
// RESOPT-NEXT:     llvm.br ^bb5(%11 : i64)
// RESOPT-NEXT:   ^bb5(%12: i64):  // 2 preds: ^bb4, ^bb9
// RESOPT-NEXT:     %13 = builtin.unrealized_conversion_cast %12 : i64 to index
// RESOPT-NEXT:     %14 = arith.cmpi slt, %13, %c10 : index
// RESOPT-NEXT:     llvm.cond_br %14, ^bb6, ^bb10
// RESOPT-NEXT:   ^bb6:  // pred: ^bb5
// RESOPT-NEXT:     %15 = builtin.unrealized_conversion_cast %c0 : index to i64
// RESOPT-NEXT:     llvm.br ^bb7(%15 : i64)
// RESOPT-NEXT:   ^bb7(%16: i64):  // 2 preds: ^bb6, ^bb8
// RESOPT-NEXT:     %17 = builtin.unrealized_conversion_cast %16 : i64 to index
// RESOPT-NEXT:     %18 = arith.cmpi slt, %17, %c64 : index
// RESOPT-NEXT:     llvm.cond_br %18, ^bb8, ^bb9
// RESOPT-NEXT:   ^bb8:  // pred: ^bb7
// RESOPT-NEXT:     memref.store %cst_0, %alloc_1[%5, %9, %13, %17] : memref<1x10x10x64xf32>
// RESOPT-NEXT:     %19 = arith.addi %17, %c1 : index
// RESOPT-NEXT:     %20 = builtin.unrealized_conversion_cast %19 : index to i64
// RESOPT-NEXT:     llvm.br ^bb7(%20 : i64)
// RESOPT-NEXT:   ^bb9:  // pred: ^bb7
// RESOPT-NEXT:     %21 = arith.addi %13, %c1 : index
// RESOPT-NEXT:     %22 = builtin.unrealized_conversion_cast %21 : index to i64
// RESOPT-NEXT:     llvm.br ^bb5(%22 : i64)
// RESOPT-NEXT:   ^bb10:  // pred: ^bb5
// RESOPT-NEXT:     %23 = arith.addi %9, %c1 : index
// RESOPT-NEXT:     %24 = builtin.unrealized_conversion_cast %23 : index to i64
// RESOPT-NEXT:     llvm.br ^bb3(%24 : i64)
// RESOPT-NEXT:   ^bb11:  // pred: ^bb3
// RESOPT-NEXT:     %25 = arith.addi %5, %c1 : index
// RESOPT-NEXT:     %26 = builtin.unrealized_conversion_cast %25 : index to i64
// RESOPT-NEXT:     llvm.br ^bb1(%26 : i64)
// RESOPT-NEXT:   ^bb12:  // pred: ^bb1
// RESOPT-NEXT:     %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// RESOPT-NEXT:     taskflow.task @Task_1 ins(%2 : memref<64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 3 : i32}, trip_count = 4096 : i32} : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// RESOPT-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// RESOPT-NEXT:       %c64_7 = arith.constant 64 : index
// RESOPT-NEXT:       %c8 = arith.constant 8 : index
// RESOPT-NEXT:       %c0_8 = arith.constant 0 : index
// RESOPT-NEXT:       %c1_9 = arith.constant 1 : index
// RESOPT-NEXT:       %51 = taskflow.counter from %c0_8 to %c1_9 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %52 = taskflow.counter parent(%51 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// RESOPT-NEXT:       %53 = taskflow.counter parent(%52 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// RESOPT-NEXT:       %54 = taskflow.counter parent(%53 : index) from %c0_8 to %c64_7 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// RESOPT-NEXT:       neura.kernel inputs(%arg1, %arg2 : memref<64xf32>, memref<1x8x8x64xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg3: !neura.data<memref<64xf32>, i1>, %arg4: !neura.data<memref<1x8x8x64xf32>, i1>):
// RESOPT-NEXT:         %55 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 1 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %56 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %57 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %58 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %59 = neura.load_indexed [%58 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.store_indexed %59 to [%55, %56, %57, %58 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.yield {yield_type = "void"}
// RESOPT-NEXT:       }
// RESOPT-NEXT:       taskflow.yield
// RESOPT-NEXT:     }
// RESOPT-NEXT:     taskflow.task @Task_2 ins(%alloc_1, %1, %alloc_2 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_2 : memref<1x8x8x64xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 6 : i32}, trip_count = 2359296 : i32} : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// RESOPT-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// RESOPT-NEXT:       %c3 = arith.constant 3 : index
// RESOPT-NEXT:       %c64_7 = arith.constant 64 : index
// RESOPT-NEXT:       %c8 = arith.constant 8 : index
// RESOPT-NEXT:       %c0_8 = arith.constant 0 : index
// RESOPT-NEXT:       %c1_9 = arith.constant 1 : index
// RESOPT-NEXT:       %51 = taskflow.counter from %c0_8 to %c1_9 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %52 = taskflow.counter parent(%51 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// RESOPT-NEXT:       %53 = taskflow.counter parent(%52 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// RESOPT-NEXT:       %54 = taskflow.counter parent(%53 : index) from %c0_8 to %c64_7 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32} : index
// RESOPT-NEXT:       %55 = taskflow.counter parent(%54 : index) from %c0_8 to %c3 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 4 : i32} : index
// RESOPT-NEXT:       %56 = taskflow.counter parent(%55 : index) from %c0_8 to %c3 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 5 : i32} : index
// RESOPT-NEXT:       %57 = taskflow.counter parent(%56 : index) from %c0_8 to %c64_7 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 6 : i32} : index
// RESOPT-NEXT:       neura.kernel inputs(%arg1, %arg2, %arg4 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg5: !neura.data<memref<1x10x10x64xf32>, i1>, %arg6: !neura.data<memref<64x3x3x64xf32>, i1>, %arg7: !neura.data<memref<1x8x8x64xf32>, i1>):
// RESOPT-NEXT:         %58 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 1 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %59 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %60 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %61 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %62 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 4 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 3 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %63 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 5 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 3 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %64 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 6 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %65 = "neura.add"(%59, %62) : (!neura.data<index, i1>, !neura.data<index, i1>) -> !neura.data<index, i1>
// RESOPT-NEXT:         %66 = "neura.add"(%60, %63) : (!neura.data<index, i1>, !neura.data<index, i1>) -> !neura.data<index, i1>
// RESOPT-NEXT:         %67 = neura.load_indexed [%58, %65, %66, %64 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// RESOPT-NEXT:         %68 = neura.load_indexed [%61, %62, %63, %64 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input1"} : !neura.data<f32, i1>
// RESOPT-NEXT:         %69 = neura.load_indexed [%58, %59, %60, %61 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input2"} : !neura.data<f32, i1>
// RESOPT-NEXT:         %70 = "neura.fmul"(%67, %68) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         %71 = "neura.fadd"(%69, %70) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         neura.store_indexed %71 to [%58, %59, %60, %61 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {rhs_value = "%input2"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.yield {yield_type = "void"}
// RESOPT-NEXT:       }
// RESOPT-NEXT:       taskflow.yield
// RESOPT-NEXT:     }
// RESOPT-NEXT:     %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// RESOPT-NEXT:     taskflow.task @Task_3_Task_4_fused_Task_5_fused ins(%alloc_2, %cst, %cst_0 : memref<1x8x8x64xf32>, f32, f32) outs(%alloc_3 : memref<1x8x8x64xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 7 : i32}, trip_count = 4096 : i32} : (memref<1x8x8x64xf32>, f32, f32, memref<1x8x8x64xf32>) -> () {
// RESOPT-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: f32, %arg3: f32, %arg4: memref<1x8x8x64xf32>):
// RESOPT-NEXT:       %c64_7 = arith.constant 64 : index
// RESOPT-NEXT:       %c8 = arith.constant 8 : index
// RESOPT-NEXT:       %c0_8 = arith.constant 0 : index
// RESOPT-NEXT:       %c1_9 = arith.constant 1 : index
// RESOPT-NEXT:       %51 = taskflow.counter from %c0_8 to %c1_9 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %52 = taskflow.counter parent(%51 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// RESOPT-NEXT:       %53 = taskflow.counter parent(%52 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// RESOPT-NEXT:       %54 = taskflow.counter parent(%53 : index) from %c0_8 to %c64_7 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// RESOPT-NEXT:       neura.kernel inputs(%arg1, %arg2, %arg3, %arg4 : memref<1x8x8x64xf32>, f32, f32, memref<1x8x8x64xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg5: !neura.data<memref<1x8x8x64xf32>, i1>, %arg6: !neura.data<f32, i1>, %arg7: !neura.data<f32, i1>, %arg8: !neura.data<memref<1x8x8x64xf32>, i1>):
// RESOPT-NEXT:         %55 = "neura.constant"() <{value = "%input1"}> : () -> !neura.data<f32, i1>
// RESOPT-NEXT:         %56 = "neura.constant"() <{value = "%input2"}> : () -> !neura.data<f32, i1>
// RESOPT-NEXT:         %57 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 1 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %58 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %59 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %60 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %61 = neura.load_indexed [%57, %58, %59, %60 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// RESOPT-NEXT:         %62 = "neura.fcmp"(%61, %55) <{cmpType = "olt"}> : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         %63 = "neura.sel"(%62, %61, %55) : (!neura.data<f32, i1>, !neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         %64 = "neura.fcmp"(%63, %56) <{cmpType = "ogt"}> : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         %65 = "neura.sel"(%64, %63, %56) : (!neura.data<f32, i1>, !neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         neura.store_indexed %65 to [%57, %58, %59, %60 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {rhs_value = "%input3"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.yield {yield_type = "void"}
// RESOPT-NEXT:       }
// RESOPT-NEXT:       taskflow.yield
// RESOPT-NEXT:     }
// RESOPT-NEXT:     %alloc_4 = memref.alloc() {alignment = 64 : i64} : memref<1x10x10x64xf32>
// RESOPT-NEXT:     %27 = builtin.unrealized_conversion_cast %c0 : index to i64
// RESOPT-NEXT:     llvm.br ^bb13(%27 : i64)
// RESOPT-NEXT:   ^bb13(%28: i64):  // 2 preds: ^bb12, ^bb23
// RESOPT-NEXT:     %29 = builtin.unrealized_conversion_cast %28 : i64 to index
// RESOPT-NEXT:     %30 = arith.cmpi slt, %29, %c1 : index
// RESOPT-NEXT:     llvm.cond_br %30, ^bb14, ^bb24
// RESOPT-NEXT:   ^bb14:  // pred: ^bb13
// RESOPT-NEXT:     %31 = builtin.unrealized_conversion_cast %c0 : index to i64
// RESOPT-NEXT:     llvm.br ^bb15(%31 : i64)
// RESOPT-NEXT:   ^bb15(%32: i64):  // 2 preds: ^bb14, ^bb22
// RESOPT-NEXT:     %33 = builtin.unrealized_conversion_cast %32 : i64 to index
// RESOPT-NEXT:     %34 = arith.cmpi slt, %33, %c10 : index
// RESOPT-NEXT:     llvm.cond_br %34, ^bb16, ^bb23
// RESOPT-NEXT:   ^bb16:  // pred: ^bb15
// RESOPT-NEXT:     %35 = builtin.unrealized_conversion_cast %c0 : index to i64
// RESOPT-NEXT:     llvm.br ^bb17(%35 : i64)
// RESOPT-NEXT:   ^bb17(%36: i64):  // 2 preds: ^bb16, ^bb21
// RESOPT-NEXT:     %37 = builtin.unrealized_conversion_cast %36 : i64 to index
// RESOPT-NEXT:     %38 = arith.cmpi slt, %37, %c10 : index
// RESOPT-NEXT:     llvm.cond_br %38, ^bb18, ^bb22
// RESOPT-NEXT:   ^bb18:  // pred: ^bb17
// RESOPT-NEXT:     %39 = builtin.unrealized_conversion_cast %c0 : index to i64
// RESOPT-NEXT:     llvm.br ^bb19(%39 : i64)
// RESOPT-NEXT:   ^bb19(%40: i64):  // 2 preds: ^bb18, ^bb20
// RESOPT-NEXT:     %41 = builtin.unrealized_conversion_cast %40 : i64 to index
// RESOPT-NEXT:     %42 = arith.cmpi slt, %41, %c64 : index
// RESOPT-NEXT:     llvm.cond_br %42, ^bb20, ^bb21
// RESOPT-NEXT:   ^bb20:  // pred: ^bb19
// RESOPT-NEXT:     memref.store %cst_0, %alloc_4[%29, %33, %37, %41] : memref<1x10x10x64xf32>
// RESOPT-NEXT:     %43 = arith.addi %41, %c1 : index
// RESOPT-NEXT:     %44 = builtin.unrealized_conversion_cast %43 : index to i64
// RESOPT-NEXT:     llvm.br ^bb19(%44 : i64)
// RESOPT-NEXT:   ^bb21:  // pred: ^bb19
// RESOPT-NEXT:     %45 = arith.addi %37, %c1 : index
// RESOPT-NEXT:     %46 = builtin.unrealized_conversion_cast %45 : index to i64
// RESOPT-NEXT:     llvm.br ^bb17(%46 : i64)
// RESOPT-NEXT:   ^bb22:  // pred: ^bb17
// RESOPT-NEXT:     %47 = arith.addi %33, %c1 : index
// RESOPT-NEXT:     %48 = builtin.unrealized_conversion_cast %47 : index to i64
// RESOPT-NEXT:     llvm.br ^bb15(%48 : i64)
// RESOPT-NEXT:   ^bb23:  // pred: ^bb15
// RESOPT-NEXT:     %49 = arith.addi %29, %c1 : index
// RESOPT-NEXT:     %50 = builtin.unrealized_conversion_cast %49 : index to i64
// RESOPT-NEXT:     llvm.br ^bb13(%50 : i64)
// RESOPT-NEXT:   ^bb24:  // pred: ^bb13
// RESOPT-NEXT:     %alloc_5 = memref.alloc() {alignment = 64 : i64} : memref<1x8x8x64xf32>
// RESOPT-NEXT:     taskflow.task @Task_6 ins(%2 : memref<64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 3 : i32}, trip_count = 4096 : i32} : (memref<64xf32>, memref<1x8x8x64xf32>) -> () {
// RESOPT-NEXT:     ^bb0(%arg1: memref<64xf32>, %arg2: memref<1x8x8x64xf32>):
// RESOPT-NEXT:       %c64_7 = arith.constant 64 : index
// RESOPT-NEXT:       %c8 = arith.constant 8 : index
// RESOPT-NEXT:       %c0_8 = arith.constant 0 : index
// RESOPT-NEXT:       %c1_9 = arith.constant 1 : index
// RESOPT-NEXT:       %51 = taskflow.counter from %c0_8 to %c1_9 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %52 = taskflow.counter parent(%51 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// RESOPT-NEXT:       %53 = taskflow.counter parent(%52 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// RESOPT-NEXT:       %54 = taskflow.counter parent(%53 : index) from %c0_8 to %c64_7 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// RESOPT-NEXT:       neura.kernel inputs(%arg1, %arg2 : memref<64xf32>, memref<1x8x8x64xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg3: !neura.data<memref<64xf32>, i1>, %arg4: !neura.data<memref<1x8x8x64xf32>, i1>):
// RESOPT-NEXT:         %55 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 1 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %56 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %57 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %58 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %59 = neura.load_indexed [%58 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.store_indexed %59 to [%55, %56, %57, %58 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.yield {yield_type = "void"}
// RESOPT-NEXT:       }
// RESOPT-NEXT:       taskflow.yield
// RESOPT-NEXT:     }
// RESOPT-NEXT:     taskflow.task @Task_7 ins(%alloc_4, %0, %alloc_5 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) outs(%alloc_5 : memref<1x8x8x64xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 6 : i32}, trip_count = 2359296 : i32} : (memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>, memref<1x8x8x64xf32>) -> () {
// RESOPT-NEXT:     ^bb0(%arg1: memref<1x10x10x64xf32>, %arg2: memref<64x3x3x64xf32>, %arg3: memref<1x8x8x64xf32>, %arg4: memref<1x8x8x64xf32>):
// RESOPT-NEXT:       %c3 = arith.constant 3 : index
// RESOPT-NEXT:       %c64_7 = arith.constant 64 : index
// RESOPT-NEXT:       %c8 = arith.constant 8 : index
// RESOPT-NEXT:       %c0_8 = arith.constant 0 : index
// RESOPT-NEXT:       %c1_9 = arith.constant 1 : index
// RESOPT-NEXT:       %51 = taskflow.counter from %c0_8 to %c1_9 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %52 = taskflow.counter parent(%51 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// RESOPT-NEXT:       %53 = taskflow.counter parent(%52 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// RESOPT-NEXT:       %54 = taskflow.counter parent(%53 : index) from %c0_8 to %c64_7 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32} : index
// RESOPT-NEXT:       %55 = taskflow.counter parent(%54 : index) from %c0_8 to %c3 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 4 : i32} : index
// RESOPT-NEXT:       %56 = taskflow.counter parent(%55 : index) from %c0_8 to %c3 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 5 : i32} : index
// RESOPT-NEXT:       %57 = taskflow.counter parent(%56 : index) from %c0_8 to %c64_7 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 6 : i32} : index
// RESOPT-NEXT:       neura.kernel inputs(%arg1, %arg2, %arg4 : memref<1x10x10x64xf32>, memref<64x3x3x64xf32>, memref<1x8x8x64xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg5: !neura.data<memref<1x10x10x64xf32>, i1>, %arg6: !neura.data<memref<64x3x3x64xf32>, i1>, %arg7: !neura.data<memref<1x8x8x64xf32>, i1>):
// RESOPT-NEXT:         %58 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 1 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %59 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %60 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %61 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %62 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 4 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 3 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %63 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 5 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 3 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %64 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 6 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %65 = "neura.add"(%59, %62) : (!neura.data<index, i1>, !neura.data<index, i1>) -> !neura.data<index, i1>
// RESOPT-NEXT:         %66 = "neura.add"(%60, %63) : (!neura.data<index, i1>, !neura.data<index, i1>) -> !neura.data<index, i1>
// RESOPT-NEXT:         %67 = neura.load_indexed [%58, %65, %66, %64 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// RESOPT-NEXT:         %68 = neura.load_indexed [%61, %62, %63, %64 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input1"} : !neura.data<f32, i1>
// RESOPT-NEXT:         %69 = neura.load_indexed [%58, %59, %60, %61 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input2"} : !neura.data<f32, i1>
// RESOPT-NEXT:         %70 = "neura.fmul"(%67, %68) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         %71 = "neura.fadd"(%69, %70) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         neura.store_indexed %71 to [%58, %59, %60, %61 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {rhs_value = "%input2"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.yield {yield_type = "void"}
// RESOPT-NEXT:       }
// RESOPT-NEXT:       taskflow.yield
// RESOPT-NEXT:     }
// RESOPT-NEXT:     %alloc_6 = memref.alloc() {alignment = 64 : i64} : memref<1x64x8x8xf32>
// RESOPT-NEXT:     taskflow.task @Task_8_Task_9_fused_Task_10_fused ins(%alloc_5, %arg0, %cst, %cst_0 : memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32) outs(%alloc_6 : memref<1x64x8x8xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, dlp_replicable = true, profile_info = {duration = 8 : i32}, trip_count = 4096 : i32} : (memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) -> () {
// RESOPT-NEXT:     ^bb0(%arg1: memref<1x8x8x64xf32>, %arg2: memref<1x64x8x8xf32>, %arg3: f32, %arg4: f32, %arg5: memref<1x64x8x8xf32>):
// RESOPT-NEXT:       %c8 = arith.constant 8 : index
// RESOPT-NEXT:       %c64_7 = arith.constant 64 : index
// RESOPT-NEXT:       %c0_8 = arith.constant 0 : index
// RESOPT-NEXT:       %c1_9 = arith.constant 1 : index
// RESOPT-NEXT:       %51 = taskflow.counter from %c0_8 to %c1_9 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// RESOPT-NEXT:       %52 = taskflow.counter parent(%51 : index) from %c0_8 to %c64_7 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// RESOPT-NEXT:       %53 = taskflow.counter parent(%52 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// RESOPT-NEXT:       %54 = taskflow.counter parent(%53 : index) from %c0_8 to %c8 step %c1_9 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32} : index
// RESOPT-NEXT:       neura.kernel inputs(%arg1, %arg2, %arg3, %arg4, %arg5 : memref<1x8x8x64xf32>, memref<1x64x8x8xf32>, f32, f32, memref<1x64x8x8xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// RESOPT-NEXT:       ^bb0(%arg6: !neura.data<memref<1x8x8x64xf32>, i1>, %arg7: !neura.data<memref<1x64x8x8xf32>, i1>, %arg8: !neura.data<f32, i1>, %arg9: !neura.data<f32, i1>, %arg10: !neura.data<memref<1x64x8x8xf32>, i1>):
// RESOPT-NEXT:         %55 = "neura.constant"() <{value = "%input2"}> : () -> !neura.data<f32, i1>
// RESOPT-NEXT:         %56 = "neura.constant"() <{value = "%input3"}> : () -> !neura.data<f32, i1>
// RESOPT-NEXT:         %57 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 1 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %58 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 64 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %59 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 2 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %60 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 3 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// RESOPT-NEXT:         %61 = neura.load_indexed [%57, %59, %60, %58 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// RESOPT-NEXT:         %62 = neura.load_indexed [%57, %58, %59, %60 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input1"} : !neura.data<f32, i1>
// RESOPT-NEXT:         %63 = "neura.fadd"(%61, %62) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         %64 = "neura.fcmp"(%63, %55) <{cmpType = "olt"}> : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         %65 = "neura.sel"(%64, %63, %55) : (!neura.data<f32, i1>, !neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         %66 = "neura.fcmp"(%65, %56) <{cmpType = "ogt"}> : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         %67 = "neura.sel"(%66, %65, %56) : (!neura.data<f32, i1>, !neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// RESOPT-NEXT:         neura.store_indexed %67 to [%57, %58, %59, %60 : !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>, !neura.data<index, i1>]  {rhs_value = "%input4"} : !neura.data<f32, i1>
// RESOPT-NEXT:         neura.yield {yield_type = "void"}
// RESOPT-NEXT:       }
// RESOPT-NEXT:       taskflow.yield
// RESOPT-NEXT:     }
// RESOPT-NEXT:     return %alloc_6 : memref<1x64x8x8xf32>
// RESOPT-NEXT:   }
// RESOPT-NEXT: }
