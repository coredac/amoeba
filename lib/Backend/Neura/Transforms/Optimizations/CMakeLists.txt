get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)

add_mlir_library(MLIRAmoebaNeuraOptimizations
  FuseTaskPass.cpp
  ResourceAwareTaskOptimizationPass.cpp

  DEPENDS
  MLIRAmoebaNeuraBackendPassesIncGen

  LINK_LIBS PUBLIC
  MLIRAmoebaNeuraConversion
  MLIRAmoebaNeuraTransforms
  MLIRTaskflow
  MLIRNeura
  MLIRNeuraTransforms
  MLIRNeuraConversion
  MLIRCallInterfaces
  MLIRIR
  MLIRPass
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIRTransforms
  MLIRViewLikeInterface
  ${dialect_libs}
  LLVMSupport
)
