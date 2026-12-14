get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)

add_mlir_library(MLIRTaskflowTransforms
  AffineLoopTreeSerializationPass.cpp
  AffineLoopPerfectionPass.cpp
  FuseTensorTaskflowPass.cpp

  DEPENDS
  MLIRTaskflowTransformsIncGen

  LINK_LIBS PUBLIC
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRMemRefTransforms
  MLIRTaskflow
  MLIRTensorDialect
  MLIRIR
  MLIRPass
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIRTransforms
  ${dialect_libs}
  LLVMSupport
)
