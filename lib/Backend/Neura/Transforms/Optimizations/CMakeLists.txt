get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)

add_mlir_library(MLIRAmoebaNeuraOptimizations
  FuseTaskPass.cpp
  ResourceAwareTaskOptimizationPass.cpp

  DEPENDS
  MLIRAmoebaNeuraBackendPassesIncGen

  LINK_LIBS PUBLIC
  MLIRAmoebaConversion
  MLIRAmoebaNeuraConversion
  MLIRAmoebaNeuraTransforms
  MLIRAffineToStandard
  MLIRAffineTransforms
  MLIRArithTransforms
  MLIRBufferizationTransforms
  MLIRControlFlowToLLVM
  MLIRLinalgTransforms
  MLIRMemRefTransforms
  MLIRSCFToControlFlow
  MLIRTaskflow
  MLIRTaskflowBufferizableOpInterfaceImpl
  MLIRTaskflowTransforms
  MLIRTensorTransforms
  MLIRNeura
  MLIRNeuraTransforms
  MLIRNeuraConversion
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRSupport
  MLIRTransforms
  ${dialect_libs}
  LLVMSupport
)
