add_mlir_library(MLIRTaskflowBufferizableOpInterfaceImpl
  BufferizableOpInterfaceImpl.cpp

  LINK_LIBS PUBLIC
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRControlFlowInterfaces
  MLIRIR
  MLIRMemRefDialect
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIRTaskflow
  MLIRTensorDialect
  MLIRViewLikeInterface
)

add_subdirectory(Optimizations)
