include_directories(${CMAKE_CURRENT_BINARY_DIR})

add_mlir_conversion_library(MLIRLinalgToTaskflowPass
  LinalgToTaskflowPass.cpp

  DEPENDS
  MLIRAmoebaConversionIncGen

  LINK_LIBS PUBLIC
  MLIRTaskflow
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
