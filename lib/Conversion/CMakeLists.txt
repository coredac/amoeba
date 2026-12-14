get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)

add_subdirectory(LinalgToTaskflow)
add_subdirectory(MemRefToAffine)

add_library(MLIRAmoebaConversion INTERFACE)

add_dependencies(MLIRAmoebaConversion MLIRAmoebaConversionIncGen)

target_link_libraries(MLIRAmoebaConversion INTERFACE
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransforms
  MLIRLinalgToTaskflowPass
  MLIRMemRefToAffinePass
  ${dialect_libs}
)