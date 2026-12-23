get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)

add_mlir_conversion_library(MLIRMemRefToAffinePass
  FoldSubViewPass.cpp
  ConvertCopyToAffineLoopsPass.cpp

  DEPENDS
  MLIRAmoebaConversionIncGen

  LINK_LIBS PUBLIC
  MLIRTaskflow
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransforms
  ${dialect_libs}
)
