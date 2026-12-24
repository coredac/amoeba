add_mlir_library(MLIROrbit
  Graph/DataflowGraph.cpp
  Architecture/TargetArchitecture.cpp
  Architecture/TargetArchitectureParser.cpp
  LINK_LIBS PUBLIC MLIRTaskflow MLIRFuncDialect MLIRMemRefDialect
  MLIRPass MLIRIR MLIRSupport)

add_subdirectory(Search)
