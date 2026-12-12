add_mlir_library(MLIROrbit
  Graph/DataflowGraph.cpp
  LINK_LIBS PUBLIC MLIRTaskflow MLIRFuncDialect MLIRMemRefDialect
  MLIRPass MLIRIR MLIRSupport)
