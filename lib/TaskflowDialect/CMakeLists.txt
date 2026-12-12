add_mlir_dialect_library(MLIRTaskflow
        Taskflow.cpp
        TaskflowPasses.cpp
        TaskflowOps.cpp
        Analysis/TaskflowDependencyAnalysis.cpp

        DEPENDS
        MLIRAmoebaConversionIncGen
        MLIRTaskflowTransformsIncGen

        LINK_LIBS PUBLIC
        MLIRCallInterfaces
        MLIRFuncDialect
        MLIRIR
        MLIRMemRefDialect
        MLIRSideEffectInterfaces
        MLIRSupport
        MLIRInferTypeOpInterface
        MLIRViewLikeInterface
)

add_subdirectory(Transforms)
