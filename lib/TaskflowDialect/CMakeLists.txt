add_mlir_dialect_library(MLIRTaskflow
        Taskflow.cpp
        TaskflowPasses.cpp
        TaskflowOps.cpp

        DEPENDS
        MLIRAmoebaConversionIncGen
        MLIRTaskflowTransformsIncGen

        LINK_LIBS PUBLIC
        MLIRBufferizationTransforms
        MLIRIR
        MLIRMemRefDialect
        MLIRSupport
        MLIRTransforms
        MLIRInferTypeOpInterface
        MLIRViewLikeInterface
)

add_subdirectory(Interfaces)
add_subdirectory(Transforms)
