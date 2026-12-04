set(AMOEBA_BACKEND_LIBS
  MLIRIR
  MLIRSupport
)

if(AMOEBA_ENABLE_NEURA)
  add_subdirectory(Neura)
  list(APPEND AMOEBA_BACKEND_LIBS MLIRAmoebaNeuraBackend)
endif()

add_mlir_library(MLIRAmoebaBackends
  Backends.cpp

  LINK_LIBS PUBLIC
  ${AMOEBA_BACKEND_LIBS}
)

if(AMOEBA_ENABLE_NEURA)
  target_compile_definitions(MLIRAmoebaBackends PRIVATE AMOEBA_ENABLE_NEURA)
endif()
