set(AMOEBA_BACKEND_LIBS
  MLIRIR
  MLIRSupport
)

if(AMOEBA_ENABLE_NEURA)
  add_subdirectory(Neura)
  list(APPEND AMOEBA_BACKEND_LIBS MLIRAmoebaNeuraBackend)
  add_compile_definitions(AMOEBA_ENABLE_NEURA)
endif()

add_mlir_library(MLIRAmoebaBackends
  Backends.cpp

  LINK_LIBS PUBLIC
  ${AMOEBA_BACKEND_LIBS}
)
