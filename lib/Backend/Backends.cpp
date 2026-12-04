//===- Backends.cpp - Amoeba backend registration ------------------------===//

#include "Backend/Backends.h"
#ifdef AMOEBA_ENABLE_NEURA
#include "Backend/Neura/NeuraBackend.h"
#endif

void mlir::amoeba::registerBackends(DialectRegistry &registry) {
#ifdef AMOEBA_ENABLE_NEURA
  registerNeuraBackend(registry);
#else
  (void)registry;
#endif
}