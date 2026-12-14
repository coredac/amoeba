#ifndef TASKFLOW_INTERFACES_BUFFERIZABLEOPINTERFACEIMPL_H
#define TASKFLOW_INTERFACES_BUFFERIZABLEOPINTERFACEIMPL_H

namespace mlir {
class DialectRegistry;

namespace taskflow {
void registerBufferizableOpInterfaceExternalModels(DialectRegistry &registry);
} // namespace taskflow
} // namespace mlir

#endif // TASKFLOW_INTERFACES_BUFFERIZABLEOPINTERFACEIMPL_H
