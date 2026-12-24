add_executable(orbit-target-architecture-graph-test EXCLUDE_FROM_ALL
  target-architecture-graph.cpp)
target_link_libraries(orbit-target-architecture-graph-test PRIVATE
  MLIROrbit
  MLIRParser
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRArithDialect
  MLIRTaskflow)

add_custom_target(check-orbit-architecture
  COMMAND $<TARGET_FILE:orbit-target-architecture-graph-test>
  DEPENDS orbit-target-architecture-graph-test)
