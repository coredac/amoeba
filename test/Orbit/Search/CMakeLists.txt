add_executable(orbit-memory-controller-model-test EXCLUDE_FROM_ALL
  memory-controller-model.cpp)
target_link_libraries(orbit-memory-controller-model-test PRIVATE OrbitSearch)

add_custom_target(check-orbit-search
  COMMAND $<TARGET_FILE:orbit-memory-controller-model-test>
  DEPENDS orbit-memory-controller-model-test
)
