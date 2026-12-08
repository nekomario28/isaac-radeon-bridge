cmake_minimum_required(VERSION 3.16)
project(vulkan_buffer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(vulkan_buffer STATIC
  src/rendezvous.cpp
)
set_target_properties(vulkan_buffer PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulkan_buffer PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
find_package(Threads REQUIRED)
target_link_libraries(vulkan_buffer PUBLIC Threads::Threads)

find_package(ament_cmake QUIET)
if(ament_cmake_FOUND)
  install(TARGETS vulkan_buffer
    EXPORT export_${PROJECT_NAME}
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
  )
  install(DIRECTORY include/ DESTINATION include)
  ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
  ament_export_include_directories(include)
  ament_export_dependencies(Threads)
  ament_package()
endif()
