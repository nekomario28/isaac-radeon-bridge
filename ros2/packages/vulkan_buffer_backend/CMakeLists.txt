cmake_minimum_required(VERSION 3.16)
project(vulkan_buffer_backend LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(Threads REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rosidl_buffer REQUIRED)
find_package(rosidl_buffer_backend REQUIRED)
find_package(vulkan_buffer REQUIRED)
find_package(vulkan_buffer_backend_msgs REQUIRED)

add_library(vulkan_buffer_backend SHARED
  src/vulkan_buffer_backend.cpp
)
target_include_directories(vulkan_buffer_backend PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(vulkan_buffer_backend PUBLIC
  pluginlib::pluginlib
  rosidl_buffer::rosidl_buffer
  rosidl_buffer_backend::rosidl_buffer_backend
  vulkan_buffer::vulkan_buffer
  ${vulkan_buffer_backend_msgs_TARGETS}
)

pluginlib_export_plugin_description_file(rosidl_buffer_backend vulkan_buffer_backend_plugins.xml)

install(TARGETS vulkan_buffer_backend
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(pluginlib rosidl_buffer rosidl_buffer_backend vulkan_buffer vulkan_buffer_backend_msgs)
ament_package()
