cmake_minimum_required(VERSION 3.16)
project(zhishen_motor_usb C CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(std_srvs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

set(MSG_FILES
  msg/MotorCommand.msg
  msg/MotorCommandArray.msg
  msg/MotorState.msg
  msg/MotorStateArray.msg
)
set(SRV_FILES
  srv/EnableMotor.srv
  srv/DisableMotor.srv
  srv/ZeroMotor.srv
)

rosidl_generate_interfaces(${PROJECT_NAME}
  ${MSG_FILES}
  ${SRV_FILES}
  DEPENDENCIES std_msgs builtin_interfaces
  SKIP_GROUP_MEMBERSHIP_CHECK
)

include_directories(
  include
  ${yaml-cpp_INCLUDE_DIRS}
)

add_library(zhishen_motor_usb_core SHARED
  src/motor_protocol.cpp
  src/motor_manager.cpp
  src/can_channel.cpp
)
ament_target_dependencies(zhishen_motor_usb_core
  rclcpp ament_index_cpp yaml-cpp std_srvs std_msgs sensor_msgs
)
target_link_libraries(zhishen_motor_usb_core yaml-cpp)

add_executable(zhishen_motor_usb_node src/zhishen_motor_node.cpp)
target_link_libraries(zhishen_motor_usb_node zhishen_motor_usb_core)
ament_target_dependencies(zhishen_motor_usb_node
  rclcpp ament_index_cpp yaml-cpp std_srvs std_msgs sensor_msgs
)
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} rosidl_typesupport_cpp)
target_link_libraries(zhishen_motor_usb_node ${cpp_typesupport_target})

target_compile_definitions(zhishen_motor_usb_core PRIVATE _GNU_SOURCE)

install(TARGETS zhishen_motor_usb_core
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS zhishen_motor_usb_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/monitor_states DESTINATION lib/${PROJECT_NAME})

ament_export_include_directories(include)
ament_export_libraries(zhishen_motor_usb_core)
ament_export_dependencies(rclcpp yaml-cpp std_srvs std_msgs sensor_msgs ament_index_cpp rosidl_default_runtime)

ament_package()
