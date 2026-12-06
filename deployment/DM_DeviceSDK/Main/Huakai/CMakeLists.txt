cmake_minimum_required(VERSION 3.10)
project(rocot_main_demo)

# 需要 C++17 (std::make_unique, std::clamp 等)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# RPATH: setcap 后 LD_LIBRARY_PATH 会被忽略，必须让二进制自带库搜索路径
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
set(CMAKE_BUILD_RPATH
  "/opt/ros/humble/lib"
  "/home/orangepi/Desktop/DM_DeviceSDK/Zhishen_Motor_USB/zhishen_motor_usb/install_newboard/lib"
)
set(CMAKE_INSTALL_RPATH
  "/opt/ros/humble/lib"
  "/home/orangepi/Desktop/DM_DeviceSDK/Zhishen_Motor_USB/zhishen_motor_usb/install_newboard/lib"
)

# pthread (用于 std::thread, pthread_setaffinity_np 等)
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)

# 依赖 ROS2 rclcpp
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(zhishen_motor_usb REQUIRED)

# ONNX Runtime
set(ONNXRUNTIME_ROOT $ENV{ONNXRUNTIME_ROOT})
if (NOT ONNXRUNTIME_ROOT)
  set(ONNXRUNTIME_ROOT "/opt/onnxruntime")
endif()
if (EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
  message(STATUS "Using ONNXRUNTIME_ROOT=${ONNXRUNTIME_ROOT}")
  include_directories(${ONNXRUNTIME_ROOT}/include)
  link_directories(${ONNXRUNTIME_ROOT}/lib)
endif()
find_library(ONNXRUNTIME_LIB onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib /usr/lib /usr/local/lib)

add_executable(robot_main src/main.cpp src/robot_main_node.cpp)
add_executable(joy_startup_check src/joy_startup_check.cpp)
add_executable(dual_policy_check src/dual_policy_check.cpp)
target_include_directories(dual_policy_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dual_policy_check ${ONNXRUNTIME_LIB} OpenSSL::Crypto)
target_include_directories(joy_startup_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
ament_target_dependencies(joy_startup_check rclcpp sensor_msgs)
target_include_directories(robot_main PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
ament_target_dependencies(robot_main rclcpp sensor_msgs geometry_msgs zhishen_motor_usb)
# 设置 RPATH 使 setcap 后仍能找到 .so
# --disable-new-dtags 强制使用 DT_RPATH（setcap 不忽略）
# 而不是 DT_RUNPATH（setcap 会忽略）
set_target_properties(robot_main PROPERTIES
  BUILD_RPATH "${CMAKE_BUILD_RPATH}"
  INSTALL_RPATH "${CMAKE_INSTALL_RPATH}"
  BUILD_RPATH_USE_ORIGIN TRUE
  LINK_FLAGS "-Wl,--disable-new-dtags"
)
if (ONNXRUNTIME_LIB)
  target_link_libraries(robot_main ${ONNXRUNTIME_LIB} Threads::Threads OpenSSL::Crypto)
else()
  message(WARNING "onnxruntime not found; robot_main will fail to link if ONNX is required")
endif()

add_executable(motor_reader src/motor_reader_main.cpp src/motor_reader_node.cpp)
target_include_directories(motor_reader PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
ament_target_dependencies(motor_reader rclcpp zhishen_motor_usb)

# 可选安装规则（若仅本地运行可忽略）
install(TARGETS robot_main motor_reader DESTINATION bin)
