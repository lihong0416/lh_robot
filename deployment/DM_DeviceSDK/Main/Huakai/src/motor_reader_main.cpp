#include <rclcpp/rclcpp.hpp>
#include "motor_reader_node.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<MotorReaderNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
