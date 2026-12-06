// Passive preflight only: no motor publishers, commands, enables, or model loading.
#include "joy_handler.hpp"
#include "joy_device_health.hpp"
#include <iostream>

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("hy_joy_startup_check");
  JoyHandler handler;
  auto subscription = node->create_subscription<sensor_msgs::msg::Joy>(
    "/joy", rclcpp::SensorDataQoS(),
    [&](const sensor_msgs::msg::Joy::SharedPtr msg) { handler.update(*msg); });
  auto health_timer = node->create_wall_timer(std::chrono::milliseconds(100), [&]() {
    handler.updateStartupEnvironment(hy_joy::healthySourceIdentity(*node));
  });
  std::cout << "[Joy gate] Main will NOT start until 3s of valid zero commands and released buttons."
            << std::endl;
  bool passed = false;
  double last_report = -1.0;
  while (rclcpp::ok()) {
    rclcpp::spin_some(node);
    auto status = handler.startupStatus();
    if (status.ready) {
      std::cout << "[Joy gate] PASS; Main must perform its own independent 3s check." << std::endl;
      passed = true;
      break;
    }
    const double now = hy_joy::steadySeconds();
    if (now - last_report >= 1.0) {
      std::cout << "[Joy gate] " << status.reason << " (" << std::fixed
                << std::setprecision(1) << status.neutral_seconds << "/3.0s, "
                << status.samples << " samples)" << std::endl;
      last_report = now;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  if (rclcpp::ok()) rclcpp::shutdown();
  return passed ? 0 : 130;
}
