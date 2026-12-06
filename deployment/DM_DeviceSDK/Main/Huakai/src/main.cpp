#include <rclcpp/rclcpp.hpp>
#include "robot_main_node.hpp"
#include "hy_diag.hpp"

int main(int argc, char** argv) {
  hy_diag::recorder().start("main");
  hy_diag::event("PROCESS_START");
  std::shared_ptr<ThreadDemoNode> node;
  try {
  rclcpp::init(argc, argv);
  node = std::make_shared<ThreadDemoNode>();

  // ROS2 spin 处理所有订阅回调 (主线程, CPU 亲和性已在构造函数中设置)
  rclcpp::spin(node);

  // Ctrl-C 触发 spin 返回，安全停止专用线程
  RCLCPP_INFO(node->get_logger(), "Shutting down threads...");
  node->running_ = false;
  if (node->control_thread_.joinable()) node->control_thread_.join();
  if (node->publish_thread_.joinable()) node->publish_thread_.join();
  RCLCPP_INFO(node->get_logger(), "Threads joined, exiting.");
  hy_diag::event("THREADS_JOINED");

  rclcpp::shutdown();
  hy_diag::event("PROCESS_EXIT", hy_diag::Object().num("exit_code",0).json());
  hy_diag::recorder().stop();
  return 0;
  } catch (const std::exception& e) {
    hy_diag::event("PROCESS_EXCEPTION",hy_diag::Object().str("what",e.what()).json());
    hy_diag::recorder().stop();
    throw; // Do not recover or restart control after an exception.
  }
}
