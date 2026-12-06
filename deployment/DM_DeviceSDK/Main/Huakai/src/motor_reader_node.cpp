#include "motor_reader_node.hpp"

MotorReaderNode::MotorReaderNode() : Node("motor_reader") {
  motor_sub_ = create_subscription<zhishen_motor_usb::msg::MotorStateArray>(
      "/zhishen_motor_usb_node/state", rclcpp::QoS(rclcpp::KeepLast(10)).best_effort(),
      std::bind(&MotorReaderNode::onMotor, this, std::placeholders::_1));
}

void MotorReaderNode::onMotor(const zhishen_motor_usb::msg::MotorStateArray::SharedPtr msg) {
  // 简单示例：打印首个电机的位姿/速度/力矩，频率跟随消息频率
  if (msg->motors.empty()) {
    RCLCPP_WARN(this->get_logger(), "motor_states empty");
    return;
  }
  const auto& m = msg->motors.front();
  RCLCPP_INFO(this->get_logger(), "motor0 pos=%.3f vel=%.3f tau=%.3f", m.position, m.velocity, m.torque);
}
