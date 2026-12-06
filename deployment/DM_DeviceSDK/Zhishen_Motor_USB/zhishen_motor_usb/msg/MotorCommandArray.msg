# Batch motor command for ZhiShen 4-CAN-FD motor stack.
# Usually contains 16 MotorCommand entries for CAN0..CAN3 and motor IDs 1..4.

std_msgs/Header header
MotorCommand[] commands
