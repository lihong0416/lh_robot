std_msgs/Header header

uint8 channel
uint8 motor_id

float32 position       # rad
float32 velocity       # rad/s
float32 torque         # Nm
float32 temperature    # deg C
float32 voltage        # V

uint8 status_code
bool   enabled
bool   online          # true if a feedback frame was received within timeout
