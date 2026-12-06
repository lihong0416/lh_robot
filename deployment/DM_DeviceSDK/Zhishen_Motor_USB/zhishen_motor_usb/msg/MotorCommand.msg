# Single motor command for ZhiShen 4-CAN-FD motor stack.
# channel: CAN channel index, 0..3
# motor_id: joint id on that channel, 1..4 (P85: 1..3, W190: 4)
# mode: 0=DISABLE, 1=ENABLE, 2=ZERO, 3=RUN

uint8 MODE_DISABLE = 0
uint8 MODE_ENABLE  = 1
uint8 MODE_ZERO    = 2
uint8 MODE_RUN     = 3

uint8 channel
uint8 motor_id
uint8 mode

# Only used when mode == MODE_RUN. Values are clamped against limits in yaml.
float32 position    # rad
float32 velocity    # rad/s
float32 kp
float32 kd
float32 torque      # Nm
