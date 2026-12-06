#include "robot_main_node.hpp"
#include "joy_device_health.hpp"
#include "hy_diag.hpp"

using namespace std::chrono_literals;



namespace {
std::atomic<double> d_imu{0},d_joy{0},d_motor{0},d_control{0},d_publish{0},d_action{0};
std::atomic<double> d_infer_ms{0};
void diagnosticArrival(std::atomic<double>& last,const char* name,double threshold) {
  const double t=hy_diag::mono(),old=last.exchange(t);
  if(old>0 && t-old>threshold)
    hy_diag::event("CALLBACK_GAP",hy_diag::Object().str("source",name).num("gap_s",t-old).json());
}
template<class M> std::string diagnosticCommands(const M& msg) {
  std::string s="[";bool first=true;
  for(const auto& c:msg.commands){if(!first)s+=',';first=false;
    s+=hy_diag::Object().num("ch",c.channel).num("id",c.motor_id).num("mode",c.mode)
      .num("q",c.position).num("dq",c.velocity).num("kp",c.kp).num("kd",c.kd).num("tau",c.torque).json();}
  return s+"]";
}
std::atomic<uint64_t> g_imu_cnt{0};
std::atomic<uint64_t> g_joy_cnt{0};
std::atomic<uint64_t> g_motor_cnt{0};
std::atomic<uint64_t> g_timer100_cnt{0};
std::atomic<uint64_t> g_timer50_cnt{0};
std::atomic<uint64_t> g_cmd_pub_cnt{0};
std::atomic<uint64_t> g_onnx_ok_cnt{0};
std::atomic<uint64_t> g_onnx_fail_cnt{0};

std::atomic<uint32_t> g_motor_count{0};
std::atomic<uint32_t> g_motor_online_count{0};
std::atomic<uint32_t> g_motor_enabled_count{0};

std::atomic<uint32_t> g_motor_online_mask{0};
std::atomic<uint32_t> g_motor_enabled_mask{0};

std::atomic<uint8_t> g_all_motors_online{0};
std::atomic<uint8_t> g_all_motors_enabled{0};

// ONNX 推理耗时统计（微秒）
std::atomic<uint64_t> g_onnx_infer_total_us{0};
std::atomic<uint64_t> g_onnx_infer_count{0};
std::atomic<uint64_t> g_onnx_infer_max_us{0};



uint64_t last_imu_cnt = 0;
uint64_t last_joy_cnt = 0;
uint64_t last_motor_cnt = 0;
uint64_t last_timer100_cnt = 0;
uint64_t last_timer50_cnt = 0;
uint64_t last_cmd_pub_cnt = 0;
uint64_t last_onnx_ok_cnt = 0;
uint64_t last_onnx_fail_cnt = 0;

std::ofstream g_freq_log;
std::chrono::steady_clock::time_point g_last_log_time;

rclcpp::TimerBase::SharedPtr g_freq_timer;

std::string nowTimeString()
{
  auto now = std::chrono::system_clock::now();
  std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm_now = *std::localtime(&t);

  std::ostringstream oss;
  oss << std::put_time(&tm_now, "%F %T");
  return oss.str();
}

void initFreqLog()
{
  const std::string path = "/home/orangepi/Desktop/DM_DeviceSDK/node_frequency_log.csv";

  bool need_header = false;
  {
    std::ifstream fin(path);
    if (!fin.good()) {
      need_header = true;
    } else {
      fin.seekg(0, std::ios::end);
      need_header = (fin.tellg() == 0);
    }
  }

  g_freq_log.open(path, std::ios::out | std::ios::app);

  if (need_header && g_freq_log.is_open()) {
    g_freq_log
      << "timestamp,dt,"
      << "imu_cb_hz,joy_cb_hz,motor_state_cb_hz,"
      << "timer100_hz,timer50_hz,"
      << "motor_cmd_pub_hz,"
      << "onnx_ok_hz,onnx_fail_hz,"
      << "imu_total,joy_total,motor_total,"
      << "timer100_total,timer50_total,"
      << "cmd_pub_total,onnx_ok_total,onnx_fail_total,"
      << "motor_count,"
      << "motor_online_count,"
      << "motor_enabled_count,"
      << "motor_online_mask,"
      << "motor_enabled_mask,"
      << "all_motors_online,"
      << "all_motors_enabled"

      << std::endl;
  }

  g_last_log_time = std::chrono::steady_clock::now();
}

void writeFreqLog()
{
  if (!g_freq_log.is_open()) return;

  auto now = std::chrono::steady_clock::now();
  double dt = std::chrono::duration<double>(now - g_last_log_time).count();
  if (dt <= 0.0) dt = 1.0;

  uint64_t imu_now = g_imu_cnt.load();
  uint64_t joy_now = g_joy_cnt.load();
  uint64_t motor_now = g_motor_cnt.load();
  uint64_t timer100_now = g_timer100_cnt.load();
  uint64_t timer50_now = g_timer50_cnt.load();
  uint64_t cmd_pub_now = g_cmd_pub_cnt.load();
  uint64_t onnx_ok_now = g_onnx_ok_cnt.load();
  uint64_t onnx_fail_now = g_onnx_fail_cnt.load();

  uint32_t motor_count = g_motor_count.load();
  uint32_t motor_online_count = g_motor_online_count.load();
  uint32_t motor_enabled_count = g_motor_enabled_count.load();

  uint32_t motor_online_mask = g_motor_online_mask.load();
  uint32_t motor_enabled_mask = g_motor_enabled_mask.load();

  uint8_t all_online = g_all_motors_online.load();
  uint8_t all_enabled = g_all_motors_enabled.load();




  double imu_hz = static_cast<double>(imu_now - last_imu_cnt) / dt;
  double joy_hz = static_cast<double>(joy_now - last_joy_cnt) / dt;
  double motor_hz = static_cast<double>(motor_now - last_motor_cnt) / dt;
  double timer100_hz = static_cast<double>(timer100_now - last_timer100_cnt) / dt;
  double timer50_hz = static_cast<double>(timer50_now - last_timer50_cnt) / dt;
  double cmd_pub_hz = static_cast<double>(cmd_pub_now - last_cmd_pub_cnt) / dt;
  double onnx_ok_hz = static_cast<double>(onnx_ok_now - last_onnx_ok_cnt) / dt;
  double onnx_fail_hz = static_cast<double>(onnx_fail_now - last_onnx_fail_cnt) / dt;

  g_freq_log
    << nowTimeString() << ","
    << std::fixed << std::setprecision(3) << dt << ","
    << imu_hz << ","
    << joy_hz << ","
    << motor_hz << ","
    << timer100_hz << ","
    << timer50_hz << ","
    << cmd_pub_hz << ","
    << onnx_ok_hz << ","
    << onnx_fail_hz << ","
    << imu_now << ","
    << joy_now << ","
    << motor_now << ","
    << timer100_now << ","
    << timer50_now << ","
    << cmd_pub_now << ","
    << onnx_ok_now << ","
    << onnx_fail_now << ","
    << motor_count << ","
    << motor_online_count << ","
    << motor_enabled_count << ","
    << "0x" << std::hex << motor_online_mask << std::dec << ","
    << "0x" << std::hex << motor_enabled_mask << std::dec << ","
    << static_cast<int>(all_online) << ","
    << static_cast<int>(all_enabled)


    << std::endl;

  g_freq_log.flush();

  last_imu_cnt = imu_now;
  last_joy_cnt = joy_now;
  last_motor_cnt = motor_now;
  last_timer100_cnt = timer100_now;
  last_timer50_cnt = timer50_now;
  last_cmd_pub_cnt = cmd_pub_now;
  last_onnx_ok_cnt = onnx_ok_now;
  last_onnx_fail_cnt = onnx_fail_now;

  g_last_log_time = now;
}
}




ThreadDemoNode::ThreadDemoNode() : Node("thread_demo") {
  initDefaults();
  initOnnx();

  // ---- 订阅 (运行在 ROS2 spin 线程) ----
  imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
    "/IMU_data", rclcpp::SensorDataQoS(),
    std::bind(&ThreadDemoNode::onImu, this, std::placeholders::_1));

  joy_sub_ = create_subscription<sensor_msgs::msg::Joy>(
    "/joy", 10,
    std::bind(&ThreadDemoNode::onJoy, this, std::placeholders::_1));

  // Independent of the launcher: even direct binary execution must qualify Joy.
  joy_health_timer_ = create_wall_timer(100ms, [this]() {
    joy_handler_.updateStartupEnvironment(hy_joy::healthySourceIdentity(*this));
  });

  motor_sub_ = create_subscription<zhishen_motor_usb::msg::MotorStateArray>(
    "/zhishen_motor_usb_node/state",
    rclcpp::QoS(rclcpp::KeepLast(10)).best_effort(),
    std::bind(&ThreadDemoNode::onMotor, this, std::placeholders::_1));

  // ---- 发布器 ----
  motor_cmd_pub_ = create_publisher<zhishen_motor_usb::msg::MotorCommandArray>(
    "/zhishen_motor_usb_node/commands", rclcpp::QoS(10).best_effort());

  // ---- 100Hz 轻量日志定时器 (ROS2 spin 线程) ----
  timer_100hz_ = create_wall_timer(10ms, std::bind(&ThreadDemoNode::onTimer100Hz, this));

  // ---- 1Hz 频率统计日志 (ROS2 spin 线程) ----
  initFreqLog();
  g_freq_timer = create_wall_timer(1s, []() {
    writeFreqLog();
  });

  // ---- 设置主线程 CPU 亲和性 ----
  setCpuAffinity(CPU_MASK_SPIN);

  // ---- 初始化共享状态的时间戳 ----
  shared_state_start_time_ = now();
  shared_state_start_mono_ = hy_diag::mono();

  // ---- 启动专用线程 ----
  running_ = true;
  control_thread_ = std::thread(&ThreadDemoNode::controlLoop, this);
  publish_thread_ = std::thread(&ThreadDemoNode::publishLoop, this);

  RCLCPP_INFO(this->get_logger(),
    "Threads started: control(CPU:%s) publish(CPU:%s) spin(CPU:%s)",
    CPU_MASK_CONTROL, CPU_MASK_PUBLISH, CPU_MASK_SPIN);
}

// ===================================================================
// 传感器订阅回调 (ROS2 spin 线程)
// ===================================================================

bool ThreadDemoNode::allMotorsEnabled() const {
  std::lock_guard<std::mutex> lk(motor_mtx_);
  for (const auto& m : motors_) {
    if (!m.online || !m.enabled) return false;
  }
  return !motors_.empty();
}

void ThreadDemoNode::publishEnableMissing() {
  std::lock_guard<std::mutex> lk(motor_mtx_);
  if (motors_.empty()) return;

  zhishen_motor_usb::msg::MotorCommandArray array_msg;
  array_msg.commands.reserve(motors_.size());
  for (const auto& m : motors_) {
    if (m.online && m.enabled) continue;
    zhishen_motor_usb::msg::MotorCommand c;
    c.channel = m.channel;
    c.motor_id = m.motor_id;
    c.mode = zhishen_motor_usb::msg::MotorCommand::MODE_ENABLE;
    c.position = 0.0f;
    c.velocity = 0.0f;
    c.kp = 0.0f;
    c.kd = 0.0f;
    c.torque = 0.0f;
    array_msg.commands.push_back(c);
  }

  if (!array_msg.commands.empty()) {
    diagnosticPublish(array_msg);
    g_cmd_pub_cnt++;
  }
}

void ThreadDemoNode::onImu(const sensor_msgs::msg::Imu::SharedPtr msg) {
  diagnosticArrival(d_imu,"imu",0.1);
  g_imu_cnt++;
  imu_handler_.update(*msg);
}

void ThreadDemoNode::onJoy(const sensor_msgs::msg::Joy::SharedPtr msg) {
  diagnosticArrival(d_joy,"joy",0.3);
  static std::vector<int32_t> previous;
  if(previous!=msg->buttons){hy_diag::event("JOY_BUTTON_CHANGE",hy_diag::Object()
    .raw("buttons",hy_diag::array(msg->buttons)).raw("axes",hy_diag::array(msg->axes)).json());previous=msg->buttons;}
  g_joy_cnt++;
  joy_handler_.update(*msg);
}

void ThreadDemoNode::onMotor(const zhishen_motor_usb::msg::MotorStateArray::SharedPtr msg) {
  diagnosticArrival(d_motor,"motor_feedback",0.1);
  g_motor_cnt++;
  std::lock_guard<std::mutex> lk(motor_mtx_);
  motors_ = msg->motors;
  motor_receipt_mono_ = hy_diag::mono();
  have_motor_ = !motors_.empty();

  uint32_t motor_count = static_cast<uint32_t>(motors_.size());
  uint32_t online_count = 0;
  uint32_t enabled_count = 0;

  uint32_t online_mask = 0;
  uint32_t enabled_mask = 0;

  for (size_t i = 0; i < motors_.size() && i < 32; ++i) {
    const auto& m = motors_[i];

    if (m.online) {
      online_count++;
      online_mask |= (1u << i);
    }

    if (m.enabled) {
      enabled_count++;
      enabled_mask |= (1u << i);
    }
  }

  g_motor_count.store(motor_count);
  g_motor_online_count.store(online_count);
  g_motor_enabled_count.store(enabled_count);

  g_motor_online_mask.store(online_mask);
  g_motor_enabled_mask.store(enabled_mask);

  g_all_motors_online.store((motor_count > 0 && online_count == motor_count) ? 1 : 0);
  g_all_motors_enabled.store((motor_count > 0 && enabled_count == motor_count) ? 1 : 0);


}

void ThreadDemoNode::onTimer100Hz() {
  static unsigned diagnostic_tick=0;
  if(++diagnostic_tick%10==0) diagnosticSnapshot();
  g_timer100_cnt++;
  if (++count_100hz_ >= 100) {
    sensor_msgs::msg::Imu imu_copy;
    sensor_msgs::msg::Joy joy_copy;
    zhishen_motor_usb::msg::MotorState motor_copy;
    size_t motor_count = 0;
    bool imu_ok = imu_handler_.get(imu_copy);
    bool joy_ok = joy_handler_.get(joy_copy);
    bool motor_ok = false;
    {
      std::lock_guard<std::mutex> lk(motor_mtx_);
      motor_count = motors_.size();
      if (have_motor_ && !motors_.empty()) { motor_copy = motors_.front(); motor_ok = true; }
    }

    if (imu_ok) {
      // RCLCPP_INFO(this->get_logger(), "[100Hz] IMU ang_vel=[%.3f %.3f %.3f]",
      //             imu_copy.angular_velocity.x, imu_copy.angular_velocity.y, imu_copy.angular_velocity.z);
    } else {
      RCLCPP_WARN(this->get_logger(), "[100Hz] IMU not received yet");
    }

    auto gvec1 = projectGravity(imu_copy.orientation);

    if (joy_ok) {
      double ax = joy_copy.axes.size() > 0 ? joy_copy.axes[0] : 0.0;
      int a_btn = joy_copy.buttons.size() > 0 ? joy_copy.buttons[0] : 0;
    } else {
      RCLCPP_WARN(this->get_logger(), "[100Hz] Joy not received yet");
    }

    if (motor_ok) {
    } else {
      RCLCPP_WARN(this->get_logger(), "[100Hz] Motor not received yet");
    }

    count_100hz_ = 0;
  }
}

// ===================================================================
// 电机指令构建辅助函数
// ===================================================================

void ThreadDemoNode::fillPositionCommand(
    zhishen_motor_usb::msg::MotorCommandArray& array_msg,
    const std::array<float, kNumJoints>& target) {
  array_msg.commands.resize(kNumJoints);
  for (size_t idx = 0; idx < kNumJoints; ++idx) {
    auto& c = array_msg.commands[idx];
    c.channel = static_cast<uint8_t>(idx / 4);
    c.motor_id = static_cast<uint8_t>(idx % 4 + 1);
    c.mode = zhishen_motor_usb::msg::MotorCommand::MODE_RUN;
    bool is_wheel = (idx == 3 || idx == 7 || idx == 11 || idx == 15);
    c.position = target[idx];
    c.velocity = 0.0f;
    c.kp = is_wheel ? 0.0f : kKpLeg;
    c.kd = is_wheel ? kKdWheel : kKdLeg;
    c.torque = 0.0f;
  }
}

void ThreadDemoNode::fillDefaultPoseCommand(
    zhishen_motor_usb::msg::MotorCommandArray& array_msg,
    const std::array<float, kNumJoints>& pose) {
  fillPositionCommand(array_msg, pose);
}

void ThreadDemoNode::fillTrotCommand(
    zhishen_motor_usb::msg::MotorCommandArray& array_msg,
    const std::array<float, kNumJoints>& action,
    const std::array<float, kNumJoints>& pose) {
  array_msg.commands.resize(kNumJoints);
  for (size_t idx = 0; idx < kNumJoints; ++idx) {
    auto& c = array_msg.commands[idx];
    c.channel = static_cast<uint8_t>(idx / 4);
    c.motor_id = static_cast<uint8_t>(idx % 4 + 1);
    c.mode = zhishen_motor_usb::msg::MotorCommand::MODE_RUN;
    bool is_wheel = (idx == 3 || idx == 7 || idx == 11 || idx == 15);
    if (is_wheel) {
      float target_dq = action[idx] * kVelScale;
      c.position = 0.0f;
      c.velocity = target_dq;
      c.kp = 0.0f;
      c.kd = kKdWheel;
      c.torque = 0.0f;
    } else {
      // float target_q = default_q_[idx] + kActionScale * action[idx];

      float target_q = 0.0f;
      bool is_hip = (idx == 0 || idx == 4 || idx == 8 || idx == 12);
      if (is_hip) 
      {
        target_q = pose[idx] + kActionScale * action[idx]*0.5f;
      }else
      {
        target_q = pose[idx] + kActionScale * action[idx];
      }


      c.position = target_q;
      c.velocity = 0.0f;
      c.kp = kKpLeg;
      c.kd = kKdLeg;
      c.torque = 0.0f;
    }
  }
}

// ===================================================================
// Control 线程: 状态机 + ONNX 推理 (50Hz)
// ===================================================================

void ThreadDemoNode::trySwitchPolicy(const sensor_msgs::msg::Joy& joy, bool joy_valid) {
  hy_dual::Gate gate;
  gate.joy_valid = joy_valid;
  gate.b_alone = joy.buttons.size()>4 && joy.buttons[1]!=0;
  for(size_t i=0;i<joy.buttons.size();++i)
    if(i!=1 && joy.buttons[i]!=0) gate.b_alone=false;
  const double t=hy_diag::mono();
  {
    std::lock_guard<std::mutex> lk(motor_mtx_);
    gate.feedback_age = motor_receipt_mono_>0 ? t-motor_receipt_mono_ : -1.;
    gate.motor_valid = motors_.size()==kNumJoints;
    for(size_t i=0;i<motors_.size() && i<kNumJoints;++i) {
      const auto& m=motors_[i];
      gate.motor_valid = gate.motor_valid && m.channel==i/4 && m.motor_id==i%4+1 &&
          m.online && m.enabled && std::isfinite(m.position) && std::isfinite(m.velocity);
      if(i%4==3) gate.wheels[i/4]=m.velocity;
    }
  }
  std::lock_guard<std::mutex> lk(state_mtx_);
  gate.command_age = last_command_mono_>0 ? t-last_command_mono_ : -1.;
  gate.transitioning = blend_active_;
  gate.state_ready = (shared_state_==RobotState::Idle && t-shared_state_start_mono_>=kStandSec) ||
      shared_state_==RobotState::TrotPause ||
      (shared_state_==RobotState::Trot && shared_trot_warmup_steps_>=kTrotWarmupSteps);
  hy_diag::Object log;
  log.num("from",active_model_).num("to",1-active_model_)
    .num("state",static_cast<int>(shared_state_)).raw("wheel_rad_s",hy_diag::array(gate.wheels))
    .num("motor_message_age_s",gate.feedback_age).num("last_command_age_s",gate.command_age)
    .num("threshold_rad_s",hy_dual::wheel_limit);
  if(const char* reason=hy_dual::reject(gate)) {
    hy_diag::event("POLICY_SWITCH_DENIED",log.str("reason",reason).json());
    RCLCPP_WARN(get_logger(),"B switch rejected: %s; wheels %.3f %.3f %.3f %.3f rad/s",
        reason,gate.wheels[0],gate.wheels[1],gate.wheels[2],gate.wheels[3]);
    return; // no queue: a new released-then-pressed B is required
  }
  blend_from_q_=last_command_q_; blend_from_v_=last_command_v_;
  active_model_=1-active_model_;
  default_q_=hy_dual::pose(active_model_);
  ++command_epoch_;
  latest_action_valid_=false;
  prev_action_.fill(0.f); obs_hist_.clear(); // control thread owns both
  blend_start_mono_=t; blend_active_=true;
  hy_diag::event("POLICY_SWITCH_ACCEPTED",log.str("model",hy_dual::labels[active_model_])
      .num("epoch",command_epoch_).num("blend_s",hy_dual::blend_seconds)
      .raw("default_q",hy_diag::array(default_q_)).json());
  RCLCPP_INFO(get_logger(),"B -> %s; reset history, 1s target blend",hy_dual::labels[active_model_]);
}

void ThreadDemoNode::controlLoop() {
  setCpuAffinity(CPU_MASK_CONTROL);
  setRealtimePriority(45);

  RCLCPP_INFO(this->get_logger(), "[Control] loop started, CPU affinity: %s", CPU_MASK_CONTROL);

  while (rclcpp::ok() && running_.load()) {
    diagnosticArrival(d_control,"control_loop",0.06);
    auto loop_start = std::chrono::steady_clock::now();
    g_timer50_cnt++;  // 统计: 与原 50Hz 定时器计数保持一致

    // ---- 1. 读取传感器数据 ----
    sensor_msgs::msg::Joy joy_copy;
    bool joy_ok = joy_handler_.get(joy_copy);
    const auto joy_startup = joy_handler_.startupStatus(true);
    joy_ok = joy_ok && joy_startup.valid;
    static std::string last_guard;
    const std::string guard_key=std::to_string(joy_startup.valid)+":"+std::to_string(joy_startup.ready)+":"+joy_startup.reason;
    if(guard_key!=last_guard){hy_diag::event("JOY_GUARD_CHANGE",hy_diag::Object()
      .num("valid",joy_startup.valid).num("ready",joy_startup.ready)
      .str("reason",joy_startup.reason).num("neutral_s",joy_startup.neutral_seconds)
      .num("samples",joy_startup.samples).json());last_guard=guard_key;}

    std::array<float, kNumJoints> q{};
    std::array<float, kNumJoints> dq{};
    {
      std::lock_guard<std::mutex> lk(motor_mtx_);
      for (size_t i = 0; i < std::min(motors_.size(), static_cast<size_t>(kNumJoints)); ++i) {
        q[i] = motors_[i].position;
        dq[i] = motors_[i].velocity;
      }
    }

    // ---- 2. 手柄按键边沿检测 ----
    bool btn_a = false, btn_b = false, btn_x = false, btn_y = false;
    bool prev_a = false, prev_b = false, prev_x = false, prev_y = false;
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      prev_a = shared_prev_a_;
      prev_b = shared_prev_b_;
      prev_x = shared_prev_x_;
      prev_y = shared_prev_y_;
    }

    if (joy_ok) {
      btn_a = joy_copy.buttons.size() > 0 ? (joy_copy.buttons[0] != 0) : false;
      btn_b = joy_copy.buttons.size() > 1 ? (joy_copy.buttons[1] != 0) : false;
      btn_x = joy_copy.buttons.size() > 3 ? (joy_copy.buttons[3] != 0) : false;
      btn_y = joy_copy.buttons.size() > 4 ? (joy_copy.buttons[4] != 0) : false;
    }

    bool a_edge = btn_a && !prev_a;
    bool b_edge = btn_b && !prev_b;
    bool x_edge = btn_x && !prev_x;
    bool y_edge = btn_y && !prev_y;

    // ---- 3. 状态机 ----
    RobotState current_state;
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      current_state = shared_state_;
    }

    auto set_state = [&](RobotState s, const char* msg) {
      std::lock_guard<std::mutex> lk(state_mtx_);
      hy_diag::event("STATE_CHANGE",hy_diag::Object().num("from",static_cast<int>(shared_state_))
        .num("to",static_cast<int>(s)).str("reason",msg).raw("q",hy_diag::array(q)).json());
      if (s == RobotState::Idle) {
        shared_idle_start_q_ = q;
        shared_idle_pose_ready_ = true;
        shared_idle_down_ready_ = false;
        shared_trot_warmup_steps_ = 0;
      } else if (s == RobotState::Trot) {
        shared_trot_warmup_steps_ = 0;
        shared_idle_pose_ready_ = false;
        shared_idle_down_ready_ = false;
      } else if (s == RobotState::IdleDown) {
        shared_idle_down_start_q_ = q;
        shared_idle_down_ready_ = true;
        shared_idle_pose_ready_ = false;
      } else {
        shared_idle_pose_ready_ = false;
        shared_idle_down_ready_ = false;
      }
      shared_state_ = s;
      shared_state_start_time_ = now();
      shared_state_start_mono_ = hy_diag::mono();
      ++command_epoch_;
      blend_active_=false;
      latest_action_valid_=false;
      if(s==RobotState::Trot) { prev_action_.fill(0.f); obs_hist_.clear(); }
      RCLCPP_INFO(this->get_logger(), "%s", msg);
    };

    if(a_edge||b_edge||x_edge||y_edge||joy_startup.a_start_edge||joy_startup.y_start_edge)
      hy_diag::event("BUTTON_EDGE",hy_diag::Object().num("state",static_cast<int>(current_state))
        .num("a",a_edge).num("b",b_edge).num("x",x_edge).num("y",y_edge)
        .num("guard_a",joy_startup.a_start_edge).num("guard_y",joy_startup.y_start_edge).json());
    switch (current_state) {
      case RobotState::WaitForY:
        if (!joy_startup.ready && !joy_startup.y_start_edge) {
          RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
            "[Joy startup guard] Y/A locked: %s (%.1f/3.0s, %zu samples)",
            joy_startup.reason.c_str(), joy_startup.neutral_seconds, joy_startup.samples);
          break;
        }
        if (allMotorsEnabled()) {
          RCLCPP_INFO_ONCE(this->get_logger(), "Joy 连续3秒归零检查通过，全部电机已使能；重新按下 Y 进入 idle");
          if (joy_startup.y_start_edge) set_state(RobotState::Idle, "全部电机已使能，按下 Y -> idle");
        } else {
          if (joy_startup.y_start_edge) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                                 "电机未全部使能，保持 wait_for_y 状态");
          }
        }
        break;
      case RobotState::Idle:
        if (joy_startup.a_start_edge && hy_diag::mono()-shared_state_start_mono_>=kStandSec)
          set_state(RobotState::Trot, "idle -> trot");
        else if (a_edge) RCLCPP_WARN(this->get_logger(),
          "[Joy startup guard] A rejected: release all buttons and keep zero commands for 3s");
        break;
      case RobotState::Trot:
        if (a_edge) set_state(RobotState::TrotPause, "trot -> trot_pause");
        break;
      case RobotState::TrotPause:
        if (joy_startup.a_start_edge) set_state(RobotState::Trot, "trot_pause -> trot");
        else if (x_edge) set_state(RobotState::IdleDown, "trot_pause -> idle_down");
        break;
      case RobotState::IdleDown:
        if (joy_startup.y_start_edge) set_state(RobotState::Idle, "idle_down -> idle");
        break;
    }

    // B: instantaneous four-wheel speed gate; no body/IMU/neutral-command gate.
    // Fault/reconnect/held button cannot generate a queued switch.
    if(!joy_ok) switch_b_armed_=false;
    else if(!btn_b) switch_b_armed_=true;
    else if(b_edge) {
      if(switch_b_armed_) trySwitchPolicy(joy_copy,joy_ok);
      else hy_diag::event("POLICY_SWITCH_DENIED",hy_diag::Object().str("reason","release_B_first").json());
      switch_b_armed_=false;
    }

    // ---- 4. 更新按键状态 ----
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      shared_prev_a_ = btn_a;
      shared_prev_b_ = btn_b;
      shared_prev_x_ = btn_x;
      shared_prev_y_ = btn_y;
    }

    // ---- 5. ONNX 推理 (仅在 Trot 且 warmup 完成后) ----
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      current_state = shared_state_;
    }

    if (current_state == RobotState::Trot) {
      int warmup;
      {
        std::lock_guard<std::mutex> lk(state_mtx_);
        warmup = shared_trot_warmup_steps_;
      }

      if (warmup >= kTrotWarmupSteps) {
        std::array<float, kNumJoints> action;
        if (runOnnx(action)) {
          std::lock_guard<std::mutex> lk(state_mtx_);
          latest_action_ = action;
          latest_action_time_ = now();
          latest_action_valid_ = true;
          d_action=hy_diag::mono();
        }
      } else {
        // warmup 阶段: 递增进位，publish 线程会发 default_q_
        std::lock_guard<std::mutex> lk(state_mtx_);
        shared_trot_warmup_steps_++;
      }
    }

    // ---- 6. 50Hz 精确定时 ----
    auto loop_end = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(loop_end - loop_start);
    auto sleep_time = std::chrono::milliseconds(
      static_cast<long>(kControlPeriodMs)) - elapsed;
    if (sleep_time > std::chrono::milliseconds(0)) {
      std::this_thread::sleep_for(sleep_time);
    }
  }

  RCLCPP_INFO(this->get_logger(), "[Control] loop exited");
}

// ===================================================================
// Publish 线程: 电机指令下发 (50Hz, 最高优先级)
// ===================================================================

void ThreadDemoNode::publishLoop() {
  setCpuAffinity(CPU_MASK_PUBLISH);
  setRealtimePriority(90);

  RCLCPP_INFO(this->get_logger(), "[Publish] loop started, CPU affinity: %s", CPU_MASK_PUBLISH);

  while (rclcpp::ok() && running_.load()) {
    auto loop_start = std::chrono::steady_clock::now();

    // ---- 1. 原子快照共享状态 (最小锁持有时间) ----
    RobotState current_state;
    rclcpp::Time state_start_time;
    std::array<float, kNumJoints> idle_start_q;
    bool idle_pose_ready;
    std::array<float, kNumJoints> idle_down_start_q;
    bool idle_down_ready;
    int trot_warmup_steps;
    std::array<float, kNumJoints> action;
    rclcpp::Time action_time;
    bool action_valid;
    std::array<float,kNumJoints> pose;
    double state_start_mono;
    uint64_t epoch;

    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      current_state = shared_state_;
      state_start_time = shared_state_start_time_;
      idle_start_q = shared_idle_start_q_;
      idle_pose_ready = shared_idle_pose_ready_;
      idle_down_start_q = shared_idle_down_start_q_;
      idle_down_ready = shared_idle_down_ready_;
      trot_warmup_steps = shared_trot_warmup_steps_;
      action = latest_action_;
      action_time = latest_action_time_;
      action_valid = latest_action_valid_;
      pose=default_q_; epoch=command_epoch_;
      state_start_mono=shared_state_start_mono_;
    }

    // ---- 2. 根据状态构建并发布电机指令 ----
    switch (current_state) {
      case RobotState::WaitForY:
        // No automatic enables until Main's OWN fresh-neutral check has passed.
        if (joy_handler_.startupStatus().ready) publishEnableMissing();
        break;

      case RobotState::Idle:
        if (idle_pose_ready) {
          const double t = hy_diag::mono()-state_start_mono;
          const auto target=hy_dual::stand(idle_start_q,pose,t);

          zhishen_motor_usb::msg::MotorCommandArray array_msg;
          fillPositionCommand(array_msg, target);
          diagnosticPublish(array_msg,epoch);
          g_cmd_pub_cnt++;
        }
        break;

      case RobotState::IdleDown:
        if (idle_down_ready) {
          const double t = std::max(0.,hy_diag::mono()-state_start_mono);
          std::array<float, kNumJoints> target{};
          auto lerp = [](float a, float b, float u) { return a + (b - a) * u; };

          float total = kIdlePhase1Sec;
          if (t <= total) {
            float u = static_cast<float>(t / total);
            for (int i = 0; i < kNumJoints; ++i)
              target[i] = lerp(idle_down_start_q[i], default_q_Init_[i], u);
          } else {
            target = default_q_Init_;
          }

          zhishen_motor_usb::msg::MotorCommandArray array_msg;
          fillPositionCommand(array_msg, target);
          diagnosticPublish(array_msg,epoch);
          g_cmd_pub_cnt++;
        }
        break;

      case RobotState::Trot:
      case RobotState::TrotPause: {
        zhishen_motor_usb::msg::MotorCommandArray array_msg;

        if (current_state == RobotState::TrotPause) {
          // TrotPause: 保持 default_q_
          fillDefaultPoseCommand(array_msg,pose);
        } else if (trot_warmup_steps < kTrotWarmupSteps) {
          // Trot warmup: 发送 default_q_ 填充历史
          fillDefaultPoseCommand(array_msg,pose);
        } else {
          // Trot 正常: 检查 action 新鲜度
          bool action_stale = !action_valid ||
            (now() - action_time).seconds() > kActionStaleSec;
          static int last_stale=-1;
          if(last_stale!=static_cast<int>(action_stale)){
            hy_diag::event(action_stale?"ACTION_FALLBACK_ENTER":"ACTION_FALLBACK_RECOVER",
              hy_diag::Object().num("ros_age_s",action_valid?(now()-action_time).seconds():-1)
                .num("steady_age_s",d_action>0?hy_diag::mono()-d_action.load():-1)
                .num("action_valid",action_valid).num("warmup",trot_warmup_steps).json());
            last_stale=static_cast<int>(action_stale);
          }

          if (action_stale) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
              "[Publish] ONNX action stale (age=%.3fs), fallback to default_q_",
              action_valid ? (now() - action_time).seconds() : -1.0);
            fillDefaultPoseCommand(array_msg,pose);
          } else {
            fillTrotCommand(array_msg, action,pose);
          }
        }

        diagnosticPublish(array_msg,epoch);
        g_cmd_pub_cnt++;
        break;
      }
    }

    // ---- 3. 50Hz 精确定时 + 超限告警 ----
    auto loop_end = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(loop_end - loop_start);
    auto sleep_time = std::chrono::microseconds(20000) - elapsed;
    if (sleep_time > std::chrono::microseconds(0)) {
      std::this_thread::sleep_for(sleep_time);
    } else {
      // Publisher 自身超时 — 这是严重问题，说明 2 个小核被占满
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
        "[Publish] loop overrun: %ld us (target: 20000 us)", elapsed.count());
    }
  }

  RCLCPP_INFO(this->get_logger(), "[Publish] loop exited");
}

// ===================================================================
// CPU 亲和性与实时调度设置
// ===================================================================

void ThreadDemoNode::setCpuAffinity(const char* cpu_mask) {
  // 解析 "0-3,6-7" 或 "0-5" 格式的 CPU mask
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);

  std::string mask_str(cpu_mask);
  size_t pos = 0;
  while (pos < mask_str.size()) {
    // 跳过逗号
    if (mask_str[pos] == ',') { pos++; continue; }

    // 解析数字
    size_t end = pos;
    while (end < mask_str.size() && mask_str[end] >= '0' && mask_str[end] <= '9') end++;
    if (end == pos) break;  // 无效字符

    int start_cpu = std::stoi(mask_str.substr(pos, end - pos));
    pos = end;

    // 检查是否有范围 (如 "0-5")
    int end_cpu = start_cpu;
    if (pos < mask_str.size() && mask_str[pos] == '-') {
      pos++;  // 跳过 '-'
      end = pos;
      while (end < mask_str.size() && mask_str[end] >= '0' && mask_str[end] <= '9') end++;
      if (end > pos) {
        end_cpu = std::stoi(mask_str.substr(pos, end - pos));
        pos = end;
      }
    }

    for (int cpu = start_cpu; cpu <= end_cpu; ++cpu) {
      CPU_SET(cpu, &cpuset);
    }
  }

  int ret = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
  if (ret != 0) {
    // 非 ROS2 日志上下文时用 fprintf (线程启动时可能 rclcpp 日志还未就绪)
    fprintf(stderr, "[ThreadDemoNode] pthread_setaffinity_np(%s) failed: %s\n",
            cpu_mask, strerror(ret));
  }
}

void ThreadDemoNode::setRealtimePriority(int priority) {
  struct sched_param param;
  param.sched_priority = priority;
  int ret = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);
  if (ret != 0) {
    fprintf(stderr,
      "[ThreadDemoNode] pthread_setschedparam(SCHED_FIFO, prio=%d) failed: %s\n"
      "  Hint: run with sudo or 'setcap cap_sys_nice+ep' on the binary\n",
      priority, strerror(ret));
  }
}

// ===================================================================
// 初始化和 ONNX (不变)
// ===================================================================

void ThreadDemoNode::initDefaults() {
  default_q_ = hy_dual::low_pose;

  default_q_Init_ = {0.0f,  1.57f, -3.14f, 0.0f,
                     -0.0f,  1.57f, -3.14f, 0.0f,
                     0.0f, -1.57f,  3.14f, 0.0f,
                     -0.0f, -1.57f,  3.14f, 0.0f};



  prev_action_.fill(0.0f);
  obs_hist_.clear();
}

void ThreadDemoNode::initOnnx() {
  try {
    policies_.load({"/home/orangepi/Desktop/DM_DeviceSDK/model.onnx",
                    "/home/orangepi/Desktop/DM_DeviceSDK/model_high_4999.onnx"});
    ort_ready_ = true;
    hy_diag::event("DUAL_POLICY_LOADED",hy_diag::Object()
      .str("model0",hy_dual::labels[0]).str("sha0",hy_dual::hashes[0])
      .str("model1",hy_dual::labels[1]).str("sha1",hy_dual::hashes[1])
      .num("stand_s",hy_dual::stand_seconds).num("wheel_switch_limit",hy_dual::wheel_limit).json());
    RCLCPP_INFO(get_logger(),"Both ONNX policies verified/prewarmed; default=%s, B wheel-only <=0.5rad/s, Y=3s",
                hy_dual::labels[0]);
  } catch (const std::exception& e) {
    RCLCPP_ERROR(this->get_logger(), "Failed to load ONNX: %s", e.what());
    ort_ready_ = false;
    throw; // Constructor has not created motor publisher/control threads yet.
  }
}

std::array<float, 3> ThreadDemoNode::projectGravity(const geometry_msgs::msg::Quaternion& q) const {
  float x = static_cast<float>(q.x);
  float y = static_cast<float>(q.y);
  float z = static_cast<float>(q.z);
  float w = static_cast<float>(q.w);
  float norm = std::sqrt(x * x + y * y + z * z + w * w);
  if (norm > 0.0f) {
    x /= norm; y /= norm; z /= norm; w /= norm;
  }

  float gx = -2.0f * (x * z - w * y);
  float gy = -2.0f * (y * z + w * x);
  float gz = -1.0f + 2.0f * (x * x + y * y);

  return {gx, gy, gz};
}

bool ThreadDemoNode::runOnnx(std::array<float, kNumJoints>& action_out) {
  if (!ort_ready_){
  g_onnx_fail_cnt++;
  return false;
  }
  int model_index;
  std::array<float,kNumJoints> pose;
  bool hold_command;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    model_index=active_model_; pose=default_q_; hold_command=blend_active_;
  }

  sensor_msgs::msg::Imu imu;
  sensor_msgs::msg::Joy joy;
  std::vector<zhishen_motor_usb::msg::MotorState> motors_copy;
  bool imu_ok = imu_handler_.get(imu);
  bool joy_ok = joy_handler_.get(joy);
  {
    std::lock_guard<std::mutex> lk(motor_mtx_);
    motors_copy = motors_;
  }
  if (!imu_ok || motors_copy.empty()){
  g_onnx_fail_cnt++;
  return false;
  }

  // build q/dq
  std::array<float, kNumJoints> q{};
  std::array<float, kNumJoints> dq{};
  for (size_t i = 0; i < std::min(motors_copy.size(), static_cast<size_t>(kNumJoints)); ++i) {
    q[i] = motors_copy[i].position;
    dq[i] = motors_copy[i].velocity;
  }


  float vx_cmd = joy_ok && joy.axes.size() > 1 ? static_cast<float>(joy.axes[1]) : 0.0f;
  float vy_cmd = joy_ok && joy.axes.size() > 1 ? static_cast<float>(joy.axes[0]*(0.5f)) : 0.0f;
  float yaw_cmd = joy_ok && joy.axes.size() > 3 ? static_cast<float>(joy.axes[2]) : 0.0f;
  if(hold_command) vx_cmd=vy_cmd=yaw_cmd=0.f; // same 1s transition behavior as sim2sim

  auto gvec = projectGravity(imu.orientation);

  // obs
  std::array<float, kObsDim> obs{};
  obs[0] = static_cast<float>(imu.angular_velocity.x) * kAngVelScale;
  obs[1] = static_cast<float>(imu.angular_velocity.y) * kAngVelScale;
  obs[2] = static_cast<float>(imu.angular_velocity.z) * kAngVelScale;
  obs[3] = gvec[0];
  obs[4] = gvec[1];
  obs[5] = gvec[2];

  // IMU and gravity are recorded asynchronously; no per-inference terminal flush.



  obs[6] = vx_cmd * kLinVelScale;
  obs[7] = vy_cmd * kLinVelScale;
  obs[8] = yaw_cmd * kYawScale;

  for (int i = 0; i < kNumJoints; ++i) {
    float err = q[i] - pose[i];
    bool is_wheel = (i == 3 || i == 7 || i == 11 || i == 15);
    if (is_wheel) err = 0.0f;
    obs[9 + i] = err;
    obs[9 + kNumJoints + i] = dq[i] * kDqScale;
    obs[9 + 2 * kNumJoints + i] = prev_action_[i];
  }

  static bool last_bad_obs=false;
  const bool bad_obs=std::any_of(obs.begin(),obs.end(),[](float x){return !std::isfinite(x);});
  if(bad_obs!=last_bad_obs){hy_diag::event("OBS_FINITE_CHANGE",hy_diag::Object()
    .num("nonfinite",bad_obs).raw("obs",hy_diag::array(obs)).json());last_bad_obs=bad_obs;}
  if(bad_obs) { obs_hist_.clear(); g_onnx_fail_cnt++; return false; }
  obs_hist_.push_back(obs);
  while (obs_hist_.size() > kHistLen) obs_hist_.pop_front();
  while (obs_hist_.size() < kHistLen) obs_hist_.push_back(obs);

  std::array<float, kHistLen * kObsDim> hist_flat{};
  for (size_t h = 0; h < obs_hist_.size(); ++h) {
    std::copy(obs_hist_[h].begin(), obs_hist_[h].end(), hist_flat.begin() + h * kObsDim);
  }

  try {
    auto t0 = std::chrono::steady_clock::now();
    action_out=policies_.run(model_index,obs,hist_flat);
    auto t1 = std::chrono::steady_clock::now();
    auto us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    d_infer_ms=us/1000.0;
    if(us>100000)hy_diag::event("INFERENCE_SLOW",hy_diag::Object().num("duration_us",us).json());
    g_onnx_infer_total_us.fetch_add(us);
    g_onnx_infer_count.fetch_add(1);
    // 更新最大值
    uint64_t prev_max = g_onnx_infer_max_us.load();
    while (us > prev_max && !g_onnx_infer_max_us.compare_exchange_weak(prev_max, us));

    prev_action_=action_out;
    g_onnx_ok_cnt++;
    static double last_policy_log=0;
    if(hy_diag::mono()-last_policy_log>=0.1){
      hy_diag::event("POLICY_IO",hy_diag::Object().num("model",model_index).raw("obs",hy_diag::array(obs))
        .raw("action",hy_diag::array(action_out)).num("inference_us",us).json(),false);
      last_policy_log=hy_diag::mono();
    }
    static bool last_bad_action=false;
    const bool bad_action=std::any_of(action_out.begin(),action_out.end(),[](float x){return !std::isfinite(x);});
    if(bad_action!=last_bad_action){hy_diag::event("ACTION_FINITE_CHANGE",hy_diag::Object()
      .num("nonfinite",bad_action).raw("action",hy_diag::array(action_out)).json());last_bad_action=bad_action;}

    // 每2秒打印一次推理耗时统计
    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
      "ONNX infer: last=%lu us, avg=%.0f us, max=%lu us",
      us,
      g_onnx_infer_count.load() > 0
        ? static_cast<double>(g_onnx_infer_total_us.load()) / g_onnx_infer_count.load()
        : 0.0,
      g_onnx_infer_max_us.load());

    return true;
  } catch (const std::exception& e) {
    hy_diag::event("INFERENCE_EXCEPTION",hy_diag::Object().str("what",e.what()).json());
    g_onnx_fail_cnt++;
    RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "ONNX run error: %s", e.what());
    return false;
  }
}

void ThreadDemoNode::diagnosticPublish(zhishen_motor_usb::msg::MotorCommandArray msg,uint64_t epoch) {
  // Reject commands constructed before a state/model change. Snapshot, blend
  // and publish are serialized against the switch; never mix two pose/action epochs.
  std::lock_guard<std::mutex> lk(state_mtx_);
  if(epoch!=UINT64_MAX && epoch!=command_epoch_) return;
  const double t=hy_diag::mono();
  if(epoch!=UINT64_MAX && msg.commands.size()==kNumJoints) {
    if(blend_active_) {
      const float alpha=hy_dual::blend(t-blend_start_mono_);
      for(int i=0;i<kNumJoints;++i) {
        auto& c=msg.commands[i];
        c.position=blend_from_q_[i]+(c.position-blend_from_q_[i])*alpha;
        c.velocity=blend_from_v_[i]+(c.velocity-blend_from_v_[i])*alpha;
      }
      if(alpha>=1.f) {
        blend_active_=false;
        hy_diag::event("POLICY_BLEND_COMPLETE",hy_diag::Object().num("model",active_model_)
            .num("epoch",command_epoch_).json());
      }
    }
    for(const auto& c:msg.commands) {
      if(!std::isfinite(c.position)||!std::isfinite(c.velocity)) {
        hy_diag::event("COMMAND_NONFINITE_REJECTED"); return;
      }
    }
  }
  motor_cmd_pub_->publish(msg);
  if(epoch!=UINT64_MAX && msg.commands.size()==kNumJoints) {
    for(int i=0;i<kNumJoints;++i) {last_command_q_[i]=msg.commands[i].position;last_command_v_[i]=msg.commands[i].velocity;}
    last_command_mono_=hy_diag::mono();
  }
  diagnosticArrival(d_publish,"command_publish",0.1);
  static double last=0;
  if(t-last>=0.1){hy_diag::event("COMMAND_PUBLISHED",hy_diag::Object()
    .num("model",active_model_).num("epoch",command_epoch_).num("blending",blend_active_)
    .raw("commands",diagnosticCommands(msg)).json(),false);last=t;}
}

void ThreadDemoNode::diagnosticSnapshot() {
  const double t=hy_diag::mono();
  hy_diag::Object o;
  {std::unique_lock<std::mutex> l(state_mtx_,std::try_to_lock);
   if(l.owns_lock())o.num("state",static_cast<int>(shared_state_)).num("warmup",shared_trot_warmup_steps_)
     .num("model",active_model_).str("model_name",hy_dual::labels[active_model_])
     .num("epoch",command_epoch_).num("blending",blend_active_)
     .num("action_valid",latest_action_valid_).raw("action",hy_diag::array(latest_action_));
   else o.num("state_lock_busy",1);}
  sensor_msgs::msg::Imu imu;sensor_msgs::msg::Joy joy;
  if(imu_handler_.get(imu)){
    o.raw("quaternion_xyzw",hy_diag::array(std::array<double,4>{imu.orientation.x,imu.orientation.y,imu.orientation.z,imu.orientation.w}))
     .raw("gyro",hy_diag::array(std::array<double,3>{imu.angular_velocity.x,imu.angular_velocity.y,imu.angular_velocity.z}))
     .raw("gravity",hy_diag::array(projectGravity(imu.orientation)));
  }
  if(joy_handler_.get(joy))o.raw("joy_axes",hy_diag::array(joy.axes)).raw("joy_buttons",hy_diag::array(joy.buttons));
  auto age=[t](double last){return last>0?t-last:-1.0;};
  o.num("ros_s",now().seconds()).num("imu_age_s",age(d_imu)).num("joy_age_s",age(d_joy))
    .num("motor_age_s",age(d_motor)).num("control_age_s",age(d_control)).num("publish_age_s",age(d_publish))
    .num("action_age_s",age(d_action)).num("imu_count",g_imu_cnt).num("joy_count",g_joy_cnt)
    .num("motor_count",g_motor_cnt).num("publish_count",g_cmd_pub_cnt).num("control_count",g_timer50_cnt)
    .num("onnx_ok",g_onnx_ok_cnt).num("onnx_fail",g_onnx_fail_cnt).num("infer_ms",d_infer_ms)
    .num("online_mask",g_motor_online_mask).num("enabled_mask",g_motor_enabled_mask)
    .num("command_subscribers",motor_cmd_pub_->get_subscription_count())
    .num("log_dropped",hy_diag::recorder().dropped).num("log_io_errors",hy_diag::recorder().io_errors);
  hy_diag::event("MAIN_SNAPSHOT",o.json(),false);
}
