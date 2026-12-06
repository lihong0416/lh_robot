#include "zhishen_motor_usb/motor_manager.hpp"
#include "zhishen_motor_usb/motor_types.hpp"
#include "zhishen_motor_usb/watchdog_command.hpp"
#include "zhishen_motor_usb/hy_diag.hpp"

#include "zhishen_motor_usb/msg/motor_command.hpp"
#include "zhishen_motor_usb/msg/motor_command_array.hpp"
#include "zhishen_motor_usb/msg/motor_state.hpp"
#include "zhishen_motor_usb/msg/motor_state_array.hpp"
#include "zhishen_motor_usb/srv/disable_motor.hpp"
#include "zhishen_motor_usb/srv/enable_motor.hpp"
#include "zhishen_motor_usb/srv/zero_motor.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace std::chrono_literals;

namespace zhishen_motor_usb {
namespace {
std::string substitute_pkg_share(const std::string& in) {
  const std::string token = "$(find-pkg-share ";
  const auto begin = in.find(token);
  if (begin == std::string::npos) return in;
  const auto end = in.find(")", begin);
  if (end == std::string::npos) return in;
  const std::string pkg = in.substr(begin + token.size(), end - (begin + token.size()));
  std::string share;
  try { share = ament_index_cpp::get_package_share_directory(pkg); } catch (...) { return in; }
  return in.substr(0, begin) + share + in.substr(end + 1);
}

void apply_yaml_to_profile(const YAML::Node& node, MotorProfile& profile) {
  if (auto r = node["ranges"]; r) {
    profile.ranges.position_min = r["position_min"].as<float>(profile.ranges.position_min);
    profile.ranges.position_max = r["position_max"].as<float>(profile.ranges.position_max);
    profile.ranges.velocity_min = r["velocity_min"].as<float>(profile.ranges.velocity_min);
    profile.ranges.velocity_max = r["velocity_max"].as<float>(profile.ranges.velocity_max);
    profile.ranges.kp_min       = r["kp_min"].as<float>(profile.ranges.kp_min);
    profile.ranges.kp_max       = r["kp_max"].as<float>(profile.ranges.kp_max);
    profile.ranges.kd_min       = r["kd_min"].as<float>(profile.ranges.kd_min);
    profile.ranges.kd_max       = r["kd_max"].as<float>(profile.ranges.kd_max);
    profile.ranges.torque_min   = r["torque_min"].as<float>(profile.ranges.torque_min);
    profile.ranges.torque_max   = r["torque_max"].as<float>(profile.ranges.torque_max);
  }
  if (auto l = node["limits"]; l) {
    profile.limits.position_min = l["position_min"].as<float>(profile.limits.position_min);
    profile.limits.position_max = l["position_max"].as<float>(profile.limits.position_max);
    profile.limits.velocity_max = l["velocity_max"].as<float>(profile.limits.velocity_max);
    profile.limits.kp_max       = l["kp_max"].as<float>(profile.limits.kp_max);
    profile.limits.kd_max       = l["kd_max"].as<float>(profile.limits.kd_max);
    profile.limits.torque_max   = l["torque_max"].as<float>(profile.limits.torque_max);
  }
  if (auto s = node["signs"]; s) {
    profile.signs.position = s["position"].as<float>(profile.signs.position);
    profile.signs.velocity = s["velocity"].as<float>(profile.signs.velocity);
    profile.signs.torque   = s["torque"].as<float>(profile.signs.torque);
  }
  if (auto o = node["position_offset"]; o) profile.position_offset = o.as<float>(profile.position_offset);
}
}  // namespace

class ZhiShenMotorUsbNode : public rclcpp::Node {
 public:
  ZhiShenMotorUsbNode() : rclcpp::Node("zhishen_motor_usb_node") {
    declare_parameters();
    if (!load_config()) {
      RCLCPP_FATAL(get_logger(), "failed to load configuration");
      throw std::runtime_error("zhishen_motor_usb: load_config failed");
    }
    if (!manager_.init(cfg_) || !manager_.start()) {
      RCLCPP_FATAL(get_logger(), "MotorManager init/start failed");
      throw std::runtime_error("zhishen_motor_usb: MotorManager init failed");
    }
    setup_ros_interfaces();
    hy_diag::event("MOTOR_CONFIG",hy_diag::Object().num("watchdog_s",command_watchdog_s_)
      .num("tx_hz",cfg_.tx_rate_hz).num("feedback_timeout_s",cfg_.feedback_timeout_s)
      .num("auto_enable",auto_enable_on_start_).json());
    if (auto_enable_on_start_) manager_.enableAll();
    RCLCPP_INFO(get_logger(),
                "ZhiShen Motor USB Node ready: %zu channel(s), tx=%.1fHz, pub=%.1fHz",
                manager_.activeChannels().size(), cfg_.tx_rate_hz, state_publish_hz_);
  }
  ~ZhiShenMotorUsbNode() override { manager_.stop(); manager_.close(); }

 private:
  void declare_parameters() {
    declare_parameter<std::vector<std::string>>("ifaces", {"can0", "can1", "can2", "can3"});
    declare_parameter<std::vector<int64_t>>("channels", {0, 1, 2, 3});
    declare_parameter<int>("arbitration_baudrate", 1000000);
    declare_parameter<int>("data_baudrate",        5000000);
    declare_parameter<double>("sample_point",      0.75);
    declare_parameter<double>("tx_rate_hz",        500.0);
    declare_parameter<double>("state_publish_hz",  200.0);
    declare_parameter<double>("feedback_timeout_s",0.05);
    declare_parameter<double>("command_watchdog_s",0.5);
    declare_parameter<bool>("auto_enable_on_start", false);

    std::vector<std::string> default_layout(kNumChannels * kMotorsPerCh, "none");
    for (int ch = 0; ch < kNumChannels; ++ch) {
      default_layout[ch * kMotorsPerCh + 0] = "p85";
      default_layout[ch * kMotorsPerCh + 1] = "p85";
      default_layout[ch * kMotorsPerCh + 2] = "p85";
      default_layout[ch * kMotorsPerCh + 3] = "w190";
    }
    declare_parameter<std::vector<std::string>>("motor_types", default_layout);

    std::vector<std::string> default_overrides(kNumChannels * kMotorsPerCh, "");
    declare_parameter<std::vector<std::string>>("motor_limit_overrides", default_overrides);

    const std::string default_share = ament_index_cpp::get_package_share_directory("zhishen_motor_usb");
    declare_parameter<std::string>("p85_limits_file",  default_share + "/config/p85_limits.yaml");
    declare_parameter<std::string>("w190_limits_file", default_share + "/config/w190_limits.yaml");
  }

  bool load_config() {
    auto ifaces = get_parameter("ifaces").as_string_array();
    if (ifaces.size() != kNumChannels) {
      RCLCPP_ERROR(get_logger(), "ifaces must have %u entries (can0..can3)", kNumChannels);
      return false;
    }
    for (size_t i = 0; i < kNumChannels; ++i) cfg_.iface_names[i] = ifaces[i];

    auto chans = get_parameter("channels").as_integer_array();
    cfg_.channels.clear();
    for (auto v : chans)
      if (v >= 0 && v < kNumChannels) cfg_.channels.push_back(static_cast<uint8_t>(v));

    cfg_.arbitration_baudrate = static_cast<uint32_t>(get_parameter("arbitration_baudrate").as_int());
    cfg_.data_baudrate        = static_cast<uint32_t>(get_parameter("data_baudrate").as_int());
    cfg_.sample_point         = static_cast<float>(get_parameter("sample_point").as_double());
    cfg_.tx_rate_hz           = get_parameter("tx_rate_hz").as_double();
    cfg_.feedback_timeout_s   = get_parameter("feedback_timeout_s").as_double();
    state_publish_hz_         = get_parameter("state_publish_hz").as_double();
    command_watchdog_s_       = get_parameter("command_watchdog_s").as_double();
    auto_enable_on_start_     = get_parameter("auto_enable_on_start").as_bool();

    MotorProfile p85_proto;  p85_proto.type  = MotorType::P85;
    MotorProfile w190_proto; w190_proto.type = MotorType::W190;
    if (!load_limits_file(get_parameter("p85_limits_file").as_string(),  p85_proto))  return false;
    if (!load_limits_file(get_parameter("w190_limits_file").as_string(), w190_proto)) return false;

    auto types = get_parameter("motor_types").as_string_array();
    if (types.size() != kNumChannels * kMotorsPerCh) {
      RCLCPP_ERROR(get_logger(), "motor_types must have %u entries (got %zu)",
                   kNumChannels * kMotorsPerCh, types.size());
      return false;
    }
    auto limit_overrides = get_parameter("motor_limit_overrides").as_string_array();
    if (limit_overrides.size() != kNumChannels * kMotorsPerCh) {
      RCLCPP_ERROR(get_logger(), "motor_limit_overrides must have %u entries (got %zu)",
                   kNumChannels * kMotorsPerCh, limit_overrides.size());
      return false;
    }

    for (uint8_t ch = 0; ch < kNumChannels; ++ch) {
      for (uint8_t i = 0; i < kMotorsPerCh; ++i) {
        const size_t idx = ch * kMotorsPerCh + i;
        const auto t = type_from_string(types[idx]);
        MotorProfile p;
        switch (t) {
          case MotorType::P85:  p = p85_proto;  break;
          case MotorType::W190: p = w190_proto; break;
          case MotorType::None: p = {};         break;
        }
        const auto& override_path = limit_overrides[idx];
        if (!override_path.empty() && p.type != MotorType::None) {
          if (!load_limits_file(override_path, p)) return false;
        }
        cfg_.motor_layout[ch][i] = p;
      }
    }
    return true;
  }

  bool load_limits_file(const std::string& path_in, MotorProfile& profile) {
    const std::string path = substitute_pkg_share(path_in);
    try {
      YAML::Node y = YAML::LoadFile(path);
      apply_yaml_to_profile(y, profile);
      RCLCPP_INFO(get_logger(), "loaded limits for %s from %s", type_name(profile.type), path.c_str());
      return true;
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "failed to load %s: %s", path.c_str(), e.what());
      return false;
    }
  }

  void setup_ros_interfaces() {
    using std::placeholders::_1;
    using std::placeholders::_2;

    cmd_sub_ = create_subscription<zhishen_motor_usb::msg::MotorCommand>(
        "~/command", rclcpp::QoS(50).best_effort(),
        std::bind(&ZhiShenMotorUsbNode::on_command, this, _1));

    cmds_sub_ = create_subscription<zhishen_motor_usb::msg::MotorCommandArray>(
        "~/commands", rclcpp::QoS(10).best_effort(),
        std::bind(&ZhiShenMotorUsbNode::on_commands, this, _1));

    state_pub_ = create_publisher<zhishen_motor_usb::msg::MotorStateArray>(
        "~/state", rclcpp::QoS(20).best_effort());

    enable_srv_ = create_service<zhishen_motor_usb::srv::EnableMotor>(
        "~/enable",  std::bind(&ZhiShenMotorUsbNode::on_enable,  this, _1, _2));
    disable_srv_ = create_service<zhishen_motor_usb::srv::DisableMotor>(
        "~/disable", std::bind(&ZhiShenMotorUsbNode::on_disable, this, _1, _2));
    zero_srv_ = create_service<zhishen_motor_usb::srv::ZeroMotor>(
        "~/zero",    std::bind(&ZhiShenMotorUsbNode::on_zero,    this, _1, _2));

    const auto pub_period = std::chrono::duration<double>(
        state_publish_hz_ > 0 ? 1.0 / state_publish_hz_ : 0.05);
    state_timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(pub_period),
        std::bind(&ZhiShenMotorUsbNode::publish_state, this));

    watchdog_timer_ = create_wall_timer(50ms, std::bind(&ZhiShenMotorUsbNode::watchdog_tick, this));
    last_command_time_ = now();
  }

  void on_command(const zhishen_motor_usb::msg::MotorCommand::SharedPtr msg) {
    if (!msg) return;
    const double t=hy_diag::mono(),gap=diag_last_command_>0?t-diag_last_command_:-1;
    if(gap>diag_max_command_gap_)diag_max_command_gap_=gap;
    if(diag_watchdog_){hy_diag::event("COMMAND_WATCHDOG_RECOVER",hy_diag::Object()
      .num("steady_gap_s",gap).num("ros_gap_s",(now()-last_command_time_).seconds()).json());diag_watchdog_=false;}
    if(gap>0.1)hy_diag::event("COMMAND_RECEIVE_GAP",hy_diag::Object().num("gap_s",gap).json());
    diag_last_command_=t;++diag_command_count_;
    if(msg->mode!=zhishen_motor_usb::msg::MotorCommand::MODE_RUN)
      hy_diag::event("MOTOR_MODE_REQUEST",hy_diag::Object().num("ch",msg->channel).num("id",msg->motor_id).num("mode",msg->mode).json());
    if(msg->channel<kNumChannels && msg->motor_id>=1 && msg->motor_id<=kMotorsPerCh)
      diag_requested_[msg->channel*kMotorsPerCh+msg->motor_id-1]=*msg;
    last_command_time_ = now();

    // 兼容 MODE_ENABLE / MODE_DISABLE / MODE_ZERO
    switch (msg->mode) {
      case zhishen_motor_usb::msg::MotorCommand::MODE_ENABLE:
        manager_.enable(static_cast<uint8_t>(msg->channel), static_cast<uint8_t>(msg->motor_id));
        return;
      case zhishen_motor_usb::msg::MotorCommand::MODE_DISABLE:
        manager_.disable(static_cast<uint8_t>(msg->channel), static_cast<uint8_t>(msg->motor_id));
        return;
      case zhishen_motor_usb::msg::MotorCommand::MODE_ZERO:
        manager_.zero(static_cast<uint8_t>(msg->channel), static_cast<uint8_t>(msg->motor_id));
        return;
      default:
        break;
    }

    DesiredCommand cmd{Mode::Run, msg->position, msg->velocity, msg->kp, msg->kd, msg->torque};
    manager_.setCommand(static_cast<uint8_t>(msg->channel), static_cast<uint8_t>(msg->motor_id), cmd);
  }
  void on_commands(const zhishen_motor_usb::msg::MotorCommandArray::SharedPtr msg) {
    if (!msg) return;
    for (const auto& c : msg->commands) on_command(std::make_shared<zhishen_motor_usb::msg::MotorCommand>(c));
  }

  void on_enable(const zhishen_motor_usb::srv::EnableMotor::Request::SharedPtr req,
                 zhishen_motor_usb::srv::EnableMotor::Response::SharedPtr res) {
    hy_diag::event("SERVICE_ENABLE",hy_diag::Object().num("ch",req->channel).num("id",req->motor_id).json());
    manager_.enable(static_cast<uint8_t>(req->channel), static_cast<uint8_t>(req->motor_id));
    res->success = true;
  }
  void on_disable(const zhishen_motor_usb::srv::DisableMotor::Request::SharedPtr req,
                  zhishen_motor_usb::srv::DisableMotor::Response::SharedPtr res) {
    hy_diag::event("SERVICE_DISABLE",hy_diag::Object().num("ch",req->channel).num("id",req->motor_id).json());
    manager_.disable(static_cast<uint8_t>(req->channel), static_cast<uint8_t>(req->motor_id));
    res->success = true;
  }
  void on_zero(const zhishen_motor_usb::srv::ZeroMotor::Request::SharedPtr req,
               zhishen_motor_usb::srv::ZeroMotor::Response::SharedPtr res) {
    hy_diag::event("SERVICE_ZERO",hy_diag::Object().num("ch",req->channel).num("id",req->motor_id).json());
    manager_.zero(static_cast<uint8_t>(req->channel), static_cast<uint8_t>(req->motor_id));
    res->success = true;
  }

  void publish_state() {
    auto msg = zhishen_motor_usb::msg::MotorStateArray();
    msg.motors.reserve(kNumChannels * kMotorsPerCh);
    const auto stamp = now();
    for (uint8_t ch : manager_.activeChannels()) {
      for (uint8_t id = 1; id <= kMotorsPerCh; ++id) {
        const auto fb = manager_.getFeedback(ch, id);
        zhishen_motor_usb::msg::MotorState m;
        m.header.stamp = stamp;
        m.header.frame_id = "zhishen_motor_usb";
        m.channel     = ch;
        m.motor_id    = id;
        m.position    = fb.position;
        m.velocity    = fb.velocity;
        m.torque      = fb.torque;
        m.temperature = fb.temperature;
        m.voltage     = fb.voltage_raw;
        m.status_code = fb.status;
        m.enabled     = fb.enabled;
        m.online      = fb.online;
        msg.motors.push_back(m);
      }
    }
    diagnosticState(msg);
    state_pub_->publish(std::move(msg));
  }

  void watchdog_tick() {
    const auto now_tp = now();
    const double dt = (now_tp - last_command_time_).seconds();
    if (dt <= command_watchdog_s_) return;
    for (uint8_t ch : manager_.activeChannels()) {
      for (uint8_t id = 1; id <= kMotorsPerCh; ++id) {
        const auto zero_cmd = make_watchdog_command(manager_.getProfile(ch, id).type);
        manager_.setCommand(ch, id, zero_cmd);
      }
    }
    // Record AFTER updating the existing fallback commands; no graph queries here.
    if(!diag_watchdog_){
      hy_diag::event("COMMAND_WATCHDOG_ENTER",hy_diag::Object().num("ros_age_s",dt)
        .num("steady_age_s",diag_last_command_>0?hy_diag::mono()-diag_last_command_:-1)
        .num("threshold_s",command_watchdog_s_).num("command_count",diag_command_count_)
        .str("action","existing damping fallback; Kp=0; see effective commands in MOTOR_SNAPSHOT").json());
      diag_watchdog_=true;
    }
  }

  rclcpp::Time now() { return get_clock()->now(); }

  void diagnosticState(const zhishen_motor_usb::msg::MotorStateArray& msg) {
    const double t=hy_diag::mono();std::array<uint32_t,kNumChannels*kMotorsPerCh> signature{};
    for(const auto& m:msg.motors)signature[m.channel*kMotorsPerCh+m.motor_id-1]=
      (static_cast<uint32_t>(m.status_code)<<2)|(static_cast<uint32_t>(m.online)<<1)|static_cast<uint32_t>(m.enabled);
    const bool changed=signature!=diag_last_status_;
    if(changed){hy_diag::event("MOTOR_FLAGS_CHANGE",hy_diag::Object().raw("status_online_enabled_packed",hy_diag::array(signature)).json());diag_last_status_=signature;}
    if(t-diag_last_snapshot_<(changed?0.05:0.2))return;
    diag_last_snapshot_=t;
    std::string states="[",commands="[",channels="[";bool first=true;
    for(const auto& m:msg.motors){
      if(!first){states+=',';commands+=',';}first=false;
      states+=hy_diag::Object().num("ch",m.channel).num("id",m.motor_id).num("q",m.position)
        .num("dq",m.velocity).num("tau",m.torque).num("temp",m.temperature).num("voltage_raw",m.voltage)
        .num("status",m.status_code).num("enabled",m.enabled).num("online",m.online).json();
      const auto& r=diag_requested_[m.channel*kMotorsPerCh+m.motor_id-1];
      auto profile=manager_.getProfile(m.channel,m.motor_id);
      DesiredCommand c{Mode::Run,r.position,r.velocity,r.kp,r.kd,r.torque};
      if(diag_watchdog_)c=make_watchdog_command(profile.type);
      protocol::apply_limits(c,profile.limits);
      commands+=hy_diag::Object().num("ch",m.channel).num("id",m.motor_id).num("requested_mode",r.mode)
        .num("q_requested",r.position).num("dq_requested",r.velocity).num("kp_requested",r.kp).num("kd_requested",r.kd)
        .num("run_q_clamped",c.position).num("run_dq_clamped",c.velocity).num("run_kp_clamped",c.kp)
        .num("run_kd_clamped",c.kd).num("run_tau_clamped",c.torque).json();
    }
    first=true;
    for(auto ch:manager_.activeChannels()){
      const auto d=manager_.diagnostics(ch);if(!first)channels+=',';first=false;
      const std::string info=hy_diag::Object().num("ch",ch).num("tx",d.tx).num("rx",d.rx)
        .num("tx_failed",d.tx_failed).num("rx_rejected",d.rx_rejected).num("tx_errno",d.tx_errno).num("rx_errno",d.rx_errno)
        .num("tx_age_s",d.last_tx_s>0?t-d.last_tx_s:-1).num("rx_age_s",d.last_rx_s>0?t-d.last_rx_s:-1)
        .num("max_tx_gap_s",d.max_tx_gap_s).num("rx_exited",d.rx_exited).json();
      channels+=info;
      const auto faults=d.tx_failed+d.rx_rejected+static_cast<uint64_t>(d.rx_exited);
      if(faults!=diag_can_faults_[ch]){hy_diag::event("CAN_IO_CHANGE",info);diag_can_faults_[ch]=faults;}
    }
    hy_diag::Object o;o.num("ros_s",now().seconds()).num("watchdog_active",diag_watchdog_)
      .num("command_count",diag_command_count_).num("last_command_age_s",diag_last_command_>0?t-diag_last_command_:-1)
      .num("max_command_gap_s",diag_max_command_gap_)
      .num("publishers",cmds_sub_->get_publisher_count()+cmd_sub_->get_publisher_count())
      .raw("motors",states+"]").raw("commands",commands+"]").raw("can",channels+"]")
      .num("log_dropped",hy_diag::recorder().dropped).num("log_io_errors",hy_diag::recorder().io_errors);
    hy_diag::event(changed?"MOTOR_STATUS_CHANGE":"MOTOR_SNAPSHOT",o.json(),changed);
  }

  // Members
  MotorManager manager_{};
  ManagerConfig cfg_{};
  rclcpp::Subscription<zhishen_motor_usb::msg::MotorCommand>::SharedPtr cmd_sub_;
  rclcpp::Subscription<zhishen_motor_usb::msg::MotorCommandArray>::SharedPtr cmds_sub_;
  rclcpp::Publisher<zhishen_motor_usb::msg::MotorStateArray>::SharedPtr state_pub_;
  rclcpp::Service<zhishen_motor_usb::srv::EnableMotor>::SharedPtr enable_srv_;
  rclcpp::Service<zhishen_motor_usb::srv::DisableMotor>::SharedPtr disable_srv_;
  rclcpp::Service<zhishen_motor_usb::srv::ZeroMotor>::SharedPtr zero_srv_;
  rclcpp::TimerBase::SharedPtr state_timer_;
  rclcpp::TimerBase::SharedPtr watchdog_timer_;
  rclcpp::Time last_command_time_;

  double state_publish_hz_{200.0};
  double command_watchdog_s_{0.5};
  bool   auto_enable_on_start_{false};
  bool diag_watchdog_{false};
  double diag_last_command_{0},diag_max_command_gap_{0},diag_last_snapshot_{0};
  uint64_t diag_command_count_{0};
  std::array<uint32_t,kNumChannels*kMotorsPerCh> diag_last_status_{};
  std::array<uint64_t,kNumChannels> diag_can_faults_{};
  std::array<zhishen_motor_usb::msg::MotorCommand,kNumChannels*kMotorsPerCh> diag_requested_;
};

}  // namespace zhishen_motor_usb

int main(int argc, char** argv) {
  hy_diag::recorder().start("motor");
  hy_diag::event("PROCESS_START");
  try {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<zhishen_motor_usb::ZhiShenMotorUsbNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  node.reset();
  hy_diag::event("PROCESS_EXIT",hy_diag::Object().num("exit_code",0).json());
  hy_diag::recorder().stop();
  return 0;
  } catch(const std::exception& e) {
    hy_diag::event("PROCESS_EXCEPTION",hy_diag::Object().str("what",e.what()).json());
    hy_diag::recorder().stop();throw;
  }
}
