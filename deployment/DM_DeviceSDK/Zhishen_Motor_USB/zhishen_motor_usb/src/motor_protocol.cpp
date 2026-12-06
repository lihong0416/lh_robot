#include "zhishen_motor_usb/motor_protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace zhishen_motor_usb::protocol {
namespace {
inline uint16_t float_to_u16(float v, float lo, float hi) {
  if (v < lo) v = lo;
  if (v > hi) v = hi;
  const float n = (v - lo) / (hi - lo);
  return static_cast<uint16_t>(n * 65535.0f + 0.5f);
}

inline float u16_to_float(uint16_t v, float lo, float hi) {
  return static_cast<float>(v) * (hi - lo) / 65535.0f + lo;
}

inline void write_u16_le(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFF);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

inline uint16_t read_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

inline void fill_disable(uint8_t* slot) {
  std::memset(slot, 0xFF, kJointCmdLen);
  slot[9] = 0xFD;
}

inline void fill_enable(uint8_t* slot) {
  std::memset(slot, 0xFF, kJointCmdLen);
  slot[9] = 0xFC;
}

inline void fill_zero(uint8_t* slot) {
  std::memset(slot, 0xFF, kJointCmdLen);
  slot[9] = 0xEF;
}

inline void fill_padding(uint8_t* slot) {
  std::memset(slot, 0xFF, kJointCmdLen);
}

inline void fill_run(uint8_t* slot, const DesiredCommand& c, const MotorProfile& p) {
  write_u16_le(&slot[0], float_to_u16((c.position - p.position_offset) * p.signs.position,
                                      p.ranges.position_min, p.ranges.position_max));
  write_u16_le(&slot[2], float_to_u16(c.velocity * p.signs.velocity,
                                      p.ranges.velocity_min, p.ranges.velocity_max));
  write_u16_le(&slot[4], float_to_u16(c.kp,       p.ranges.kp_min,       p.ranges.kp_max));
  write_u16_le(&slot[6], float_to_u16(c.kd,       p.ranges.kd_min,       p.ranges.kd_max));
  write_u16_le(&slot[8], float_to_u16(c.torque * p.signs.torque,
                                      p.ranges.torque_min,   p.ranges.torque_max));
}
}  // namespace

void apply_limits(DesiredCommand& cmd, const Limits& lim) {
  if (cmd.mode != Mode::Run) return;
  cmd.position = std::clamp(cmd.position, lim.position_min, lim.position_max);
  cmd.velocity = std::clamp(cmd.velocity, -lim.velocity_max, lim.velocity_max);
  cmd.kp       = std::clamp(cmd.kp,       0.0f,             lim.kp_max);
  cmd.kd       = std::clamp(cmd.kd,       0.0f,             lim.kd_max);
  cmd.torque   = std::clamp(cmd.torque,   -lim.torque_max,  lim.torque_max);
}

void build_channel_frame(uint8_t                                          msg_id_low,
                         uint8_t                                          msg_id_high,
                         const std::array<MotorProfile,   kMotorsPerCh>& profiles,
                         const std::array<DesiredCommand, kMotorsPerCh>& commands,
                         uint8_t                                          payload[kFramePayload]) {
  std::memset(payload, 0, kFramePayload);
  payload[0] = msg_id_low;
  payload[1] = msg_id_high;

  for (uint8_t slot = 0; slot < kProtocolSlots; ++slot) {
    uint8_t* p = &payload[2 + slot * kJointCmdLen];
    if (slot >= kMotorsPerCh) {
      fill_padding(p);
      continue;
    }
    const MotorProfile&   prof = profiles[slot];
    const DesiredCommand& cmd  = commands[slot];
    if (prof.type == MotorType::None) {
      fill_padding(p);
      continue;
    }
    switch (cmd.mode) {
      case Mode::Disable: fill_disable(p);                    break;
      case Mode::Enable:  fill_enable(p);                     break;
      case Mode::Zero:    fill_zero(p);                       break;
      case Mode::Run:     fill_run(p, cmd, prof);             break;
    }
  }
}

bool decode_feedback(const uint8_t*      payload,
                     int                 length,
                     const MotorProfile& profile,
                     MotorFeedback&      out) {
  if (payload == nullptr || length < kFeedbackLen) return false;
  out.msg_id      = read_u16_le(&payload[0]);
  const float pos_raw = u16_to_float(read_u16_le(&payload[2]),
                                     profile.ranges.position_min, profile.ranges.position_max);
  const float vel_raw = u16_to_float(read_u16_le(&payload[4]),
                                     profile.ranges.velocity_min, profile.ranges.velocity_max);
  const float tor_raw = u16_to_float(read_u16_le(&payload[6]),
                                     profile.ranges.torque_min,   profile.ranges.torque_max);
  out.position    = pos_raw * profile.signs.position + profile.position_offset;
  out.velocity    = vel_raw * profile.signs.velocity;
  out.torque      = tor_raw * profile.signs.torque;
  out.temperature = static_cast<float>(payload[8]) - 40.0f;
  out.status      = payload[9];
  out.voltage_raw = payload[10];
  out.enabled     = (payload[9] & 0x01) != 0;
  out.online      = true;
  out.last_update = std::chrono::steady_clock::now();
  return true;
}

}  // namespace zhishen_motor_usb::protocol
