#include "zhishen_motor_usb/motor_manager.hpp"

#include <chrono>
#include <cstdio>
#include <thread>

namespace zhishen_motor_usb {

MotorManager::MotorManager() = default;
MotorManager::~MotorManager() { close(); }

bool MotorManager::init(const ManagerConfig& cfg) {
  cfg_ = cfg;

  active_channels_.clear();
  for (uint8_t ch : cfg_.channels) {
    if (ch >= kNumChannels) {
      std::fprintf(stderr, "[zhishen_motor_usb] invalid channel %u\n", ch);
      return false;
    }
    auto c = std::make_unique<CanChannel>();
    ChannelConfig ccfg{};
    ccfg.channel               = ch;
    ccfg.iface                 = cfg_.iface_names[ch];
    ccfg.arbitration_baudrate  = cfg_.arbitration_baudrate;
    ccfg.data_baudrate         = cfg_.data_baudrate;
    ccfg.sample_point          = cfg_.sample_point;
    ccfg.tx_rate_hz            = cfg_.tx_rate_hz;
    ccfg.feedback_timeout_s    = cfg_.feedback_timeout_s;
    ccfg.profiles              = cfg_.motor_layout[ch];
    if (!c->open(ccfg)) return false;
    channels_[ch] = std::move(c);
    active_channels_.push_back(ch);
  }
  return true;
}

bool MotorManager::start() {
  if (running_) return true;
  for (uint8_t ch : active_channels_) {
    if (!channels_[ch]->start()) return false;
  }
  running_ = true;
  return true;
}

void MotorManager::stop() {
  if (!running_) return;
  for (uint8_t ch : active_channels_) channels_[ch]->stop();
  running_ = false;
}

void MotorManager::close() {
  stop();
  for (auto& c : channels_) c.reset();
  active_channels_.clear();
}

CanChannel* MotorManager::channelByIndex(uint8_t ch) {
  if (ch >= kNumChannels) return nullptr;
  return channels_[ch].get();
}

const CanChannel* MotorManager::channelByIndex(uint8_t ch) const {
  if (ch >= kNumChannels) return nullptr;
  return channels_[ch].get();
}

void MotorManager::setCommand(uint8_t channel, uint8_t motor_id, const DesiredCommand& cmd) {
  if (auto* c = channelByIndex(channel)) c->setCommand(motor_id, cmd);
}
void MotorManager::enable(uint8_t channel, uint8_t motor_id) {
  if (auto* c = channelByIndex(channel)) c->enableMotor(motor_id);
}
void MotorManager::disable(uint8_t channel, uint8_t motor_id) {
  if (auto* c = channelByIndex(channel)) c->disableMotor(motor_id);
}
void MotorManager::zero(uint8_t channel, uint8_t motor_id) {
  if (auto* c = channelByIndex(channel)) c->zeroMotor(motor_id);
}

void MotorManager::enableAll() {
  for (uint8_t ch : active_channels_) {
    for (uint8_t id = 1; id <= kMotorsPerCh; ++id) {
      if (cfg_.motor_layout[ch][id - 1].type != MotorType::None)
        channels_[ch]->enableMotor(id);
    }
  }
}
void MotorManager::disableAll() {
  for (uint8_t ch : active_channels_) {
    for (uint8_t id = 1; id <= kMotorsPerCh; ++id) {
      if (cfg_.motor_layout[ch][id - 1].type != MotorType::None)
        channels_[ch]->disableMotor(id);
    }
  }
}
void MotorManager::zeroAll() {
  for (uint8_t ch : active_channels_) {
    for (uint8_t id = 1; id <= kMotorsPerCh; ++id) {
      if (cfg_.motor_layout[ch][id - 1].type != MotorType::None)
        channels_[ch]->zeroMotor(id);
    }
  }
}

MotorFeedback MotorManager::getFeedback(uint8_t channel, uint8_t motor_id) const {
  if (auto* c = channelByIndex(channel)) return c->getFeedback(motor_id);
  return {};
}
bool MotorManager::isEnabled(uint8_t channel, uint8_t motor_id) const {
  if (auto* c = channelByIndex(channel)) return c->isEnabled(motor_id);
  return false;
}
bool MotorManager::isOnline(uint8_t channel, uint8_t motor_id) const {
  if (auto* c = channelByIndex(channel)) return c->isOnline(motor_id);
  return false;
}
MotorProfile MotorManager::getProfile(uint8_t channel, uint8_t motor_id) const {
  if (channel >= kNumChannels || motor_id < 1 || motor_id > kMotorsPerCh) return {};
  return cfg_.motor_layout[channel][motor_id - 1];
}

}  // namespace zhishen_motor_usb
