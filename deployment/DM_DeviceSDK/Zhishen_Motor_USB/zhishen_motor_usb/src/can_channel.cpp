#include "zhishen_motor_usb/can_channel.hpp"
#include "zhishen_motor_usb/hy_diag.hpp"

#include <arpa/inet.h>
#include <cstdio>
#include <cstring>
#include <errno.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

namespace zhishen_motor_usb {

CanChannel::~CanChannel() { stop(); if (sock_ >= 0) { ::close(sock_); sock_ = -1; } }

ChannelDiagnostics CanChannel::diagnostics() const {
  return {tx_frames_.load(),rx_frames_.load(),diag_tx_failed_.load(),diag_rx_rejected_.load(),
    diag_tx_errno_.load(),diag_rx_errno_.load(),diag_last_tx_.load(),diag_last_rx_.load(),
    diag_max_gap_.load(),diag_rx_exited_.load()};
}

bool CanChannel::open(const ChannelConfig& cfg) {
  cfg_ = cfg;

  sock_ = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (sock_ < 0) {
    std::perror("socket(PF_CAN)");
    return false;
  }

  // Enable CAN FD frames
  int enable_fd = 1;
  if (::setsockopt(sock_, SOL_CAN_RAW, CAN_RAW_FD_FRAMES, &enable_fd, sizeof(enable_fd)) < 0) {
    std::perror("setsockopt CAN_RAW_FD_FRAMES");
    return false;
  }

  // Disable loopback
  int loopback = 0;
  ::setsockopt(sock_, SOL_CAN_RAW, CAN_RAW_LOOPBACK, &loopback, sizeof(loopback));

  ifreq ifr{};
  std::strncpy(ifr.ifr_name, cfg_.iface.c_str(), IFNAMSIZ);
  if (ioctl(sock_, SIOCGIFINDEX, &ifr) < 0) {
    std::perror("SIOCGIFINDEX");
    return false;
  }

  sockaddr_can addr{};
  addr.can_family  = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (::bind(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("bind(canX)");
    return false;
  }

  for (auto& fb : feedback_) {
    fb         = MotorFeedback{};
    fb.online  = false;
    fb.enabled = false;
  }
  for (auto& cmd : commands_) cmd = DesiredCommand{Mode::Disable, 0, 0, 0, 0, 0};
  return true;
}

bool CanChannel::start() {
  if (running_.exchange(true)) return true;
  tx_thread_ = std::thread([this] { txLoop(); });
  rx_thread_ = std::thread([this] { rxLoop(); });
  return true;
}

void CanChannel::stop() {
  if (!running_.exchange(false)) return;
  if (sock_ >= 0) ::shutdown(sock_, SHUT_RDWR);
  if (tx_thread_.joinable()) tx_thread_.join();
  if (rx_thread_.joinable()) rx_thread_.join();
}

void CanChannel::setCommand(uint8_t motor_id, const DesiredCommand& cmd) {
  if (!valid_id(motor_id)) return;
  std::lock_guard<std::mutex> lk(mtx_);
  DesiredCommand local = cmd;
  protocol::apply_limits(local, cfg_.profiles[kSlotIndex(motor_id)].limits);
  commands_[kSlotIndex(motor_id)] = local;
}

void CanChannel::enableMotor(uint8_t motor_id) {
  if (!valid_id(motor_id)) return;
  std::lock_guard<std::mutex> lk(mtx_);
  commands_[kSlotIndex(motor_id)] = DesiredCommand{Mode::Enable, 0, 0, 0, 0, 0};
}

void CanChannel::disableMotor(uint8_t motor_id) {
  if (!valid_id(motor_id)) return;
  std::lock_guard<std::mutex> lk(mtx_);
  commands_[kSlotIndex(motor_id)] = DesiredCommand{Mode::Disable, 0, 0, 0, 0, 0};
}

void CanChannel::zeroMotor(uint8_t motor_id) {
  if (!valid_id(motor_id)) return;
  std::lock_guard<std::mutex> lk(mtx_);
  commands_[kSlotIndex(motor_id)] = DesiredCommand{Mode::Zero, 0, 0, 0, 0, 0};
}

MotorFeedback CanChannel::getFeedback(uint8_t motor_id) const {
  if (!valid_id(motor_id)) return {};
  std::lock_guard<std::mutex> lk(mtx_);
  return feedback_[kSlotIndex(motor_id)];
}

bool CanChannel::isOnline(uint8_t motor_id) const {
  if (!valid_id(motor_id)) return false;
  std::lock_guard<std::mutex> lk(mtx_);
  return feedback_[kSlotIndex(motor_id)].online;
}

bool CanChannel::isEnabled(uint8_t motor_id) const {
  if (!valid_id(motor_id)) return false;
  std::lock_guard<std::mutex> lk(mtx_);
  return feedback_[kSlotIndex(motor_id)].enabled;
}

void CanChannel::buildAndSendOnce() {
  uint8_t                                       payload[kFramePayload];
  std::array<MotorProfile,   kMotorsPerCh>      profiles_snapshot;
  std::array<DesiredCommand, kMotorsPerCh>      commands_snapshot;

  {
    std::lock_guard<std::mutex> lk(mtx_);
    profiles_snapshot = cfg_.profiles;
    commands_snapshot = commands_;
    last_sent_        = commands_;
  }

  protocol::build_channel_frame(0x00, 0x00, profiles_snapshot, commands_snapshot, payload);

  canfd_frame frame{};
  frame.can_id = 0x00;           // host id 0
  frame.len    = kFramePayload;
  frame.flags  = CANFD_BRS;      // BRS on
  std::memcpy(frame.data, payload, kFramePayload);

  const ssize_t n = ::write(sock_, &frame, sizeof(frame));
  const int saved_errno=errno;
  if (n == static_cast<ssize_t>(sizeof(frame))) ++tx_frames_;
  if(n==static_cast<ssize_t>(sizeof(frame))){
    const double t=hy_diag::mono(),old=diag_last_tx_.exchange(t);
    if(old>0 && t-old>diag_max_gap_.load())diag_max_gap_=t-old;
  }else{++diag_tx_failed_;diag_tx_errno_=n<0?saved_errno:0;}
}

void CanChannel::refreshOnlineFlags() {
  using clock = std::chrono::steady_clock;
  const auto now    = clock::now();
  const auto cutoff = std::chrono::duration_cast<clock::duration>(
      std::chrono::duration<double>(cfg_.feedback_timeout_s));
  std::lock_guard<std::mutex> lk(mtx_);
  for (auto& fb : feedback_) {
    if (fb.last_update.time_since_epoch().count() == 0) {
      fb.online = false;
      continue;
    }
    fb.online = (now - fb.last_update) <= cutoff;
  }
}

void CanChannel::txLoop() {
  using clock = std::chrono::steady_clock;
  const double period_s = cfg_.tx_rate_hz > 0.0 ? 1.0 / cfg_.tx_rate_hz : 0.001;
  const auto period = std::chrono::duration_cast<clock::duration>(
      std::chrono::duration<double>(period_s));
  auto next = clock::now();

  uint32_t tick = 0;
  while (running_.load(std::memory_order_acquire)) {
    buildAndSendOnce();
    if ((++tick & 0x1F) == 0) refreshOnlineFlags();   // every 32 ticks

    next += period;
    auto now = clock::now();
    if (next < now) next = now + period;
    std::this_thread::sleep_until(next);
  }
}

void CanChannel::rxLoop() {
  while (running_.load(std::memory_order_acquire)) {
    canfd_frame frame{};
    const ssize_t n = ::read(sock_, &frame, sizeof(frame));
    if (n < 0) {
      if (errno == EINTR || errno == EAGAIN) continue;
      diag_rx_errno_=errno;
      break;  // socket closed or fatal
    }
    if (n < static_cast<ssize_t>(sizeof(canfd_frame))) {++diag_rx_rejected_;continue;}
    if (frame.can_id < 1 || frame.can_id > kMotorsPerCh) {++diag_rx_rejected_;continue;}
    const int slot = static_cast<int>(frame.can_id) - 1;
    const int payload_len = std::min<int>(frame.len, kFeedbackLen);

    std::lock_guard<std::mutex> lk(mtx_);
    if(!protocol::decode_feedback(frame.data, payload_len, cfg_.profiles[slot], feedback_[slot]))++diag_rx_rejected_;
    diag_last_rx_=hy_diag::mono();
    ++rx_frames_;
  }
  diag_rx_exited_=true;
}

}  // namespace zhishen_motor_usb
