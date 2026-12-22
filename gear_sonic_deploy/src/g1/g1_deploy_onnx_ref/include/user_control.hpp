#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <thread>

#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/g1/loco/g1_loco_client.hpp>

#include "robot_parameters.hpp"
#include "utils.hpp"

// Only the main thread makes RPCs. The 500 Hz writer never waits for the client.
class UserControl {
  using Clock = std::chrono::steady_clock;
  using LowState = unitree_hg::msg::dds_::LowState_;
  using IMU = unitree_hg::msg::dds_::IMUState_;
  using Mode = unitree::robot::g1::InternalFsmMode;
  enum class Phase { Standby, Arm, Hold, Active, Fault };
  static constexpr int kUser = 1000;

  std::atomic<Phase> phase_{Phase::Standby};
  std::atomic<bool> ready_{false};
  std::atomic<bool> emergency_{false};
  bool may_own_ = false;  // Main thread only, including ambiguous RPC outcomes.
  MotorCommand hold_{}, damping_{};
  Clock::time_point stable_since_ = Clock::now();
  const std::atomic<bool>& stop_;
  bool stopping() const { return stop_ || interrupted || emergency_; }

  static bool walking(int id) {
    return id == 500 || id == 501 || id == 801 || id == 802;
  }

  // The deployment target uses -ffast-math.
  static bool finite(float x) {
    return (std::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
  }

  static bool validImu(const IMU& imu) {
    float norm = 0;
    for (float q : imu.quaternion()) {
      if (!finite(q)) return false;
      norm += q * q;
    }
    for (float v : imu.gyroscope()) if (!finite(v)) return false;
    for (float v : imu.accelerometer()) if (!finite(v)) return false;
    return norm > 0.9f && norm < 1.1f;
  }

  static bool healthy(const LowState& state, const MotorCommand& policy, bool& still) {
    const auto& imu = state.imu_state();
    if (!validImu(imu)) return false;
    const auto& q = imu.quaternion();
    const float tilt = q[1] * q[1] + q[2] * q[2];  // sin²(tilt / 2)
    if (tilt > 0.06f) return false;
    still = tilt < 0.01f;
    for (float v : imu.gyroscope()) still &= std::abs(v) < 0.3f;
    for (int i = 0; i < G1_NUM_MOTOR; ++i) {
      const auto& m = state.motor_state()[i];
      if (m.motorstate() || !finite(m.q()) || !finite(m.dq()) || !finite(m.tau_est()) ||
          !finite(policy.q_target[i]) || !finite(policy.kp[i]) || !finite(policy.kd[i])) return false;
      still &= std::abs(m.dq()) < 0.5f && policy.kp[i] > 0 && policy.kd[i] > 0;
    }
    still &= std::abs(state.motor_state()[LeftKnee].q()) < 0.9f &&
             std::abs(state.motor_state()[RightKnee].q()) < 0.9f;
    return true;
  }

  template<class Predicate>
  bool waitFor(Predicate done, int timeout_ms) const {
    using namespace std::chrono_literals;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    do {
      if (stopping() || faulted()) return false;
      if (done()) return !stopping() && !faulted();
      std::this_thread::sleep_for(2ms);
    } while (Clock::now() < deadline);
    return false;
  }

public:
  static inline std::atomic<bool> interrupted{false};

  explicit UserControl(const std::atomic<bool>& stop) : stop_(stop) {
    damping_.kd.fill(8.0f);
  }

  bool faulted() const { return phase_ == Phase::Fault || emergency_; }

  void checkRemote(const LowState& state) {
    const auto& remote = state.wireless_remote();
    if ((remote[2] & 0x20) && (remote[3] & 0x02)) emergency_ = true;  // Raw L2+B
  }

  bool active() const { return phase_ == Phase::Active; }

  // Called only by the writer. Freeze one measured pose and its support torques.
  const MotorCommand* select(const TimestampedData<LowState>& state,
                             const TimestampedData<IMU>& torso,
                             const TimestampedData<MotorCommand>& policy, bool idle) {
    using namespace std::chrono_literals;
    bool still = false;
    const bool valid = !stopping() && state.data && state.GetAgeMs() < 50 &&
        torso.data && torso.GetAgeMs() < 100 && validImu(*torso.data) &&
        policy.data && policy.GetAgeMs() < 100 && healthy(*state.data, *policy.data, still);
    const auto now = Clock::now();
    if (!valid || !still || !idle) stable_since_ = now;
    ready_ = now - stable_since_ >= 250ms;
    const auto phase = phase_.load();
    if (phase == Phase::Standby) return nullptr;
    if (!valid || phase == Phase::Fault) {
      phase_ = Phase::Fault;
      return &damping_;
    }
    if (phase == Phase::Active) return policy.data.get();
    if (phase == Phase::Arm) {
      hold_.kp = policy.data->kp;
      hold_.kd = policy.data->kd;
      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        const auto& m = state.data->motor_state()[i];
        hold_.q_target[i] = m.q();
        const bool wrist = i == LeftWristPitch || i == LeftWristYaw ||
                           i == RightWristPitch || i == RightWristYaw;
        const bool ankle = i == LeftAnklePitch || i == LeftAnkleRoll ||
                           i == RightAnklePitch || i == RightAnkleRoll;
        const float limit = wrist ? 5.f : (ankle || i >= WaistRoll ? 25.f : 80.f);
        hold_.tau_ff[i] = std::clamp(m.tau_est(), -limit, limit);
      }
    }
    return &hold_;
  }

  void published(const MotorCommand* sent, bool ok) {
    auto expected = Phase::Arm;
    if (!ok && phase_ != Phase::Standby) phase_ = Phase::Fault;
    if (ok && sent == &hold_) phase_.compare_exchange_strong(expected, Phase::Hold);
  }

  template<class Client>
  const char* request(Client& client, bool take) {
    int id = -1;
    const auto before = phase_.load();
    if (before == Phase::Fault || stopping()) return "Handoff interrupted";
    if (take == active()) {
      if (client.GetFsmId(id) == 0 && !faulted() && (take ? id == kUser : walking(id))) return "OK";
      return "Unexpected G1 FSM";
    }
    const auto settled = Clock::now() + std::chrono::milliseconds(250);
    if (!waitFor([&] { return Clock::now() >= settled && ready_; }, 3000))
      return "Need fresh idle policy and stationary upright G1";
    if (client.GetFsmId(id) != 0 || !ready_ || stopping() || faulted())
      return "Could not verify G1 state";
    if (take && !walking(id)) return "G1 must be in WALKRUN";
    if (!take && id != kUser) {
      phase_ = Phase::Standby;
      may_own_ = false;
      return walking(id) ? "OK" : "G1 is not in user control";
    }

    auto expected = before;
    if (!phase_.compare_exchange_strong(expected, Phase::Arm)) return "Handoff interrupted";
    if (!waitFor([&] { return phase_ == Phase::Hold; }, 100) || !ready_) {
      expected = Phase::Arm;
      if (!phase_.compare_exchange_strong(expected, before)) {
        expected = Phase::Hold;
        phase_.compare_exchange_strong(expected, before);
      }
      return "Could not publish stable hold";
    }
    may_own_ = true;
    const int result = take ? client.SwitchToUserCtrl() : client.SwitchToInternalCtrl(Mode::WALKRUN);
    const bool confirmed = waitFor([&] {
      return client.GetFsmId(id) == 0 && (take ? id == kUser : walking(id));
    }, take ? 300 : 500);

    expected = Phase::Hold;
    if (confirmed && phase_.compare_exchange_strong(expected, take ? Phase::Active : Phase::Standby)) {
      may_own_ = take;
      return "OK";
    }

    // Keep balancing on a rejected return. Never re-arm after an emergency.
    if (!take && id == kUser) {
      phase_.compare_exchange_strong(expected, Phase::Active);
    } else if (take && client.GetFsmId(id) == 0 && walking(id)) {
      may_own_ = false;
      phase_.compare_exchange_strong(expected, Phase::Standby);
    } else {
      phase_ = Phase::Fault;
    }
    return result ? "G1 switch RPC failed" : "G1 switch not confirmed";
  }

  // A return can complete after the request timed out.
  template<class Client>
  void checkOwner(Client& client) {
    int id = -1;
    if (active() && client.GetFsmId(id) == 0 && id != kUser) {
      may_own_ = false;
      phase_ = Phase::Standby;
      std::cerr << "[UserControl] G1 left user control, FSM " << id << std::endl;
    }
  }

  template<class Client>
  void shutdown(Client& client) {
    if (!may_own_) return;
    phase_ = Phase::Fault;
    std::cerr << "[UserControl] Emergency stop, requesting PASSIVE" << std::endl;
    for (int attempt = 0; attempt < 3; ++attempt) {
      client.SwitchToInternalCtrl(Mode::PASSIVE);
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      int id = -1;
      if (client.GetFsmId(id) == 0 && id == 1) return;
    }
    std::cerr << "[UserControl] PASSIVE unconfirmed, use external emergency stop!" << std::endl;
  }
};
