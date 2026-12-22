#include <gtest/gtest.h>

#include <future>
#include <limits>

#include "user_control.hpp"

namespace {
using namespace std::chrono_literals;
using Mode = unitree::robot::g1::InternalFsmMode;
using Clock = std::chrono::steady_clock;

struct FakeLoco {
  int fsm = 501;
  bool reject = false;
  std::atomic<int> holds{0};
  int passive = 0;

  int GetFsmId(int& id) {
    id = fsm;
    return 0;
  }

  int change(int target) {
    const int count = holds.load();
    EXPECT_GT(count, 0);
    std::this_thread::sleep_for(30ms);
    EXPECT_GT(holds.load(), count);
    if (reject) return -1;
    fsm = target;
    return 0;
  }

  int SwitchToUserCtrl() { return change(1000); }
  int SwitchToInternalCtrl(Mode mode) {
    if (mode == Mode::WALKRUN) return change(501);
    EXPECT_EQ(mode, Mode::PASSIVE);
    ++passive;
    fsm = 1;
    return 0;
  }
};

struct Handoff : testing::Test {
  std::atomic<bool> stop{false};
  UserControl ctrl{stop};
  FakeLoco client;
  using LowState = unitree_hg::msg::dds_::LowState_;
  std::shared_ptr<LowState> state = std::make_shared<LowState>();
  std::shared_ptr<MotorCommand> policy = std::make_shared<MotorCommand>();

  Handoff() {
    state->imu_state().quaternion()[0] = 1;
    state->motor_state()[LeftKnee].q() = 0.3f;
    state->motor_state()[LeftKnee].tau_est() = 8;
    policy->kp.fill(99);
    policy->kd.fill(2);
  }

  const MotorCommand* tick(bool stale = false) {
    const auto now = Clock::now();
    const auto torso = std::make_shared<unitree_hg::msg::dds_::IMUState_>(state->imu_state());
    return ctrl.select({state, now}, {torso, now}, {policy, stale ? now - 1s : now}, true);
  }

  std::string request(bool take, bool sent = true) {
    client.holds = 0;
    auto reply = std::async(std::launch::async, [&] { return ctrl.request(client, take); });
    while (reply.wait_for(2ms) != std::future_status::ready) {
      const auto* cmd = tick();
      if (!cmd) continue;
      if (cmd != policy.get() && !ctrl.faulted()) {
        EXPECT_EQ(cmd->q_target[LeftKnee], 0.3f);
        EXPECT_EQ(cmd->tau_ff[LeftKnee], 8);
        EXPECT_EQ(cmd->kp[LeftKnee], 99);
        ++client.holds;
      }
      ctrl.published(cmd, sent);
    }
    return reply.get();
  }
};

TEST_F(Handoff, RoundTrip) {
  EXPECT_EQ(tick(), nullptr);
  ASSERT_EQ(request(true), "OK");
  EXPECT_EQ(tick(), policy.get());
  EXPECT_EQ(request(false), "OK");
  EXPECT_EQ(tick(), nullptr);
  ctrl.shutdown(client);
  EXPECT_EQ(client.passive, 0);
}

TEST_F(Handoff, RejectedSwitchRetainsOwner) {
  client.reject = true;
  EXPECT_NE(request(true), "OK");
  EXPECT_EQ(tick(), nullptr);
  client.reject = false;
  ASSERT_EQ(request(true), "OK");
  client.reject = true;
  EXPECT_NE(request(false), "OK");
  EXPECT_EQ(tick(), policy.get());
  client.fsm = 501;
  ctrl.checkOwner(client);
  EXPECT_EQ(tick(), nullptr);
}

TEST_F(Handoff, RejectUnexpectedFsm) {
  client.fsm = 1;
  EXPECT_NE(request(true), "OK");
  EXPECT_EQ(client.holds, 0);
  EXPECT_EQ(tick(), nullptr);
}

TEST_F(Handoff, RejectMotionBeforeTakeover) {
  state->motor_state()[LeftKnee].dq() = 1.0f;
  EXPECT_NE(request(true), "OK");
  EXPECT_EQ(client.holds, 0);
  EXPECT_EQ(client.fsm, 501);
}

TEST_F(Handoff, RequireSuccessfulHoldWrite) {
  EXPECT_NE(request(true, false), "OK");
  EXPECT_EQ(client.fsm, 501);
  ctrl.shutdown(client);
  EXPECT_EQ(client.passive, 0);
}

TEST_F(Handoff, EmergencyIsLatched) {
  ASSERT_EQ(request(true), "OK");
  state->wireless_remote()[2] = 0x20;
  state->wireless_remote()[3] = 0x02;
  ctrl.checkRemote(*state);
  EXPECT_EQ(tick()->kp[0], 0);
  state->wireless_remote().fill(0);
  ctrl.checkRemote(*state);
  EXPECT_EQ(tick()->kd[0], 8);
  EXPECT_NE(request(false), "OK");
  ctrl.shutdown(client);
  EXPECT_EQ(client.passive, 1);
}

TEST_F(Handoff, StalePolicy) {
  ASSERT_EQ(request(true), "OK");
  EXPECT_EQ(tick(true)->kp[0], 0);
  EXPECT_TRUE(ctrl.faulted());
}

TEST_F(Handoff, InvalidPolicy) {
  ASSERT_EQ(request(true), "OK");
  policy->q_target[0] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(tick()->kp[0], 0);
  EXPECT_TRUE(ctrl.faulted());
}
}  // namespace
