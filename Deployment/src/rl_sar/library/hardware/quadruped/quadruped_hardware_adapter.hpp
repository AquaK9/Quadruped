#pragma once

#include "controller.hpp"
#include "xsens_mti630.hpp"
#include "robstride_can.hpp"
#include <memory>
#include <string>

namespace quadruped {
struct ImuMounting {
     
    Quaternion base_from_sensor{};
    Quaternion wire_from_sensor{};  
    static ImuMounting IdentityForTesting() { return {{1,0,0,0}, {1,0,0,0}}; }
};

struct HardwareValidity {
    bool imu_mounting_verified = false;
    bool same_host_timestamps_verified = false;
};
class QuadrupedHardwareAdapter final : public HardwareAdapter {
public:
    explicit QuadrupedHardwareAdapter(ImuMounting mounting, uint16_t port = 15150,
                                     XsensMTi630::Clock clock = ImuMonotonicNowNs);
    QuadrupedHardwareAdapter(ImuMounting mounting, std::unique_ptr<rs04::RobstrideCan> motors,
                             HardwareValidity validity, uint16_t port = 15150,
                             XsensMTi630::Clock clock = ImuMonotonicNowNs);
    ~QuadrupedHardwareAdapter() override;
    void ConnectMotorBridge(const std::string& socket_path);
     
    void RequestEnableMotors();
    void RequestDampedStop();
    void SendStartupZeroTorque();
    State ReadPolicyOrderedState() override;
     
    void DisableMotors() override;
     
    void WriteTorqueOnly(const Joints& torque) override;
     
     
    void WriteFaultCrouchTorque(const State& measured,const Joints& torque);
    bool imu_valid() const { return imu_valid_; }  
    const XsensStats& imu_stats() const { return receiver_.stats(); }
    uint16_t port() const { return receiver_.port(); }
private:
    Quaternion base_from_sensor_, base_from_wire_;
    XsensMTi630 receiver_;
    XsensMTi630::Clock clock_;
    bool imu_valid_ = false;
    std::unique_ptr<rs04::RobstrideCan> motors_;
    HardwareValidity validity_{};
    int bridge_fd_ = -1;
    bool last_state_valid_ = false;
    uint64_t last_state_ns_ = 0;
    bool last_joints_valid_ = false;
    uint64_t last_joints_ns_ = 0;
    std::array<uint64_t,kJoints> last_joint_times_ns_{};
    Joints last_joint_position_{},last_joint_velocity_{};
};
}  
