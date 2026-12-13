#include <cstdio>
#include "quadruped_hardware_adapter.hpp"

#include <limits>
#include <algorithm>
#include <utility>
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace quadruped {
QuadrupedHardwareAdapter::QuadrupedHardwareAdapter(ImuMounting mounting, uint16_t port,
                                                 XsensMTi630::Clock clock)
    : base_from_sensor_(imu::CheckedRotation(mounting.base_from_sensor)),
      base_from_wire_(imu::CheckedRotation(imu::Multiply(base_from_sensor_,
                          imu::Conjugate(imu::CheckedRotation(mounting.wire_from_sensor))))),
      receiver_(port, mounting.wire_from_sensor, clock), clock_(clock) {}

QuadrupedHardwareAdapter::QuadrupedHardwareAdapter(ImuMounting mounting,
    std::unique_ptr<rs04::RobstrideCan> motors,HardwareValidity validity,uint16_t port,XsensMTi630::Clock clock)
    : QuadrupedHardwareAdapter(mounting,port,clock) {
    if(!motors)throw std::invalid_argument("Missing motor receiver");
    motors_=std::move(motors);validity_=validity;
}

State QuadrupedHardwareAdapter::ReadPolicyOrderedState() {
    State state;
    state.valid = false;  
    state.joints_valid = false;
    state.joints_time = 0;
    state.imu_valid = false;
    const float unknown = std::numeric_limits<float>::quiet_NaN();
    state.position.fill(unknown);  
    state.velocity.fill(unknown);
    state.orientation.fill(unknown);
    state.gyro.fill(unknown);
    state.time = std::numeric_limits<double>::quiet_NaN();
    imu_valid_ = false;
    last_state_valid_ = false;
    last_state_ns_ = 0;
    last_joints_valid_ = false;
    last_joints_ns_ = 0;
    last_joint_times_ns_.fill(0);
    if(motors_) motors_->Poll();

    XsensSample sample{};
    if (receiver_.PollLatest(sample)) {
         
        auto orientation = imu::Multiply(sample.quaternion, imu::Conjugate(base_from_sensor_));
        const auto gyro = imu::Rotate(base_from_wire_, sample.gyro);
        const auto gravity = imu::Rotate(base_from_wire_, sample.gravity);
        if (imu::Normalize(orientation) && imu::Finite(gyro) && imu::Finite(gravity) &&
            imu::Distance(imu::Gravity(orientation), gravity) <= imu::kGravityTolerance &&
            receiver_.IsFresh(sample)) {
            state.orientation = orientation;
            state.gyro = gyro;  
             
             
            state.time = double(sample.host_time_ns)*1e-9;
            imu_valid_ = true;
            state.imu_valid = validity_.imu_mounting_verified &&
                validity_.same_host_timestamps_verified;
        }
    }
     
    if(motors_) {
        const auto joints=motors_->Read();
        state.position=joints.position;state.velocity=joints.velocity;
        if(imu_valid_&&!receiver_.IsFresh(sample)) {
            imu_valid_=false;
            state.imu_valid=false;
            state.orientation.fill(unknown);
            state.gyro.fill(unknown);
            state.time=std::numeric_limits<double>::quiet_NaN();
        }
        state.joints_valid=joints.complete&&joints.calibrated&&
            validity_.same_host_timestamps_verified;
        if(state.joints_valid) {
            state.joints_time=double(joints.oldest_ns)*1e-9;
            last_joints_valid_=true;
            last_joints_ns_=joints.oldest_ns;
            last_joint_position_=state.position;
            last_joint_velocity_=state.velocity;
            for(std::size_t i=0;i<kJoints;++i)
                last_joint_times_ns_[i]=motors_->samples()[i].time_ns;
        }
        const auto oldest=std::min(joints.oldest_ns,sample.host_time_ns);
        const auto newest=std::max(joints.newest_ns,sample.host_time_ns);
        state.valid=state.joints_valid&&state.imu_valid&&receiver_.IsFresh(sample)&&
            newest-oldest<=uint64_t(rs04::RobstrideCan::kMaxSpreadMs*1e6);
        if(state.valid) {

            state.time = double(oldest)*1e-9;
            last_state_valid_ = true;
            last_state_ns_ = oldest;
        }
    }
    return state;
}
namespace {
struct BridgeMessage {
    char magic[4] = {'G','L','T','R'};
    uint8_t operation = 0;
    uint8_t reserved[3]{};
    float torque[12]{};
    uint64_t sent_ns = 0;
};

static_assert(sizeof(BridgeMessage)==64,
              "Python/C++ motor IPC packet mismatch");

void ValidateMotorTorque(const Joints& torque) {
    for(float value:torque)
        if(!std::isfinite(value)||std::abs(value)>110.0f)
            throw std::runtime_error("Invalid requested motor torque");
}

void SendBridgeMessage(int fd, uint8_t op, const Joints& torque) {
    BridgeMessage message;
    message.operation=op;
    std::copy(torque.begin(),torque.end(),message.torque);
    message.sent_ns=ImuMonotonicNowNs();

    if(::send(fd,&message,sizeof(message),
              MSG_DONTWAIT|MSG_NOSIGNAL)!=
              static_cast<ssize_t>(sizeof(message)))
        throw std::runtime_error("Motor bridge IPC send failed");
}
}

QuadrupedHardwareAdapter::~QuadrupedHardwareAdapter() {
    if(bridge_fd_>=0) ::close(bridge_fd_);
}

void QuadrupedHardwareAdapter::ConnectMotorBridge(
    const std::string& socket_path) {

    if(bridge_fd_>=0)
        throw std::logic_error("Motor bridge already connected");

    sockaddr_un address{};

    if(socket_path.empty() ||
       socket_path.size()>=sizeof(address.sun_path))
        throw std::invalid_argument("Invalid bridge path");

    address.sun_family=AF_UNIX;
    std::memcpy(address.sun_path,
                socket_path.c_str(),socket_path.size()+1);

    int fd=::socket(AF_UNIX,
                    SOCK_DGRAM|SOCK_CLOEXEC|SOCK_NONBLOCK,0);

    if(fd<0)
        throw std::runtime_error("Cannot create IPC socket");

    if(::connect(fd,
       reinterpret_cast<sockaddr*>(&address),
       sizeof(address))<0) {
        ::close(fd);
        throw std::runtime_error("Cannot connect to Python motor bridge");
    }

    bridge_fd_=fd;
}

void QuadrupedHardwareAdapter::RequestEnableMotors() {
    if (bridge_fd_ < 0)
        throw std::logic_error("Motor bridge not connected");

    Joints zero{};
    SendBridgeMessage(bridge_fd_, 'E', zero);
}


void QuadrupedHardwareAdapter::SendStartupZeroTorque() {
    if (bridge_fd_ < 0)
        throw std::logic_error("Motor bridge not connected");

    Joints zero{};
    SendBridgeMessage(bridge_fd_, 'T', zero);
}

void QuadrupedHardwareAdapter::RequestDampedStop() {
    if (bridge_fd_ < 0)
        throw std::logic_error("Motor bridge not connected");
    Joints zero{};
    SendBridgeMessage(bridge_fd_, 'P', zero);
}

void QuadrupedHardwareAdapter::DisableMotors() {
    if(bridge_fd_<0) return;
    Joints zero{};
    SendBridgeMessage(bridge_fd_,'D',zero);
}

void QuadrupedHardwareAdapter::WriteTorqueOnly(
    const Joints& torque) {

    if(bridge_fd_<0)
        throw std::logic_error("Motor bridge not connected");

    const uint64_t now=clock_();

    if(!last_state_valid_ || !last_state_ns_ ||
       last_state_ns_>now ||
       now-last_state_ns_>50000000ULL) {
        const double age_ms =
            last_state_ns_ && last_state_ns_ <= now
            ? double(now - last_state_ns_) / 1e6
            : -1.0;

        std::fprintf(stderr,
            "STALE_TORQUE_GUARD valid=%d sensor_age_ms=%.3f limit_ms=50.000\\n",
            int(last_state_valid_), age_ms);

        throw std::runtime_error("Invalid or stale robot state");
    }

     
    const Joints& motor_torque = torque;

     
     
    ValidateMotorTorque(motor_torque);

    SendBridgeMessage(bridge_fd_, 'T', motor_torque);
}

void QuadrupedHardwareAdapter::WriteFaultCrouchTorque(const State& measured,const Joints& torque) {
    if(bridge_fd_<0)
        throw std::logic_error("Motor bridge not connected");

    const uint64_t now=clock_();
    const uint64_t max_age_ns=uint64_t(rs04::RobstrideCan::kMaxAgeMs*1e6);
    if(!motors_||!validity_.same_host_timestamps_verified||!last_joints_valid_||
       !last_joints_ns_||last_joints_ns_>now||now-last_joints_ns_>max_age_ns)
        throw std::runtime_error("Fault crouch requires fresh calibrated joint feedback");
    if(!measured.joints_valid||!std::isfinite(measured.joints_time)||
       measured.joints_time!=double(last_joints_ns_)*1e-9||
       measured.position!=last_joint_position_||measured.velocity!=last_joint_velocity_)
        throw std::runtime_error("Fault crouch torque does not match the measured joint snapshot");

     
     
     
    const auto joints=motors_->Read();
    if(!joints.complete||!joints.calibrated)
        throw std::runtime_error("Fault crouch joint feedback became invalid");
    for(std::size_t i=0;i<kJoints;++i)
        if(motors_->samples()[i].time_ns!=last_joint_times_ns_[i])
            throw std::runtime_error("Fault crouch joint snapshot changed before torque send");

    ValidateMotorTorque(torque);
    SendBridgeMessage(bridge_fd_,'T',torque);
}
}  
