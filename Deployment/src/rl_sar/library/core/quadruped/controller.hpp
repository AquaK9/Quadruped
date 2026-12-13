#pragma once
 
#include <array>
#include <cstddef>
#include <memory>
#include <string>

namespace quadruped {
constexpr std::size_t kJoints = 12, kFrame = 45, kHistory = 270;
using Joints = std::array<float, kJoints>;
using Vec3 = std::array<float, 3>;
using Quaternion = std::array<float, 4>;   
using Frame = std::array<float, kFrame>;
using History = std::array<float, kHistory>;
enum class Mode { Passive, Stand, Crouch, Locomotion, SafeStop };
const char* ModeName(Mode mode);
struct State {
    double time = 0;   
    Joints position{}, velocity{};   
    Vec3 gyro{};                     
    Quaternion orientation{1,0,0,0};
    bool valid = true;
     
     
     
     
    bool joints_valid = false;
    double joints_time = 0;
    bool imu_valid = false;
     
};
struct Command { Vec3 velocity{}; };  
struct Config {
    std::array<std::string, kJoints> names;
    Joints defaults{}, lower{}, upper{}, slew{}, kp{}, kd{}, effort{}, speed{}, saturation{};
    Joints crouch{0,0,0,0,.65f,-.65f,.65f,-.65f,1.35f,-1.35f,1.281544f,-1.35f};
    Joints stand{};  
    double posture_seconds = 4.0, handoff_seconds = 3.0;
    bool live_watchdog_retreat = false;
    Vec3 command_scale{}, command_lower{}, command_upper{};
    float gyro_scale{}, velocity_scale{}, observation_clip{}, action_clip{}, action_scale{};
    double dt{};
    int decimation{};
    float min_gravity_z{}, stand_position_tolerance{}, stand_velocity_tolerance{}, stand_seconds{};
    std::string model_path;
    static Config Load(const std::string& path);
    void Validate() const;
};
Vec3 ProjectedGravity(const Quaternion& body_to_world);
Frame Observation(const Config&, const State&, const Command&, const Joints& previous_action);
Joints FilterTarget(const Config&, const Joints& action, const Joints& previous_target);
Joints PDMotorTorque(const Config&, const State&, const Joints& target);
class Policy {
public:
    virtual ~Policy() = default;
    virtual Joints Infer(const History&) = 0;

     
    virtual void Submit(const History& history) {
        pending_action_ = Infer(history);
        pending_result_ = true;
    }

    virtual bool TryReceive(Joints& action) {
        if (!pending_result_) return false;
        action = pending_action_;
        pending_result_ = false;
        return true;
    }

     
    virtual void ResetSession() {
        pending_result_ = false;
    }

private:
    Joints pending_action_{};
    bool pending_result_ = false;
};
std::shared_ptr<Policy> LoadTorchPolicy(const std::string& path);
struct Output {
    Joints torque{}, target{}, action{};
    bool policy_updated = false;
    Mode mode = Mode::Passive;
};
class Controller {
public:
    Controller(Config config, std::shared_ptr<Policy> policy);
     
    bool Request(Mode mode, const State& state);
     
    bool RequestSafetyPosture(Mode posture, const State& state);
    bool safety_posture_latched() const { return safety_posture_latched_; }
     
     
    bool RequestFaultCrouch(const State& state, const std::string& reason);
    bool fault_crouch_active() const { return fault_crouch_latched_ && mode_==Mode::Crouch; }
    const std::string& fault_crouch_reason() const { return fault_crouch_reason_; }
    Output Step(const State&, const Command&);
    void Stop(const std::string& reason);
     
     
    void Reset(bool source_automatic_reset = false);
    bool StandReady(const State&) const;
    Mode mode() const { return mode_; }
    bool transitioning() const;
    Mode destination_mode() const { return leaving_rl_?requested_posture_:mode_; }
    const std::string& fault() const { return fault_; }
    const History& history() const { return history_; }
    const Config& config() const { return cfg_; }
    std::size_t policy_steps() const { return policy_steps_; }
private:
    bool Valid(const State&) const;
    const char* FaultCrouchStateError(const State&) const;
    Output StepFaultCrouch(const State&);
    Config cfg_;
    std::shared_ptr<Policy> policy_;
    Mode mode_ = Mode::Passive;
    History history_{};
    Joints previous_action_{}, target_{}, transition_start_{}, policy_target_{};
    double transition_duration_ = 0;
    bool leaving_rl_ = false;
    bool safety_posture_latched_ = false;
    bool fault_crouch_latched_ = false;
    double fault_crouch_elapsed_ = 0;
    double fault_crouch_last_joint_time_ = 0;
    std::string fault_crouch_reason_;
    Mode requested_posture_ = Mode::Stand;
    std::size_t exit_ticks_ = 0;
    Command last_command_{}, exit_command_{};
    std::size_t tick_ = 0, policy_steps_ = 0;
    double last_time_ = -1;
    std::string fault_;
};
 
 
 
class HardwareAdapter {
public:
    virtual ~HardwareAdapter() = default;
    virtual State ReadPolicyOrderedState() = 0;
    virtual void DisableMotors() = 0;
    virtual void WriteTorqueOnly(const Joints& torque) = 0;
};
}   
