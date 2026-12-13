#include "controller.hpp"
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <utility>

namespace quadruped {
namespace {
template<std::size_t N> std::array<float,N> Read(const YAML::Node& n, const char* key) {
    const auto values = n[key].as<std::vector<float>>();
    if (values.size()!=N) throw std::runtime_error(std::string("Invalid dimension: ")+key);
    std::array<float,N> out; std::copy(values.begin(),values.end(),out.begin()); return out;
}
template<class A> bool Finite(const A& a) {
    return std::all_of(a.begin(),a.end(),[](float v){return std::isfinite(v);});
}
float Smooth(double u) {u=std::clamp(u,0.0,1.0);return static_cast<float>(u*u*u*(10+u*(-15+6*u)));}
float Clip(float v,float lo,float hi) {return std::clamp(v,lo,hi);}
}
const char* ModeName(Mode m) {
    switch(m) {case Mode::Passive:return "passive";case Mode::Stand:return "stand";
        case Mode::Crouch:return "crouch";case Mode::Locomotion:return "locomotion";default:return "safe_stop";}
}
Config Config::Load(const std::string& path) {
    auto n=YAML::LoadFile(path)["quadruped/state_estimation_encoders"]; Config c;
    if(n["num_observations"].as<int>()!=45 || n["history_frames"].as<int>()!=6 ||
       n["num_actions"].as<int>()!=12 || !n["nominal_evaluation"].as<bool>() ||
       n["reset_history"].as<std::string>()!="source") throw std::runtime_error("Unsupported HIM contract");
    auto names=n["joint_names"].as<std::vector<std::string>>();
    if(names.size()!=kJoints) throw std::runtime_error("Expected twelve joint names");
    std::copy(names.begin(),names.end(),c.names.begin());
    c.defaults=Read<12>(n,"default_position");
    c.stand=n["stand_position"]?Read<12>(n,"stand_position"):c.defaults;
    if(n["posture_transition_seconds"])c.posture_seconds=n["posture_transition_seconds"].as<double>();
    if(n["rl_handoff_seconds"])c.handoff_seconds=n["rl_handoff_seconds"].as<double>(); c.lower=Read<12>(n,"target_lower");
    c.upper=Read<12>(n,"target_upper"); c.slew=Read<12>(n,"target_slew");
    c.kp=Read<12>(n,"kp"); c.kd=Read<12>(n,"kd"); c.effort=Read<12>(n,"effort_limit");
    c.speed=Read<12>(n,"velocity_limit"); c.saturation=Read<12>(n,"saturation_effort");
    c.command_scale=Read<3>(n,"command_scale"); c.command_lower=Read<3>(n,"command_lower");
    c.command_upper=Read<3>(n,"command_upper");
    c.gyro_scale=n["angular_velocity_scale"].as<float>(); c.velocity_scale=n["joint_velocity_scale"].as<float>();
    c.observation_clip=n["observation_clip"].as<float>(); c.action_clip=n["action_clip"].as<float>();
    c.action_scale=n["action_scale"].as<float>(); c.dt=n["control_dt"].as<double>(); c.decimation=n["decimation"].as<int>();
    auto s=n["safety"]; c.min_gravity_z=s["min_gravity_z"].as<float>();
    c.stand_position_tolerance=s["stand_position_tolerance"].as<float>();
    c.stand_velocity_tolerance=s["stand_velocity_tolerance"].as<float>(); c.stand_seconds=s["stand_min_seconds"].as<float>();
    c.model_path=(std::filesystem::path(path).parent_path()/n["model_name"].as<std::string>()).string();
    c.Validate(); return c;
}
void Config::Validate() const {
    const std::array<std::string,12> expected={"BL_hip_joint","BR_hip_joint","FL_hip_joint","FR_hip_joint",
      "BL_thigh_joint","BR_thigh_joint","FL_thigh_joint","FR_thigh_joint",
      "BL_calf_joint","BR_calf_joint","FL_calf_joint","FR_calf_joint"};
     
     
    const bool timing_200hz =
        std::abs(dt - 0.005) < 1e-9 && decimation == 4;

    const bool timing_400hz =
        std::abs(dt - 0.0025) < 1e-9 && decimation == 8;

    if (names != expected || !(timing_200hz || timing_400hz))
        throw std::runtime_error("Joint order/control period mismatch");
    for(auto* a:{&stand,&crouch,&defaults,&lower,&upper,&slew,&kp,&kd,&effort,&speed,&saturation})
        if(!Finite(*a)) throw std::runtime_error("Nonfinite control configuration");
    for(std::size_t i=0;i<12;i++) if(lower[i]>stand[i] || upper[i]<stand[i] || lower[i]>crouch[i] || upper[i]<crouch[i] || lower[i]>defaults[i] || upper[i]<defaults[i] || slew[i]<=0 ||
       kp[i]<0 || kd[i]<0 || effort[i]<=0 || speed[i]<=0 || saturation[i]<=0) throw std::runtime_error("Invalid motor configuration");
    if(!std::isfinite(posture_seconds)||posture_seconds<1||!std::isfinite(handoff_seconds)||handoff_seconds<1)throw std::runtime_error("Transition durations must be finite and >=1 second");
    if(!Finite(command_scale)||!Finite(command_lower)||!Finite(command_upper)||
       action_scale!=.25f||gyro_scale!=.25f||velocity_scale!=.05f||observation_clip!=100||action_clip!=100)
       throw std::runtime_error("Observation/action scale mismatch");
    for(int i=0;i<3;i++) if(command_lower[i]>command_upper[i]) throw std::runtime_error("Command range mismatch");
    if(!std::isfinite(min_gravity_z)||min_gravity_z>=0||min_gravity_z<=-1||
       !std::isfinite(stand_seconds)||stand_seconds<=0||!std::isfinite(stand_position_tolerance)||
       stand_position_tolerance<=0||!std::isfinite(stand_velocity_tolerance)||stand_velocity_tolerance<=0)
       throw std::runtime_error("Invalid safety configuration");
}
Vec3 ProjectedGravity(const Quaternion& q) {
     
    return {2*(q[0]*q[2]-q[1]*q[3]), -2*(q[2]*q[3]+q[0]*q[1]), 2*(q[1]*q[1]+q[2]*q[2])-1};
}
Frame Observation(const Config& c,const State& s,const Command& command,const Joints& previous) {
    Frame f{}; const auto gravity=ProjectedGravity(s.orientation);
    for(int i=0;i<3;i++) {
        f[i]=Clip(command.velocity[i],c.command_lower[i],c.command_upper[i])*c.command_scale[i];
        f[3+i]=s.gyro[i]*c.gyro_scale; f[6+i]=gravity[i];
    }
    for(int i=0;i<12;i++) { f[9+i]=s.position[i]-c.defaults[i]; f[21+i]=s.velocity[i]*c.velocity_scale; f[33+i]=previous[i]; }
    for(auto& v:f) v=Clip(v,-c.observation_clip,c.observation_clip);
    return f;
}
Joints FilterTarget(const Config& c,const Joints& action,const Joints& previous) {
    if(!Finite(action)) throw std::runtime_error("Nonfinite policy action");
    Joints result{};
    for(int i=0;i<12;i++) {
        const float desired=Clip(Clip(action[i],-c.action_clip,c.action_clip)*c.action_scale+c.defaults[i],c.lower[i],c.upper[i]);
        result[i]=Clip(previous[i]+Clip(desired-previous[i],-c.slew[i],c.slew[i]),c.lower[i],c.upper[i]);
    }
    return result;
}
Joints PDMotorTorque(const Config& c,const State& s,const Joints& target) {
    Joints tau{};
    for(int i=0;i<12;i++) {
         
        const float corner=c.speed[i]*(1+c.effort[i]/c.saturation[i]);
        const float velocity=Clip(s.velocity[i],-corner,corner);
        const float hi=std::min(c.saturation[i]*(1-velocity/c.speed[i]),c.effort[i]);
        const float lo=std::max(c.saturation[i]*(-1-velocity/c.speed[i]),-c.effort[i]);
        tau[i]=Clip(c.kp[i]*(target[i]-s.position[i])-c.kd[i]*s.velocity[i],lo,hi);
    }
    return tau;
}
Controller::Controller(Config c,std::shared_ptr<Policy> p):cfg_(std::move(c)),policy_(std::move(p)) {
    cfg_.Validate(); if(!policy_) throw std::runtime_error("Missing policy"); Reset();
}
bool Controller::Valid(const State& s) const {
    if(!s.valid||!std::isfinite(s.time)||!Finite(s.position)||!Finite(s.velocity)||!Finite(s.gyro)||!Finite(s.orientation)) return false;
    float norm=0; for(float v:s.orientation) norm+=v*v;
    return std::abs(norm-1)<.002f;
}
const char* Controller::FaultCrouchStateError(const State& s) const {
    if(!s.joints_valid || !std::isfinite(s.joints_time) || s.joints_time<=0 ||
       !Finite(s.position) || !Finite(s.velocity))
        return "Fault crouch: invalid joint feedback";
    for(std::size_t i=0;i<kJoints;++i)
        if(s.position[i]<cfg_.lower[i] || s.position[i]>cfg_.upper[i])
            return "Fault crouch: joint position outside safety limits";
     
     
    if(s.imu_valid) {
        if(!Finite(s.gyro) || !Finite(s.orientation))
            return "Fault crouch: invalid fresh IMU";
        float norm=0; for(float value:s.orientation) norm+=value*value;
        if(std::abs(norm-1)>=.002f)
            return "Fault crouch: invalid fresh IMU quaternion";
        if(ProjectedGravity(s.orientation)[2]>cfg_.min_gravity_z)
            return "body tilt exceeds safety limit";
    }
    return nullptr;
}
bool Controller::transitioning() const {
    if(fault_crouch_active()) {
        if(fault_crouch_elapsed_<transition_duration_) return true;
        for(std::size_t i=0;i<kJoints;++i)
            if(std::abs(target_[i]-cfg_.crouch[i])>1e-5f) return true;
        return false;
    }
    return mode_!=Mode::Passive && mode_!=Mode::SafeStop &&
        (leaving_rl_ || tick_*cfg_.dt<transition_duration_);
}
void Controller::Reset(bool automatic) {
    if(automatic && safety_posture_latched_) return;
    if(!automatic) {
        safety_posture_latched_=false;
        fault_crouch_latched_=false;
        fault_crouch_reason_.clear();
        fault_crouch_elapsed_=0;
        fault_crouch_last_joint_time_=0;
        history_.fill(0);
        previous_action_.fill(0);
        policy_steps_=0;
        policy_->ResetSession();
    }
    target_=cfg_.defaults; transition_start_=target_;policy_target_=target_;transition_duration_=0; tick_=0; last_time_=-1;
    if(!automatic) {mode_=Mode::Passive; fault_.clear();leaving_rl_=false;last_command_={};exit_command_={};}
     
     
     
}
void Controller::Stop(const std::string& reason) { mode_=Mode::SafeStop; fault_=reason; }
bool Controller::StandReady(const State& s) const {
    if(mode_!=Mode::Stand || tick_*cfg_.dt<transition_duration_+cfg_.stand_seconds || !Valid(s)) return false;
    for(int i=0;i<12;i++) if(std::abs(s.position[i]-cfg_.stand[i])>cfg_.stand_position_tolerance ||
       std::abs(target_[i]-cfg_.stand[i])>1e-5 || std::abs(s.velocity[i])>cfg_.stand_velocity_tolerance) return false;
    return true;
}
bool Controller::Request(Mode m,const State& s) {
    if(m==Mode::SafeStop) {Stop("operator stop");return true;}
     
     
    if(fault_crouch_latched_) return fault_crouch_active() && m==Mode::Crouch &&
        !FaultCrouchStateError(s) && s.joints_time>=fault_crouch_last_joint_time_;
    if(safety_posture_latched_) return m==mode_ &&
        (mode_==Mode::Stand || mode_==Mode::Crouch) && Valid(s) &&
        ProjectedGravity(s.orientation)[2]<=cfg_.min_gravity_z;
    if(m==Mode::Passive) {Reset();return true;}
    if(mode_==Mode::SafeStop || !Valid(s) || ProjectedGravity(s.orientation)[2]>cfg_.min_gravity_z) return false;
    if((m==Mode::Stand || m==Mode::Crouch) && mode_==Mode::Locomotion) {
        if(!leaving_rl_) {exit_command_=last_command_;exit_ticks_=0;}
        leaving_rl_=true;requested_posture_=m;return true;
    }
    if((m==Mode::Stand || m==Mode::Crouch) && mode_!=m) {
         
         
        if(mode_==Mode::Passive)
            for(int i=0;i<12;i++) if(s.position[i]<cfg_.lower[i]-.01f||s.position[i]>cfg_.upper[i]+.01f) return false;
        if(mode_==Mode::Passive)target_=s.position;
        transition_start_=target_;transition_duration_=cfg_.posture_seconds;
        const auto& destination=m==Mode::Crouch?cfg_.crouch:cfg_.stand;
        double distance=0;for(int i=0;i<12;i++)distance=std::max(distance,double(std::abs(destination[i]-target_[i])));
        if(distance<1e-5)transition_duration_=0;
        mode_=m; tick_=0; last_time_=-1; return true;
    }
    if(m==Mode::Locomotion && StandReady(s)) {
        policy_->ResetSession();
        transition_start_=target_;policy_target_=target_;transition_duration_=cfg_.handoff_seconds;
        mode_=m; history_.fill(0); previous_action_.fill(0); tick_=0; return true;
    }
    return m==mode_ && !leaving_rl_;
}
 
bool Controller::RequestSafetyPosture(Mode posture,const State& s) {
    if(fault_crouch_latched_) return fault_crouch_active() && posture==Mode::Crouch &&
        !FaultCrouchStateError(s) && s.joints_time>=fault_crouch_last_joint_time_;
    if ((posture!=Mode::Stand && posture!=Mode::Crouch) ||
        mode_==Mode::Passive || mode_==Mode::SafeStop || !Valid(s) ||
        ProjectedGravity(s.orientation)[2]>cfg_.min_gravity_z) return false;
    for (std::size_t i=0; i<kJoints; ++i)
        if (s.position[i]<cfg_.lower[i] || s.position[i]>cfg_.upper[i] ||
            !std::isfinite(target_[i]) || target_[i]<cfg_.lower[i] ||
            target_[i]>cfg_.upper[i]) return false;
     
    if (safety_posture_latched_ &&
        (mode_==Mode::Crouch || mode_==posture)) return true;

    policy_->ResetSession();   
    safety_posture_latched_=true;
    leaving_rl_=false;
    requested_posture_=posture;
    last_command_={}; exit_command_={}; exit_ticks_=0;
    history_.fill(0); previous_action_.fill(0);
    policy_target_=target_;
    if (mode_!=posture) {
        transition_start_=target_;   
        transition_duration_=cfg_.posture_seconds;
        mode_=posture;
        tick_=0;
        last_time_=-1;
    }
    return true;
}

 
bool Controller::RequestFaultCrouch(const State& s,const std::string& reason) {
    if(mode_==Mode::Passive || mode_==Mode::SafeStop || FaultCrouchStateError(s))
        return false;
    if(fault_crouch_latched_)
        return fault_crouch_active() && s.joints_time>=fault_crouch_last_joint_time_;
    for(std::size_t i=0;i<kJoints;++i)
        if(!std::isfinite(target_[i]) || target_[i]<cfg_.lower[i] || target_[i]>cfg_.upper[i])
            return false;

    policy_->ResetSession();
    fault_crouch_reason_=reason;
    fault_crouch_latched_=true;
    safety_posture_latched_=true;
    leaving_rl_=false;
    requested_posture_=Mode::Crouch;
    last_command_={}; exit_command_={}; exit_ticks_=0;
    history_.fill(0); previous_action_.fill(0);
    policy_target_=target_;
    transition_start_=target_;   
    transition_duration_=cfg_.posture_seconds;
    fault_crouch_elapsed_=0;
    fault_crouch_last_joint_time_=s.joints_time;
    mode_=Mode::Crouch;
    tick_=0;
    last_time_=-1;
    return true;
}

Output Controller::StepFaultCrouch(const State& s) {
    Output out; out.mode=mode_; out.target=target_;
    if(const char* error=FaultCrouchStateError(s)) {
        Stop(error); out.mode=mode_; return out;
    }
    if(s.joints_time<fault_crouch_last_joint_time_) {
        Stop("Fault crouch: joint timestamp moved backwards");
        out.mode=mode_; return out;
    }
     
     
     
    const double advance=std::min(s.joints_time-fault_crouch_last_joint_time_,cfg_.dt);
    fault_crouch_last_joint_time_=s.joints_time;
    fault_crouch_elapsed_=std::min(transition_duration_,fault_crouch_elapsed_+advance);
    const float blend=Smooth(fault_crouch_elapsed_/transition_duration_);
    for(std::size_t i=0;i<kJoints;++i) {
        const float desired=transition_start_[i]+blend*(cfg_.crouch[i]-transition_start_[i]);
         
         
        const float limit=static_cast<float>(cfg_.slew[i]*advance/(cfg_.dt*cfg_.decimation));
        target_[i]=Clip(target_[i]+Clip(desired-target_[i],-limit,limit),cfg_.lower[i],cfg_.upper[i]);
    }
    out.target=target_;
    out.torque=PDMotorTorque(cfg_,s,target_);
    if(!Finite(out.torque)) {
        Stop("Nonfinite fault-crouch torque"); out.torque.fill(0);
    }
    ++tick_; out.mode=mode_;
    return out;
}

Output Controller::Step(const State& s,const Command& command) {
    if(fault_crouch_active()) return StepFaultCrouch(s);
    Output out; out.target=target_; out.action=previous_action_; out.mode=mode_;
    if(!Valid(s)||!Finite(command.velocity)) Stop("invalid sensor or command");
    if(mode_==Mode::Passive||mode_==Mode::SafeStop) {out.mode=mode_; return out;}
    if(last_time_>=0 && (s.time<=last_time_ || std::abs((s.time-last_time_)-cfg_.dt)>cfg_.dt*.5)) Stop("stale or discontinuous state timestamp");
    if(ProjectedGravity(s.orientation)[2]>cfg_.min_gravity_z) Stop("body tilt exceeds safety limit");
    last_time_=s.time;
    if(mode_==Mode::SafeStop) {out.mode=mode_;return out;}
    if(leaving_rl_ && exit_ticks_*cfg_.dt>=cfg_.handoff_seconds) {
        mode_=requested_posture_;transition_start_=target_;transition_duration_=cfg_.posture_seconds;
        tick_=0;leaving_rl_=false;
    }
    Command effective=command;
    if(mode_==Mode::Locomotion) {
        const float ramp=leaving_rl_?1-Smooth(exit_ticks_*cfg_.dt/cfg_.handoff_seconds):Smooth(tick_*cfg_.dt/cfg_.handoff_seconds);
        for(int i=0;i<3;i++)effective.velocity[i]=ramp*(leaving_rl_?exit_command_.velocity[i]:command.velocity[i]);
        last_command_=effective;
    }
    bool policy_call=false;
    try {
         
        if(tick_%cfg_.decimation==0 && mode_==Mode::Locomotion) {
            auto f=Observation(cfg_,s,effective,previous_action_);
            std::move_backward(history_.begin(),history_.end()-kFrame,history_.end());
            std::copy(f.begin(),f.end(),history_.begin());
            policy_call=true;
            policy_->Submit(history_);
            policy_call=false;
        }

         
        if(mode_==Mode::Locomotion) {
            Joints action{};
            policy_call=true;
            const bool received=policy_->TryReceive(action);
            policy_call=false;
            if(received) {
                 
                 
                if(!Finite(action)) {
                    if(cfg_.live_watchdog_retreat &&
                       RequestFaultCrouch(s,"Nonfinite policy action"))
                        return StepFaultCrouch(s);
                    throw std::runtime_error("Nonfinite policy action");
                }
                policy_target_=FilterTarget(cfg_,action,policy_target_);
                for(int i=0;i<12;i++)
                    previous_action_[i]=Clip(
                        action[i],-cfg_.action_clip,cfg_.action_clip
                    );
                ++policy_steps_;
                out.policy_updated=true;
            }
        }
         
        const float blend=transition_duration_>0?Smooth(tick_*cfg_.dt/transition_duration_):1.f;
        const auto& destination=mode_==Mode::Locomotion?policy_target_:(mode_==Mode::Crouch?cfg_.crouch:cfg_.stand);
        for(int i=0;i<12;i++)target_[i]=transition_start_[i]+blend*(destination[i]-transition_start_[i]);
        out.torque=PDMotorTorque(cfg_,s,target_);
        if(!Finite(out.torque)) throw std::runtime_error("Nonfinite torque");
    } catch(const std::exception& e) {
        const std::string reason=e.what();
        if(cfg_.live_watchdog_retreat && mode_==Mode::Locomotion && policy_call &&
           RequestFaultCrouch(s,reason))
            return StepFaultCrouch(s);
        Stop(reason);out.torque.fill(0);
    }
    if(leaving_rl_)++exit_ticks_;
    ++tick_; out.mode=mode_;out.target=target_;out.action=previous_action_;return out;
}
}  
