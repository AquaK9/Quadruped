#pragma once
#include "controller.hpp"
#include <mujoco/mujoco.h>
#include <iosfwd>
namespace quadruped {
class MujocoAdapter {
public:
    MujocoAdapter(const mjModel* model,const Config& config);
    State Read(const mjData* data) const;
    void Write(mjData* data,const Output& output) const;
    void ResetPosture(mjData* data, bool crouch = false) const;
    void Describe(std::ostream&) const;
    const std::array<int,12>& actuator_ids() const {return actuator_;}
private:
    int Sensor(const std::string& name,int type,int dimension,int object_type,int object_id) const;
    const mjModel* m_;
    Config cfg_;
    std::array<int,12> joint_{},position_{},velocity_{},actuator_{};
    int gyro_{},accel_{},quat_{},site_{},base_{},free_{};
    Quaternion mounting_{};  
};
}
