#include "robstride_protocol.hpp"

#include <stdexcept>
#define CHECK(expr) do { if(!(expr))throw std::runtime_error("Check failed: " #expr); } while(false)
#include <cmath>
#include <iostream>

using namespace quadruped::rs04;

int main() {
    const auto& joints = JointRoutes();
    CHECK(joints.size() == 12);
    const std::array<unsigned,12> expected_ids{{10,7,4,1,11,8,5,2,12,9,6,3}};
    const std::array<const char*,12> expected_names{{"BL_hip_joint","BR_hip_joint","FL_hip_joint","FR_hip_joint",
        "BL_thigh_joint","BR_thigh_joint","FL_thigh_joint","FR_thigh_joint",
        "BL_calf_joint","BR_calf_joint","FL_calf_joint","FR_calf_joint"}};

    for (std::size_t i = 0; i < joints.size(); ++i) {
        const auto& j = joints[i];
        CHECK(j.motor_id==expected_ids[i]);
        CHECK(std::string_view(j.name)==expected_names[i]);
        const std::array<const char*,12> expected_buses{{
            "can1","can1","can1","can1","can2","can0",
            "can2","can0","can2","can0","can2","can0"}};
        CHECK(std::string_view(j.bus)==expected_buses[i]);
        CHECK(j.direction==(i<8?-1:1));

         
        Frame f{
            j.bus,
            (2u << 24) | ((0x8000u | j.motor_id) << 8) | 0xFDu,
            true,
            8,
            {0x9F, 0xFF, 0x8F, 0xFF,
             0x7F, 0xFF, 0x00, 0xFA}
        };

        Feedback out;
        CHECK(DecodeFrame(f, out) == DecodeResult::Status);
        CHECK(out.joint_index == i);
        CHECK(out.mode == 2);
        CHECK(out.fault == 0);

         
        CHECK(std::fabs(out.position_rad -
                         j.direction * 3.1416f) < 0.002f);
        CHECK(std::fabs(out.velocity_rad_s -
                         j.direction * 1.875f) < 0.002f);
        CHECK(std::fabs(out.torque_nm) < 0.01f);
        CHECK(std::fabs(out.temperature_c - 25.0f) < 0.001f);

        f.arbitration_id=(24u<<24)|(f.arbitration_id&0x00ffffffu);
        CHECK(DecodeFrame(f,out)==DecodeResult::Status);
        CHECK(out.joint_index==i);
        f.length = 7;
        CHECK(DecodeFrame(f, out) == DecodeResult::Malformed);

        f.length = 8;
        f.extended = false;
        CHECK(DecodeFrame(f, out) == DecodeResult::Ignored);

        f.extended = true;
        f.arbitration_id =
            (21u << 24) | (static_cast<unsigned>(j.motor_id) << 8) | 0xFDu;
        CHECK(DecodeFrame(f, out) == DecodeResult::Fault);
        CHECK(out.fault_payload == f.data);
        f.length=0;CHECK(DecodeFrame(f,out)==DecodeResult::Malformed);
        f.length=8;f.bus=(std::string_view(j.bus)=="can0"?"can1":"can0");
        CHECK(DecodeFrame(f,out)==DecodeResult::Ignored);
        f.bus=j.bus;f.arbitration_id^=1;CHECK(DecodeFrame(f,out)==DecodeResult::Ignored);
        f.arbitration_id=(2u<<24)|(99u<<8)|0xfdu;
        CHECK(DecodeFrame(f,out)==DecodeResult::Ignored);
        f.arbitration_id=0xffffffffu;CHECK(DecodeFrame(f,out)==DecodeResult::Malformed);
    }

    std::cout << "PASS: 12 RS04 joints, CAN IDs, signs, "
                 "positions, velocities, temperature, "
                 "faults and malformed frames\n";
}
