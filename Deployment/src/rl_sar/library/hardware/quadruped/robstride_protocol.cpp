#include "robstride_protocol.hpp"

#include <algorithm>

namespace quadruped::rs04 {
namespace {

constexpr std::array<JointRoute, 12> kRoutes{{
    {"BL_hip_joint",   "can1", 0x0A, -1},
    {"BR_hip_joint",   "can1", 0x07, -1},
    {"FL_hip_joint",   "can1", 0x04, -1},
    {"FR_hip_joint",   "can1", 0x01, -1},

    {"BL_thigh_joint", "can2", 0x0B, -1},
    {"BR_thigh_joint", "can0", 0x08, -1},
    {"FL_thigh_joint", "can2", 0x05, -1},
    {"FR_thigh_joint", "can0", 0x02, -1},

    {"BL_calf_joint",  "can2", 0x0C, +1},
    {"BR_calf_joint",  "can0", 0x09, +1},
    {"FL_calf_joint",  "can2", 0x06, +1},
    {"FR_calf_joint",  "can0", 0x03, +1}
}};

constexpr std::uint8_t HOST_ID = 0xFD;

constexpr std::uint32_t STATUS = 2;
constexpr std::uint32_t FAULT = 21;
constexpr std::uint32_t ACTIVE = 24;

constexpr float POSITION_MAX = 12.566370614359172f;
constexpr float VELOCITY_MAX = 15.0f;
constexpr float TORQUE_MAX = 120.0f;

std::uint16_t ReadU16(
    const std::array<std::uint8_t, 8>& data,
    std::size_t offset
) noexcept {
    return static_cast<std::uint16_t>(
        (static_cast<unsigned>(data[offset]) << 8)
        | data[offset + 1]
    );
}

float DecodeSigned(std::uint16_t raw, float limit) noexcept {
    return std::clamp(
        (static_cast<float>(raw) / 32767.0f - 1.0f) * limit,
        -limit,
        limit
    );
}

}  

const std::array<JointRoute, 12>& JointRoutes() noexcept {
    return kRoutes;
}

DecodeResult DecodeFrame(
    const Frame& frame,
    Feedback& output
) noexcept {
    if (!frame.extended)
        return DecodeResult::Ignored;

    if (frame.arbitration_id > 0x1FFFFFFFu)
        return DecodeResult::Malformed;

    const auto kind = (frame.arbitration_id >> 24) & 0x1Fu;

    if (kind != STATUS && kind != ACTIVE && kind != FAULT)
        return DecodeResult::Ignored;

    if ((frame.arbitration_id & 0xFFu) != HOST_ID)
        return DecodeResult::Ignored;

    const auto extra = (frame.arbitration_id >> 8) & 0xFFFFu;
    const auto motor_id = extra & 0xFFu;

    for (std::size_t i = 0; i < kRoutes.size(); ++i) {
        const auto& joint = kRoutes[i];

        if (frame.bus != joint.bus || motor_id != joint.motor_id)
            continue;

        output = Feedback{};
        output.joint_index = i;
        output.fault = static_cast<std::uint8_t>(
            (extra >> 8) & 0x3Fu
        );
        output.mode = static_cast<std::uint8_t>(
            (extra >> 14) & 0x03u
        );

        if (frame.length != 8)
            return DecodeResult::Malformed;
        if (kind == FAULT) {
            output.fault_payload = frame.data;
            return DecodeResult::Fault;
        }

        output.position_rad = joint.direction * DecodeSigned(
            ReadU16(frame.data, 0), POSITION_MAX
        );

        output.velocity_rad_s = joint.direction * DecodeSigned(
            ReadU16(frame.data, 2), VELOCITY_MAX
        );

        output.torque_nm = joint.direction * DecodeSigned(
            ReadU16(frame.data, 4), TORQUE_MAX
        );

        output.temperature_c =
            0.1f * ReadU16(frame.data, 6);

        return DecodeResult::Status;
    }

    return DecodeResult::Ignored;
}

}  
