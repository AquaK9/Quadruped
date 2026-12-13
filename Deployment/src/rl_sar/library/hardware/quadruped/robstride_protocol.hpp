#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace quadruped::rs04 {

struct JointRoute {
    const char* name;
    const char* bus;
    std::uint8_t motor_id;
    int direction;
};

struct Frame {
    std::string_view bus;
    std::uint32_t arbitration_id;  
    bool extended;
    std::uint8_t length;
    std::array<std::uint8_t, 8> data;
};

struct Feedback {
    std::size_t joint_index = 0;
    float position_rad = 0;
    float velocity_rad_s = 0;
    float torque_nm = 0;
    float temperature_c = 0;
    std::uint8_t fault = 0;
    std::uint8_t mode = 0;
     
    std::array<std::uint8_t,8> fault_payload{};
};

enum class DecodeResult {
    Ignored,
    Status,
    Fault,
    Malformed
};

const std::array<JointRoute, 12>& JointRoutes() noexcept;

DecodeResult DecodeFrame(
    const Frame& frame,
    Feedback& output
) noexcept;

}  
