#include "fourbar_kinematics.hpp"

#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>

using namespace quadruped::hardware::fourbar;

int main() {
    for (std::size_t joint = 8; joint < 12; ++joint) {
        const int side = Side(joint);
        const double low = -0.3;
        const double high = 1.3;
        const auto zero = MotorToCalf(joint, 0.0);
        assert(std::abs(zero.calf_position) < 1e-10);

        for (int i = 0; i <= 1000; ++i) {
            const double motor = side * (low + (high - low) * i / 1000.0);
            const auto result = MotorToCalf(joint, motor);
            const double reconstructed = CalfToMotor(joint, result.calf_position);
            assert(std::abs(reconstructed - motor) < 1e-9);

            const double h = 1e-6;
            const double numerical =
                (MotorToCalf(joint, motor + h).calf_position -
                 MotorToCalf(joint, motor - h).calf_position) / (2 * h);
            assert(std::abs(numerical - result.jacobian) < 1e-5);
        }

        assert(std::abs(CalfVelocity(joint, 0.0, 1.0) - zero.jacobian) < 1e-10);
        assert(std::abs(MotorTorque(joint, 0.0, 10.0) - 10.0 * zero.jacobian) < 1e-10);
    }

    std::cout << "PASS: 4004 position, inverse and Jacobian checks, including velocity and torque conversions\n";
}
