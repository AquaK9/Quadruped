#include "fourbar_kinematics.hpp"
#include "robstride_can.hpp"

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main() {
    namespace fb = quadruped::hardware::fourbar;

    const quadruped::rs04::JointCalibration calibration;
    const std::array<const char*, 4> names{
        "BL_calf", "BR_calf", "FL_calf", "FR_calf"
    };

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "FOUR-BAR LEG RANGE AUDIT\n";

    for (size_t leg = 0; leg < 4; ++leg) {
        const size_t i = leg + 8;
        const double lo = calibration.lower[i];
        const double hi = calibration.upper[i];

        std::cout << names[leg]
                  << " limits=[" << lo << ", " << hi << "]\n";

        bool covered = true;
        for (double q : {lo, hi, 0.0}) {
            std::cout << "  virtual=" << q << " -> ";

            try {
                const double motor = fb::CalfToMotor(i, q);
                const auto result = fb::MotorToCalf(i, motor);

                std::cout << "motor=" << motor
                          << " rad, J=" << result.jacobian
                          << "\n";
            } catch (const std::exception& e) {
                covered = false;
                std::cout << "UNREACHABLE: "
                          << e.what() << "\n";
            }
        }

        std::cout << "  RANGE CHECK: "
                  << (covered ? "COVERED" : "MISMATCH")
                  << "\n\n";
    }

    std::cout << "OFFLINE TEST ONLY — NO CAN TRANSMISSION\n";
}
