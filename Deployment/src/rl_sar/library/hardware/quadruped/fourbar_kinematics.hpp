#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>

namespace quadruped::hardware::fourbar {

 

constexpr double PI = 3.14159265358979323846;

 
constexpr double AB = 55.30;
constexpr double BC = 343.67;
constexpr double CD = 55.30;
constexpr double AD = 340.00;

constexpr double THETA2_ZERO = 134.29 * PI / 180.0;

struct Result {
    double calf_position;
    double jacobian;
};

 
 
 
 
 

inline int Side(std::size_t index) {
    if (index == 8 || index == 10)
        return +1;

    if (index == 9 || index == 11)
        return -1;

    throw std::invalid_argument("Not a calf joint");
}

struct Geometry {
    double rocker;
    double jacobian;
};

inline Geometry SolveCrank(double theta2) {

     
     
    if (!std::isfinite(theta2) ||
        !(theta2 > 0.0 && theta2 < PI))
        throw std::out_of_range(
            "Outside CAD assembly branch"
        );

    const double bx = AB * std::cos(theta2);
    const double by = AB * std::sin(theta2);

    const double bd = std::hypot(bx - AD, by);

    if (!(bd > std::abs(BC - CD) &&
          bd < BC + CD))
        throw std::domain_error(
            "Four-bar cannot close"
        );

    const double c =
        (bd*bd + CD*CD - BC*BC) /
        (2.0*bd*CD);

    if (!std::isfinite(c) ||
        c < -1.0-1e-12 ||
        c > 1.0+1e-12)
        throw std::domain_error(
            "Invalid linkage triangle"
        );

    const double alpha =
        std::acos(std::clamp(c, -1.0, 1.0));

    const double beta =
        PI - std::atan2(by, AD-bx);

    const double theta4 = beta-alpha;

    const double cx =
        AD + CD*std::cos(theta4);
    const double cy =
        CD*std::sin(theta4);

    const double theta3 =
        std::atan2(cy-by, cx-bx);

    const double den =
        CD*std::sin(theta3-theta4);

    if (std::abs(den) < 1e-9)
        throw std::domain_error(
            "Four-bar singularity"
        );

    const double J =
        AB*std::sin(theta3-theta2)/den;

    if (!std::isfinite(J) || J <= 0.0)
        throw std::domain_error(
            "Invalid transmission Jacobian"
        );

    return {theta4, J};
}

inline double RockerZero() {
    static const double zero =
        SolveCrank(THETA2_ZERO).rocker;

    return zero;
}

 
inline Result MotorToCalf(
    std::size_t index,
    double motor
) {
    const int side = Side(index);

    if (!std::isfinite(motor))
        throw std::invalid_argument(
            "Invalid motor angle"
        );

    const auto geometry =
        SolveCrank(THETA2_ZERO-side*motor);

    return {
        side*(RockerZero()-geometry.rocker),
        geometry.jacobian
    };
}

 
 
inline double CalfToMotor(
    std::size_t index,
    double rocker_target
) {
    const int side = Side(index);

    if (!std::isfinite(rocker_target))
        throw std::invalid_argument(
            "Invalid rocker target"
        );

    const double theta4 =
        RockerZero()-side*rocker_target;

    const double cx =
        AD+CD*std::cos(theta4);
    const double cy =
        CD*std::sin(theta4);

    const double ac = std::hypot(cx,cy);

    if (!(ac > 0.0))
        throw std::domain_error(
            "Degenerate inverse geometry"
        );

    const double a =
        (AB*AB+ac*ac-BC*BC)/(2.0*ac);

    const double h2=AB*AB-a*a;

    if (!(h2 > 1e-9))
        throw std::out_of_range(
            "Rocker target outside CAD branch"
        );

    const double ux=cx/ac;
    const double uy=cy/ac;
    const double h=std::sqrt(h2);

    bool found=false;
    double answer=0.0;

    for (int sign : {+1,-1}) {

        const double bx =
            a*ux-sign*h*uy;
        const double by =
            a*uy+sign*h*ux;

        if (!(by > 0.0))
            continue;

        const double theta2 =
            std::atan2(by,bx);

        if (!(theta2 > 0.0 && theta2 < PI))
            continue;

        const double motor =
            side*(THETA2_ZERO-theta2);

        try {
            const auto result =
                MotorToCalf(index,motor);

            if (std::abs(
                result.calf_position-rocker_target
            ) > 1e-9)
                continue;

            if (found)
                throw std::domain_error(
                    "Ambiguous four-bar inverse"
                );

            found=true;
            answer=motor;

        } catch (const std::out_of_range&) {
            continue;
        }
    }

    if (!found)
        throw std::out_of_range(
            "Rocker target unreachable"
        );

    return answer;
}

inline double CalfVelocity(
    std::size_t index,
    double motor,
    double motor_velocity
) {
    if (!std::isfinite(motor_velocity))
        throw std::invalid_argument(
            "Invalid motor velocity"
        );

    return MotorToCalf(index,motor).jacobian
           *motor_velocity;
}

inline double MotorTorque(
    std::size_t index,
    double motor,
    double rocker_torque
) {
    if (!std::isfinite(rocker_torque))
        throw std::invalid_argument(
            "Invalid rocker torque"
        );

    return MotorToCalf(index,motor).jacobian
           *rocker_torque;
}

}  
