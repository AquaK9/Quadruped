#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

namespace quadruped::imu {
using Quaternion = std::array<float, 4>;  
using Vec3 = std::array<float, 3>;
inline constexpr double kNormTolerance = 0.002;  
inline constexpr double kGravityTolerance = 0.01;

inline bool Normalize(Quaternion& q) {
    double norm = 0;
    for (float v : q) {
        if (!std::isfinite(v)) return false;
        norm += double(v) * v;
    }
    if (std::abs(norm - 1.0) > kNormTolerance) return false;
    for (float& v : q) v = static_cast<float>(v / std::sqrt(norm));
    return true;
}
inline Quaternion CheckedRotation(Quaternion q) {
    if (!Normalize(q)) throw std::invalid_argument("IMU rotation must be a finite unit wxyz quaternion");
    return q;
}
inline Quaternion Conjugate(Quaternion q) {
    for (int i = 1; i < 4; ++i) q[i] = -q[i];
    return q;
}
inline Quaternion Multiply(const Quaternion& a, const Quaternion& b) {
    return {a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],
            a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
            a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1],
            a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]};
}
inline Vec3 Rotate(const Quaternion& q, const Vec3& v) {
    auto p = Multiply(Multiply(q, {0, v[0], v[1], v[2]}), Conjugate(q));
    return {p[1], p[2], p[3]};
}
inline Vec3 Gravity(const Quaternion& q) {
    return {2*(q[0]*q[2]-q[1]*q[3]), -2*(q[2]*q[3]+q[0]*q[1]),
            2*(q[1]*q[1]+q[2]*q[2])-1};
}
inline double Distance(const Vec3& a, const Vec3& b) {
    double squared = 0;
    for (int i = 0; i < 3; ++i) squared += (double(a[i])-b[i])*(double(a[i])-b[i]);
    return std::sqrt(squared);
}
inline bool Finite(const Vec3& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}
}  
