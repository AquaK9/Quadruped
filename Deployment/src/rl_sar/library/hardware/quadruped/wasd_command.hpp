#pragma once

#include "controller.hpp"

#include <chrono>
#include <stdexcept>

namespace quadruped {

 
struct WasdCommand {
    using Clock = std::chrono::steady_clock;

    static constexpr float kSpeed = 0.5f;
     
    static constexpr float kYawRate = 0.2f;
    static constexpr auto kTimeout =
        std::chrono::milliseconds(750);

    static Vec3 ForKey(char key) {
        switch (key) {
            case 'w': case 'W':
                return { kSpeed, 0.f, 0.f };

            case 's': case 'S':
                return {-kSpeed, 0.f, 0.f };

            case 'a': case 'A':
                return {0.f,  kSpeed, 0.f};

            case 'd': case 'D':
                return {0.f, -kSpeed, 0.f};

            case 'q': case 'Q':
                return {0.f, 0.f, kYawRate};
            case 'e': case 'E':
                return {0.f, 0.f, -kYawRate};
            default:
                throw std::invalid_argument(
                    "Unknown WASD direction"
                );
        }
    }

    static bool Expired(
        Clock::time_point now,
        Clock::time_point last_key
    ) {
        return now - last_key > kTimeout;
    }
};

}  
