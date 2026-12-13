#include "wasd_command.hpp"
#pragma once

#include "controller.hpp"
#include "async_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace quadruped {
namespace bench {

using Clock = std::chrono::steady_clock;

inline double Ms(Clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
}

inline double Percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    double pos = p * (values.size() - 1);
    auto lo = static_cast<std::size_t>(pos);
    auto hi = std::min(lo + 1, values.size() - 1);
    return values[lo] + (values[hi] - values[lo]) * (pos - lo);
}

inline void Report(const char* name, const std::vector<double>& v) {
    if (v.empty()) {
        std::cout << name << ": NO DATA\n";
        return;
    }

    double sum = 0;
    for (double x : v) sum += x;

    std::cout << std::fixed << std::setprecision(3)
              << name
              << " N=" << v.size()
              << " mean=" << sum / v.size()
              << " P95=" << Percentile(v, .95)
              << " P99=" << Percentile(v, .99)
              << " MAX=" << *std::max_element(v.begin(), v.end())
              << " ms\n";
}

}  

inline int RunAsyncPolicyBench(
    const Config& cfg,
    Controller& controller,
    AsyncPolicy& policy
) {
    using namespace bench;

    std::cout << "\nMOTOR-FREE STATE_ESTIMATION_ENCODERS ASYNC BENCHMARK\n"
              << "NO CAN, IMU, MOTOR BRIDGE OR TORQUE TRANSMISSION\n";

    if (std::abs(cfg.dt * cfg.decimation - 0.02) > 1e-9)
        throw std::runtime_error("Benchmark requires a 50 Hz policy");

     
    State state{};
    state.valid = true;
    state.position = cfg.stand;
    state.velocity.fill(0.f);
    state.orientation = {1.f, 0.f, 0.f, 0.f};
    state.gyro.fill(0.f);
    state.time = 0.0;
    Command cmd{};

     
    if (WasdCommand::ForKey('w') != Vec3{ .5f, 0.f, 0.f} ||
        WasdCommand::ForKey('S') != Vec3{-.5f, 0.f, 0.f} ||
        WasdCommand::ForKey('a') != Vec3{0.f, .5f, 0.f} ||
        WasdCommand::ForKey('D') != Vec3{0.f,-.5f, 0.f})
        throw std::runtime_error("WASD mapping mismatch");

     
    if (WasdCommand::ForKey('q') != Vec3{0.f,0.f,.2f} ||
        WasdCommand::ForKey('E') != Vec3{0.f,0.f,-.2f})
        throw std::runtime_error("Q/E yaw mapping mismatch");

    Command yaw_cmd{};
    yaw_cmd.velocity = WasdCommand::ForKey('q');
    const auto yaw_frame = Observation(cfg, state, yaw_cmd, Joints{});

    if (std::abs(yaw_frame[2] - .2f*cfg.command_scale[2]) > 1e-5f)
        throw std::runtime_error("Yaw missing from policy observation");

    std::cout << "PASS: Q/E yaw -> state_estimation_encoders observation\n";

    const auto test_time = Clock::now();

    if (WasdCommand::Expired(
            test_time + std::chrono::milliseconds(750),
            test_time) ||
        !WasdCommand::Expired(
            test_time + std::chrono::milliseconds(751),
            test_time))
        throw std::runtime_error("WASD timeout mismatch");

    std::cout << "PASS: shared C++ WASD mapping and timeout\n";


    if (!controller.Request(Mode::Stand, state))
        throw std::runtime_error("Synthetic Stand rejected");

    const int stand_ticks =
        static_cast<int>(std::ceil(
            (cfg.stand_seconds + 0.1) / cfg.dt
        )) + 2;

    for (int i = 0; i < stand_ticks; ++i) {
        state.time += cfg.dt;
        controller.Step(state, cmd);

        if (controller.mode() == Mode::SafeStop)
            throw std::runtime_error(controller.fault());
    }

    if (!controller.StandReady(state) ||
        !controller.Request(Mode::Locomotion, state))
        throw std::runtime_error("Synthetic locomotion entry rejected");

    const auto before = policy.Snapshot();

    const int ticks_per_reference_tick = cfg.decimation / 4;
    const int ticks = 2000 * ticks_per_reference_tick;  

    const auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(cfg.dt)
    );

    std::vector<double> step_ms, wake_ms, tick_ms;
    std::vector<double> inference_ms, action_age_ms, action_gap_ms;

    std::size_t deadline_misses = 0;
    std::size_t late_starts = 0;
    std::size_t updates = 0;
    std::size_t command_checks = 0;

    auto due = Clock::now() + period;
    Clock::time_point previous_tick{}, previous_action{};

    for (int i = 0; i < ticks; ++i) {
        std::this_thread::sleep_until(due);

        auto start = Clock::now();

        if (i > 0)
            tick_ms.push_back(Ms(start - previous_tick));
        previous_tick = start;

        double lateness = std::max(0.0, Ms(start - due));
        wake_ms.push_back(lateness);

        if (lateness > 2.5)
            ++late_starts;

         
         
        state.time += cfg.dt;

         
         
        const int reference_tick = i / ticks_per_reference_tick;
        const char simulated_key =
            reference_tick < 760  ? 'w' :
            reference_tick < 1000 ? 's' :
            reference_tick < 1240 ? 'a' :
            reference_tick < 1480 ? 'd' : '0';

        cmd.velocity = simulated_key == '0'
            ? Vec3{}
            : WasdCommand::ForKey(simulated_key);

        Output output = controller.Step(state, cmd);
        auto finish = Clock::now();

         
         
        if (i % ticks_per_reference_tick == 0 &&
            (reference_tick == 720 || reference_tick == 880 || reference_tick == 1120 ||
             reference_tick == 1360 || reference_tick == 1600)) {

            const auto& history = controller.history();

            const float expected_x = std::clamp(
                cmd.velocity[0] * cfg.command_scale[0],
                -cfg.observation_clip,
                 cfg.observation_clip
            );

            const float expected_y = std::clamp(
                cmd.velocity[1] * cfg.command_scale[1],
                -cfg.observation_clip,
                 cfg.observation_clip
            );

            if (std::abs(history[0] - expected_x) > 1e-4f ||
                std::abs(history[1] - expected_y) > 1e-4f)
                throw std::runtime_error(
                    "WASD command not reflected in state_estimation_encoders history"
                );

            ++command_checks;
        }

        step_ms.push_back(Ms(finish - start));

        if (finish > due + period)
            ++deadline_misses;

        if (controller.mode() == Mode::SafeStop)
            throw std::runtime_error(
                "Controller SafeStop tick=" + std::to_string(i) +
                " reason=" + controller.fault()
            );

        if (output.policy_updated) {
            ++updates;

            const auto stats = policy.Snapshot();
            inference_ms.push_back(stats.last_inference_ms);
            action_age_ms.push_back(stats.last_delivery_age_ms);

            if (previous_action != Clock::time_point{})
                action_gap_ms.push_back(Ms(finish - previous_action));

            previous_action = finish;
        }

        due += period;
    }

    const auto after = policy.Snapshot();

    if (command_checks != 5)
        throw std::runtime_error("Missing WASD observation checks");

    std::cout << "PASS: WASD -> state_estimation_encoders observation (5/5)\n";

    std::cout << "\n========== REAL ASYNC POLICY ==========\n";
    Report("Controller Step() execution", step_ms);
    Report("Controller wake-up lateness", wake_ms);
    Report("Controller tick spacing", tick_ms);
    Report("TorchScript accepted inference", inference_ms);
    Report("Observation-to-action age", action_age_ms);
    Report("Delivered action spacing", action_gap_ms);

    std::cout << "\nScheduled ticks: " << ticks
              << "\nDeadline misses: " << deadline_misses
              << "\nStarts later than 2.5 ms: " << late_starts
              << "\nPolicy submissions: "
              << after.submitted - before.submitted
              << "\nWorker completions: "
              << after.completed - before.completed
              << "\nDelivered results: "
              << after.delivered - before.delivered
              << "\nController policy updates: " << updates
              << '\n';

    const auto minimum_updates = static_cast<std::size_t>(ticks / cfg.decimation) * 4 / 5;
    if (updates < minimum_updates)
        throw std::runtime_error("Insufficient policy output updates");

     
     
    std::cout << "\n========== 40 ms WATCHDOG TEST ==========\n";

    policy.ResetSession();

    History observation{};
    const auto submitted = Clock::now();
    policy.Submit(observation);

    bool received = false;
    bool expired = false;
    double expiry_ms = 0;

    for (int i = 0; i < 16 && !expired; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));

        Joints action{};
        try {
            received = policy.TryReceive(action) || received;
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("watchdog") ==
                std::string::npos)
                throw;

            expired = true;
            expiry_ms = Ms(Clock::now() - submitted);
        }
    }

    std::cout << "Initial action received: " << received
              << "\nWatchdog triggered: " << expired
              << "\nTimeout observed at: " << expiry_ms
              << " ms\n";

    if (!received || !expired)
        throw std::runtime_error("Real-worker watchdog test failed");

    std::cout << "\nPASS: MOTOR-FREE REAL STATE_ESTIMATION_ENCODERS ASYNC TEST\n";
    return 0;
}

}  
