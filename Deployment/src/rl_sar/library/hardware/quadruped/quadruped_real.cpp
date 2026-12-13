#include <yaml-cpp/yaml.h>
#include <vector>
#include <array>
#include "wasd_command.hpp"
#include "gamepad_input.hpp"
#include <cstdlib>
#include "active_timing.hpp"
#include "scheduling_recovery.hpp"
#include "passive_timing.hpp"
#include "xsens_mti630.hpp"
#include "async_benchmark.hpp"
#include "async_policy.hpp"
#include <cmath>
#include <vector>
#include <numeric>
#include <algorithm>
#include "controller.hpp"
#include "fsm_quadruped.hpp"
#include "quadruped_hardware_adapter.hpp"
#include "robstride_can.hpp"
#include "motor_safety_guard.hpp"

#include <iostream>
#include <chrono>
#include <csignal>
#include <thread>
#include <string>
#include <memory>
#include <stdexcept>
#include <utility>
#include <termios.h>
#include <unistd.h>
#include <poll.h>

using namespace quadruped;

namespace {
volatile std::sig_atomic_t interrupted = 0;
void Interrupt(int) { interrupted = 1; }

class TerminalKeyboard {
public:
    TerminalKeyboard() {
        if (!::isatty(STDIN_FILENO))
            throw std::runtime_error("SSH terminal required");

        if (::tcgetattr(STDIN_FILENO, &saved_) != 0)
            throw std::runtime_error("tcgetattr failed");

        termios raw = saved_;
        raw.c_lflag &= ~(ICANON | ECHO);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;

        if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0)
            throw std::runtime_error("tcsetattr failed");

        active_ = true;
    }

    ~TerminalKeyboard() {
        if (active_)
            ::tcsetattr(STDIN_FILENO, TCSANOW, &saved_);
    }

    char ReadKey() const {
        pollfd pfd{STDIN_FILENO, POLLIN, 0};

        if (::poll(&pfd, 1, 0) <= 0 ||
            !(pfd.revents & POLLIN))
            return 0;

        char key = 0;
        return ::read(STDIN_FILENO, &key, 1) == 1
            ? key : 0;
    }

private:
    termios saved_{};
    bool active_ = false;
};
}



 
 
namespace {
constexpr double kDirectPi = 3.14159265358979323846;
constexpr bool kDirect1to1PhysicallyVerified = true;
constexpr double kRecordedLow[4] = {
    -22.0, -87.7, -27.52, -87.0
};
constexpr double kRecordedHigh[4] = {
    90.0, 19.15, 88.51, 21.12
};

void EnforceDirectCalfTargets(
    const quadruped::Joints& target,
    const double* low,
    const double* high,
    double margin
) {
    for (std::size_t i = 8; i < 12; ++i) {
        const double deg = double(target[i]) * 180.0 / kDirectPi;
        if (!std::isfinite(deg) ||
            !(deg > low[i-8] + margin &&
              deg < high[i-8] - margin)) {
            throw std::runtime_error(
                "DIRECT_1TO1_TARGET_OUTSIDE_MOTOR_WINDOW joint=" +
                std::to_string(i)
            );
        }
    }
}
}  

int main(int argc, char** argv) {
    const bool valid_args =
        argc == 2 ||
        (argc == 3 &&
         (                  std::string(argv[2]) == "--monitor" ||
          std::string(argv[2]) == "--monitor-can" ||
          std::string(argv[2]) == "--fsm-dry-run" ||
          std::string(argv[2]) == "--ipc-dry-run" ||
          std::string(argv[2]) == "--offline-torque" ||
          std::string(argv[2]) == "--full-body-live" ||
          std::string(argv[2]) == "--policy-bench" ||
          std::string(argv[2]) == "--async-policy-bench" ||
          std::string(argv[2]) == "--direct-1to1-offline" ||
          std::string(argv[2]) == "--live-config-check"));

    if (!valid_args) {
        std::cerr << "Usage: quadruped_real <controller_config.yaml>\n";
        return 1;
    }

    try {
         
        Config cfg = Config::Load(argv[1]);

        
        const bool config_check = argc == 3 &&
            std::string(argv[2]) == "--live-config-check";
        const bool validate_live_config = config_check || (argc == 3 &&
            std::string(argv[2]) == "--full-body-live");

         
         
        std::array<double,4> live_low{}, live_high{};
        double live_guard_margin = 2.5;

        if (validate_live_config) {

            auto hardware_cfg =
                YAML::LoadFile(argv[1])
                ["quadruped/state_estimation_encoders"]["direct_1to1_hardware"];

            if (!hardware_cfg ||
                hardware_cfg["transmission"].as<std::string>()
                    != "parallelogram_1to1")
                throw std::runtime_error(
                    "Missing direct 1:1 hardware configuration"
                );

            const auto low =
                hardware_cfg["motor_lower_deg"]
                .as<std::vector<double>>();
            const auto high =
                hardware_cfg["motor_upper_deg"]
                .as<std::vector<double>>();
            const auto crouch =
                hardware_cfg["calf_crouch_rad"]
                .as<std::vector<double>>();
            const double margin =
                hardware_cfg["target_margin_deg"].as<double>();

            if (low.size()!=4 || high.size()!=4 ||
                crouch.size()!=4 ||
                !std::isfinite(margin) || margin < 2.6)
                throw std::runtime_error(
                    "Invalid direct 1:1 hardware configuration"
                );

            live_guard_margin = margin - 0.1;

            for (std::size_t k=0; k<4; ++k) {
                const std::size_t i = k + 8;

                if (!std::isfinite(low[k]) ||
                    !std::isfinite(high[k]) ||
                    !std::isfinite(crouch[k]) ||
                    low[k] < kRecordedLow[k] ||
                    high[k] > kRecordedHigh[k] ||
                    !(low[k] + 2*margin < high[k]))
                    throw std::runtime_error(
                        "Invalid direct motor travel window"
                    );

                live_low[k] = low[k];
                live_high[k] = high[k];

                cfg.lower[i] = std::max(
                    cfg.lower[i],
                    float((low[k]+margin)*kDirectPi/180.0)
                );
                cfg.upper[i] = std::min(
                    cfg.upper[i],
                    float((high[k]-margin)*kDirectPi/180.0)
                );
                cfg.crouch[i] = float(crouch[k]);

                if (cfg.lower[i] > cfg.crouch[i] ||
                    cfg.crouch[i] > cfg.upper[i])
                    throw std::runtime_error(
                        "Crouch outside direct motor limits"
                    );

                std::cout
                    << "DIRECT_1TO1_LIMIT " << cfg.names[i]
                    << " lower_deg=" << cfg.lower[i]*180.0/kDirectPi
                    << " upper_deg=" << cfg.upper[i]*180.0/kDirectPi
                    << " crouch_deg=" << cfg.crouch[i]*180.0/kDirectPi
                    << std::endl;
            }
        }

        cfg.Validate();




         
         
         




         
        if (validate_live_config) {
            for (int axis = 0; axis < 2; ++axis) {
                if (cfg.command_lower[axis] > -0.5f ||
                    cfg.command_upper[axis] < 0.5f)
                    throw std::runtime_error(
                        "WASD requires command limits covering +/-0.5 m/s"
                    );
            }
        }

        if (config_check) {
            auto hw = YAML::LoadFile(argv[1])["quadruped/state_estimation_encoders"]["direct_1to1_hardware"];
            if (!kDirect1to1PhysicallyVerified || !hw || !hw["calibration_verified"].as<bool>())
                throw std::runtime_error("Calibration not verified");
            EnforceDirectCalfTargets(cfg.defaults, live_low.data(), live_high.data(), live_guard_margin);
            EnforceDirectCalfTargets(cfg.stand, live_low.data(), live_high.data(), live_guard_margin);
            EnforceDirectCalfTargets(cfg.crouch, live_low.data(), live_high.data(), live_guard_margin);
            EnforceDirectCalfTargets(cfg.lower, live_low.data(), live_high.data(), live_guard_margin);
            EnforceDirectCalfTargets(cfg.upper, live_low.data(), live_high.data(), live_guard_margin);
            std::cout.precision(10);
            for (std::size_t i=0; i<12; ++i)
                std::cout << "EFFECTIVE_LIMIT " << cfg.names[i]
                          << " " << cfg.lower[i]*180.0/kDirectPi
                          << " " << cfg.upper[i]*180.0/kDirectPi << "\n";
            std::cout << "PASS: LIVE CONFIG CHECK; NO HARDWARE I/O\n";
            return 0;
        }

         
        auto policy = LoadTorchPolicy(cfg.model_path);

         
        std::shared_ptr<quadruped::AsyncPolicy> async_bench;
        if (argc == 3 &&
            (std::string(argv[2]) == "--full-body-live" ||
             (std::string(argv[2]) == "--async-policy-bench" ||
              std::string(argv[2]) == "--direct-1to1-offline"))) {
            async_bench = std::make_shared<quadruped::AsyncPolicy>(policy);
            policy = async_bench;
            std::cout << "[POLICY] Async worker enabled; watchdog=40 ms\n";
        }

         
        cfg.live_watchdog_retreat = argc == 3 && std::string(argv[2]) == "--full-body-live";
         
        Controller controller(cfg, std::move(policy));

         
        FsmContext context{controller};

        RegisterQuadrupedFSM();

        auto fsm = FSMManager::GetInstance()
            .CreateFSM("quadruped", &context);

        if (!fsm)
            throw std::runtime_error("FSM creation failed");

        std::cout << "QUADRUPED REAL HARDWARE\n";
        std::cout << "Policy: " << cfg.model_path << '\n';
        std::cout << "Control period: "
                  << cfg.dt * 1000.0 << " ms\n";
        std::cout << "Policy decimation: "
                  << cfg.decimation << '\n';
        std::cout << "Initial mode: "
                  << ModeName(controller.mode()) << '\n';

        std::cout << "Controller and FSM initialized\n";
        std::cout << "Hardware I/O not connected yet\n";


        if (argc == 3 &&
            (std::string(argv[2]) == "--async-policy-bench" ||
             std::string(argv[2]) == "--direct-1to1-offline")) {
            return quadruped::RunAsyncPolicyBench(
                cfg, controller, *async_bench);
        }

        if (argc == 3 &&
            std::string(argv[2]) == "--policy-bench") {

            using BenchClock = std::chrono::steady_clock;

            std::cout << "STATE_ESTIMATION_ENCODERS CPU POLICY BENCHMARK\n";
            std::cout << "NO CAN, NO MOTOR BRIDGE, NO ACTUATION\n";

            auto bench_policy = quadruped::LoadTorchPolicy(cfg.model_path);

            quadruped::History input{};

            auto infer_ms = [&]() {
                const auto t0 = BenchClock::now();
                auto action = bench_policy->Infer(input);
                const auto t1 = BenchClock::now();

                if (!std::isfinite(action[0]))
                    throw std::runtime_error("Invalid policy result");

                return std::chrono::duration<double, std::milli>(
                    t1 - t0
                ).count();
            };

            const double first_ms = infer_ms();

            for (int i = 0; i < 20; ++i)
                infer_ms();

            std::vector<double> samples;
            samples.reserve(500);

            for (int i = 0; i < 500; ++i) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(20)
                );
                samples.push_back(infer_ms());
            }

            double sum = 0.0;
            int over5 = 0;
            int over10 = 0;

            for (double ms : samples) {
                sum += ms;
                if (ms > 5.0) ++over5;
                if (ms > 10.0) ++over10;
            }

            std::sort(samples.begin(), samples.end());

            auto percentile = [&](double p) {
                const double index = p * (samples.size() - 1);
                const auto lo = static_cast<std::size_t>(index);
                const auto hi = std::min(lo + 1, samples.size() - 1);
                return samples[lo] +
                    (samples[hi] - samples[lo]) * (index - lo);
            };

            std::cout << "\n===== POLICY INFERENCE LATENCY =====\n";
            std::cout << "First post-load: " << first_ms << " ms\n";
            std::cout << "Mean: " << sum / samples.size() << " ms\n";
            std::cout << "P50: " << percentile(0.50) << " ms\n";
            std::cout << "P95: " << percentile(0.95) << " ms\n";
            std::cout << "P99: " << percentile(0.99) << " ms\n";
            std::cout << "MAX: " << samples.back() << " ms\n";
            std::cout << "Over 5 ms: " << over5 << '\n';
            std::cout << "Over 10 ms: " << over10 << '\n';
            std::cout << "Samples: " << samples.size() << '\n';

            return 0;
        }

        if (argc == 3 &&
            std::string(argv[2]) == "--ipc-dry-run") {

            QuadrupedHardwareAdapter hardware(
                ImuMounting{{1,0,0,0}, {1,0,0,0}},
                0
            );

            hardware.ConnectMotorBridge(
                "/tmp/quadruped_motor_bridge_offline.sock"
            );

            hardware.RequestEnableMotors();
            std::cout << "IPC: Enable request submitted\n";

            hardware.DisableMotors();
            std::cout << "IPC: Disable request submitted\n";

            std::cout << "IPC dry-run complete\n";
            return 0;
        }


        if (argc == 3 &&
            std::string(argv[2]) == "--full-body-live") {

            rs04::JointCalibration calibration;
            calibration.zero_raw.fill(0.0f);
            calibration.verified.fill(true);

             
             
             
            calibration.lower = cfg.lower;
            calibration.upper = cfg.upper;


             
            auto hardware_cfg =
                YAML::LoadFile(argv[1])
                ["quadruped/state_estimation_encoders"]["direct_1to1_hardware"];

            if (!kDirect1to1PhysicallyVerified ||
                !hardware_cfg ||
                !hardware_cfg["calibration_verified"].as<bool>())
                throw std::runtime_error(
                    "DIRECT_1TO1_LIVE_BLOCKED: "
                    "new linkage reference, directions and travel "
                    "must be physically verified"
                );

            auto motors = std::make_unique<rs04::RobstrideCan>(
                std::make_unique<rs04::SocketCanTransport>(),
                calibration
            );

            auto* live_receiver = motors.get();

            QuadrupedHardwareAdapter hardware(
                ImuMounting{{0,1,0,0}, {0,1,0,0}},
                std::move(motors),
                HardwareValidity{true, true},
                15151
            );

            hardware.ConnectMotorBridge(
                "/tmp/quadruped_motor_bridge.sock"
            );

            struct DisableGuard {
                QuadrupedHardwareAdapter& hw;
                bool damped_stop_requested = false;

                ~DisableGuard() {
                    if (damped_stop_requested) return;
                    try { hw.DisableMotors(); }
                    catch (...) {}
                }
            } disable_guard{hardware};

            std::signal(SIGINT, Interrupt);
            TerminalKeyboard keyboard;
             
            GamepadInput gamepad(std::getenv("QUADRUPED_GAMEPAD"));
            bool gamepad_owns_motion = false;
            if (gamepad.Connected())
                std::cout << "GAMEPAD: A=Crouch Y=Stand B=Zero X=Damped stop; Start=arm/disarm at neutral; sticks; D-pad speed; 750 ms lease\n";

             
            SpeedSelection speeds(
                std::min({1.f, cfg.command_upper[0], -cfg.command_lower[0],
                               cfg.command_upper[1], -cfg.command_lower[1]}),
                std::min({1.f, cfg.command_upper[2], -cfg.command_lower[2]})
            );
            auto print_speeds = [&]() {
                std::cout << "[CMD] Selected linear=" << speeds.Linear()
                          << " m/s yaw=" << speeds.Yaw() << " rad/s\n";
            };
            print_speeds();


            using Clock = std::chrono::steady_clock;
            const auto period =
                std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double>(cfg.dt)
                );

            std::cout
                << "QUADRUPED FULL BODY LIVE\n"
                << "C=Crouch SPACE=Stand WASD=linear Q/E=yaw U/J=linear speed I/K=yaw speed 0=Zero X=Damped stop\n"
                << "Startup: zero-torque MIT commands\n";

            hardware.RequestEnableMotors();

            quadruped::SchedulingRecovery schedule(period, Clock::now());
            std::cout << "TIMING_RECOVERY period_ms="
                      << cfg.dt * 1000.0
                      << " hard_gap_ms=50 consecutive_limit=3\n";
            unsigned long long ticks = 0;
            unsigned valid_streak = 0;
            unsigned dropout_reports = 0;
            MotorSafetyGuard motor_safety_guard;

             
            bool drive_active = false;
            char last_direction = '\0';
            auto last_drive_key = Clock::now();
             
            quadruped::PassiveTiming passive_timing;
            quadruped::ActiveTiming active_timing;
             

            while (!interrupted) {
                const auto tick_start = Clock::now();

                const bool passive_tick =
                    controller.mode() == Mode::Passive;

                const auto timing_tick = schedule.Begin(tick_start, !passive_tick);
                const double wake_lateness_ms = timing_tick.wake_ms;
                if (passive_tick && timing_tick.disrupted) valid_streak=0;

                double passive_read_ms = -1.0;
                double passive_fsm_ms = -1.0;
                double passive_ipc_ms = -1.0;
                double passive_read_to_ipc_ms = -1.0;
                double passive_sensor_age_ms = -1.0;
                bool passive_sent = false;
                bool passive_valid = false;
                Clock::time_point passive_read_begin{};

                passive_read_begin = Clock::now();

                context.state =
                    hardware.ReadPolicyOrderedState();

                const auto passive_read_end = Clock::now();

                passive_read_ms = quadruped::PassiveTiming::Ms(
                    passive_read_end - passive_read_begin
                );

                passive_valid = context.state.valid;

                 
                 
                const double sensor_time_at_read =
                    context.state.time;

                char key = keyboard.ReadKey();
                const bool pad_connected = gamepad.Connected();
                auto pad = gamepad.Poll();
                if (pad_connected && !gamepad.Connected())
                    std::cerr << "GAMEPAD: input lost; controller motion revoked, keyboard remains available\n";
                 
                if (pad.key == 'x' ||
                    (pad.key == '0' && key != 'x' && key != 'X') ||
                    (key == 0 && pad.key != 0))
                    key = pad.key;
                if (key != 0 && !SpeedSelection::IsAdjustmentKey(key)) {
                    gamepad.Inhibit();
                    pad.ready = false;
                }
                if (gamepad_owns_motion &&
                    (!pad.ready || controller.mode()!=Mode::Locomotion)) {
                    context.command.velocity = {};
                    gamepad_owns_motion = false;
                }

                 
                 
                const auto key_now = Clock::now();
                if (drive_active &&
                    (controller.mode() != Mode::Locomotion ||
                     quadruped::WasdCommand::Expired(key_now, last_drive_key))) {
                    context.command.velocity = {};
                    drive_active = false;
                    last_direction = '\0';
                    std::cout << "[CMD] Zero velocity: key timeout/mode change\n";
                }

                if (key == 'x' || key == 'X') {
                    controller.Stop("operator stop");
                    hardware.RequestDampedStop();
                    disable_guard.damped_stop_requested = true;
                    std::cout << "DAMPED STOP requested; bridge owns stop sequence\n";
                    passive_timing.Print();
                    active_timing.Print();
                    break;
                }

                 
                 
                const auto motor_feedback=live_receiver->Read();
                if (!motor_feedback.complete || !motor_feedback.calibrated) {
                    context.state.valid=false;
                    context.state.joints_valid=false;
                }
                const auto safety_warning=motor_safety_guard.Observe(
                    controller.mode()!=Mode::Passive && controller.mode()!=Mode::SafeStop,
                    context.state.joints_valid,motor_feedback,live_receiver->stats(),
                    live_receiver->samples());
                if (safety_warning.triggered()) {
                    const bool thermal=
                        safety_warning.reason==MotorSafetyGuard::Reason::Temperature;
                    if (thermal && controller.mode()==Mode::Passive)
                        throw std::runtime_error("Motor temperature >=75 C: active control blocked");
                    if (!controller.fault_crouch_active()) {
                        if (!controller.RequestFaultCrouch(context.state,
                                thermal ? "motor temperature warning" : "recovered CAN feedback gap"))
                            throw std::runtime_error("Fault crouch unavailable: stopping control");
                        std::cerr << (thermal ? "THERMAL_SAFETY_RETREAT" : "RECOVERED_CAN_GAP_RETREAT")
                                  << " joint=" << cfg.names[safety_warning.joint];
                        if (thermal)
                            std::cerr << " temperature_c=" << safety_warning.value
                                      << " trigger_c=" << MotorSafetyGuard::kTemperatureWarningC;
                        else
                            std::cerr << " cause="
                                      << (safety_warning.reason==MotorSafetyGuard::Reason::FeedbackGap
                                          ? "feedback_gap" : "feedback_age")
                                      << " delay_ms=" << safety_warning.value
                                      << " trigger_ms=" << MotorSafetyGuard::kCanWarningMs;
                        std::cerr << " transition_s=" << cfg.posture_seconds
                                  << " locomotion_locked=1" << std::endl;
                    }
                }
                 
                 
                 
                if (!context.state.valid && context.state.joints_valid &&
                    controller.mode()!=Mode::Passive && controller.mode()!=Mode::SafeStop &&
                    !controller.fault_crouch_active()) {
                    if (!controller.RequestFaultCrouch(context.state,
                            "IMU or combined sensor synchronization unavailable"))
                        throw std::runtime_error("Joint-feedback fault crouch unavailable");
                    std::cerr << "FAULT_CROUCH: " << controller.fault_crouch_reason()
                              << "; full_state_valid=0 joints_valid=1 locomotion_locked=1\n";
                }
                 
                 
                if (timing_tick.request_crouch && !controller.fault_crouch_active()) {
                    if (!controller.RequestFaultCrouch(context.state,
                            "repeated scheduling jitter"))
                        throw std::runtime_error("Scheduling fault crouch unavailable");
                    std::cerr << "FAULT_CROUCH: repeated scheduling jitter; locomotion_locked=1\n";
                }
                if (controller.safety_posture_latched()) {
                    context.command.velocity={};
                    drive_active=false;
                    last_direction='\0';
                }

                const bool fault_crouch_tick =
                    controller.fault_crouch_active() && context.state.joints_valid;
                if (!context.state.valid && !fault_crouch_tick) {
                    if (valid_streak > 0 &&
                        dropout_reports < 20) {

                        ++dropout_reports;
                        const auto joints = live_receiver->Read();

                        int fresh = 0;
                        for (bool ok : joints.valid)
                            fresh += ok;

                        std::cerr
                            << "\nSENSOR DROPOUT"
                            << " t=" << ticks * cfg.dt
                            << " mode=" << ModeName(controller.mode())
                            << " imu=" << hardware.imu_valid()
                            << " joints_complete=" << joints.complete
                            << " calibrated=" << joints.calibrated
                            << " fresh=" << fresh << "/12"
                            << std::endl;

                        for (std::size_t i = 0; i < 12; ++i) {
                            if (joints.valid[i])
                                continue;

                            const auto& sample =
                                live_receiver->samples()[i];

                            std::cerr
                                << "INVALID " << cfg.names[i]
                                << " q=" << sample.feedback.position_rad
                                << " target=" << context.output.target[i]
                                << " limits=["
                                << cfg.lower[i] << ","
                                << cfg.upper[i] << "]"
                                << " age_ms=" << joints.age_ms[i]
                                << " present=" << sample.present
                                << " fault="
                                << int(sample.feedback.fault)
                                << std::endl;
                        }
                    }

                    valid_streak = 0;

                    if (controller.mode() != Mode::Passive)
                        throw std::runtime_error(
                            "Sensor state lost during active control"
                        );

                    hardware.SendStartupZeroTorque();
                    schedule.Sent(Clock::now(), false);

                } else {
                    if (context.state.valid) ++valid_streak;
                    else valid_streak = 0;

                     
                     
                    context.state.time =
                        (static_cast<double>(ticks) + 1.0)
                        * cfg.dt;

                    Mode requested = Mode::Passive;
                    bool request = true;

                    Vec3 drive_velocity{};
                    bool drive_key = false;
                    char direction = '\0';

                     
                    if (key == ' ' || key == 'c' || key == 'C') {
                        context.command.velocity = {};
                        drive_active = false;
                        last_direction = '\0';
                    }

                    switch (key) {
                        case 'c':
                        case 'C':
                            requested = Mode::Crouch;
                            break;
                        case ' ':
                            requested = Mode::Stand;
                            break;
                        case 'w':
                        case 'W':
                            requested = Mode::Locomotion;
                            drive_key = true;
                            direction = 'w';
                            drive_velocity = speeds.ForKey(key);
                            break;

                        case 's':
                        case 'S':
                            requested = Mode::Locomotion;
                            drive_key = true;
                            direction = 's';
                            drive_velocity = speeds.ForKey(key);
                            break;

                        case 'a':
                        case 'A':
                            requested = Mode::Locomotion;
                            drive_key = true;
                            direction = 'a';
                            drive_velocity = speeds.ForKey(key);
                            break;

                        case 'd':
                        case 'D':
                            requested = Mode::Locomotion;
                            drive_key = true;
                            direction = 'd';
                            drive_velocity = speeds.ForKey(key);
                            break;


                         
                        case 'u': case 'U': case 'j': case 'J':
                        case 'i': case 'I': case 'k': case 'K':
                            speeds.AdjustKey(key);
                            request = false;
                            if (drive_active && last_direction != '\0')
                                context.command.velocity = speeds.ForKey(last_direction);
                            print_speeds();
                            break;

                         
                        case 'q':
                        case 'Q':
                            requested = Mode::Locomotion;
                            drive_key = true;
                            direction = 'q';
                            drive_velocity = speeds.ForKey(key);
                            break;

                        case 'e':
                        case 'E':
                            requested = Mode::Locomotion;
                            drive_key = true;
                            direction = 'e';
                            drive_velocity = speeds.ForKey(key);
                            break;

                        case '0':
                            request = false;
                            context.command.velocity = {};
                            drive_active = false;
                            last_direction = '\0';
                            std::cout << "[CMD] vx=0 vy=0 wz=0\n";
                            break;
                        default:
                            request = false;
                            break;
                    }

                    bool pad_request = false;
                    if (key == 0 && !controller.safety_posture_latched() &&
                        pad.speed_count != 0) {
                        speeds.AdjustPad(pad);
                        if (drive_active && last_direction != '\0')
                            context.command.velocity = speeds.ForKey(last_direction);
                        print_speeds();
                    }
                    if ((key == 0 || SpeedSelection::IsAdjustmentKey(key)) &&
                        pad.ready && !controller.safety_posture_latched()) {
                        const auto pad_velocity = speeds.Scale(pad.velocity);
                        const bool nonzero = pad_velocity[0]!=0 || pad_velocity[1]!=0 || pad_velocity[2]!=0;
                         
                         
                        if (valid_streak >= 20 &&
                            ((controller.mode()==Mode::Locomotion && (nonzero || gamepad_owns_motion)) ||
                             (nonzero && controller.StandReady(context.state)))) {
                            requested = Mode::Locomotion;
                            request = true;
                            drive_key = false;
                            pad_request = true;
                            drive_velocity = pad_velocity;
                        } else if (nonzero) {
                            gamepad.Inhibit();
                        }
                    }
                    if (controller.safety_posture_latched()) {
                        context.command.velocity={};
                        drive_active=false;
                        last_direction='\0';
                        gamepad.Inhibit();
                        gamepad_owns_motion=false;
                        pad_request=false;
                        request=false;
                    }

                    if (request) {
                        const bool accepted =
                            valid_streak >= 20 &&
                            controller.Request(
                                requested, context.state
                            );

                        bool print_request = true;

                        if (pad_request) {
                            print_request = !gamepad_owns_motion || !accepted;
                            drive_active = false;
                            last_direction = '\0';
                            if (accepted) {
                                context.command.velocity = drive_velocity;
                                gamepad_owns_motion = true;
                            } else {
                                gamepad.Inhibit();
                                context.command.velocity = {};
                                gamepad_owns_motion = false;
                            }
                        }

                        if (drive_key && accepted) {
                             
                            print_request =
                                !drive_active ||
                                last_direction != direction;

                            context.command.velocity = drive_velocity;
                            last_drive_key = Clock::now();
                            last_direction = direction;
                            drive_active = true;
                        }

                        if (print_request) {
                            std::cout
                                << "KEY -> " << ModeName(requested)
                                << " | "
                                << (accepted ? "ACCEPTED" : "REJECTED")
                                << " | current="
                                << ModeName(controller.mode())
                                << " | vx=" << context.command.velocity[0]
                                << " vy=" << context.command.velocity[1]
                                << " wz=" << context.command.velocity[2]
                                << std::endl;
                        }
                    }

                    const bool was_safety_latched=controller.safety_posture_latched();
                    const auto fsm_begin = Clock::now();
                    if (controller.fault_crouch_active())
                        context.output = controller.Step(context.state, Command{});
                    else
                        fsm->Run();
                    const auto fsm_end = Clock::now();
                    if (!was_safety_latched && controller.fault_crouch_active())
                        std::cerr << "FAULT_CROUCH: " << controller.fault_crouch_reason()
                                  << "; locomotion_locked=1\n";

                    passive_fsm_ms = quadruped::PassiveTiming::Ms(
                        fsm_end - fsm_begin
                    );

                    if (controller.mode() == Mode::SafeStop)
                        throw std::runtime_error(
                            controller.fault()
                        );

                    if (controller.mode() == Mode::Passive) {
                        const auto ipc_begin = Clock::now();

                        hardware.SendStartupZeroTorque();

                        const auto ipc_end = Clock::now();
                        schedule.Sent(ipc_end, false);
                        passive_sent = true;

                        passive_ipc_ms =
                            quadruped::PassiveTiming::Ms(
                                ipc_end - ipc_begin
                            );

                        passive_read_to_ipc_ms =
                            quadruped::PassiveTiming::Ms(
                                ipc_end - passive_read_begin
                            );

                        if (passive_valid &&
                            std::isfinite(sensor_time_at_read)) {
                            const double now_s =
                                double(ImuMonotonicNowNs()) * 1e-9;

                            passive_sensor_age_ms =
                                (now_s - sensor_time_at_read) * 1000.0;
                        }
                    }
                    else {
                        const auto torque_begin = Clock::now();

                         
                         
                        double active_sensor_age_ms = -1.0;

                        const double torque_sensor_time = controller.fault_crouch_active()
                            ? context.state.joints_time : sensor_time_at_read;
                        if ((context.state.valid || fault_crouch_tick) &&
                            std::isfinite(torque_sensor_time)) {
                            const double now_s =
                                double(ImuMonotonicNowNs()) * 1e-9;

                            active_sensor_age_ms =
                                (now_s - torque_sensor_time) * 1000.0;
                        }

                        try {
                            EnforceDirectCalfTargets(
                                context.output.target,
                                live_low.data(),
                                live_high.data(),
                                live_guard_margin
                            );
                            schedule.RequireSendBudget(Clock::now(), true);
                            if (controller.fault_crouch_active())
                                hardware.WriteFaultCrouchTorque(context.state, context.output.torque);
                            else
                                hardware.WriteTorqueOnly(context.output.torque);

                            const auto torque_end = Clock::now();
                            schedule.Sent(torque_end, true);
                            const auto cycle_end = Clock::now();

                            active_timing.Record(
                                cycle_end > schedule.Deadline(),
                                passive_read_ms,
                                passive_fsm_ms,
                                quadruped::PassiveTiming::Ms(
                                    torque_end - torque_begin
                                ),
                                quadruped::PassiveTiming::Ms(
                                    torque_end - passive_read_begin
                                ),
                                active_sensor_age_ms,
                                wake_lateness_ms,
                                quadruped::PassiveTiming::Ms(
                                    cycle_end - tick_start
                                )
                            );

                        } catch (const std::exception& e) {
                            std::cerr
                                << "LIVE_TIMING_FAULT"
                                << " tick=" << ticks
                                << " mode=" << ModeName(controller.mode())
                                << " fsm_ms="
                                << std::chrono::duration<double, std::milli>(
                                       fsm_end - fsm_begin).count()
                                << " read_to_fault_ms="
                                << std::chrono::duration<double, std::milli>(
                                       Clock::now() - tick_start).count()
                                << " state_valid=" << context.state.valid
                                << " exception=" << e.what()
                                << std::endl;
                            throw;
                        }
                    }
                }

                if (passive_tick &&
                    controller.mode() == Mode::Passive) {

                    const auto cycle_end = Clock::now();

                    passive_timing.Record(
                        passive_valid,
                        passive_sent,
                        cycle_end > schedule.Deadline(),
                        passive_read_ms,
                        passive_fsm_ms,
                        passive_ipc_ms,
                        passive_read_to_ipc_ms,
                        passive_sensor_age_ms,
                        wake_lateness_ms,
                        quadruped::PassiveTiming::Ms(
                            cycle_end - tick_start
                        )
                    );
                }

                if (++ticks % 200 == 0) {
                                        if (!context.state.valid) {
                        const auto joints = live_receiver->Read();

                        std::cerr
                            << "DIAG imu=" << hardware.imu_valid()
                            << " complete=" << joints.complete
                            << " calibrated=" << joints.calibrated
                            << std::endl;

                        for (std::size_t i = 0; i < 12; ++i) {
                            if (!joints.valid[i]) {
                                const auto& sample =
                                    live_receiver->samples()[i];

                                std::cerr
                                    << "INVALID " << cfg.names[i]
                                    << " q=" << sample.feedback.position_rad
                                    << " age_ms=" << joints.age_ms[i]
                                    << " present=" << sample.present
                                    << " fault=" << int(sample.feedback.fault)
                                    << std::endl;
                            }
                        }
                    }
                    std::cout
                        << "LIVE mode="
                        << ModeName(controller.mode())
                        << " state_valid="
                        << context.state.valid
                        << " joints_valid=" << context.state.joints_valid
                        << " fault_crouch=" << controller.fault_crouch_active()
                        << " feedback_ready="
                        << (valid_streak >= 20)
                        << " ticks=" << ticks
                        << " jitter_ticks=" << schedule.disrupted_ticks()
                        << " schedule_resyncs=" << schedule.resyncs()
                        << " consecutive_jitter=" << schedule.streak()
                        << std::endl;
                }

                const auto next_due = schedule.Finish(
                    Clock::now(), controller.mode()!=Mode::Passive);
                std::this_thread::sleep_until(next_due);
            }

            if (!disable_guard.damped_stop_requested) {
                hardware.DisableMotors();
                std::cout << "Motor disable requested\n";
            } else {
                std::cout << "Bridge will finish damping and request disable\n";
            }
            return 0;
        }

        if (argc == 3) {
             
            rs04::JointCalibration calibration;
            calibration.zero_raw.fill(0.0f);

             
             
            const bool verified_dry_run =
                std::string(argv[2]) == "--fsm-dry-run" ||
                std::string(argv[2]) == "--offline-torque";

            if (verified_dry_run)
                calibration.verified.fill(true);

            auto motors = std::make_unique<rs04::RobstrideCan>(
                std::make_unique<rs04::SocketCanTransport>(),
                calibration
            );

            auto* receiver = motors.get();

            QuadrupedHardwareAdapter hardware(
                ImuMounting{{0,1,0,0}, {0,1,0,0}},
                std::move(motors),
                HardwareValidity{verified_dry_run, verified_dry_run},
                (std::string(argv[2]) == "--monitor" ? 15150 : 15151)
            );

            const bool offline_torque =
                std::string(argv[2]) == "--offline-torque";

            if (offline_torque)
                hardware.ConnectMotorBridge(
                    "/tmp/quadruped_motor_bridge_offline.sock"
                );

            bool enable_submitted = false;
            unsigned torque_submitted = 0;

            std::signal(SIGINT, Interrupt);

            std::unique_ptr<TerminalKeyboard> keyboard;

            if (std::string(argv[2]) == "--fsm-dry-run") {
                keyboard = std::make_unique<TerminalKeyboard>();

                std::cout
                    << "KEYBOARD DRY RUN\n"
                    << "C=Crouch SPACE=Stand 1=state_estimation_encoders X=Stop\n"
                    << "Motor actuation disabled\n";
            }

            using Clock = std::chrono::steady_clock;
            const auto period =
                std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double>(cfg.dt));

            auto next = Clock::now();
            unsigned ticks = 0;
            unsigned fsm_steps = 0;

            std::cout << "READ-ONLY SENSOR MONITOR 200 Hz\n";
            std::cout << "No motor commands. Ctrl+C to exit.\n";

            std::vector<double> loop_ms;
            auto previous_tick = Clock::now();
            bool first_tick = true;

            while (!interrupted) {
                const auto tick_start = Clock::now();

                if (offline_torque && !first_tick)
                    loop_ms.push_back(
                        std::chrono::duration<double, std::milli>(
                            tick_start - previous_tick
                        ).count()
                    );

                previous_tick = tick_start;
                first_tick = false;

                context.state = hardware.ReadPolicyOrderedState();

                if (verified_dry_run) {
                     
                     
                    if (context.state.valid) {
                        if (keyboard) {
                            const char key = keyboard->ReadKey();

                            Mode requested = Mode::Passive;
                            bool recognized = true;

                            switch (key) {
                                case 'c':
                                case 'C':
                                    requested = Mode::Crouch;
                                    break;

                                case ' ':
                                    requested = Mode::Stand;
                                    break;

                                case '1':
                                    requested = Mode::Locomotion;
                                    break;

                                case 'x':
                                case 'X':
                                    requested = Mode::SafeStop;
                                    break;

                                default:
                                    recognized = false;
                                    break;
                            }

                            if (recognized) {
                                const bool accepted =
                                    controller.Request(
                                        requested, context.state
                                    );

                                std::cout
                                    << "\nKEY -> "
                                    << ModeName(requested)
                                    << " | "
                                    << (accepted ? "ACCEPTED" : "REJECTED")
                                    << " | current="
                                    << ModeName(controller.mode())
                                    << std::endl;

                                if (!accepted &&
                                    requested != Mode::SafeStop) {

                                    std::cout
                                        << "REJECT DIAG state_valid="
                                        << context.state.valid
                                        << " min_gravity_z="
                                        << cfg.min_gravity_z
                                        << " orientation=";

                                    for (const auto value :
                                         context.state.orientation)
                                        std::cout << value << " ";

                                    std::cout << std::endl;

                                    int outside = 0;

                                    for (std::size_t i = 0; i < 12; ++i) {
                                        const float q =
                                            context.state.position[i];

                                        if (q < cfg.lower[i] - 0.01f ||
                                            q > cfg.upper[i] + 0.01f) {
                                            ++outside;

                                            std::cout
                                                << "OUTSIDE "
                                                << cfg.names[i]
                                                << " q=" << q
                                                << " allowed=["
                                                << cfg.lower[i]
                                                << ","
                                                << cfg.upper[i]
                                                << "]"
                                                << std::endl;
                                        }
                                    }

                                    std::cout
                                        << "Outside joint count: "
                                        << outside << std::endl;
                                }

                                if (requested == Mode::SafeStop)
                                    interrupted = 1;
                            }
                        }

                         
                         
                         
                        if (keyboard)
                            context.state.time =
                                static_cast<double>(fsm_steps) * cfg.dt;

                        fsm->Run();
                        ++fsm_steps;

                        if (offline_torque) {
                            if (controller.mode() != Mode::Passive)
                                throw std::runtime_error(
                                    "Offline torque test requires Passive mode"
                                );

                            if (!enable_submitted) {
                                hardware.RequestEnableMotors();
                                enable_submitted = true;
                            }

                            hardware.WriteTorqueOnly(
                                context.output.torque
                            );
                            ++torque_submitted;
                        }
                    }

                    if (controller.mode() == Mode::SafeStop) {
                        std::cerr
                            << "FSM DRY RUN STOP: "
                            << controller.fault()
                            << " | state.valid="
                            << context.state.valid
                            << " | steps=" << fsm_steps
                            << '\n';
                        break;
                    }
                }

                if (++ticks % 200 == 0) {
                    if (verified_dry_run) {
                        const auto joints = receiver->Read();

                        double skew_ms = -1.0;

                        if (hardware.imu_valid() &&
                            joints.complete &&
                            joints.oldest_ns &&
                            joints.newest_ns) {

                            const double imu_ns =
                                context.state.time * 1e9;

                            const double oldest = std::min(
                                imu_ns,
                                double(joints.oldest_ns));

                            const double newest = std::max(
                                imu_ns,
                                double(joints.newest_ns));

                            skew_ms = (newest - oldest) / 1e6;
                        }

                        std::cout
                            << "STATE valid=" << context.state.valid
                            << " imu=" << hardware.imu_valid()
                            << " joints_complete=" << joints.complete
                            << " calibrated=" << joints.calibrated
                            << " skew_ms=" << skew_ms
                            << " fsm_steps=" << fsm_steps
                            << '\n';
                    }

                    auto joints = receiver->Read();

                    int present = 0;
                    int fresh = 0;

                    for (const auto& sample : receiver->samples())
                        present += sample.present;

                    for (bool valid : joints.valid)
                        fresh += valid;

                    const rs04::JointCalibration limits{};

                    for (std::size_t i = 0; i < 12; ++i) {
                        if (joints.valid[i]) continue;

                        const auto& sample = receiver->samples()[i];

                        std::cout
                            << "\nINVALID " << cfg.names[i]
                            << " q=" << sample.feedback.position_rad
                            << " limits=[" << limits.lower[i]
                            << "," << limits.upper[i] << "]"
                            << " age_ms=" << joints.age_ms[i]
                            << " decoded_valid=" << sample.valid
                            << " fault=" << int(sample.feedback.fault)
                            << std::endl;
                    }

                    std::cout
                        << "IMU=" << hardware.imu_valid()
                        << " RS04_seen=" << present
                        << "/12 RS04_fresh=" << fresh
                        << "/12\\n";
                }

                next += period;
                std::this_thread::sleep_until(next);

                 
                 
                if (Clock::now() >= next + period)
                    next = Clock::now();
            }

            if (offline_torque && !loop_ms.empty()) {
                std::sort(loop_ms.begin(), loop_ms.end());

                auto percentile = [&](double p) {
                    const auto i = static_cast<std::size_t>(
                        p * (loop_ms.size() - 1)
                    );
                    return loop_ms[i];
                };

                const double mean = std::accumulate(
                    loop_ms.begin(), loop_ms.end(), 0.0
                ) / loop_ms.size();

                std::cout
                    << "LOOP TIMING mean=" << mean
                    << " ms p95=" << percentile(0.95)
                    << " ms p99=" << percentile(0.99)
                    << " ms max=" << loop_ms.back()
                    << " ms samples=" << loop_ms.size()
                    << '\n';
            }

            if (offline_torque) {
                if (enable_submitted)
                    hardware.DisableMotors();

                std::cout
                    << "Offline torque packets submitted: "
                    << torque_submitted << '\n';
            }
        }

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
