 
#include "xsens_mti630.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    try {
        uint16_t port = 15150;
        double duration = 5;
        quadruped::imu::Quaternion wire_from_sensor{1,0,0,0};
        for (int i=1; i<argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--port" && i+1<argc) {
                const int value = std::stoi(argv[++i]);
                if (value<1 || value>65535) throw std::invalid_argument("invalid port");
                port = static_cast<uint16_t>(value);
            } else if (arg == "--duration" && i+1<argc) duration = std::stod(argv[++i]);
            else if (arg == "--wire-from-sensor" && i+4<argc) {
                for (auto& v : wire_from_sensor) v = std::stof(argv[++i]);
            } else throw std::invalid_argument("Usage: test_xsens_mti630 [--duration seconds] [--port port] [--wire-from-sensor w x y z]");
        }
        if (!std::isfinite(duration) || duration<1 || duration>3600) throw std::invalid_argument("duration must be 1..3600 seconds");
        quadruped::XsensMTi630 receiver(port,wire_from_sensor);
        std::cout << "Listening on 127.0.0.1:" << port << "; 56-byte packets; no motor transport\n"
                  << "Python wire-from-sensor wxyz:";
        for (auto v : wire_from_sensor) std::cout << ' ' << v;
        std::cout << " (identity is a TEST configuration, not mounting calibration)\n" << std::flush;
        const auto start = quadruped::ImuMonotonicNowNs();
        uint64_t first = 0, last = 0, received = 0;
        double max_silence_ms = 0;
        quadruped::XsensSample sample;
        while (true) {
            receiver.PollLatest(sample);
            const auto now = quadruped::ImuMonotonicNowNs();
            if (receiver.stats().received != received) {
                received = receiver.stats().received;
                if (first == 0) first = now;
                last = now;
            }
            if (first == 0) { if (now-start >= 10000000000ULL) break; }
            else {
                max_silence_ms = std::max(max_silence_ms,double(now-last)/1e6);
                if (double(now-first)*1e-9 >= duration) break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(250));
        }
        const auto& s = receiver.stats();
        std::cout << std::fixed << std::setprecision(6)
                  << "UDP packets received: " << s.received << '\n'
                  << "Valid packets: " << s.valid << '\n'
                  << "Invalid packets (includes stale/quarantine): " << s.invalid << '\n'
                  << "Stale packets (>50 ms): " << s.stale << '\n'
                  << "Duplicate packets: " << s.duplicates << '\n'
                  << "Out-of-order packets: " << s.out_of_order << '\n'
                  << "Missing sequences: " << s.sequence_gaps << '\n'
                  << "Sensor timestamp mismatches: " << s.timestamp_mismatches << '\n'
                  << "Confirmed sender restarts: " << s.sender_restarts << '\n'
                  << "Poll budget hits: " << s.poll_limit_hits << '\n'
                  << "Mean host receive frequency: " << s.mean_host_hz << " Hz\n"
                  << "Mean sensor cadence from ticks/sequences: " << s.mean_sensor_hz << " Hz\n"
                  << "Maximum host arrival gap (userspace recv): " << s.max_gap_ms << " ms\n"
                  << "Host gaps >50 ms: " << s.host_gap_events << '\n'
                  << "Maximum observed silence after first packet: " << max_silence_ms << " ms\n"
                  << "Maximum packet age (since Python publication): " << s.max_age_ms << " ms\n"
                  << "Maximum gravity error: " << s.max_gravity_error << '\n';
        const bool pass = s.valid >= duration*400*.95 && s.invalid == 0 &&
            s.sequence_gaps == 0 && s.timestamp_mismatches == 0 && s.sender_restarts == 0 &&
            s.poll_limit_hits == 0 && s.mean_host_hz >= 396 && s.mean_host_hz <= 404 &&
            s.mean_sensor_hz >= 398 && s.mean_sensor_hz <= 402 &&
            s.max_gap_ms <= quadruped::XsensMTi630::kMaxAgeMs &&
            max_silence_ms <= quadruped::XsensMTi630::kMaxAgeMs &&
            s.max_age_ms <= quadruped::XsensMTi630::kMaxAgeMs &&
            s.max_gravity_error <= quadruped::imu::kGravityTolerance;
        std::cout << (pass ? "PASS" : "FAIL") << ": read-only 400 Hz delivery check; mean rate alone is insufficient\n"
                  << "Publication age excludes upstream USB latency. Verify Python host gaps too.\n";
        return pass ? 0 : 1;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
