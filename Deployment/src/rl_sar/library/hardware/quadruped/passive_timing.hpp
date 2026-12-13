#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace quadruped {

struct PassiveTiming {
    using Clock = std::chrono::steady_clock;

    std::vector<double> read_ms;
    std::vector<double> fsm_ms;
    std::vector<double> ipc_ms;
    std::vector<double> read_to_ipc_ms;
    std::vector<double> sensor_age_ms;
    std::vector<double> wake_ms;
    std::vector<double> cycle_ms;

    unsigned long long ticks = 0;
    unsigned long long valid_reads = 0;
    unsigned long long zero_sends = 0;
    unsigned long long overruns = 0;
    unsigned long long ages_over_10ms = 0;

    PassiveTiming() {
        for (auto* v : {&read_ms, &fsm_ms, &ipc_ms,
                        &read_to_ipc_ms, &sensor_age_ms,
                        &wake_ms, &cycle_ms})
            v->reserve(30000);
    }

    static double Ms(Clock::duration duration) {
        return std::chrono::duration<double, std::milli>(
            duration
        ).count();
    }

    static void Add(std::vector<double>& values, double v) {
        if (std::isfinite(v) && v >= 0)
            values.push_back(v);
    }

    void Record(
        bool valid,
        bool sent,
        bool overrun,
        double read,
        double fsm,
        double ipc,
        double read_to_ipc,
        double age,
        double wake,
        double cycle
    ) {
        ++ticks;
        if (valid) ++valid_reads;
        if (sent) ++zero_sends;
        if (overrun) ++overruns;

        Add(read_ms, read);
        Add(fsm_ms, fsm);
        Add(ipc_ms, ipc);
        Add(read_to_ipc_ms, read_to_ipc);
        Add(sensor_age_ms, age);
        Add(wake_ms, wake);
        Add(cycle_ms, cycle);

        if (std::isfinite(age) && age > 10.0)
            ++ages_over_10ms;
    }

    static double Percentile(std::vector<double> values, double p) {
        std::sort(values.begin(), values.end());
        const double index = p * (values.size() - 1);
        const auto lo = static_cast<std::size_t>(index);
        const auto hi = std::min(lo + 1, values.size() - 1);

        return values[lo] +
            (values[hi] - values[lo]) * (index - lo);
    }

    static void Report(
        const char* name,
        const std::vector<double>& values
    ) {
        std::cout << name << ": ";

        if (values.empty()) {
            std::cout << "NO DATA\n";
            return;
        }

        const double mean =
            std::accumulate(values.begin(), values.end(), 0.0)
            / values.size();

        std::cout
            << "N=" << values.size()
            << " mean=" << mean
            << " P50=" << Percentile(values, .50)
            << " P95=" << Percentile(values, .95)
            << " P99=" << Percentile(values, .99)
            << " MAX=" << *std::max_element(
                values.begin(), values.end())
            << " ms\n";
    }

    void Print() const {
        std::cout << std::fixed << std::setprecision(3);

        std::cout
            << "\n========== QUADRUPED PASSIVE 200 HZ TIMING ==========\n";

        Report("Sensor Read()", read_ms);
        Report("FSM Run()", fsm_ms);
        Report("Zero-torque IPC send()", ipc_ms);
        Report("Read start -> IPC send complete", read_to_ipc_ms);
        Report("Sensor age at IPC send", sensor_age_ms);
        Report("Controller wake-up lateness", wake_ms);
        Report("Loop work duration", cycle_ms);

        std::cout
            << "\nPassive ticks: " << ticks
            << "\nValid sensor reads: " << valid_reads
            << "\nZero-torque IPC sends: " << zero_sends
            << "\nCycle deadline overruns: " << overruns
            << "\nSensor ages >10 ms: " << ages_over_10ms
            << "\n====================================================\n";
    }
};

}  
