#pragma once

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace quadruped {

struct ActiveTiming {
    std::vector<double> read_ms;
    std::vector<double> fsm_ms;
    std::vector<double> torque_ipc_ms;
    std::vector<double> read_to_torque_ms;
    std::vector<double> sensor_age_ms;
    std::vector<double> wake_ms;
    std::vector<double> cycle_ms;

    unsigned long long successful_sends = 0;
    unsigned long long overruns = 0;
    unsigned long long ages_over_10ms = 0;

    ActiveTiming() {
        for (auto* v : {
            &read_ms, &fsm_ms, &torque_ipc_ms,
            &read_to_torque_ms, &sensor_age_ms,
            &wake_ms, &cycle_ms
        }) {
            v->reserve(100000);
        }
    }

    static void Add(std::vector<double>& v, double x) {
        if (std::isfinite(x) && x >= 0.0)
            v.push_back(x);
    }

    void Record(
        bool overrun,
        double read,
        double fsm,
        double torque,
        double read_to_torque,
        double age,
        double wake,
        double cycle
    ) {
        ++successful_sends;
        if (overrun) ++overruns;

        Add(read_ms, read);
        Add(fsm_ms, fsm);
        Add(torque_ipc_ms, torque);
        Add(read_to_torque_ms, read_to_torque);
        Add(sensor_age_ms, age);
        Add(wake_ms, wake);
        Add(cycle_ms, cycle);

        if (std::isfinite(age) && age > 10.0)
            ++ages_over_10ms;
    }

    static double Percentile(
        const std::vector<double>& data,
        double p
    ) {
        std::vector<double> v = data;
        std::sort(v.begin(), v.end());

        const double index = p * (v.size() - 1);
        const auto lo = static_cast<std::size_t>(index);
        const auto hi = std::min(lo + 1, v.size() - 1);

        return v[lo] + (v[hi] - v[lo]) * (index - lo);
    }

    static void Report(
        const char* name,
        const std::vector<double>& v
    ) {
        std::cout << name << ": ";

        if (v.empty()) {
            std::cout << "NO DATA\n";
            return;
        }

        const double mean =
            std::accumulate(v.begin(), v.end(), 0.0) / v.size();

        std::cout
            << "N=" << v.size()
            << " mean=" << mean
            << " P50=" << Percentile(v, .50)
            << " P95=" << Percentile(v, .95)
            << " P99=" << Percentile(v, .99)
            << " MAX=" << *std::max_element(v.begin(), v.end())
            << " ms\n";
    }

    void Print() const {
        std::cout << std::fixed << std::setprecision(3);

        std::cout
            << "\n========== QUADRUPED ACTIVE 200 HZ TIMING ==========\n";

        Report("CAN + IMU read", read_ms);
        Report("FSM + PD computation", fsm_ms);
        Report("Torque IPC transmission", torque_ipc_ms);
        Report("Read start -> torque IPC complete", read_to_torque_ms);
        Report("Sensor age at torque start", sensor_age_ms);
        Report("Wake-up lateness", wake_ms);
        Report("Active loop work", cycle_ms);

        std::cout
            << "\nSuccessful torque IPC sends: " << successful_sends
            << "\nMeasured cycle overruns: " << overruns
            << "\nSuccessful sends with sensor age >10 ms: "
            << ages_over_10ms
            << "\n====================================================\n";
    }
};

}  
