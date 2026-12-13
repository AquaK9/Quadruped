#pragma once

#include "imu_frames.hpp"
#include <cstddef>
#include <cstdint>

namespace quadruped {

uint64_t ImuMonotonicNowNs();

struct XsensSample {
     
    uint64_t host_time_ns = 0;
    uint32_t sensor_ticks = 0;  
    uint32_t sequence = 0;      
    imu::Quaternion quaternion{};  
    imu::Vec3 gyro{};               
    imu::Vec3 gravity{};            
    double age_ms = 0;
    double gravity_error = 0;
};

struct XsensStats {
    uint64_t received = 0, valid = 0, invalid = 0, stale = 0;
    uint64_t duplicates = 0, out_of_order = 0, sequence_gaps = 0;
    uint64_t timestamp_mismatches = 0, gravity_mismatches = 0;
    uint64_t restart_candidates = 0, sender_restarts = 0, poll_limit_hits = 0;
    uint64_t host_gap_events = 0;
    double max_age_ms = 0, max_gap_ms = 0, max_gravity_error = 0;
     
    double mean_host_hz = 0;
    double mean_sensor_hz = 0;
};

 
class XsensMTi630 {
public:
    using Clock = uint64_t (*)();
    static constexpr double kMaxAgeMs = 50.0;
    static constexpr std::size_t kMaxPacketsPerPoll = 64;
     
     
    explicit XsensMTi630(uint16_t port = 15150,
                        imu::Quaternion wire_from_sensor = {1,0,0,0},
                        Clock clock = ImuMonotonicNowNs);
    ~XsensMTi630();
    XsensMTi630(const XsensMTi630&) = delete;
    XsensMTi630& operator=(const XsensMTi630&) = delete;

     
     
     
    bool PollLatest(XsensSample& sample);
    bool IsFresh(const XsensSample& sample, double max_age_ms = kMaxAgeMs) const;
    const XsensStats& stats() const { return stats_; }
    uint16_t port() const { return port_; }  

private:
    bool Accept(const uint8_t* bytes, std::size_t length, uint64_t rx_ns);
    void Baseline(const XsensSample& sample, uint64_t rx_ns);
    int fd_ = -1;
    uint16_t port_ = 0;
    imu::Quaternion wire_from_sensor_;
    Clock clock_;
    bool have_previous_ = false, have_latest_ = false, have_restart_ = false;
    XsensSample previous_{}, latest_{}, restart_{};
    uint64_t previous_rx_ns_ = 0, first_rx_ns_ = 0, last_rx_ns_ = 0;
    uint64_t sensor_intervals_ = 0, sensor_elapsed_ticks_ = 0;
    uint32_t sample_step_ticks_ = 0;  
    XsensStats stats_{};
};
}  
