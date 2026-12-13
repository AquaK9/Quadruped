#include "xsens_mti630.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <netinet/in.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

namespace quadruped {
namespace {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE float32 required");
uint32_t ReadU32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
uint64_t ReadU64(const uint8_t* p) { return uint64_t(ReadU32(p)) | (uint64_t(ReadU32(p+4)) << 32); }
float ReadF32(const uint8_t* p) {
    const uint32_t bits = ReadU32(p);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
}
uint64_t ImuMonotonicNowNs() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) throw std::runtime_error("CLOCK_MONOTONIC failed");
    return uint64_t(ts.tv_sec)*1000000000ULL + uint64_t(ts.tv_nsec);
}
XsensMTi630::XsensMTi630(uint16_t port, imu::Quaternion wire_from_sensor, Clock clock)
    : wire_from_sensor_(imu::CheckedRotation(wire_from_sensor)), clock_(clock) {
    if (!clock_) throw std::invalid_argument("Missing IMU clock");
    fd_ = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd_ < 0) throw std::runtime_error("Xsens UDP socket failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t size = sizeof(addr);
    if (bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        getsockname(fd_, reinterpret_cast<sockaddr*>(&addr), &size) != 0) {
        close(fd_);
        fd_ = -1;
        throw std::runtime_error("Xsens UDP bind/getsockname failed");
    }
    port_ = ntohs(addr.sin_port);
}
XsensMTi630::~XsensMTi630() { if (fd_ >= 0) close(fd_); }
bool XsensMTi630::IsFresh(const XsensSample& s, double max_age_ms) const {
    if (!std::isfinite(max_age_ms) || max_age_ms <= 0) return false;
    const auto now = clock_();
    return s.host_time_ns != 0 && s.host_time_ns <= now &&
           double(now-s.host_time_ns)/1e6 <= max_age_ms;
}
void XsensMTi630::Baseline(const XsensSample& s, uint64_t rx_ns) {
    previous_ = s;
    previous_rx_ns_ = rx_ns;
    have_previous_ = true;
}
bool XsensMTi630::Accept(const uint8_t* bytes, std::size_t length, uint64_t rx_ns) {
     
    have_latest_ = false;
    auto invalid = [&]() { ++stats_.invalid; have_restart_ = false; return false; };
    if (length != 56) return invalid();
    XsensSample s{};
    s.host_time_ns = ReadU64(bytes);
    s.sensor_ticks = ReadU32(bytes+8);
    s.sequence = ReadU32(bytes+12);
    for (int i = 0; i < 4; ++i) s.quaternion[i] = ReadF32(bytes+16+4*i);
    for (int i = 0; i < 3; ++i) {
        s.gyro[i] = ReadF32(bytes+32+4*i);
        s.gravity[i] = ReadF32(bytes+44+4*i);
    }
    if (!imu::Normalize(s.quaternion) || !imu::Finite(s.gyro) || !imu::Finite(s.gravity) ||
        s.host_time_ns == 0 || s.host_time_ns > rx_ns) return invalid();
    s.age_ms = double(rx_ns-s.host_time_ns)/1e6;
    stats_.max_age_ms = std::max(stats_.max_age_ms, s.age_ms);
    if (s.age_ms > kMaxAgeMs) { ++stats_.stale; return invalid(); }
     
    s.gravity_error = imu::Distance(imu::Rotate(wire_from_sensor_, imu::Gravity(s.quaternion)), s.gravity);
    stats_.max_gravity_error = std::max(stats_.max_gravity_error, s.gravity_error);
    if (s.gravity_error > imu::kGravityTolerance) { ++stats_.gravity_mismatches; return invalid(); }

    bool restarted = false;
    if (have_restart_) {
         
         
        const uint32_t restart_step =
            uint32_t(s.sensor_ticks - restart_.sensor_ticks);

        restarted = s.host_time_ns > restart_.host_time_ns &&
                    uint32_t(s.sequence-restart_.sequence) == 1 &&
                    (restart_step == 25u || restart_step == 50u);

        if (restarted) {
            sample_step_ticks_ = restart_step;
            ++stats_.sender_restarts;
        }
        have_restart_ = false;
    }
    if (have_previous_ && !restarted) {
        const uint32_t ds = s.sequence-previous_.sequence;
        const uint32_t dt = s.sensor_ticks-previous_.sensor_ticks;
        const bool newer_host = s.host_time_ns > previous_.host_time_ns;
        const bool backwards = ds == 0 || ds >= 0x80000000u;
         
         
         
        if (newer_host && ((s.sequence == 1 && previous_.sequence != 0 && backwards) ||
            (backwards && rx_ns >= previous_rx_ns_ && rx_ns-previous_rx_ns_ >= 100000000ULL))) {
            restart_ = s;
            have_restart_ = true;
            ++stats_.restart_candidates;
            ++stats_.invalid;
            return false;
        }
        if (ds == 0) { ++stats_.duplicates; return invalid(); }
        if (ds >= 0x80000000u || !newer_host) { ++stats_.out_of_order; return invalid(); }
        stats_.sequence_gaps += ds-1;
         
         
        if (dt > 0 && dt < 0x80000000u) {
            sensor_intervals_ += ds;
            sensor_elapsed_ticks_ += dt;
            stats_.mean_sensor_hz = double(sensor_intervals_)*10000.0/double(sensor_elapsed_ticks_);
        }
        const uint32_t step =
            uint64_t(dt) == uint64_t(ds)*25ULL ? 25u :
            uint64_t(dt) == uint64_t(ds)*50ULL ? 50u : 0u;

        if (step == 0 ||
            (sample_step_ticks_ != 0 && step != sample_step_ticks_)) {
            ++stats_.timestamp_mismatches;
             
            Baseline(s, rx_ns);
            return invalid();
        }

        if (sample_step_ticks_ == 0)
            sample_step_ticks_ = step;
    }
    Baseline(s, rx_ns);
    latest_ = s;
    have_latest_ = true;
    ++stats_.valid;
    return true;
}
bool XsensMTi630::PollLatest(XsensSample& output) {
    bool drained = false;
    for (std::size_t attempt = 0; attempt < kMaxPacketsPerPoll; ++attempt) {
        uint8_t bytes[56];
         
        const ssize_t n = recv(fd_, bytes, sizeof(bytes), MSG_TRUNC);
        if (n < 0) {
            if (errno == EINTR) continue;  
            if (errno == EAGAIN || errno == EWOULDBLOCK) { drained = true; break; }
            have_latest_ = false;
            throw std::runtime_error("Xsens UDP receive failed");
        }
        const auto rx_ns = clock_();
        if (stats_.received == 0) first_rx_ns_ = rx_ns;
        else {
            const double gap = rx_ns >= last_rx_ns_ ? double(rx_ns-last_rx_ns_)/1e6 : 0;
            stats_.max_gap_ms = std::max(stats_.max_gap_ms, gap);
            if (gap > kMaxAgeMs) ++stats_.host_gap_events;
        }
        last_rx_ns_ = rx_ns;
        ++stats_.received;
        if (rx_ns > first_rx_ns_)
            stats_.mean_host_hz = double(stats_.received-1)*1e9/double(rx_ns-first_rx_ns_);
        Accept(bytes, static_cast<std::size_t>(n), rx_ns);
    }
    if (!drained) {
        ++stats_.poll_limit_hits;
        have_latest_ = false;
    }
    if (!have_latest_ || !IsFresh(latest_)) { have_latest_ = false; return false; }
    latest_.age_ms = double(clock_()-latest_.host_time_ns)/1e6;
    output = latest_;
    return true;
}
}  
