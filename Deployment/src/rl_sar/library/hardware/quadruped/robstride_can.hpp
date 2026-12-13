#pragma once
#include "robstride_protocol.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace quadruped::rs04 {
uint64_t MonotonicNs();
using Clock = uint64_t (*)();
enum class ReceiveResult { Empty, Frame, Invalid, LocalEcho };
struct ReceivedFrame {
    uint32_t id = 0;
    bool extended = false;
    uint8_t length = 0;
    std::array<uint8_t,8> data{};
    uint64_t time_ns = 0;  
};
 
class CanTransport {
public:
    virtual ~CanTransport() = default;
    virtual ReceiveResult Receive(std::size_t bus, ReceivedFrame& frame) = 0;
};
class SocketCanTransport final : public CanTransport {
public:
    explicit SocketCanTransport(std::array<std::string,3> interfaces = {"can0","can1","can2"});
     
    explicit SocketCanTransport(std::array<std::string,2> interfaces);
    ~SocketCanTransport() override;
    SocketCanTransport(const SocketCanTransport&) = delete;
    SocketCanTransport& operator=(const SocketCanTransport&) = delete;
    ReceiveResult Receive(std::size_t bus, ReceivedFrame& frame) override;
private:
    std::array<int,3> fd_{{-1,-1,-1}};
    int64_t wall_offset_ns_ = 0;
};
struct JointSample {
    Feedback feedback{};  
    uint64_t time_ns = 0;
    bool present = false, valid = false, fault_message = false;
};
struct JointStats {
    uint64_t received = 0, first_ns = 0, last_ns = 0;
    double hz = 0, max_gap_ms = 0, current_gap_ms = 0;
     
    std::array<uint64_t,512> gap_ends_ns{}, gap_sizes_ns{};
    std::size_t gap_next = 0;

    double MaxGap1s(uint64_t now_ns) const {
        uint64_t maximum = 0;
        for (std::size_t n=0; n<gap_ends_ns.size(); ++n) {
            if (gap_ends_ns[n] && gap_ends_ns[n] <= now_ns &&
                now_ns-gap_ends_ns[n] <= 1000000000ULL &&
                gap_sizes_ns[n] > maximum)
                maximum = gap_sizes_ns[n];
        }
        return double(maximum) / 1e6;
    }
};
struct CanStats {
    uint64_t received = 0, ignored = 0, malformed = 0, faults = 0, stale = 0;
    uint64_t invalid_time = 0, invalid_values = 0, budget_hits = 0;
    std::array<JointStats,12> joints{};
};
struct JointCalibration {
     
    std::array<float,12> zero_raw{};
    std::array<bool,12> verified{};  

    std::array<float,12> lower{{-0.7f,-0.7f,-0.7f,-0.7f,-1.68f,-1.68f,-1.68f,-1.68f,-0.1720f,-1.4820f,-0.2604f,-1.4320f}};
    std::array<float,12> upper{{0.7f,0.7f,0.7f,0.7f,1.68f,1.68f,1.68f,1.68f,1.4020f,0.1143f,1.4519f,0.1557f}};
    void Validate() const;
};
struct JointState {
    std::array<float,12> position{}, velocity{};
    std::array<double,12> age_ms{};
    std::array<bool,12> valid{};
    uint64_t oldest_ns = 0, newest_ns = 0;
    bool complete = false, calibrated = false;
};
class RobstrideCan {
public:
    static constexpr std::size_t kBudgetPerBus = 64;
    static constexpr double kMaxAgeMs = 50, kMaxSpreadMs = 50;
    explicit RobstrideCan(std::unique_ptr<CanTransport> transport,
                         JointCalibration calibration = {}, Clock clock = MonotonicNs);
    void Poll();
    JointState Read() const;
    const std::array<JointSample,12>& samples() const { return samples_; }
    const CanStats& stats() const { return stats_; }
private:
    void InvalidateBus(std::size_t bus);
    void Process(std::size_t bus, const ReceivedFrame& frame);
    std::unique_ptr<CanTransport> transport_;
    JointCalibration calibration_;
    Clock clock_;
    std::array<JointSample,12> samples_{};
    CanStats stats_{};
};
}  
