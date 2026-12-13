#pragma once
#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace quadruped {
 
 
 
class SchedulingRecovery {
public:
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    using Duration = Clock::duration;
    static constexpr auto kHardGap = std::chrono::milliseconds(50);
    static constexpr unsigned kConsecutiveLimit = 3;
    struct Tick {
        double wake_ms;
        bool disrupted;
        bool request_crouch;
    };

    SchedulingRecovery(Duration period, Time initial)
        : period_(period), due_(initial), start_(initial), last_send_(initial) {
        const auto period_200hz =
            std::chrono::duration_cast<Duration>(
                std::chrono::milliseconds(5)
            );

        const auto period_400hz =
            std::chrono::duration_cast<Duration>(
                std::chrono::microseconds(2500)
            );

        if (period_ != period_200hz && period_ != period_400hz)
            throw std::runtime_error(
                "Scheduling recovery supports only 5 ms (200 Hz) "
                "or 2.5 ms (400 Hz) control periods"
            );
    }

    Tick Begin(Time now, bool active) {
        if (in_tick_ || now < due_ || now < start_ || now < last_send_)
            throw std::runtime_error("Invalid control scheduling clock/sequence");
        if (active && (!sent_ || now-start_ > kHardGap || now-last_send_ > kHardGap))
            throw std::runtime_error("Control scheduling gap exceeded 50 ms");
        const auto lateness = now-due_;
        const bool late = lateness > period_/2;
        const bool disrupted = late || previous_overrun_;
        if (disrupted) ++disrupted_ticks_;
        streak_ = active && disrupted ? (streak_ < kConsecutiveLimit ? streak_+1 : streak_) : 0;
        if (late) {
            due_ = now;  
            ++resyncs_;
        }
        start_ = now;
        in_tick_ = true;
        return {std::chrono::duration<double,std::milli>(lateness).count(),
                disrupted, active && streak_ >= kConsecutiveLimit};
    }

    Time Deadline() const { return due_+period_; }

     
     
    void RequireSendBudget(Time now, bool active) const {
        if (!in_tick_ || now < start_ || now < last_send_)
            throw std::runtime_error("Invalid control scheduling clock/sequence");
        if (active && (!sent_ || now-start_ > kHardGap || now-last_send_ > kHardGap))
            throw std::runtime_error("Control command scheduling gap exceeded 50 ms");
    }
    void Sent(Time now, bool active) {
        RequireSendBudget(now,active);
        last_send_=now;
        sent_=true;
    }

    Time Finish(Time now, bool active) {
        RequireSendBudget(now,active);
        due_ += period_;
        previous_overrun_ = now >= due_;
        if (previous_overrun_) {
             
            due_ = now+period_;
            ++resyncs_;
        }
        in_tick_ = false;
        return due_;
    }
    std::uint64_t disrupted_ticks() const { return disrupted_ticks_; }
    std::uint64_t resyncs() const { return resyncs_; }
    unsigned streak() const { return streak_; }
private:
    Duration period_;
    Time due_,start_,last_send_;
    bool sent_=false,in_tick_=false,previous_overrun_=false;
    unsigned streak_=0;
    std::uint64_t disrupted_ticks_=0,resyncs_=0;
};
}  
