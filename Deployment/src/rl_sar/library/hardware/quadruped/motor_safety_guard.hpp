#pragma once
 
#include "controller.hpp"
#include "robstride_can.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace quadruped {
class MotorSafetyGuard {
public:
    static constexpr double kCanWarningMs = 50.0;  
    static constexpr double kTemperatureWarningC = 75.0;  
    static_assert(kCanWarningMs == rs04::RobstrideCan::kMaxAgeMs,
                  "Recovered gap threshold must match CAN freshness cutoff");
    enum class Reason { None, FeedbackAge, FeedbackGap, Temperature };
    struct Result {
        Reason reason = Reason::None;
        std::size_t joint = 0;
        double value = 0;
        bool triggered() const { return reason!=Reason::None; }
        Mode posture() const {
            return Mode::Stand;
        }
    };
    Result Observe(bool active, bool valid, const rs04::JointState& state,
                   const rs04::CanStats& stats,
                   const std::array<rs04::JointSample,12>& samples) {
        Result can, thermal;
        bool eligible = valid && state.complete && state.calibrated;
        for (std::size_t i=0; i<12; ++i) {
            const auto& s=samples[i];
            eligible = eligible && state.valid[i] && s.present && s.valid &&
                !s.fault_message && !s.feedback.fault &&
                std::isfinite(state.age_ms[i]) && state.age_ms[i]>=0 &&
                state.age_ms[i]<=rs04::RobstrideCan::kMaxAgeMs &&
                std::isfinite(s.feedback.temperature_c) &&
                s.feedback.temperature_c>=0 && s.feedback.temperature_c<80.0;
        }
        for (std::size_t i=0; i<12; ++i) {
            const auto record = [&](double delay, Reason reason) {
                if (active && eligible && std::isfinite(delay) && delay>kCanWarningMs &&
                    (!can.triggered() || delay>can.value)) can={reason,i,delay};
            };
            const auto& js=stats.joints[i];
            if (initialized_ && js.gap_next>=cursors_[i]) {
                const auto count=std::min(js.gap_next-cursors_[i],js.gap_sizes_ns.size());
                for (std::size_t n=js.gap_next-count; n<js.gap_next; ++n)
                    record(double(js.gap_sizes_ns[n % js.gap_sizes_ns.size()])/1e6,
                           Reason::FeedbackGap);
            }
            cursors_[i]=js.gap_next;   
             
             
            const double temperature=samples[i].feedback.temperature_c;
            if (eligible && temperature>=kTemperatureWarningC &&
                (!thermal.triggered() || temperature>thermal.value))
                thermal={Reason::Temperature,i,temperature};
        }
        initialized_=true;
        return thermal.triggered() ? thermal : can;
    }
private:
    bool initialized_=false;
    std::array<std::size_t,12> cursors_{};
};
}  
