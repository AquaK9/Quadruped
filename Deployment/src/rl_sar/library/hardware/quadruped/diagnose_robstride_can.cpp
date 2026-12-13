#include <system_error>
#include "robstride_can.hpp"
#include "xsens_mti630.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <thread>
#include <cerrno>
#include <cstring>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/socket.h>
#include <unistd.h>

 
 
 
namespace {
class StopPoller {
    std::array<int,3> fd_{{-1,-1,-1}};

public:
    explicit StopPoller(const std::array<std::string,3>& buses) {
        try {
            for (int i=0; i<3; ++i) {
                unsigned index=if_nametoindex(buses[i].c_str());
                if (!index)
                    throw std::runtime_error("CAN interface missing");

                fd_[i]=::socket(
                    PF_CAN,
                    SOCK_RAW|SOCK_NONBLOCK|SOCK_CLOEXEC,
                    CAN_RAW
                );

                if (fd_[i]<0)
                    throw std::runtime_error("CAN TX socket failed");

                int off=0;
                if (::setsockopt(
                    fd_[i],SOL_CAN_RAW,CAN_RAW_LOOPBACK,
                    &off,sizeof(off)))
                    throw std::runtime_error("CAN option failed");

                sockaddr_can addr{};
                addr.can_family=AF_CAN;
                addr.can_ifindex=int(index);

                if (::bind(
                    fd_[i],
                    reinterpret_cast<sockaddr*>(&addr),
                    sizeof(addr)))
                    throw std::runtime_error("CAN bind failed");
            }
        } catch (...) {
            Close();
            throw;
        }
    }

    void Close() noexcept {
        for (auto& fd:fd_)
            if (fd>=0) {
                ::close(fd);
                fd=-1;
            }
    }

    ~StopPoller() { Close(); }

    void RequestRound() {
        for (const auto& route:quadruped::rs04::JointRoutes()) {
            const std::string_view route_bus(route.bus);
            int bus = route_bus == "can0" ? 0 :
                      route_bus == "can1" ? 1 :
                      route_bus == "can2" ? 2 : -1;
            if (bus < 0)
                throw std::runtime_error("Unknown CAN route: " + std::string(route.bus));

            can_frame frame{};
            frame.can_id=CAN_EFF_FLAG |
                         (4u<<24) |
                         (0xFDu<<8) |
                         route.motor_id;
            frame.can_dlc=8;

            const ssize_t written =
                ::write(fd_[bus], &frame, sizeof(frame));

            if (written < 0) {
                const int error = errno;
                throw std::system_error(
                    error,
                    std::generic_category(),
                    "RS04 STOP-poll CAN send failed bus=" +
                    std::string(route.bus) +
                    " motor_id=" + std::to_string(route.motor_id)
                );
            }

            if (written != sizeof(frame))
                throw std::runtime_error(
                    "RS04 STOP-poll short write: " +
                    std::to_string(written)
                );
        }
    }
};
}  

using namespace quadruped::rs04;
int main(int argc,char**argv){try{
    std::array<std::string,3> interfaces{{"can0","can1","can2"}};double duration=0;bool stop_poll=false;
    for(int i=1;i<argc;i++){
        std::string arg=argv[i];
        if(arg=="--stop-poll")stop_poll=true;
        else if(arg=="--can0"&&i+1<argc)interfaces[0]=argv[++i];
        else if(arg=="--can1"&&i+1<argc)interfaces[1]=argv[++i];
        else if(arg=="--can2"&&i+1<argc)interfaces[2]=argv[++i];
        else if(arg=="--duration"&&i+1<argc){std::string v=argv[++i];std::size_t used;duration=std::stod(v,&used);if(used!=v.size())throw std::invalid_argument("invalid duration");}
        else throw std::invalid_argument("Usage: diagnose_robstride_can [--can0 can0] [--can1 can1] [--can2 can2] [--duration 10]");
    }
    if(!std::isfinite(duration)||duration<0||duration>3600)throw std::invalid_argument("duration must be 0..3600 seconds (0=continuous)");
    RobstrideCan receiver(std::make_unique<SocketCanTransport>(interfaces));
    std::unique_ptr<StopPoller> poller;
    if(stop_poll) poller=std::make_unique<StopPoller>(interfaces);
    quadruped::XsensMTi630 imu(15150); quadruped::XsensSample imu_sample{};
    std::cout<<(stop_poll?"STOP-POLL DIAGNOSTIC: ":"Receive-only CAN: ")<<interfaces[0]<<" / "<<interfaces[1]<<" / "<<interfaces[2]<<(stop_poll?"; sending type-4 STOP/DISABLE requests.\n":"; no TX, no interface configuration.\n")
             <<"Direct signed motor coordinates, zero offsets unverified. No four-bar conversion.\n";
    const auto start=MonotonicNs();uint64_t next=start,next_poll=start;bool complete_seen=false;
    while(duration==0 || double(MonotonicNs()-start)*1e-9<duration){
        if(poller && MonotonicNs()>=next_poll) {
            poller->RequestRound();
            next_poll=MonotonicNs()+5000000ULL;
        }
        receiver.Poll();bool imu_ok=imu.PollLatest(imu_sample);auto state=receiver.Read();complete_seen|=state.complete;
        auto now=MonotonicNs();if(now>=next){next=now+200000000ULL;
            std::cout<<"\033[H\033[2J";
            std::cout<<(stop_poll?"QUADRUPED LIVE SENSORS | STOP-POLL (DISABLE)":"QUADRUPED LIVE SENSORS | RECEIVE ONLY")<<" | Ctrl+C to exit\n";
            std::cout<<"IMU: "<<(imu_ok?"FRESH":"MISSING/STALE");
            if(imu_ok) {
                std::cout<<"  age="<<std::fixed<<std::setprecision(2)
                         <<imu_sample.age_ms<<" ms"
                         <<"  gyro="<<imu_sample.gyro[0]<<","
                         <<imu_sample.gyro[1]<<","<<imu_sample.gyro[2]
                         <<" rad/s"
                         <<"  quaternion(wxyz)="
                         <<imu_sample.quaternion[0]<<","
                         <<imu_sample.quaternion[1]<<","
                         <<imu_sample.quaternion[2]<<","
                         <<imu_sample.quaternion[3];
            }
            std::cout<<"\n";
            const bool both=imu_ok&&state.complete&&state.oldest_ns>0;
            const uint64_t oldest=both?
                std::min(state.oldest_ns,imu_sample.host_time_ns):0;
            const uint64_t newest=both?
                std::max(state.newest_ns,imu_sample.host_time_ns):0;
            const double spread=both?double(newest-oldest)/1e6:0.;
            std::cout<<"IMU+12 RS04 sync: "
                     <<(both&&spread<=RobstrideCan::kMaxSpreadMs?
                        "PASS":"INCOMPLETE/OUT-OF-SYNC")
                     <<"  spread="<<(both?std::to_string(spread):"--")
                     <<" ms (max "<<RobstrideCan::kMaxSpreadMs<<" ms)"
                     <<"  individual age max="
                     <<RobstrideCan::kMaxAgeMs<<" ms\n";
            std::cout<<"Raw motor coordinates; calibration/four-bar not applied.\n";
            
             
            const std::array<int,12> widths{{
                14,10,13,13,6,4,2,4,5,5,10,3
            }};

            const auto border = [&]() {
                std::cout << '+';
                for (int w : widths)
                    std::cout << std::string(w+2, '-') << '+';
                std::cout << '\n';
            };

            const auto row = [&](const std::array<std::string,12>& a) {
                std::cout << '|';
                for (size_t c=0; c<a.size(); ++c)
                    std::cout << ' ' << std::left
                              << std::setw(widths[c])
                              << a[c] << " |";
                std::cout << '\n';
            };

            const auto fmt = [](double v, int precision) {
                std::ostringstream os;
                os << std::fixed << std::setprecision(precision) << v;
                return os.str();
            };

            constexpr double to_deg = 57.29577951308232;

            border();
            row({{
                "Joint", "CAN", "q(rad/deg)", "dq(rad/deg)/s",
                "tau", "Temp", "M", "Fault", "Age", "Hz", "Gap/Max1s", "E/J"
            }});
            border();

            for (int i=0; i<12; ++i) {
                const auto& r = JointRoutes()[i];
                const auto& sample = receiver.samples()[i];
                const auto& fb = sample.feedback;
                const auto& st = receiver.stats().joints[i];

                std::ostringstream bus;
                bus << interfaces[std::string_view(r.bus)=="can0"?0:(std::string_view(r.bus)=="can1"?1:2)] << "/0x"
                    << std::hex << unsigned(r.motor_id);

                std::array<std::string,12> cells{};
                cells[0] = r.name;
                cells[1] = bus.str();

                if (!sample.present) {
                    cells[2] = "MISSING";
                    cells[11] = "0/0";
                } else {
                    cells[2] = fmt(fb.position_rad,3) + "/" +
                               fmt(fb.position_rad*to_deg,1);

                    cells[3] = fmt(fb.velocity_rad_s,3) + "/" +
                               fmt(fb.velocity_rad_s*to_deg,1);

                    cells[4] = fmt(fb.torque_nm,2);
                    cells[5] = fmt(fb.temperature_c,0);
                    cells[6] = std::to_string(unsigned(fb.mode));

                    std::ostringstream fault;
                    fault << "0x" << std::hex << unsigned(fb.fault);
                    cells[7] = sample.fault_message ? "EVT" : fault.str();

                    cells[8]  = fmt(state.age_ms[i],1);
                    cells[9]  = fmt(st.hz,1);
                    cells[10] = st.received > 1
        ? fmt(st.current_gap_ms,1) + "/" +
          fmt(st.MaxGap1s(MonotonicNs()),1)
        : "--/--";
                    const bool encoder_ok =
                        sample.present &&
                        sample.valid &&
                        state.age_ms[i] <= RobstrideCan::kMaxAgeMs;

                    cells[11] = std::string(encoder_ok ? "1" : "0")
                              + "/"
                              + (state.valid[i] ? "1" : "0");
                }

                row(cells);
                border();
            }

            std::cout<<std::flush;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    auto& s=receiver.stats();std::cout<<"received="<<s.received<<" ignored="<<s.ignored<<" malformed="<<s.malformed
        <<" faults="<<s.faults<<" stale="<<s.stale<<" invalid_time="<<s.invalid_time<<" invalid_values="<<s.invalid_values
        <<" budget_hits="<<s.budget_hits<<" complete_fresh_snapshot_seen="<<complete_seen<<'\n';
    std::cout<<"Calibration remains unverified. Rates are per motor, independent of host poll rate.\n";
    if(!complete_seen)std::cout<<"Insufficient passive feedback: no complete fresh snapshot. No request frames were sent.\n";
    return complete_seen&&receiver.Read().complete&&s.malformed==0&&s.faults==0&&s.stale==0&&s.invalid_time==0&&s.invalid_values==0&&s.budget_hits==0?0:1;
}catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
