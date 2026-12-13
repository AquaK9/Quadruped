#include <system_error>
#include <cstdio>
#include "robstride_can.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

namespace quadruped::rs04 {
namespace {
uint64_t TimeNs(clockid_t clock) {
    timespec ts{};
    if(clock_gettime(clock,&ts))throw std::runtime_error("CAN clock read failed");
    return uint64_t(ts.tv_sec)*1000000000ULL+uint64_t(ts.tv_nsec);
}
const char* Bus(std::size_t bus) {
    static constexpr const char* names[] = {"can0", "can1", "can2"};
    return bus < 3 ? names[bus] : "invalid";
}
}
uint64_t MonotonicNs() {return TimeNs(CLOCK_MONOTONIC);}
SocketCanTransport::SocketCanTransport(std::array<std::string,3> interfaces) {
    if (interfaces[0].empty() || interfaces[1].empty() ||
        interfaces[0] == interfaces[1] ||
        (!interfaces[2].empty() && (interfaces[0] == interfaces[2] ||
                                    interfaces[1] == interfaces[2])))
        throw std::invalid_argument("Distinct CAN interfaces required");
    wall_offset_ns_=int64_t(TimeNs(CLOCK_REALTIME))-int64_t(MonotonicNs());
    try {
        for(std::size_t b=0;b<3;b++) {
            if (interfaces[b].empty()) continue;  
            unsigned index=if_nametoindex(interfaces[b].c_str());
            if(!index)throw std::runtime_error("CAN interface unavailable: "+interfaces[b]);
            fd_[b]=socket(PF_CAN,SOCK_RAW|SOCK_NONBLOCK|SOCK_CLOEXEC,CAN_RAW);
            if(fd_[b]<0)throw std::runtime_error("CAN socket failed");
            const int on=1,off=0;
            const can_err_mask_t errors=CAN_ERR_MASK;
            if(setsockopt(fd_[b],SOL_SOCKET,SO_TIMESTAMPNS,&on,sizeof(on)) ||
               setsockopt(fd_[b],SOL_CAN_RAW,CAN_RAW_RECV_OWN_MSGS,&off,sizeof(off)) ||
               setsockopt(fd_[b],SOL_CAN_RAW,CAN_RAW_ERR_FILTER,&errors,sizeof(errors)))
                throw std::runtime_error("CAN receive options failed");
             
             
            can_filter filter{CAN_EFF_FLAG,CAN_EFF_FLAG|CAN_RTR_FLAG};
            if(setsockopt(fd_[b],SOL_CAN_RAW,CAN_RAW_FILTER,&filter,sizeof(filter)))
                throw std::runtime_error("CAN receive filter failed");
            sockaddr_can addr{};addr.can_family=AF_CAN;addr.can_ifindex=int(index);
            if(bind(fd_[b],reinterpret_cast<sockaddr*>(&addr),sizeof(addr)))
                throw std::runtime_error("CAN bind failed: "+interfaces[b]);
        }
    }catch(...){for(int& fd:fd_){if(fd>=0)close(fd);fd=-1;}throw;}
}
SocketCanTransport::SocketCanTransport(std::array<std::string,2> interfaces)
    : SocketCanTransport(std::array<std::string,3>{interfaces[0], interfaces[1], ""}) {}

SocketCanTransport::~SocketCanTransport(){for(int fd:fd_)if(fd>=0)close(fd);}
ReceiveResult SocketCanTransport::Receive(std::size_t bus,ReceivedFrame& out) {
    if(bus>=3 || fd_[bus] < 0)throw std::out_of_range("CAN bus index unavailable");
    can_frame frame{};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(timespec))]{};
    iovec io{&frame,sizeof(frame)};msghdr msg{};
    msg.msg_iov=&io;msg.msg_iovlen=1;msg.msg_control=control;msg.msg_controllen=sizeof(control);
    const ssize_t size=recvmsg(fd_[bus],&msg,MSG_DONTWAIT);
    if(size<0){if(errno==EAGAIN||errno==EWOULDBLOCK)return ReceiveResult::Empty;
        if(errno==EINTR)return ReceiveResult::Invalid;
        const int saved_errno = errno;
        throw std::system_error(
            saved_errno,
            std::generic_category(),
            std::string("CAN receive failed on ") +
                (bus == 0 ? "can0" : (bus == 1 ? "can1" : "can2"))
        );}
    if(size==CAN_MTU && (msg.msg_flags & MSG_DONTROUTE) && !(frame.can_id & CAN_ERR_FLAG))
        return ReceiveResult::LocalEcho;
    if(size!=CAN_MTU||(msg.msg_flags&(MSG_TRUNC|MSG_CTRUNC|MSG_CONFIRM))||
       (frame.can_id&(CAN_RTR_FLAG|CAN_ERR_FLAG))||!(frame.can_id&CAN_EFF_FLAG)||frame.can_dlc!=8)
        return ReceiveResult::Invalid;
    uint64_t kernel_ns=0;
    for(auto* c=CMSG_FIRSTHDR(&msg);c;c=CMSG_NXTHDR(&msg,c))
        if(c->cmsg_level==SOL_SOCKET&&c->cmsg_type==SCM_TIMESTAMPNS&&c->cmsg_len>=CMSG_LEN(sizeof(timespec))){
            timespec ts;std::memcpy(&ts,CMSG_DATA(c),sizeof(ts));
            if(ts.tv_sec>=0&&ts.tv_nsec>=0&&ts.tv_nsec<1000000000)
                kernel_ns=uint64_t(ts.tv_sec)*1000000000ULL+uint64_t(ts.tv_nsec);
        }
    const auto wall=TimeNs(CLOCK_REALTIME),mono=MonotonicNs();
    const int64_t offset=int64_t(wall)-int64_t(mono);
    const bool clock_jump=std::abs(offset-wall_offset_ns_)>1000000;
    wall_offset_ns_=offset;
    if(clock_jump||!kernel_ns||kernel_ns>wall||wall-kernel_ns>mono)return ReceiveResult::Invalid;
    out={};out.id=frame.can_id&CAN_EFF_MASK;out.extended=true;out.length=frame.can_dlc;
    std::copy_n(frame.data,8,out.data.begin());out.time_ns=mono-(wall-kernel_ns);
    return ReceiveResult::Frame;
}
void JointCalibration::Validate() const {
    for (std::size_t i=0; i<12; ++i) {
        if (!std::isfinite(zero_raw[i]) ||
            !std::isfinite(lower[i]) ||
            !std::isfinite(upper[i]) ||
            lower[i] > upper[i])
            throw std::invalid_argument(
                "Invalid direct 1:1 joint calibration/limits"
            );
    }
}

RobstrideCan::RobstrideCan(std::unique_ptr<CanTransport> transport,JointCalibration calibration,Clock clock)
    :transport_(std::move(transport)),calibration_(calibration),clock_(clock){
    if(!transport_||!clock_)throw std::invalid_argument("Missing CAN transport/clock");
    calibration_.Validate();
}
void RobstrideCan::InvalidateBus(std::size_t bus){
    for(std::size_t i=0;i<12;i++)if(JointRoutes()[i].bus==std::string_view(Bus(bus)))samples_[i].valid=false;
}
void RobstrideCan::Process(std::size_t bus,const ReceivedFrame& f){
    ++stats_.received;
    Feedback fb;auto result=DecodeFrame({Bus(bus),f.id,f.extended,f.length,f.data},fb);
    if(result==DecodeResult::Ignored){++stats_.ignored;return;}
    if(result==DecodeResult::Malformed){
        ++stats_.malformed;
        if(stats_.malformed<=20)
            std::fprintf(stderr,
                "CAN_DIAG DECODE_MALFORMED bus=%zu count=%llu\n",
                bus, (unsigned long long)stats_.malformed);
        InvalidateBus(bus);
        return;
    }
    auto& sample=samples_[fb.joint_index];
    sample.valid=false;
    if(result==DecodeResult::Fault){
        ++stats_.faults;sample.fault_message=true;
        sample.feedback.fault=fb.fault;sample.feedback.fault_payload=fb.fault_payload;
        return;  
    }
    const auto now=clock_();
    if(!f.time_ns||f.time_ns>now||(sample.present&&f.time_ns<=sample.time_ns)){
        ++stats_.invalid_time;return;
    }
    auto& js=stats_.joints[fb.joint_index];
    if(js.received++) {
        const uint64_t gap_ns = f.time_ns - js.last_ns;
        js.current_gap_ms = double(gap_ns) / 1e6;
        js.max_gap_ms = std::max(js.max_gap_ms, js.current_gap_ms);
        const std::size_t slot = js.gap_next++ % js.gap_ends_ns.size();
        js.gap_ends_ns[slot] = f.time_ns;
        js.gap_sizes_ns[slot] = gap_ns;
    }
    else js.first_ns=f.time_ns;
    js.last_ns=f.time_ns;
    if(js.last_ns>js.first_ns)js.hz=double(js.received-1)*1e9/double(js.last_ns-js.first_ns);
    sample.feedback=fb;sample.time_ns=f.time_ns;sample.present=true;sample.fault_message=false;
    if(double(now-f.time_ns)/1e6>kMaxAgeMs){++stats_.stale;return;}
    if(fb.fault){++stats_.faults;return;}
    if(!std::isfinite(fb.position_rad)||!std::isfinite(fb.velocity_rad_s)||!std::isfinite(fb.torque_nm)||
       !std::isfinite(fb.temperature_c)||fb.temperature_c>=80.0||fb.temperature_c<0||fb.mode>2||
       std::abs(fb.velocity_rad_s)>15||std::abs(fb.torque_nm)>120){++stats_.invalid_values;return;}
    sample.valid=true;
}
void RobstrideCan::Poll(){
    for(std::size_t bus=0;bus<3;bus++) {
        bool drained=false;
        try {
            for(std::size_t i=0;i<kBudgetPerBus;i++) {
                ReceivedFrame f;auto r=transport_->Receive(bus,f);
                if(r==ReceiveResult::Empty){drained=true;break;}
                if(r==ReceiveResult::LocalEcho)continue;
                if(r==ReceiveResult::Invalid){
                    ++stats_.malformed;
                    if(stats_.malformed<=20)
                        std::fprintf(stderr,
                            "CAN_DIAG RX_INVALID bus=%zu count=%llu\n",
                            bus, (unsigned long long)stats_.malformed);
                    InvalidateBus(bus);
                    continue;
                }
                Process(bus,f);
            }
        }catch(...){InvalidateBus(0);InvalidateBus(1);InvalidateBus(2);throw;}
        if(!drained){
            ++stats_.budget_hits;
            if(stats_.budget_hits<=20)
                std::fprintf(stderr,
                    "CAN_DIAG BUDGET_HIT bus=%zu count=%llu\n",
                    bus, (unsigned long long)stats_.budget_hits);
            InvalidateBus(bus);
        }
    }
}
JointState RobstrideCan::Read() const {
    JointState state;const auto nan=std::numeric_limits<float>::quiet_NaN();
    state.position.fill(nan);state.velocity.fill(nan);
    state.age_ms.fill(std::numeric_limits<double>::infinity());
    state.complete=true;state.calibrated=true;state.oldest_ns=std::numeric_limits<uint64_t>::max();
    const auto now=clock_();
    for(std::size_t i=0;i<12;i++) {
        const auto& sample=samples_[i];state.calibrated &= calibration_.verified[i];
        if(sample.present&&sample.time_ns<=now)state.age_ms[i]=double(now-sample.time_ns)/1e6;
        const float motor_q =
            sample.feedback.position_rad -
            JointRoutes()[i].direction * calibration_.zero_raw[i];

        float q = motor_q;
        float dq = sample.feedback.velocity_rad_s;

        bool geometry_valid =
            std::isfinite(q) && std::isfinite(dq);



        const bool valid =
            sample.present && sample.valid &&
            state.age_ms[i] <= kMaxAgeMs &&
            geometry_valid &&
            q >= calibration_.lower[i] &&
            q <= calibration_.upper[i];

        state.valid[i] = valid;
        state.complete &= valid;

        if (valid) {
            state.position[i] = q;
            state.velocity[i] = dq;

            state.oldest_ns =
                std::min(state.oldest_ns, sample.time_ns);
            state.newest_ns =
                std::max(state.newest_ns, sample.time_ns);
        }
    }
    if(state.oldest_ns==std::numeric_limits<uint64_t>::max())state.oldest_ns=0;
    if(state.newest_ns-state.oldest_ns>uint64_t(kMaxSpreadMs*1e6))state.complete=false;
    return state;
}
}  
