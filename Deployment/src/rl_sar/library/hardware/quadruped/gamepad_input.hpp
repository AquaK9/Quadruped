#pragma once
 
#include <linux/input.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <poll.h>
#include <time.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace quadruped {
struct PadSample {
    char key = 0;   
    bool ready = false;
    std::array<float,3> velocity{};  
    std::array<std::array<int,2>,64> speed_steps{};
    unsigned speed_count=0;
};
 
 
class SpeedSelection {
public:
    SpeedSelection(float linear_cap=1.f,float yaw_cap=1.f)
        : linear_max_(CapSteps(linear_cap)),yaw_max_(CapSteps(yaw_cap)),
          linear_(std::min(5,linear_max_)),yaw_(std::min(2,yaw_max_)) {}
    float Linear() const {return .1f*linear_;}
    float Yaw() const {return .1f*yaw_;}
    float LinearMax() const {return .1f*linear_max_;}
    float YawMax() const {return .1f*yaw_max_;}
    void Adjust(int linear_steps,int yaw_steps) {
        linear_=std::clamp(linear_+std::clamp(linear_steps,-10,10),0,linear_max_);
        yaw_=std::clamp(yaw_+std::clamp(yaw_steps,-10,10),0,yaw_max_);
    }
    void AdjustPad(const PadSample& sample) {
        for(unsigned i=0;i<sample.speed_count && i<sample.speed_steps.size();++i)
            Adjust(sample.speed_steps[i][0],sample.speed_steps[i][1]);
    }
    static bool IsAdjustmentKey(char k) {
        return k=='u'||k=='U'||k=='j'||k=='J'||k=='i'||k=='I'||k=='k'||k=='K';
    }
    bool AdjustKey(char k) {
        switch(k) {
            case 'u':case 'U':Adjust(-1,0);return true;
            case 'j':case 'J':Adjust(1,0);return true;
            case 'i':case 'I':Adjust(0,-1);return true;
            case 'k':case 'K':Adjust(0,1);return true;
            default:return false;
        }
    }
    std::array<float,3> Scale(std::array<float,3> v) const {
        return {Linear()*v[0],Linear()*v[1],Yaw()*v[2]};
    }
    std::array<float,3> ForKey(char k) const {
        switch(k) {
            case 'w':case 'W':return {Linear(),0,0};
            case 's':case 'S':return {-Linear(),0,0};
            case 'a':case 'A':return {0,Linear(),0};
            case 'd':case 'D':return {0,-Linear(),0};
            case 'q':case 'Q':return {0,0,Yaw()};
            case 'e':case 'E':return {0,0,-Yaw()};
            default:throw std::invalid_argument("Unknown drive direction");
        }
    }
private:
    static int CapSteps(float cap) {
        if(!std::isfinite(cap)||cap<0)throw std::runtime_error("Invalid speed envelope");
        int n=10;while(n>0 && .1f*n>cap)--n;return n;
    }
    int linear_max_,yaw_max_,linear_,yaw_;
};
 
 
class PadHat {
public:
    explicit PadHat(int initial=0):last_(initial) {Validate(initial);}
    int Update(int value) {
        Validate(value);const int step=last_==0?value:0;last_=value;return step;
    }
private:
    static void Validate(int v){if(v < -1 || v > 1)throw std::runtime_error("Invalid D-pad value");}
    int last_;
};
struct PadAxis {
    int lo, hi, flat;
    float Normalize(int value) const {
        if (lo >= hi || value < lo || value > hi)
            throw std::runtime_error("Gamepad axis outside reported range");
        const double middle = (double(lo) + double(hi)) / 2;
        const double half = (double(hi) - double(lo)) / 2;
        const double v = (value - middle) / half;
        const double dead = std::max(0.15, double(flat)/half);
        if (dead >= 0.9) throw std::runtime_error("Invalid gamepad dead zone");
        return std::abs(v) <= dead ? 0.f : float(std::copysign((std::abs(v)-dead)/(1-dead),v));
    }
};
 
class PadLogic {
public:
    static constexpr uint64_t kLeaseNs = 750000000ULL;
    explicit PadLogic(std::array<float,3> initial) : axes_(initial) {}
    void Inhibit() { armed_=false; }
    void Expire(uint64_t now) {
        if (armed_ && (now<last_ || false)) Inhibit();
    }
    void Axis(unsigned i,float value,uint64_t stamp) {
        Expire(stamp);
        if (axes_[i]!=value) {axes_[i]=value;if(armed_) last_=stamp;}
    }
    void Start(uint64_t stamp) {
        Expire(stamp);
        if (armed_) {Inhibit();return;}
        if (Neutral()) {armed_=true;last_=stamp;}
    }
    static char Action(unsigned code) {
        switch(code) {
            case BTN_NORTH:return 'x';   
            case BTN_EAST:return '0';    
            case BTN_SOUTH:return 'c';   
            case BTN_WEST:return ' ';    
            default:return 0;
        }
    }
    static int Priority(char key) {
        return key=='x'?4:key=='0'?3:key=='c'?2:key==' '?1:0;
    }
    PadSample Sample(uint64_t now) {
        Expire(now);PadSample s;
        if (!armed_) return s;
        s.ready=true;
        float vx=-axes_[1],vy=-axes_[0],wz=-axes_[2];
        const float norm=std::max(1.f,std::hypot(vx,vy));
         
         
        s.velocity={vx/norm,vy/norm,(vx==0 && vy==0)?wz:0.f};
        return s;
    }
private:
    bool Neutral() const {return axes_[0]==0 && axes_[1]==0 && axes_[2]==0;}
    std::array<float,3> axes_{};
    bool armed_=false;
    uint64_t last_=0;
};
class GamepadInput {
public:
    explicit GamepadInput(const char* path) : logic_({0,0,0}) {
        if (!path || !*path) return;  
        fd_=::open(path,O_RDONLY|O_NONBLOCK|O_CLOEXEC);
        if(fd_<0) throw std::runtime_error("Cannot open gamepad: "+std::string(path));
        try {
            int clock=CLOCK_MONOTONIC;
            if(::ioctl(fd_,EVIOCSCLOCKID,&clock)<0) throw std::runtime_error("Gamepad monotonic timestamps unavailable");
            std::array<float,3> initial{};
            for(unsigned i=0;i<3;++i){
                input_absinfo a{};
                if(::ioctl(fd_,EVIOCGABS(codes_[i]),&a)<0)throw std::runtime_error("Missing gamepad axis");
                axes_[i]={a.minimum,a.maximum,a.flat};initial[i]=axes_[i].Normalize(a.value);
            }
            for(unsigned i=0;i<2;++i){
                input_absinfo a{};
                if(::ioctl(fd_,EVIOCGABS(hat_codes_[i]),&a)<0 || a.minimum!=-1 || a.maximum!=1)
                    throw std::runtime_error("Missing XInput D-pad hat axis");
                hats_[i]=PadHat(a.value);
            }
            std::array<unsigned char,(KEY_MAX+8)/8> keys{},caps{};
            if(::ioctl(fd_,EVIOCGBIT(EV_KEY,caps.size()),caps.data())<0 ||
               ::ioctl(fd_,EVIOCGKEY(keys.size()),keys.data())<0)
                throw std::runtime_error("Cannot read gamepad buttons");
            for(unsigned b:{BTN_START,BTN_NORTH,BTN_EAST,BTN_SOUTH,BTN_WEST})
                if(!Bit(caps,b)) throw std::runtime_error("Missing required gamepad button");
            logic_=PadLogic(initial);
             
            down_=keys;
        } catch (...) {::close(fd_);fd_=-1;throw;}
    }
    ~GamepadInput(){if(fd_>=0)::close(fd_);}
    GamepadInput(const GamepadInput&)=delete;
    GamepadInput& operator=(const GamepadInput&)=delete;
    bool Connected()const{return fd_>=0;}
    void Inhibit(){logic_.Inhibit();pending_start_=false;}
    PadSample Poll() {
        if(fd_<0)return {};
        try {
            char action=0;PadSample events;
             
            for(int n=0;n<64;++n){
                input_event e{};const auto got=::read(fd_,&e,sizeof(e));
                if(got<0&&(errno==EAGAIN||errno==EWOULDBLOCK)) {
                    const uint64_t now=Now();auto s=logic_.Sample(now);
                     
                    if(partial_) {s.ready=false;s.velocity={};}
                    s.key=action;
                     
                    if(!action){s.speed_steps=events.speed_steps;s.speed_count=events.speed_count;}
                    return s;
                }
                if(got<0&&errno==EINTR)continue;
                if(got!=sizeof(e))return Lost();
                const auto now=Now();
                if(e.input_event_sec<0||e.input_event_usec<0||e.input_event_usec>=1000000)return Lost();
                const uint64_t stamp=uint64_t(e.input_event_sec)*1000000000ULL+uint64_t(e.input_event_usec)*1000ULL;
                if(!stamp||stamp>now||now-stamp>PadLogic::kLeaseNs)return Lost();
                if(e.type==EV_SYN&&e.code==SYN_DROPPED)return Lost();
                if(e.type==EV_SYN&&e.code==SYN_REPORT){
                    partial_=false;
                    if(PadLogic::Priority(pending_)>PadLogic::Priority(action))action=pending_;
                    if(pending_start_ && !action && !pending_)logic_.Start(stamp);
                    pending_start_=false;
                    pending_=0;
                    if(pending_linear_ || pending_yaw_) {
                        if(events.speed_count>=events.speed_steps.size())return Lost();
                        events.speed_steps[events.speed_count++]={pending_linear_,pending_yaw_};
                    }
                    pending_linear_=pending_yaw_=0;
                    continue;
                }
                partial_=true;
                if(e.type==EV_ABS){
                    for(unsigned i=0;i<3;++i)if(e.code==codes_[i])logic_.Axis(i,axes_[i].Normalize(e.value),stamp);
                     
                    if(e.code==ABS_HAT0Y){const int step=hats_[0].Update(e.value);if(step)pending_linear_=-step;}
                    if(e.code==ABS_HAT0X){const int step=hats_[1].Update(e.value);if(step)pending_yaw_=step;}
                } else if(e.type==EV_KEY&&e.code<=KEY_MAX&&(e.value==0||e.value==1)) {
                    const bool previous=Bit(down_,e.code),held=e.value==1;
                    if(held)down_[e.code/8]|=1u<<(e.code%8);
                    else down_[e.code/8]&=~(1u<<(e.code%8));
                    if(held&&!previous){
                        if(e.code==BTN_START)pending_start_=true;
                        const char k=PadLogic::Action(e.code);
                        if(k){Inhibit();if(PadLogic::Priority(k)>PadLogic::Priority(pending_))pending_=k;}
                    }
                }
            }
             
            return Lost();
        }catch(...){return Lost();}
    }
private:
    static uint64_t Now(){timespec t{};if(::clock_gettime(CLOCK_MONOTONIC,&t)!=0)throw std::runtime_error("Gamepad clock failure");return uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec;}
    template<class A> static bool Bit(const A& a,unsigned i){return a[i/8]&(1u<<(i%8));}
    PadSample Lost(){logic_.Inhibit();if(fd_>=0)::close(fd_);fd_=-1;pending_=0;pending_linear_=pending_yaw_=0;partial_=false;return {};}
    int fd_=-1;
    const std::array<unsigned,3> codes_{ABS_X,ABS_Y,ABS_RX};
    std::array<PadAxis,3> axes_{};
    const std::array<unsigned,2> hat_codes_{ABS_HAT0Y,ABS_HAT0X};
    std::array<PadHat,2> hats_{PadHat{},PadHat{}};
    std::array<unsigned char,(KEY_MAX+8)/8> down_{};
    PadLogic logic_;
    char pending_=0;int pending_linear_=0,pending_yaw_=0;bool partial_=false,pending_start_=false;
};
}  
