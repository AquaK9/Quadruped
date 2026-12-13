#include <array>
#include <string>
#include "robstride_can.hpp"
#include "quadruped_hardware_adapter.hpp"
#include "test_xsens_support.hpp"
#include <deque>
#include <dirent.h>
#include <iostream>
#include <limits>
using namespace quadruped;
using namespace quadruped::rs04;
using test_imu::Check;using test_imu::Near;using test_imu::Reject;
namespace {
class Fake final:public CanTransport {
public:
    std::array<std::deque<ReceivedFrame>,3> queue;
    bool invalid=false;
    ReceiveResult Receive(std::size_t b,ReceivedFrame& out)override {
        if(invalid){invalid=false;return ReceiveResult::Invalid;}
        if(queue[b].empty())return ReceiveResult::Empty;
        out=queue[b].front();queue[b].pop_front();return ReceiveResult::Frame;
    }
};
uint16_t Encode(float v,float limit){return uint16_t(std::lround((v/limit+1)*32767));}
ReceivedFrame FrameFor(std::size_t i,uint64_t time=test_imu::now) {
    const auto& j=JointRoutes()[i];ReceivedFrame f;
    f.id=(2u<<24)|(uint32_t(j.motor_id)<<8)|0xfd;f.extended=true;f.length=8;f.time_ns=time;
    float q=i<4?.1f:(i<8?.3f:(i%2?-.5f:.5f));
    const uint16_t values[]={Encode(q*j.direction,12.566370614359172f),Encode(.2f*j.direction,15),32767,250};
    for(int k=0;k<4;k++){f.data[2*k]=uint8_t(values[k]>>8);f.data[2*k+1]=uint8_t(values[k]);}
    return f;
}
void Add(Fake& f,std::size_t i,ReceivedFrame p){
    const auto bus = std::string_view(JointRoutes()[i].bus);
    const std::size_t index = bus=="can0" ? 0 : (bus=="can1" ? 1 : 2);
    f.queue[index].push_back(p);
}
void All(Fake& f){for(int i=0;i<12;i++)Add(f,i,FrameFor(i));}
JointCalibration Verified(){JointCalibration c;c.verified.fill(true);return c;}
struct Fixture {
    Fake* fake;
    RobstrideCan rx;
    explicit Fixture(JointCalibration c=Verified()):fake(new Fake),rx(std::unique_ptr<CanTransport>(fake),c,test_imu::Clock){}
    void Fill(){test_imu::Advance();All(*fake);rx.Poll();}
};
void Reception(){
    Fixture f;Check(!f.rx.Read().complete,"empty complete");
    f.Fill();auto s=f.rx.Read();Check(s.complete&&s.calibrated,"twelve motors not complete");
    for(int i=0;i<12;i++){Near(s.position[i],i<4?.1:(i<8?.3:(i%2?-.5:.5)),.0005);Near(s.velocity[i],.2,.001);}
    f.Fill();for(auto& j:f.rx.stats().joints)Near(j.hz,200);
    test_imu::Advance(49999900);Check(f.rx.Read().complete,"49.9999 ms rejected");test_imu::Advance(100);Check(f.rx.Read().complete,"50 ms rejected");test_imu::Advance(1);Check(!f.rx.Read().complete,"50ms+1ns stale accepted");f.Fill();
    auto p=FrameFor(0);p.time_ns=test_imu::now+1;Add(*f.fake,0,p);f.rx.Poll();Check(!f.rx.Read().complete,"future accepted");f.Fill();
    p=FrameFor(0);Add(*f.fake,0,p);f.rx.Poll();Check(!f.rx.Read().complete,"duplicate timestamp accepted");f.Fill();
    p=FrameFor(0);p.time_ns-=20000000;Add(*f.fake,0,p);f.rx.Poll();Check(!f.rx.Read().complete,"old timestamp accepted");f.Fill();
    p=FrameFor(0);p.length=7;Add(*f.fake,0,p);f.rx.Poll();Check(!f.rx.Read().complete,"malformed accepted");f.Fill();
    test_imu::Advance();p=FrameFor(0);p.id|=1u<<16;Add(*f.fake,0,p);f.rx.Poll();Check(!f.rx.Read().complete,"fault bit accepted");f.Fill();
    p=FrameFor(0);p.id=(21u<<24)|(10u<<8)|0xfd;p.data.fill(0);p.data[0]=1;
    Add(*f.fake,0,p);f.rx.Poll();Check(!f.rx.Read().complete&&f.rx.samples()[0].feedback.fault_payload[0]==1,"fault message ignored");f.Fill();
    test_imu::Advance();p=FrameFor(0);
    p.data[6]=2;p.data[7]=238;  
    Add(*f.fake,0,p);f.rx.Poll();
    Check(f.rx.Read().complete,"75 C feedback must remain usable for retreat");f.Fill();
    for(int value:{3,4}) {
        test_imu::Advance();p=FrameFor(0);
        if(value==3)p.id|=3u<<22;else {p.data[6]=3;p.data[7]=32;}  
        Add(*f.fake,0,p);f.rx.Poll();Check(!f.rx.Read().complete,"bad mode/temperature accepted");f.Fill();
    }
    f.fake->invalid=true;f.rx.Poll();Check(!f.rx.Read().complete,"transport error ignored");f.Fill();
    for(int i=0;i<65;i++){test_imu::Advance(1000);Add(*f.fake,0,FrameFor(0));}
    f.rx.Poll();Check(f.rx.stats().budget_hits==1&&!f.rx.Read().complete,"unbounded/backlogged poll");
    f.rx.Poll();f.Fill();Check(f.rx.Read().complete,"recovery failed");
    Fixture missing;test_imu::Advance();for(int i=0;i<11;i++)Add(*missing.fake,i,FrameFor(i));missing.rx.Poll();
    Check(!missing.rx.Read().complete&&std::isnan(missing.rx.Read().position[11]),"invented missing motor");
    Fixture wrong;auto q=FrameFor(0);wrong.fake->queue[0].push_back(q);q.id^=1;Add(*wrong.fake,0,q);wrong.rx.Poll();
    Check(wrong.rx.stats().ignored==2&&!wrong.rx.Read().complete,"wrong bus/host accepted");
    Fixture spread;test_imu::Advance(20000000);All(*spread.fake);spread.fake->queue[1].front().time_ns-=6000000;
    spread.rx.Poll();Check(spread.rx.Read().complete,"6ms spread should pass under 20ms limit");
    Fixture stale;test_imu::Advance(50000000);q=FrameFor(0,test_imu::now-51000000);Add(*stale.fake,0,q);stale.rx.Poll();
    Check(stale.rx.stats().stale==1&&!stale.rx.Read().complete,"stale first frame accepted");
}

void Rate400HzThreeBus() {
    Fixture f;

    std::array<int,3> motors_per_bus{};

    for (const auto& route : JointRoutes()) {
        if (route.bus == std::string_view("can0")) ++motors_per_bus[0];
        else if (route.bus == std::string_view("can1")) ++motors_per_bus[1];
        else if (route.bus == std::string_view("can2")) ++motors_per_bus[2];
        else Check(false, "unknown CAN route");
    }

    for (int count : motors_per_bus)
        Check(count == 4, "expected four motors per CAN bus");

     
    for (int step = 0; step < 100; ++step) {
        test_imu::Advance(2500000);

        for (std::size_t i = 0; i < 12; ++i)
            Add(*f.fake, i, FrameFor(i));

        f.rx.Poll();
    }

    const auto state = f.rx.Read();
    Check(state.complete && state.calibrated,
          "400 Hz three-bus state incomplete");

    for (const auto& joint : f.rx.stats().joints)
        Near(joint.hz, 400.0, 0.01);

    Check(f.rx.stats().budget_hits == 0,
          "400 Hz synthetic test hit receiver budget");

    std::cout
        << "PASS: 400 Hz synthetic feedback, "
        << "12 motors, three CAN buses, four motors per bus\n";
}

void Calibration(){
    Fixture unverified{JointCalibration{}};unverified.Fill();Check(unverified.rx.Read().complete&&!unverified.rx.Read().calibrated,"zero offsets assumed calibrated");
    auto c=Verified();c.zero_raw[0]=.2f;Fixture f(c);f.Fill();Near(f.rx.Read().position[0],.3,.0005);  
    c.lower[0]=.35f;Fixture limit(c);limit.Fill();Check(!limit.rx.Read().complete,"joint limit ignored");
    for(float v:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()}){
        auto bad=Verified();bad.zero_raw[0]=v;Reject([&]{Fixture f(bad);});bad=Verified();bad.upper[1]=v;Reject([&]{Fixture f(bad);});
    }
    c=Verified();c.lower[0]=1;Reject([&]{Fixture f(c);});
    Reject([]{SocketCanTransport t(std::array<std::string,2>{"definitely_missing_can0","definitely_missing_can1"});});
    Reject([]{SocketCanTransport t(std::array<std::string,2>{"same","same"});});
    auto descriptors=[](){int count=0;auto* d=opendir("/proc/self/fd");Check(d,"fd directory");while(readdir(d))++count;closedir(d);return count;};
    const int before=descriptors();
    for(int i=0;i<5;i++)Reject([]{SocketCanTransport t(std::array<std::string,2>{"lo","missing_can"});});
    Check(descriptors()==before,"constructor failure leaked socket");
}
void CompleteState(){
    for(int gate=0;gate<4;gate++){
        auto* fake=new Fake;auto calibration=Verified();if(gate==1)calibration.verified[5]=false;
        auto can=std::make_unique<RobstrideCan>(std::unique_ptr<CanTransport>(fake),calibration,test_imu::Clock);
        HardwareValidity validity{gate!=2,gate!=3};
        QuadrupedHardwareAdapter adapter(ImuMounting::IdentityForTesting(),std::move(can),validity,0,test_imu::Clock);
        test_imu::Sender imu(adapter.port());
        test_imu::Advance();All(*fake);imu.Send(test_imu::Packet(1,50));auto state=adapter.ReadPolicyOrderedState();
        Check(state.valid==(gate==0),"calibration/same-host gate bypassed");
        Near(state.gyro[0],.1);Near(state.position[10],.5,.0005);Near(state.time,double(test_imu::now)*1e-9);
        if(gate)continue;
        test_imu::Advance(51000000);imu.Send(test_imu::Packet(2,100));state=adapter.ReadPolicyOrderedState();Check(!state.valid,"stale motors valid");
        test_imu::Advance();All(*fake);imu.Send(test_imu::Packet(3,150));Check(adapter.ReadPolicyOrderedState().valid,"full-state recovery failed");
        test_imu::Advance(6000000);imu.Send(test_imu::Packet(4,200));Check(adapter.ReadPolicyOrderedState().valid,"6ms IMU-motor skew should pass");
        test_imu::Advance();All(*fake);imu.Send(test_imu::Packet(5,250));Check(adapter.ReadPolicyOrderedState().valid,"skew recovery");
        adapter.DisableMotors();Reject([&]{adapter.WriteTorqueOnly(Joints{});});
    }
    auto* fake=new Fake;auto can=std::make_unique<RobstrideCan>(std::unique_ptr<CanTransport>(fake),Verified(),test_imu::Clock);
    QuadrupedHardwareAdapter adapter(ImuMounting::IdentityForTesting(),std::move(can),{true,true},0,test_imu::Clock);
    test_imu::Sender imu(adapter.port());test_imu::Advance();imu.Send(test_imu::Packet(1,50));
    for(int i=0;i<11;i++)Add(*fake,i,FrameFor(i));
    Check(!adapter.ReadPolicyOrderedState().valid,"missing required motor valid");
}
}
int main(){try{Reception();Rate400HzThreeBus();Calibration();CompleteState();std::cout<<"PASS: three-bus RS04 reception, rates, faults, timestamps, calibration/limits, complete IMU state, fail-closed writes\n";return 0;}
catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
