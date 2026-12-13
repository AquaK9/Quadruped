#include "quadruped_hardware_adapter.hpp"
#include "test_xsens_support.hpp"
#include <iostream>
#include <limits>
using namespace quadruped;
using namespace test_imu;
namespace {
void MissingJoints(const State& s) {
    Check(!s.valid, "incomplete robot state marked valid");
    for (int i=0; i<12; ++i)
        Check(std::isnan(s.position[i]) && std::isnan(s.velocity[i]), "fabricated joint feedback");
}
void IdentityAndFailures() {
    QuadrupedHardwareAdapter adapter(ImuMounting::IdentityForTesting(),0,Clock);
    HardwareAdapter& contract = adapter;
    auto state = contract.ReadPolicyOrderedState();
    MissingJoints(state);
    Check(!adapter.imu_valid() && std::isnan(state.time), "missing IMU accepted");
    Sender tx(adapter.port());
    tx.Send(Packet(1,50)); state = contract.ReadPolicyOrderedState();
    MissingJoints(state); Check(adapter.imu_valid(), "valid IMU rejected");
    Near(state.time,double(now)*1e-9); Near(state.orientation[0],1);
    Near(state.gyro[0],.1); Near(state.gyro[1],-.2); Near(state.gyro[2],.3);  
    Advance(50000001); state = contract.ReadPolicyOrderedState();
    MissingJoints(state); Check(!adapter.imu_valid() && std::isnan(state.gyro[0]), "stale IMU reused");
    tx.Send(Packet(2,100)); state = contract.ReadPolicyOrderedState();
    Check(adapter.imu_valid(), "freshness recovery"); MissingJoints(state);
    auto bad = Packet(3,150); PutFloat(bad.data()+52,1); tx.Send(bad);
    state = contract.ReadPolicyOrderedState();
    MissingJoints(state); Check(!adapter.imu_valid(), "gravity mismatch accepted by adapter");
    contract.DisableMotors();  
    Reject([&] { contract.WriteTorqueOnly(Joints{}); });
    Joints torque; torque.fill(100);
    Reject([&] { contract.WriteTorqueOnly(torque); });
    torque.fill(std::numeric_limits<float>::quiet_NaN());
    Reject([&] { contract.WriteTorqueOnly(torque); });
    Reject([] { QuadrupedHardwareAdapter bad({{0,0,0,0},{1,0,0,0}},0); });
    Reject([] { QuadrupedHardwareAdapter bad({{1,0,0,0},{1,1,0,0}},0); });
}
void Mounting() {
    const float h = std::sqrt(.5f);
     
     
    for (bool rotated_wire : {false,true}) {
        ImuMounting mount{{h,h,0,0}, rotated_wire ? Quaternion{h,0,0,h} : Quaternion{1,0,0,0}};
        QuadrupedHardwareAdapter adapter(mount,0,Clock); Sender tx(adapter.port());
        auto p = Packet(1,50);
        PutFloat(p.data()+16,h); PutFloat(p.data()+28,h);
        PutFloat(p.data()+32,rotated_wire ? -2 : 1);
        PutFloat(p.data()+36,rotated_wire ? 1 : 2);
        PutFloat(p.data()+40,3);
        tx.Send(p); auto s = adapter.ReadPolicyOrderedState();
        MissingJoints(s); Check(adapter.imu_valid(), "mounted sample invalid");
        Near(s.orientation[0],.5); Near(s.orientation[1],-.5);
        Near(s.orientation[2],-.5); Near(s.orientation[3],.5);
        Near(s.gyro[0],1); Near(s.gyro[1],-3); Near(s.gyro[2],2);
        auto gravity = imu::Gravity(s.orientation);
        Near(gravity[0],0); Near(gravity[1],1); Near(gravity[2],0);
    }
     
    QuadrupedHardwareAdapter mismatch({{1,0,0,0},{h,h,0,0}},0,Clock);
    Sender tx(mismatch.port()); tx.Send(Packet(1,50));
    MissingJoints(mismatch.ReadPolicyOrderedState());
    Check(!mismatch.imu_valid(), "wire frame mismatch accepted");
}
}
int main() {
    try {
        IdentityAndFailures(); Mounting();
        std::cout << "PASS: read-only HardwareAdapter contract, missing joints, stale/invalid IMU, SI units, nonidentity mounting, prohibited torque\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
