#include "test_xsens_support.hpp"
#include <iostream>
#include <limits>

using namespace quadruped;
using namespace test_imu;
namespace {
struct Fixture {
    XsensMTi630 rx{0, {1,0,0,0}, Clock};
    Sender tx{rx.port()};
    XsensSample sample{};
    bool Send(uint32_t sequence, uint32_t ticks) {
        Advance(); tx.Send(Packet(sequence,ticks)); return rx.PollLatest(sample);
    }
};
void ValuesAndFreshness() {
    Fixture f;
    Check(!f.rx.PollLatest(f.sample) && f.rx.stats().received == 0, "empty receiver accepted");
     
    now = 0x1234567800000000ULL;
    Check(f.Send(0x12345678,0xabcdef00), "valid packet rejected");
    Check(f.sample.host_time_ns == now && f.sample.sequence == 0x12345678 &&
          f.sample.sensor_ticks == 0xabcdef00, "integer decoding");
    Near(f.sample.gyro[0],.1); Near(f.sample.gyro[1],-.2); Near(f.sample.gyro[2],.3);
    Near(f.sample.quaternion[0],1); Near(f.sample.gravity[2],-1);
    Check(f.rx.PollLatest(f.sample), "fresh cache lost");
    Advance(50000000);
    Check(f.rx.PollLatest(f.sample), "exact freshness boundary rejected");
    Advance(1);
    Check(!f.rx.PollLatest(f.sample) && !f.rx.IsFresh(f.sample), "expired cache accepted");
    Check(!f.rx.IsFresh(f.sample,0) && !f.rx.IsFresh(f.sample,-1) &&
          !f.rx.IsFresh(f.sample,std::numeric_limits<double>::infinity()), "invalid age threshold");
    f.sample.host_time_ns = now+1;
    Check(!f.rx.IsFresh(f.sample), "future sample fresh");
    f.sample.host_time_ns = 0;
    Check(!f.rx.IsFresh(f.sample), "zero timestamp fresh");
}
void Malformed() {
    Fixture f;
    auto bad = [&](const auto& p) {
        const auto count = f.rx.stats().invalid;
        f.tx.Send(p);
        Check(!f.rx.PollLatest(f.sample), "invalid packet accepted");
        Check(f.rx.stats().invalid == count+1, "invalid packet not counted");
    };
    bad(std::array<uint8_t,0>{}); bad(std::array<uint8_t,55>{});
    bad(std::array<uint8_t,57>{}); bad(std::array<uint8_t,4096>{});
    auto p = Packet(1,50); PutFloat(p.data()+16,0); bad(p);
    p = Packet(1,50); PutFloat(p.data()+16,1.002f); bad(p);
    for (int i = 0; i < 10; ++i) {
        for (float v : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
            p = Packet(1,50); PutFloat(p.data()+16+4*i,v); bad(p);
        }
    }
    bad(Packet(1,50,0)); bad(Packet(1,50,now+1));
    bad(Packet(1,50,now-50000001)); Check(f.rx.stats().stale == 1, "stale counter");
    p = Packet(1,50); PutFloat(p.data()+52,1); bad(p);
    Check(f.rx.stats().gravity_mismatches == 1, "gravity mismatch counter");
    Near(f.rx.stats().max_gravity_error,2);
    Check(f.Send(1,50), "valid recovery failed");
    bad(std::array<uint8_t,3>{});
    Check(!f.rx.PollLatest(f.sample), "invalid packet reused old cache");
    Check(f.Send(2,100), "recovery after bad data");
     
    Advance(); p = Packet(3,150); PutFloat(p.data()+16,1.0004f); f.tx.Send(p);
    Check(f.rx.PollLatest(f.sample), "near-unit quaternion rejected"); Near(f.sample.quaternion[0],1);
}
void OrderingAndTiming() {
    Fixture f;
    Check(f.Send(10,1000), "first");
    auto old = Packet(10,1000);
    f.tx.Send(old); Check(!f.rx.PollLatest(f.sample), "duplicate accepted");
    Check(f.rx.stats().duplicates == 1, "duplicate counter");
    Check(!f.Send(9,950) && f.rx.stats().out_of_order == 1, "out of order accepted");
    Check(f.Send(11,1050), "ordered recovery");
    Advance(10000000); f.tx.Send(Packet(14,1200));
    Check(f.rx.PollLatest(f.sample) && f.rx.stats().sequence_gaps == 2, "sequence gap");
    Check(!f.Send(15,1251) && f.rx.stats().timestamp_mismatches == 1, "timestamp mismatch accepted");
    Check(f.Send(16,1301), "timestamp recovery");
    Advance(); f.tx.Send(Packet(17,1351,now-5000000));
    Check(!f.rx.PollLatest(f.sample) && f.rx.stats().out_of_order == 2, "non-increasing host time");
    Fixture wrap;
    Check(wrap.Send(0xfffffffeu,0xffffffceu), "wrap start");
    Check(wrap.Send(0xffffffffu,0), "sensor wrap");
    Check(wrap.Send(0,50), "sequence wrap"); Check(wrap.Send(1,100), "after wrap");
    Check(wrap.rx.stats().sequence_gaps == 0 && wrap.rx.stats().timestamp_mismatches == 0 &&
          wrap.rx.stats().sender_restarts == 0, "wrap diagnostics");
    Fixture timing;
    Check(timing.Send(1,50) && timing.Send(2,100), "timing first pair");
    Near(timing.rx.stats().mean_host_hz,200); Near(timing.rx.stats().mean_sensor_hz,200);
    Advance(55000000); timing.tx.Send(Packet(3,150));
    Check(timing.rx.PollLatest(timing.sample), "gap sample");
    Near(timing.rx.stats().max_gap_ms,55); Near(timing.rx.stats().mean_sensor_hz,200);
    Check(timing.rx.stats().host_gap_events == 1 && timing.rx.stats().mean_host_hz < 200, "host/sensor timing conflated");
}
void RestartAndBounds() {
    Fixture f;
    Check(f.Send(100,5000), "restart start");
    auto old = Packet(101,5050);
    Check(!f.Send(1,100), "first restart candidate exposed");
    Check(f.Send(2,150) && f.rx.stats().sender_restarts == 1, "restart not confirmed");
    f.tx.Send(old); Check(!f.rx.PollLatest(f.sample), "old epoch accepted");
    Check(f.Send(3,200), "new epoch recovery");
    Advance(150000000);
    Check(!f.Send(2,900), "missed initial restart candidate exposed");
    Check(f.Send(3,950) && f.rx.stats().sender_restarts == 2, "restart after missed seq 1");
    Check(f.rx.stats().sequence_gaps == 0, "restart counted as huge loss");
    Fixture same;
    Check(same.Send(1,50), "short epoch start");
    Check(!same.Send(1,1000) && same.Send(2,1050), "restart from seq 1");
    Check(same.rx.stats().sender_restarts == 1, "short epoch restart counter");
     
    Check(!f.Send(1,500), "restart quarantine");
    Check(!f.Send(2,551), "inconsistent restart confirmed");
    Check(f.rx.stats().sender_restarts == 2, "false restart count");
    Fixture flood;
    for (std::size_t i=0; i<XsensMTi630::kMaxPacketsPerPoll+1; ++i) flood.tx.Send(std::array<uint8_t,1>{});
    Check(!flood.rx.PollLatest(flood.sample), "flood accepted");
    Check(flood.rx.stats().received == XsensMTi630::kMaxPacketsPerPoll &&
          flood.rx.stats().poll_limit_hits == 1, "poll unbounded");
    Check(!flood.rx.PollLatest(flood.sample) && flood.rx.stats().received == 65, "queue not drained");
    Fixture backlog;
    for (uint32_t i=1; i<=65; ++i) {
        Advance(1000);
        backlog.tx.Send(Packet(i,i*50));
    }
    Check(!backlog.rx.PollLatest(backlog.sample) && backlog.rx.stats().valid == 64,
          "bounded poll exposed sample with unknown queued successor");
    Check(backlog.rx.PollLatest(backlog.sample) && backlog.sample.sequence == 65,
          "newest queued sample not recovered");
    Fixture batch;
    batch.tx.Send(Packet(1,50));
    batch.tx.Send(std::array<uint8_t,1>{});
    Check(!batch.rx.PollLatest(batch.sample), "invalid tail reused valid sample from same batch");
    batch.tx.Send(std::array<uint8_t,1>{}); Advance(); batch.tx.Send(Packet(2,100));
    Check(batch.rx.PollLatest(batch.sample) && batch.sample.sequence == 2,
          "valid tail did not recover from invalid batch head");
}
void MountingAndCleanup() {
    const float h = std::sqrt(.5f);
    XsensMTi630 rx(0, {h,h,0,0}, Clock); Sender tx(rx.port()); XsensSample sample;
    auto p = Packet(1,50);  
    PutFloat(p.data()+48,1); PutFloat(p.data()+52,0); tx.Send(p);
    Check(rx.PollLatest(sample), "nonidentity wire frame rejected"); Near(sample.gravity_error,0);
     
    XsensMTi630 raw(0, {1,0,0,0}, Clock); Sender raw_tx(raw.port());
    p = Packet(1,50); PutFloat(p.data()+16,h); PutFloat(p.data()+20,h);
    PutFloat(p.data()+48,-1); PutFloat(p.data()+52,0); raw_tx.Send(p);
    Check(raw.PollLatest(sample), "wxyz roll/gravity convention");
    Reject([] { XsensMTi630 bad(0,{0,0,0,0}); });
    Reject([] { XsensMTi630 bad(0,{1,0,0,0},nullptr); });
    Reject([&] { XsensMTi630 occupied(rx.port()); });
    uint16_t port;
    { XsensMTi630 scoped(0); port = scoped.port(); }
    XsensMTi630 rebound(port);  
}
}
int main() {
    try {
        ValuesAndFreshness(); Malformed(); OrderingAndTiming(); RestartAndBounds(); MountingAndCleanup();
        std::cout << "PASS: Xsens decoding, finite/norm, freshness, ordering, gaps, timestamps/wrap, restart, gravity/frames, bounded polling, cleanup\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
