#pragma once
 
#include "xsens_mti630.hpp"
#include <cstring>
#include <stdexcept>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace test_imu {
inline uint64_t now = 1000000000ULL;
inline uint64_t Clock() { return now; }
inline void Advance(uint64_t ns = 5000000) { now += ns; }
inline void Check(bool b, const char* why) { if (!b) throw std::runtime_error(why); }
inline void Near(double a, double b, double eps = 1e-6) {
    Check(std::isfinite(a) && std::isfinite(b) && std::abs(a-b) <= eps, "numeric mismatch");
}
template<class F> void Reject(F f) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    Check(threw, "expected rejection");
}
inline void Put32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8*i));
}
inline void PutFloat(uint8_t* p, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    Put32(p, bits);
}
inline std::array<uint8_t,56> Packet(uint32_t sequence, uint32_t ticks, uint64_t time = now) {
    std::array<uint8_t,56> p{};
    Put32(p.data(), uint32_t(time));
    Put32(p.data()+4, uint32_t(time >> 32));
    Put32(p.data()+8, ticks);
    Put32(p.data()+12, sequence);
    const float values[] = {1,0,0,0, .1f,-.2f,.3f, 0,0,-1};
    for (int i = 0; i < 10; ++i) PutFloat(p.data()+16+4*i, values[i]);
    return p;
}
class Sender {
    int fd_;
    sockaddr_in addr_{};
public:
    explicit Sender(uint16_t port) : fd_(socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0)) {
        Check(fd_ >= 0, "sender socket failed");
        addr_.sin_family = AF_INET;
        addr_.sin_port = htons(port);
        addr_.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    ~Sender() { close(fd_); }
    Sender(const Sender&) = delete;
    Sender& operator=(const Sender&) = delete;
    template<class Packet> void Send(const Packet& p) {
        Check(sendto(fd_, p.data(), p.size(), 0, reinterpret_cast<sockaddr*>(&addr_), sizeof(addr_)) ==
              static_cast<ssize_t>(p.size()), "UDP send failed");
    }
};
}  
