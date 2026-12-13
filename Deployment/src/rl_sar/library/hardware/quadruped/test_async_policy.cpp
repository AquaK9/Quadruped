#include "async_policy.hpp"

#include <chrono>
#include <condition_variable>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

using namespace quadruped;
using namespace std::chrono_literals;

struct GatePolicy : Policy {
    std::mutex mu;
    std::condition_variable cv;
    unsigned started = 0, permitted = 0;

    Joints Infer(const History& input) override {
        {
            std::unique_lock<std::mutex> lock(mu);
            const unsigned index = ++started;
            cv.notify_all();
            cv.wait(lock, [&] { return permitted >= index; });
        }

        if (input[0] == 9.f)
            throw std::runtime_error("SYNTHETIC_INFERENCE_FAILURE");

        Joints action{};
        action[0] = input[0];
        return action;
    }

    void Started(unsigned n) {
        std::unique_lock<std::mutex> lock(mu);
        if (!cv.wait_for(lock, 500ms,
                         [&] { return started >= n; }))
            throw std::runtime_error("Inference did not start");
    }

    void Release(unsigned n) {
        {
            std::lock_guard<std::mutex> lock(mu);
            permitted = n;
        }
        cv.notify_all();
    }
};

void Check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

History Input(float value) {
    History h{};
    h[0] = value;
    return h;
}

bool PollFor(AsyncPolicy& p, float expected) {
    const auto end = std::chrono::steady_clock::now() + 25ms;

    while (std::chrono::steady_clock::now() < end) {
        Joints action{};

        if (p.TryReceive(action)) {
            Check(action[0] == expected, "Wrong action received");
            return true;
        }

        std::this_thread::sleep_for(100us);
    }

    return false;
}

int main() {
    auto gate = std::make_shared<GatePolicy>();
    AsyncPolicy policy(gate);

    try {
         
        policy.Submit(Input(1));
        gate->Started(1);

        policy.Submit(Input(2));
        gate->Release(1);
        gate->Started(2);

        Check(PollFor(policy, 1), "First result lost");

        gate->Release(2);
        Check(PollFor(policy, 2), "Second result lost");

        std::cout << "PASS: overlapping inference results\n";

         
        policy.Submit(Input(3));
        gate->Started(3);

        policy.ResetSession();
        policy.Submit(Input(4));

        gate->Release(3);
        gate->Started(4);

        Joints action{};
        Check(!policy.TryReceive(action),
              "Old session result leaked");

        gate->Release(4);
        Check(PollFor(policy, 4), "New session result lost");

        std::cout << "PASS: session cancellation\n";

         
        policy.ResetSession();
        policy.Submit(Input(5));
        gate->Started(5);

        std::this_thread::sleep_for(46ms);

        bool timed_out = false;
        try {
            policy.TryReceive(action);
        } catch (const std::runtime_error& e) {
            timed_out =
                std::string(e.what()).find("watchdog") !=
                std::string::npos;
        }

        Check(timed_out, "40 ms watchdog failed");
        gate->Release(5);

        std::cout << "PASS: 40 ms policy watchdog\n";

         
        policy.ResetSession();
        policy.Submit(Input(9));
        gate->Started(6);
        gate->Release(6);

        bool propagated = false;
        const auto end =
            std::chrono::steady_clock::now() + 20ms;

        while (std::chrono::steady_clock::now() < end &&
               !propagated) {
            try {
                policy.TryReceive(action);
            } catch (const std::runtime_error& e) {
                propagated =
                    std::string(e.what()) ==
                    "SYNTHETIC_INFERENCE_FAILURE";
            }

            std::this_thread::sleep_for(100us);
        }

        Check(propagated, "Worker exception not propagated");

        std::cout << "PASS: exception propagation\n";
        std::cout << "PASS: all motor-free async tests\n";

    } catch (const std::exception& e) {
        gate->Release(1000);  
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
