#pragma once

#include "controller.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace quadruped {

class AsyncPolicy final : public Policy {
    using Clock = std::chrono::steady_clock;

    static constexpr auto kPolicyWatchdog =
        std::chrono::milliseconds(40);

    struct Request {
        History history{};
        uint64_t session = 0;
        uint64_t sequence = 0;
        Clock::time_point submitted{};
    };

    struct Result {
        Joints action{};
        uint64_t session = 0;
        uint64_t sequence = 0;
        Clock::time_point submitted{};
        double inference_ms = 0.0;
    };

public:
    struct Telemetry {
        uint64_t submitted = 0, completed = 0, delivered = 0;
        double last_delivery_age_ms = 0.0;
        double last_inference_ms = 0.0;
    };

    Telemetry Snapshot() {
        std::lock_guard<std::mutex> lock(mutex_);
        return telemetry_;
    }

    explicit AsyncPolicy(std::shared_ptr<Policy> wrapped)
        : wrapped_(std::move(wrapped)) {
        if (!wrapped_)
            throw std::invalid_argument("Missing wrapped policy");

        worker_ = std::thread([this] { WorkerLoop(); });
    }

    ~AsyncPolicy() override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            pending_.reset();
        }

        cv_.notify_one();

        if (worker_.joinable())
            worker_.join();
    }

    AsyncPolicy(const AsyncPolicy&) = delete;
    AsyncPolicy& operator=(const AsyncPolicy&) = delete;

    Joints Infer(const History&) override {
        throw std::logic_error(
            "Direct synchronous inference disabled for AsyncPolicy"
        );
    }

     
     
    void Submit(const History& history) override {
        const auto now = Clock::now();

        {
            std::lock_guard<std::mutex> lock(mutex_);

            if (error_)
                std::rethrow_exception(error_);

            if (stopping_)
                throw std::runtime_error("Policy worker stopped");

            if (!submitted_once_) {
                submitted_once_ = true;
                first_submission_ = now;
            }

            pending_ = Request{
                history, session_, ++sequence_, now
            };
            ++telemetry_.submitted;

             
             
        }

        cv_.notify_one();
    }

     
    bool TryReceive(Joints& action) override {
        const auto now = Clock::now();
        std::lock_guard<std::mutex> lock(mutex_);

        if (error_)
            std::rethrow_exception(error_);

        if (!submitted_once_)
            return false;

         
         
        const auto reference = have_delivered_
            ? last_delivered_submission_
            : first_submission_;

        if (now < reference ||
            now - reference > kPolicyWatchdog)
            throw std::runtime_error(
                "Async policy watchdog: no fresh action"
            );

        if (ready_) {
            if (ready_->session != session_ ||
                ready_->sequence <= last_delivered_sequence_) {
                ready_.reset();
            } else {
                if (now < ready_->submitted ||
                    now - ready_->submitted > kPolicyWatchdog)
                    throw std::runtime_error(
                        "Async policy result expired"
                    );

                action = ready_->action;
                telemetry_.last_delivery_age_ms =
                    std::chrono::duration<double, std::milli>(
                        now - ready_->submitted).count();
                telemetry_.last_inference_ms = ready_->inference_ms;
                ++telemetry_.delivered;
                last_delivered_submission_ = ready_->submitted;
                last_delivered_sequence_ = ready_->sequence;
                have_delivered_ = true;
                ready_.reset();
                return true;
            }
        }

        return false;
    }

     
    void ResetSession() override {
        std::lock_guard<std::mutex> lock(mutex_);

        ++session_;
        sequence_ = 0;
        last_delivered_sequence_ = 0;

        pending_.reset();
        ready_.reset();
        error_ = nullptr;

        submitted_once_ = false;
        have_delivered_ = false;
    }

private:
    void WorkerLoop() {
        while (true) {
            Request request;

            {
                std::unique_lock<std::mutex> lock(mutex_);

                cv_.wait(lock, [this] {
                    return stopping_ || pending_.has_value();
                });

                if (stopping_)
                    return;

                request = *pending_;
                pending_.reset();
            }

            Joints action{};
            std::exception_ptr failure;

             
            const auto infer_begin = Clock::now();
            try {
                action = wrapped_->Infer(request.history);
            } catch (...) {
                failure = std::current_exception();
            }
            const double infer_ms =
                std::chrono::duration<double, std::milli>(
                    Clock::now() - infer_begin).count();

            {
                std::lock_guard<std::mutex> lock(mutex_);

                if (stopping_)
                    return;
                ++telemetry_.completed;

                 
                if (request.session != session_)
                    continue;

                 
                if (failure) {
                    error_ = failure;
                    ready_.reset();
                    continue;
                }

                 
                if (request.sequence <= last_delivered_sequence_ ||
                    (ready_ && ready_->sequence > request.sequence))
                    continue;

                ready_ = Result{
                    action,
                    request.session,
                    request.sequence,
                    request.submitted,
                    infer_ms
                };
            }
        }
    }

    std::shared_ptr<Policy> wrapped_;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_;

    bool stopping_ = false;
    bool submitted_once_ = false;
    bool have_delivered_ = false;

    uint64_t session_ = 0;
    uint64_t sequence_ = 0;
    uint64_t last_delivered_sequence_ = 0;

    std::optional<Request> pending_;
    std::optional<Result> ready_;
    std::exception_ptr error_;
    Telemetry telemetry_{};

    Clock::time_point first_submission_{};
    Clock::time_point last_delivered_submission_{};
};

}  
