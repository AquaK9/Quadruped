#pragma once
#include "fsm.hpp"
#include "controller.hpp"
namespace quadruped {
 
 
struct FsmContext { Controller& controller; State state{}; Command command{}; Output output{}; };
class QuadrupedState final:public FSMState {
    FsmContext& context_;
public:
    QuadrupedState(FsmContext& c,const std::string& name):FSMState(name),context_(c){}
    void Enter() override {}
    void Exit() override {}
    void Run() override {context_.output=context_.controller.Step(context_.state,context_.command);}
    std::string CheckChange() override {return ModeName(context_.controller.mode());}
};
class QuadrupedFSMFactory final:public FSMFactory {
public:
    std::shared_ptr<FSMState> CreateState(void* c,const std::string& name) override {
        if(!c)throw std::runtime_error("Missing Quadruped FSM context");
        return std::make_shared<QuadrupedState>(*static_cast<FsmContext*>(c),name);
    }
    std::string GetType() const override {return "quadruped";}
    std::vector<std::string> GetSupportedStates() const override {return {"passive","stand","crouch","locomotion","safe_stop"};}
    std::string GetInitialState() const override {return "passive";}
};
inline void RegisterQuadrupedFSM() {
    FSMManager::GetInstance().RegisterFactory(std::make_shared<QuadrupedFSMFactory>());
}
}
