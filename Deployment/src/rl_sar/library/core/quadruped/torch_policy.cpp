#include "controller.hpp"
#include <torch/script.h>
#include <torch/torch.h>
#include <algorithm>
#include <stdexcept>
namespace quadruped {
class TorchPolicy final:public Policy {
    torch::jit::Module module_;
public:
    explicit TorchPolicy(const std::string& path):module_(torch::jit::load(path,torch::kCPU)) {
        torch::set_num_threads(1); module_.eval();
        for(auto p:module_.parameters()) p.set_requires_grad(false);
        Infer(History{});  
    }
    Joints Infer(const History& h) override {
        torch::InferenceMode guard;
        auto in=torch::from_blob(const_cast<float*>(h.data()),{1,270},torch::kFloat32).clone();
        if(!torch::isfinite(in).all().item<bool>()) throw std::runtime_error("Nonfinite policy input");
        auto out=module_.forward({in}).toTensor();
        if(out.dim()!=2||out.size(0)!=1||out.size(1)!=12||out.scalar_type()!=torch::kFloat32||
           !torch::isfinite(out).all().item<bool>()) throw std::runtime_error("Invalid TorchScript output: expected finite [1,12] float32");
        out=out.contiguous(); Joints a; std::copy_n(out.data_ptr<float>(),12,a.begin());return a;
    }
};
std::shared_ptr<Policy> LoadTorchPolicy(const std::string& path) {return std::make_shared<TorchPolicy>(path);}
}
