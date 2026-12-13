#!/usr/bin/env python3
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoints import DEFAULT_CHECKPOINT, read_checkpoint, verify_playback_architecture
from .network import StateEstimationEncoderActorCritic


class InferenceOnlyStateEstimationEncoder(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.encoder = model.estimator.encoder
        self.actor = model.actor

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        enc = self.encoder(history)
        vel = enc[:, :3]
        latent = F.normalize(enc[:, 3:], p=2, dim=-1)
        return self.actor(torch.cat((history[:, :45], vel, latent), dim=-1))


def main():
    parser = argparse.ArgumentParser(description="Export the estimator and deterministic actor as TorchScript.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = read_checkpoint(args.checkpoint)
    config = checkpoint["config"]
    model = StateEstimationEncoderActorCritic(config=config, prototypes=int(config["model"]["prototypes"]))
    verify_playback_architecture(checkpoint, model)
    if checkpoint["joint_order"] != config["robot"]["joint_order"]:
        raise ValueError("Checkpoint joint order differs from the saved configuration")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    with torch.inference_mode():
        example = torch.zeros(1, 270)
        traced = torch.jit.freeze(torch.jit.trace(InferenceOnlyStateEstimationEncoder(model).eval(), example))
        history = torch.randn(64, 270, generator=torch.Generator().manual_seed(8900))
        torch.testing.assert_close(traced(history), model.actor_mean(history))
    with args.output.open("xb") as stream:
        torch.jit.save(traced, stream)


if __name__ == "__main__":
    main()
