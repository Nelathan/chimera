from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import Any

from tinygrad import Device, Tensor

from chimera.config import MODEL_CONFIGS


def run_smoke(config_name: str) -> dict[str, Any]:
    config = MODEL_CONFIGS[config_name]
    activation = Tensor.rand(2, config.d_model)
    projection = Tensor.rand(config.d_model, config.head_dim)
    value = (activation @ projection).relu().sum().item()
    return {
        "config": config.name,
        "device": Device.DEFAULT,
        "layer_pattern": list(config.layer_pattern),
        "d_model": config.d_model,
        "head_dim": config.head_dim,
        "tensor_sum": float(value),
        "block_boundary_every_layers": config.attn_res.block_size_layers,
        "config_dict": asdict(config),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Chimera tinygrad smoke path.")
    parser.add_argument(
        "--config",
        choices=tuple(MODEL_CONFIGS),
        default="proxy",
        help="Which spec-backed model config to use.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_smoke(args.config)
    print(f"config={result['config']}")
    print(f"device={result['device']}")
    print(f"d_model={result['d_model']} head_dim={result['head_dim']}")
    print(f"layer_pattern={','.join(result['layer_pattern'])}")
    print(f"block_boundary_every_layers={result['block_boundary_every_layers']}")
    print(f"tensor_sum={result['tensor_sum']:.6f}")


if __name__ == "__main__":
    main()

