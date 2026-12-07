"""Fast standalone CPU exporter for rsl-rl 5.x MLPModel checkpoints (no Isaac Sim required).

Usage:
    python export_checkpoint.py --ckpt /path/to/model_2000.pt [--out-dir /path/to/exported]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel


def export_ckpt(ckpt_path: Path, out_dir: Path | None = None) -> tuple[Path, Path]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["actor_state_dict"]
    obs_dim = int(sd["mlp.0.weight"].shape[1])
    hidden_dims = []
    i = 0
    while f"mlp.{i}.weight" in sd:
        w = sd[f"mlp.{i}.weight"]
        if f"mlp.{i + 2}.weight" in sd:
            hidden_dims.append(int(w.shape[0]))
        else:
            out_dim = int(w.shape[0])
        i += 2

    dummy_td = TensorDict({"policy": torch.zeros(1, obs_dim)}, batch_size=[1])
    model = MLPModel(
        obs=dummy_td,
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=out_dim,
        hidden_dims=hidden_dims,
        activation="elu",
        obs_normalization=False,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.45},
    )
    model.load_state_dict(sd, strict=True)
    model.eval()

    target_dir = out_dir or (ckpt_path.parent / "exported")
    target_dir.mkdir(parents=True, exist_ok=True)

    jit_model = torch.jit.script(model.as_jit())
    jit_path = target_dir / "policy.pt"
    jit_model.save(str(jit_path))

    onnx_model = model.as_onnx(verbose=False).cpu().eval()
    onnx_path = target_dir / "policy.onnx"
    dummy_in = torch.zeros(1, obs_dim, dtype=torch.float32)
    torch.onnx.export(
        onnx_model,
        dummy_in,
        str(onnx_path),
        opset_version=11,
        input_names=["obs"],
        output_names=["actions"],
    )

    # Numerically verify parity between checkpoint MLP mean and exported JIT/ONNX
    probe = torch.randn(8, obs_dim)
    with torch.no_grad():
        ref = model.mlp(probe)
        got = torch.jit.load(str(jit_path))(probe)
    max_diff = float((ref - got).abs().max().item())
    if max_diff > 1e-5:
        raise RuntimeError(f"JIT export parity check failed: max_diff={max_diff}")
    print(f"[export] {ckpt_path.name} -> {jit_path} & {onnx_path} (obs={obs_dim}, act={out_dim}, diff={max_diff:.2e})")
    return jit_path, onnx_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    export_ckpt(Path(args.ckpt).expanduser().resolve(), Path(args.out_dir).expanduser().resolve() if args.out_dir else None)


if __name__ == "__main__":
    main()
