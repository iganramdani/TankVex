"""TankVex M3/v2 ONNX Export & Batch-20 CPU Latency Benchmark (Helio G85 Contract).

Exports the fog-safe `TankActorNet` (NEVER the centralized critic) to ONNX with
explicit recurrent state I/O (`h_in` -> `h_out`), validates PyTorch vs ONNX Runtime
numerical parity, reports model size, and measures batch-20 single-thread latency.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnx
import onnxruntime as ort
import torch

import sys as _sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from training.models import (
    ALLY_TOKEN_DIM,
    ENEMY_TOKEN_DIM,
    GLOBAL_DIM,
    MAX_ALLY_SLOTS,
    MAX_ENEMY_SLOTS,
    SELF_DIM,
    TERRAIN_DIM,
    TankActorNet,
    count_parameters,
    infer_actor_kwargs_from_state_dict,
)


def make_dummy_inputs(batch_size: int = 20, hidden_dim: int = 128) -> tuple:
    torch.manual_seed(42)
    self_vec = torch.randn(batch_size, SELF_DIM, dtype=torch.float32)
    self_vec[:, 11] = 1.0  # alive
    self_vec[:, 12] = 0.0  # not disabled
    self_vec[:, 19:23] = 0.0
    self_vec[:, 19] = 1.0  # Light class one-hot
    terrain = torch.rand((batch_size, TERRAIN_DIM), dtype=torch.float32)
    ally_tokens = torch.randn(batch_size, MAX_ALLY_SLOTS, ALLY_TOKEN_DIM, dtype=torch.float32)
    ally_mask = torch.ones(batch_size, MAX_ALLY_SLOTS, dtype=torch.float32)
    enemy_tokens = torch.randn(batch_size, MAX_ENEMY_SLOTS, ENEMY_TOKEN_DIM, dtype=torch.float32)
    enemy_mask = torch.zeros(batch_size, MAX_ENEMY_SLOTS, dtype=torch.float32)
    enemy_mask[:, :3] = 1.0
    global_vec = torch.randn(batch_size, GLOBAL_DIM, dtype=torch.float32)
    h_in = torch.zeros(batch_size, hidden_dim, dtype=torch.float32)
    return (
        self_vec,
        terrain,
        ally_tokens,
        ally_mask,
        enemy_tokens,
        enemy_mask,
        global_vec,
        h_in,
    )


def export_and_benchmark(
    out_path: Path,
    batch_size: int = 20,
    hidden_dim: int = 128,
    iters: int = 200,
    warmup: int = 30,
    actor: Optional[TankActorNet] = None,
    checkpoint_path: Optional[Path] = None,
    entity_dim: int = 48,
    use_cross_attn: bool = False,
    attn_heads: int = 4,
    entity_layer_norm: bool = False,
) -> Dict[str, float]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if actor is not None:
        arch = actor.arch_kwargs()
        export_actor = TankActorNet(**arch).eval()
        export_actor.load_state_dict({k: v.detach().cpu() for k, v in actor.state_dict().items()})
        hidden_dim = int(arch["hidden_dim"])
    elif checkpoint_path is not None:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            sd = ckpt.get("actor", ckpt.get("actor_state_dict", ckpt))
        else:
            sd = ckpt
        arch = infer_actor_kwargs_from_state_dict(sd)
        export_actor = TankActorNet(**arch).eval()
        export_actor.load_state_dict(sd)
        hidden_dim = int(arch["hidden_dim"])
    else:
        export_actor = TankActorNet(
            entity_dim=entity_dim,
            hidden_dim=hidden_dim,
            use_cross_attn=use_cross_attn,
            attn_heads=attn_heads,
            entity_layer_norm=entity_layer_norm,
        ).eval()
    actor = export_actor
    params = count_parameters(actor)
    dummy = make_dummy_inputs(batch_size=batch_size, hidden_dim=hidden_dim)

    input_names = [
        "self_vec",
        "terrain",
        "ally_tokens",
        "ally_mask",
        "enemy_tokens",
        "enemy_mask",
        "global_vec",
        "h_in",
    ]
    output_names = [
        "move_logits",
        "speed_logits",
        "target_logits",
        "fire_logits",
        "h_out",
    ]

    with torch.no_grad():
        pt_outs = [t.numpy() for t in actor(*dummy)]

    dynamic_axes = {name: {0: "batch"} for name in input_names + output_names}
    export_kwargs = dict(
        f=str(out_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(actor, dummy, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(actor, dummy, **export_kwargs)

    model_proto = onnx.load(str(out_path))
    onnx.checker.check_model(model_proto)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(out_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    feed = {name: t.numpy() for name, t in zip(input_names, dummy)}
    ort_outs = sess.run(output_names, feed)

    max_abs_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))
    if max_abs_diff > 1e-4:
        raise AssertionError(f"ONNX vs PyTorch parity failed: max_abs_diff={max_abs_diff}")

    for _ in range(warmup):
        sess.run(output_names, feed)
    latencies_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(output_names, feed)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_ms.sort()
    p50_ms = statistics.median(latencies_ms)
    p95_ms = latencies_ms[int(0.95 * len(latencies_ms))]
    size_kb = out_path.stat().st_size / 1024.0

    result = {
        "params": float(params["total"]),
        "onnx_size_kb": size_kb,
        "est_int8_kb": size_kb * 0.28,
        "max_abs_diff": max_abs_diff,
        "ort_1t_p50_ms": p50_ms,
        "ort_1t_p95_ms": p95_ms,
    }
    print(
        f"ONNX_EXPORT_OK path={out_path.name} batch={batch_size} params={params['total']} "
        f"fp32_kb={size_kb:.1f} est_int8_kb={result['est_int8_kb']:.1f} "
        f"max_abs_diff={max_abs_diff:.2e} ort_1t_p50_ms={p50_ms:.3f} ort_1t_p95_ms={p95_ms:.3f}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TankVex Actor ONNX & benchmark batch-20")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("target/tank_actor_b20_fp32.onnx"),
        help="Output ONNX file path",
    )
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--entity-dim", type=int, default=48)
    parser.add_argument("--use-cross-attn", action="store_true")
    parser.add_argument("--attn-heads", type=int, default=4)
    parser.add_argument("--entity-layer-norm", action="store_true")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    export_and_benchmark(
        args.out,
        batch_size=args.batch,
        hidden_dim=args.hidden,
        iters=args.iters,
        checkpoint_path=args.checkpoint,
        entity_dim=args.entity_dim,
        use_cross_attn=args.use_cross_attn,
        attn_heads=args.attn_heads,
        entity_layer_norm=args.entity_layer_norm,
    )


if __name__ == "__main__":
    main()
