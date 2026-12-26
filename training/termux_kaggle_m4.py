#!/usr/bin/env python3
"""Pure-Python stdlib Termux launcher & live-telemetry poller for TankVex M4 on Kaggle GPU T4 x2 (v3.2).

Permanent rules:
- ZERO auto-repush: pushes strictly ONCE and polls until completion.
- Live Termux telemetry: streams new M4_* progress lines while Kaggle status is running.
- Decoupled Stage A (BC + u00000 gate) -> Stage B (parallel T4 x2 MAPPO arms with --fail-fast-gates).

Modes:
- smoke       : ~2-min verification (real 512-step/10-ep BC + u00000 + 4 MAPPO updates + u0004 eval)
- bc-ablation : ~2.5-min BC-only ablation (3 main demo-distribution arms + 2 isolated eval diagnostic controls)
- bc-v33      : ~2-min v3.3 expert floor (Brawler & 4p RuleBot) + BC coverage/phase2/ff1.0 (Brawler vs 4p)
- dual-slot1  : Stage A BC -> Parallel T4 x2 (arm_a_v3_ctrl Control + arm_b_v3_klbc Baker VPT KL-to-BC)
- dual-slot2  : Stage A BC -> Parallel T4 x2 (arm_c_v3_critic Ortho+Unclipped VF + arm_d_v3_gradacc Full-Batch)
- train       : Custom single-GPU run
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

KAGGLE_API = "https://www.kaggle.com/api/v1"
REPO_URL = "https://github.com/iganramdani/TankVex.git"
BC_SHARED_CKPT = "/kaggle/working/bc_init_u00000.pt"
LIVE_PREFIXES = (
    ">>>",
    "=== STAGE",
    "=== ARM",
    "M4_RUN_MANIFEST",
    "M4_BC_WARMSTART",
    "M4_BC_SAVED",
    "M4_BC_LOADED",
    "M4_GAUNTLET",
    "M4_UPDATE",
    "M4_FAIL_FAST_ABORT",
    "M4_TRAJ",
    "M4_KAGGLE_TRAIN_WALL_S",
    "TANKVEX_M4_KAGGLE_DONE",
)


def load_kaggle_auth() -> Tuple[str, str]:
    cred_path = Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.is_file():
        raise FileNotFoundError(f"Missing {cred_path}")
    data = json.loads(cred_path.read_text(encoding="utf-8"))
    return data["username"], data["key"]


def kaggle_req(
    method: str,
    path: str,
    auth: Tuple[str, str],
    payload: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    token = base64.b64encode(f"{auth[0]}:{auth[1]}".encode("utf-8")).decode("ascii")
    headers = {"Authorization": f"Basic {token}"}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{KAGGLE_API}{path}", data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {path}: {err_body}") from exc


def _execution_waves(args: argparse.Namespace) -> List[List[Tuple[str, str]]]:
    if args.mode == "bc-v33":
        eval_base = "--seed 42 --bc-seed 7001 --num-envs 32 --rollout-steps 64 --eval-seeds 4 --eval-batch-size 16"
        bc_base = (
            "--seed 42 --bc-seed 7001 --num-envs 32 --rollout-steps 64 --gamma 0.997 "
            "--bc-steps 512 --bc-epochs 10 --bc-phase-id 2.0 --bc-ff-weight 1.0 --draw-penalty 0.30 "
            "--eval-seeds 4 --eval-batch-size 16 --bc-only"
        )
        return [
            # Wave 1: RuleBot Expert Floor (Brawler & 4p) on official deterministic phase2/ff1.0 eval
            [
                (
                    "expert_floor_brawler",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 {eval_base} "
                    "--eval-rulebot-expert 1 "
                    "--registry-dir /kaggle/working/m4_expert_floor_brawler",
                ),
                (
                    "expert_floor_4p",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 {eval_base} "
                    "--eval-rulebot-expert 1,2,3,4 "
                    "--registry-dir /kaggle/working/m4_expert_floor_4p",
                ),
            ],
            # Wave 2: BC Brawler-only vs 4p with tick-0 3x3 map*comp coverage + phase2/ff1.0, official det eval
            [
                (
                    "bc_v33_brawler",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 {bc_base} "
                    "--bc-personalities 1 "
                    "--registry-dir /kaggle/working/m4_bc_v33_brawler",
                ),
                (
                    "bc_v33_4p",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 {bc_base} "
                    "--bc-personalities 1,2,3,4 "
                    "--registry-dir /kaggle/working/m4_bc_v33_4p",
                ),
            ],
        ]
    if args.mode == "bc-ablation":
        bc_base = (
            "--seed 42 --bc-seed 7001 --num-envs 32 --rollout-steps 64 --gamma 0.997 "
            "--bc-steps 512 --bc-epochs 10 --draw-penalty 0.30 "
            "--eval-seeds 4 --eval-batch-size 16 --bc-only"
        )
        ckpt_4p = "/kaggle/working/bc_ablation_4p.pt"
        return [
            # Wave 1 (Main BC arms: 4p baseline + Brawler-only, official deterministic phase2 eval)
            [
                (
                    "bc_arm_4p",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 {bc_base} "
                    f"--bc-personalities 1,2,3,4 --save-bc-ckpt {ckpt_4p} "
                    "--registry-dir /kaggle/working/m4_bc_arm_4p",
                ),
                (
                    "bc_arm_brawler",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 {bc_base} "
                    "--bc-personalities 1 "
                    "--registry-dir /kaggle/working/m4_bc_arm_brawler",
                ),
            ],
            # Wave 2 (Main BC arm: Brawler+Flanker + Separate Diagnostic Control 1: stochastic eval on 4p ckpt)
            [
                (
                    "bc_arm_brawler_flanker",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 {bc_base} "
                    "--bc-personalities 1,2 "
                    "--registry-dir /kaggle/working/m4_bc_arm_brawler_flanker",
                ),
                (
                    "diag_ctrl_stochastic",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 {bc_base} "
                    f"--load-bc-ckpt {ckpt_4p} --eval-stochastic "
                    "--registry-dir /kaggle/working/m4_diag_ctrl_stochastic",
                ),
            ],
            # Wave 3 (Separate Diagnostic Control 2: phase_id=1.0, ff_weight=0.5 eval on 4p ckpt)
            [
                (
                    "diag_ctrl_phase1_ff05",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 {bc_base} "
                    f"--load-bc-ckpt {ckpt_4p} --eval-phase-id 1.0 --eval-ff-weight 0.5 "
                    "--registry-dir /kaggle/working/m4_diag_ctrl_phase1_ff05",
                ),
            ],
        ]
    bc_stage, arms = _stage_and_arm_commands(args)
    waves: List[List[Tuple[str, str]]] = []
    if bc_stage is not None:
        waves.append([bc_stage])
    if arms:
        waves.append(arms)
    return waves


def _stage_and_arm_commands(args: argparse.Namespace) -> Tuple[Optional[Tuple[str, str]], List[Tuple[str, str]]]:
    if args.mode == "smoke":
        return (
            None,
            [
                (
                    "smoke",
                    (
                        "python3 training/train_m4_kaggle.py --device cuda:0 "
                        "--seed 42 --bc-seed 7001 "
                        "--num-envs 32 --rollout-steps 64 --gamma 0.997 "
                        "--bc-steps 512 --bc-epochs 10 --bc-personalities 1 "
                        "--bc-phase-id 2.0 --bc-ff-weight 1.0 --draw-penalty 0.30 "
                        "--actor-lr 0.0001 --critic-lr 0.0005 "
                        "--entropy-start 0.01 --entropy-end 0.003 "
                        "--warmup-updates 2 --total-updates 4 "
                        "--eval-every 4 --eval-seeds 4 --eval-batch-size 16 "
                        "--registry-dir /kaggle/working/m4_registry_smoke"
                    ),
                )
            ],
        )

    base_v3 = (
        f"--num-envs {args.num_envs} --rollout-steps {args.rollout_steps} "
        f"--gamma {args.gamma} --bc-steps 512 --bc-epochs 10 "
        "--bc-personalities 1 --bc-phase-id 2.0 --bc-ff-weight 1.0 "
        f"--draw-penalty {args.draw_penalty} "
        f"--actor-lr {args.actor_lr} --critic-lr {args.critic_lr} "
        f"--entropy-start {args.entropy_start} --entropy-end {args.entropy_end} "
        f"--warmup-updates {args.warmup_updates} --total-updates {args.total_updates} "
        f"--eval-every {args.eval_every} --eval-seeds {args.eval_seeds} "
        "--eval-batch-size 16 --autosave-every 25"
    )
    ff_flag = " --fail-fast-gates" if not args.no_fail_fast_gates else ""
    bc_stage = (
        "bc_stage_u00000",
        (
            f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
            f"{base_v3} --bc-only --save-bc-ckpt {BC_SHARED_CKPT}{ff_flag} "
            "--registry-dir /kaggle/working/m4_bc_stage"
        ),
    )

    if args.mode == "dual-slot1":
        return (
            bc_stage,
            [
                (
                    "arm_a_v3_ctrl",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"{base_v3} --registry-dir /kaggle/working/m4_arm_a_v3_ctrl",
                ),
                (
                    "arm_b_v3_klbc",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--kl-bc-start 0.05 --kl-bc-end 0.0 --kl-bc-decay-end-update 120 "
                    f"{base_v3} --registry-dir /kaggle/working/m4_arm_b_v3_klbc",
                ),
            ],
        )
    if args.mode == "dual-slot2":
        return (
            bc_stage,
            [
                (
                    "arm_c_v3_critic",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--value-clip-eps 0.0 --critic-ortho-init "
                    f"{base_v3} --registry-dir /kaggle/working/m4_arm_c_v3_critic",
                ),
                (
                    "arm_d_v3_gradacc",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--grad-accum-full-batch "
                    f"{base_v3} --registry-dir /kaggle/working/m4_arm_d_v3_gradacc",
                ),
            ],
        )
    if args.mode == "dual-slot3":
        base_v35 = (
            f"--num-envs {args.num_envs} --rollout-steps {args.rollout_steps} "
            f"--gamma {args.gamma} --bc-steps 512 --bc-epochs 10 "
            "--bc-personalities 1 --bc-phase-id 2.0 --bc-ff-weight 1.0 "
            f"--draw-penalty {args.draw_penalty} "
            f"--actor-lr {args.actor_lr} --critic-lr {args.critic_lr} "
            f"--entropy-start {args.entropy_start} --entropy-end {args.entropy_end} "
            f"--warmup-updates {args.warmup_updates} --total-updates {args.total_updates} "
            f"--eval-every 25 --eval-seeds {args.eval_seeds} "
            "--eval-batch-size 16 --autosave-every 25"
        )
        bc_stage_v35 = (
            "bc_stage_u00000",
            (
                f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                f"{base_v35} --bc-only --save-bc-ckpt {BC_SHARED_CKPT}{ff_flag} "
                "--registry-dir /kaggle/working/m4_bc_stage"
            ),
        )
        return (
            bc_stage_v35,
            [
                (
                    "arm_b_fast",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--kl-bc-start 0.05 --kl-bc-end 0.0 --kl-bc-decay-end-update 50 "
                    f"{base_v35} --registry-dir /kaggle/working/m4_arm_b_fast",
                ),
                (
                    "arm_b_hold",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--kl-bc-start 0.05 --kl-bc-end 0.02 --kl-bc-decay-end-update 150 "
                    f"{base_v35} --registry-dir /kaggle/working/m4_arm_b_hold",
                ),
            ],
        )
    if args.mode == "dual-slot4":
        base_v36 = (
            f"--num-envs {args.num_envs} --rollout-steps {args.rollout_steps} "
            f"--gamma {args.gamma} --bc-steps 512 --bc-epochs 10 "
            "--bc-personalities 1 --bc-phase-id 2.0 --bc-ff-weight 1.0 "
            f"--draw-penalty {args.draw_penalty} "
            f"--actor-lr {args.actor_lr} --critic-lr {args.critic_lr} "
            f"--entropy-start {args.entropy_start} --entropy-end {args.entropy_end} "
            f"--warmup-updates {args.warmup_updates} --total-updates {args.total_updates} "
            f"--eval-every 25 --eval-seeds {args.eval_seeds} "
            "--eval-batch-size 16 --autosave-every 25"
        )
        bc_stage_v36 = (
            "bc_stage_u00000",
            (
                f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                f"{base_v36} --bc-only --save-bc-ckpt {BC_SHARED_CKPT}{ff_flag} "
                "--registry-dir /kaggle/working/m4_bc_stage"
            ),
        )
        return (
            bc_stage_v36,
            [
                (
                    "arm_s1_gentle",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--kl-bc-start 0.05 --kl-bc-end 0.0 --kl-bc-decay-end-update 120 "
                    f"--stuck-penalty-weight 0.0002 --stuck-penalty-cap 0.05 "
                    f"{base_v36} --registry-dir /kaggle/working/m4_arm_s1_gentle",
                ),
                (
                    "arm_s2_moderate",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--kl-bc-start 0.05 --kl-bc-end 0.0 --kl-bc-decay-end-update 120 "
                    f"--stuck-penalty-weight 0.0005 --stuck-penalty-cap 0.15 "
                    f"{base_v36} --registry-dir /kaggle/working/m4_arm_s2_moderate",
                ),
            ],
        )
    if args.mode == "dual-slot5":
        base_v37 = (
            f"--num-envs {args.num_envs} --rollout-steps {args.rollout_steps} "
            f"--gamma {args.gamma} --bc-steps 512 --bc-epochs 10 "
            "--bc-personalities 1 --bc-phase-id 2.0 --bc-ff-weight 1.0 "
            f"--draw-penalty {args.draw_penalty} "
            f"--actor-lr {args.actor_lr} --critic-lr {args.critic_lr} "
            f"--entropy-start {args.entropy_start} --entropy-end {args.entropy_end} "
            f"--warmup-updates {args.warmup_updates} --total-updates {args.total_updates} "
            f"--eval-every 25 --eval-seeds {args.eval_seeds} "
            "--eval-batch-size 16 --autosave-every 25"
        )
        bc_stage_v37 = (
            "bc_stage_u00000",
            (
                f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                f"{base_v37} --bc-only --save-bc-ckpt {BC_SHARED_CKPT}{ff_flag} "
                "--registry-dir /kaggle/working/m4_bc_stage"
            ),
        )
        return (
            bc_stage_v37,
            [
                (
                    "arm_s3_cap30",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--kl-bc-start 0.05 --kl-bc-end 0.0 --kl-bc-decay-end-update 120 "
                    f"--stuck-penalty-weight 0.0005 --stuck-penalty-cap 0.30 "
                    f"{base_v37} --registry-dir /kaggle/working/m4_arm_s3_cap30",
                ),
                (
                    "arm_s4_strong",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--kl-bc-start 0.05 --kl-bc-end 0.0 --kl-bc-decay-end-update 120 "
                    f"--stuck-penalty-weight 0.0010 --stuck-penalty-cap 0.30 "
                    f"{base_v37} --registry-dir /kaggle/working/m4_arm_s4_strong",
                ),
            ],
        )
    if args.mode == "dual-slot6":
        base_v38_common = (
            f"--num-envs {args.num_envs} --rollout-steps {args.rollout_steps} "
            f"--gamma {args.gamma} --bc-steps 512 --bc-epochs 10 "
            "--bc-personalities 1 --bc-phase-id 2.0 --bc-ff-weight 1.0 "
            f"--draw-penalty {args.draw_penalty} "
            f"--critic-lr {args.critic_lr} "
            f"--entropy-start {args.entropy_start} --entropy-end {args.entropy_end} "
            f"--total-updates {args.total_updates} "
            f"--eval-every 25 --eval-seeds {args.eval_seeds} "
            "--eval-batch-size 16 --autosave-every 25"
        )
        bc_stage_v38 = (
            "bc_stage_u00000",
            (
                f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                f"--actor-lr 0.0001 --warmup-updates 15 "
                f"{base_v38_common} --bc-only --save-bc-ckpt {BC_SHARED_CKPT}{ff_flag} "
                "--registry-dir /kaggle/working/m4_bc_stage"
            ),
        )
        return (
            bc_stage_v38,
            [
                (
                    "arm_w40",
                    f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--kl-bc-start 0.05 --kl-bc-end 0.0 --kl-bc-decay-end-update 120 "
                    f"--stuck-penalty-weight 0.0005 --stuck-penalty-cap 0.15 "
                    f"--warmup-updates 40 --actor-lr 0.0001 "
                    f"{base_v38_common} --registry-dir /kaggle/working/m4_arm_w40",
                ),
                (
                    "arm_lrhalf",
                    f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 42 --bc-seed 7001 "
                    f"--load-bc-ckpt {BC_SHARED_CKPT} --skip-u00000-eval{ff_flag} "
                    f"--kl-bc-start 0.05 --kl-bc-end 0.0 --kl-bc-decay-end-update 120 "
                    f"--stuck-penalty-weight 0.0005 --stuck-penalty-cap 0.15 "
                    f"--warmup-updates 15 --actor-lr 0.00005 "
                    f"{base_v38_common} --registry-dir /kaggle/working/m4_arm_lrhalf",
                ),
            ],
        )
    return (
        None,
        [
            (
                "train",
                (
                    f"python3 training/train_m4_kaggle.py --device cuda:0 "
                    f"{base_v3}{ff_flag} --registry-dir /kaggle/working/m4_registry"
                ),
            )
        ],
    )


def build_remote_script(args: argparse.Namespace) -> str:
    waves = _execution_waves(args)
    waves_json = json.dumps(waves)
    return f'''import json, os, pathlib, shutil, subprocess, sys, time

def run(cmd, cwd=None, env=None):
    print(f"\\n>>> {{cmd}}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, env=env)
    if r.returncode != 0:
        sys.exit(r.returncode)

t0 = time.perf_counter()
run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")

repo_dir = pathlib.Path("/kaggle/working/TankVex")
if repo_dir.exists():
    shutil.rmtree(repo_dir)
run("git clone --depth 1 {REPO_URL} /kaggle/working/TankVex")
run("git rev-parse --short HEAD", cwd=str(repo_dir))

env = os.environ.copy()
cargo_bin = str(pathlib.Path.home() / ".cargo" / "bin")
env["PATH"] = f"{{cargo_bin}}:{{env.get('PATH', '')}}"
if shutil.which("cargo", path=env["PATH"]) is None:
    run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", env=env)

run("cargo build --release -p tank_ffi", cwd=str(repo_dir), env=env)
run("python3 training/test_m3_parity.py", cwd=str(repo_dir), env=env)
run("python3 training/test_m4_smoke.py --require-live-ffi", cwd=str(repo_dir), env=env)

waves = json.loads({waves_json!r})
t_train = time.perf_counter()
arm_logs = []

for wi, wave in enumerate(waves, start=1):
    if len(wave) == 1:
        name, cmd = wave[0]
        log_p = pathlib.Path(f"/kaggle/working/{{name}}.log")
        print(f"\\n=== STAGE_W{{wi}} {{name}} ===", flush=True)
        print(f">>> [SINGLE {{name}}] {{cmd}}", flush=True)
        with open(log_p, "w", encoding="utf-8") as fh:
            r = subprocess.run(cmd, shell=True, cwd=str(repo_dir), env=env, stdout=fh, stderr=subprocess.STDOUT)
        txt = log_p.read_text(encoding="utf-8", errors="replace")
        print(txt[-2000:], flush=True)
        arm_logs.append((name, log_p))
        if r.returncode != 0:
            print(f"M4_FAIL_FAST_ABORT stage=W{{wi}}_{{name}} exit={{r.returncode}}", flush=True)
            sys.exit(r.returncode)
    else:
        procs = []
        print(f"\\n=== STAGE_W{{wi}} PARALLEL({{len(wave)}}) ===", flush=True)
        for name, cmd in wave:
            log_p = pathlib.Path(f"/kaggle/working/{{name}}.log")
            print(f">>> [PARALLEL {{name}}] {{cmd}}", flush=True)
            fh = open(log_p, "w", encoding="utf-8")
            p = subprocess.Popen(cmd, shell=True, cwd=str(repo_dir), env=env, stdout=fh, stderr=subprocess.STDOUT)
            procs.append((name, p, fh, log_p))
        rc_fail = 0
        for name, p, fh, log_p in procs:
            rc = p.wait()
            fh.close()
            print(f"\\n=== ARM {{name}} EXIT={{rc}} ===", flush=True)
            txt = log_p.read_text(encoding="utf-8", errors="replace")
            print(txt[-1500:], flush=True)
            arm_logs.append((name, log_p))
            if rc != 0:
                rc_fail = rc
        if rc_fail != 0:
            sys.exit(rc_fail)

train_s = time.perf_counter() - t_train
print(f"M4_KAGGLE_TRAIN_WALL_S={{train_s:.2f}} TOTAL_WALL_S={{time.perf_counter() - t0:.2f}}", flush=True)

# Compact end-of-log summary (anti-clipping: always fits inside final 8000 chars of Kaggle stdout)
print("\\n=== ALL_ARMS_M4_TRAJECTORY_SUMMARY ===", flush=True)
for name, log_p in arm_logs:
    print(f"--- ARM: {{name}} ---", flush=True)
    for line in log_p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("M4_BC_WARMSTART", "M4_BC_LOADED", "M4_TRAJ", "M4_FAIL_FAST_ABORT")):
            print(line, flush=True)

print("\\n=== COMPACT_FINAL_MANIFESTS ===", flush=True)
for reg_dir in sorted(pathlib.Path("/kaggle/working").glob("m4_*")):
    if not reg_dir.is_dir():
        continue
    manifests = sorted(reg_dir.glob("*/manifest.json"))
    if not manifests:
        continue
    last_m = json.loads(manifests[-1].read_text(encoding="utf-8"))
    gm = last_m.get("gauntlet_metrics", {{}})
    ba = last_m.get("behavior_audit", {{}})
    pg = last_m.get("promotion_gate", {{}})
    per_p = {{k: {{"wr": v.get("win_rate"), "d": v.get("draws"), "to": v.get("timeouts")}} for k, v in gm.get("per_personality", {{}}).items()}}
    compact = {{
        "arm_dir": reg_dir.name,
        "ckpt": last_m.get("checkpoint_id"),
        "agg_wr": gm.get("aggregate_win_rate"),
        "draw_rate": gm.get("draw_rate"),
        "avg_dur_s": gm.get("avg_duration_s"),
        "worst_p": pg.get("worst_personality"),
        "worst_p_wr": pg.get("worst_personality_win_rate"),
        "fire": ba.get("fire_utilization_rate"),
        "stuck": ba.get("stuck_step_rate"),
        "active_stuck": ba.get("active_stuck_step_rate"),
        "ammo0": ba.get("disabled_by_ammo_count"),
        "actor_mode": gm.get("eval_actor_mode"),
        "eval_det": gm.get("eval_deterministic"),
        "eval_ph": gm.get("eval_phase_id"),
        "eval_ff": gm.get("eval_ff_weight"),
        "per_p": per_p,
    }}
    print(json.dumps(compact, sort_keys=True), flush=True)
print("TANKVEX_M4_KAGGLE_DONE", flush=True)
'''


def push_kernel(
    auth: Tuple[str, str],
    title: str,
    slug: str,
    script_code: str,
    machine_shape: str = "Gpu",
) -> Dict[str, Any]:
    payload = {
        "newTitle": title,
        "slug": slug,
        "text": script_code,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "machineShape": machine_shape,
        "datasetDataSources": [],
        "competitionDataSources": [],
        "kernelDataSources": [],
    }
    res = kaggle_req("POST", "/kernels/push", auth, payload)
    if res.get("hasError") or res.get("error") or res.get("versionNumber") == 0:
        raise RuntimeError(f"Kaggle push rejected: {json.dumps(res)}")
    return res


def fetch_log(auth: Tuple[str, str], username: str, kernel_slug: str, include_stderr: bool = False) -> str:
    q = urllib.parse.urlencode({"userName": username, "kernelSlug": kernel_slug})
    out = kaggle_req("GET", f"/kernels/output?{q}", auth)
    raw_log = out.get("log", "")
    try:
        entries = json.loads(raw_log)
        if isinstance(entries, list):
            allowed = {"stdout", "stderr"} if include_stderr else {"stdout"}
            return "".join(e.get("data", "") for e in entries if e.get("stream_name") in allowed)
    except Exception:
        pass
    return str(raw_log)


def extract_live_telemetry_lines(log_text: str) -> List[str]:
    return [
        ln.strip()
        for ln in log_text.splitlines()
        if ln.strip().startswith(LIVE_PREFIXES)
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Push & live-poll TankVex M4 Kaggle GPU T4 x2 job from Termux (v3.2)")
    p.add_argument("--mode", choices=["smoke", "bc-ablation", "bc-v33", "dual-slot1", "dual-slot2", "dual-slot3", "dual-slot4", "dual-slot5", "dual-slot6", "train"], default="smoke")
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--bc-steps", type=int, default=512)
    p.add_argument("--bc-epochs", type=int, default=10)
    p.add_argument("--draw-penalty", type=float, default=0.30)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--entropy-start", type=float, default=0.01)
    p.add_argument("--entropy-end", type=float, default=0.003)
    p.add_argument("--warmup-updates", type=int, default=15)
    p.add_argument("--total-updates", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-seeds", type=int, default=8)
    p.add_argument("--no-fail-fast-gates", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--machine-shape", type=str, default="Gpu")
    args = p.parse_args()

    title_map = {
        "smoke": "TankVex M4 Smoke GPU",
        "bc-ablation": "TankVex M4 BC Ablation GPU",
        "bc-v33": "TankVex M4 BC v33 GPU",
        "dual-slot1": "TankVex M4 Dual Slot1 GPU",
        "dual-slot2": "TankVex M4 Dual Slot2 GPU",
        "dual-slot3": "TankVex M4 Dual Slot3 GPU",
        "dual-slot4": "TankVex M4 Dual Slot4 GPU",
        "dual-slot5": "TankVex M4 Dual Slot5 GPU",
        "dual-slot6": "TankVex M4 Dual Slot6 GPU",
        "train": "TankVex M4 Train GPU",
    }
    title = title_map[args.mode]
    kernel_slug = title.lower().replace(" ", "-")
    script_code = build_remote_script(args)

    if args.dry_run:
        print(f"DRY_RUN title={title!r} kernel_slug={kernel_slug!r} code_bytes={len(script_code)}")
        return

    auth = load_kaggle_auth()
    full_slug = f"{auth[0]}/{kernel_slug}"
    res = push_kernel(auth, title, full_slug, script_code, machine_shape=args.machine_shape)
    print(f"PUSHED {full_slug} v={res.get('versionNumber')} ref={res.get('ref')}", flush=True)

    time.sleep(5)
    poll_count = 0
    printed_telemetry = 0
    while True:
        poll_count += 1
        q = urllib.parse.urlencode({"userName": auth[0], "kernelSlug": kernel_slug})
        st = kaggle_req("GET", f"/kernels/status?{q}", auth)
        status = str(st.get("status", "unknown")).lower()
        msg = st.get("failureMessage") or ""
        print(f"[{time.strftime('%H:%M:%S')}] status={status} {msg}".strip(), flush=True)

        if status == "running" and poll_count % 2 == 0:
            try:
                live_txt = fetch_log(auth, auth[0], kernel_slug, include_stderr=False)
                lines = extract_live_telemetry_lines(live_txt)
                if len(lines) > printed_telemetry:
                    for ln in lines[printed_telemetry:]:
                        print(f"  [LIVE] {ln}", flush=True)
                    printed_telemetry = len(lines)
            except Exception:
                pass

        if status in {"complete", "error", "cancel_acknowledged"}:
            time.sleep(5)
            log_text = fetch_log(auth, auth[0], kernel_slug, include_stderr=(status != "complete"))
            print("\n=== KAGGLE STDOUT LOG ===")
            print(log_text[-8000:])
            sys.exit(0 if status == "complete" else 1)

        time.sleep(10)


if __name__ == "__main__":
    main()
