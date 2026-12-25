#!/usr/bin/env python3
"""Pure-Python stdlib Termux launcher & poller for TankVex M4 on Kaggle GPU T4 x2 (v3).

Modes (all 4 Re-Gate v3 arms share seed=42, bc_seed=7001, dp=0.30, bc=15ep for pure 1-to-1 isolation):
- smoke      : Fast benchmark re-smoke (mirrored BC + u00000 + MAPPO + Layer 0 telemetry + trajectory summary)
- dual-slot1 : Parallel T4 x2 (arm_a_v3_ctrl Control + arm_b_v3_klbc Baker VPT KL-to-BC 0.05->0.0)
- dual-slot2 : Parallel T4 x2 (arm_c_v3_critic Ortho+Unclipped VF + arm_d_v3_gradacc Pure full-batch grad_accum)
- train      : Custom single-GPU run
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
from typing import Any, Dict, List, Tuple

KAGGLE_API = "https://www.kaggle.com/api/v1"
REPO_URL = "https://github.com/iganramdani/TankVex.git"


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


def _arm_commands(args: argparse.Namespace) -> List[Tuple[str, str]]:
    if args.mode == "smoke":
        return [
            (
                "smoke",
                (
                    "python3 training/train_m4_kaggle.py --device cuda:0 "
                    "--num-envs 32 --rollout-steps 64 --gamma 0.997 "
                    "--bc-steps 64 --bc-epochs 2 --draw-penalty 0.30 "
                    "--actor-lr 0.0001 --critic-lr 0.0005 "
                    "--entropy-start 0.01 --entropy-end 0.003 "
                    "--warmup-updates 2 --total-updates 4 "
                    "--eval-every 4 --eval-seeds 2 --eval-batch-size 16 "
                    "--registry-dir /kaggle/working/m4_registry_smoke"
                ),
            )
        ]
    base_v3 = (
        f"--num-envs {args.num_envs} --rollout-steps {args.rollout_steps} "
        f"--gamma {args.gamma} --bc-steps {args.bc_steps} --bc-epochs {args.bc_epochs} "
        f"--draw-penalty {args.draw_penalty} "
        f"--actor-lr {args.actor_lr} --critic-lr {args.critic_lr} "
        f"--entropy-start {args.entropy_start} --entropy-end {args.entropy_end} "
        f"--warmup-updates {args.warmup_updates} --total-updates {args.total_updates} "
        f"--eval-every {args.eval_every} --eval-seeds {args.eval_seeds} "
        "--eval-batch-size 16 --autosave-every 25"
    )
    if args.mode == "dual-slot1":
        return [
            (
                "arm_a_v3_ctrl",
                f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                f"{base_v3} --registry-dir /kaggle/working/m4_arm_a_v3_ctrl",
            ),
            (
                "arm_b_v3_klbc",
                f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 42 --bc-seed 7001 "
                f"--kl-bc-start 0.05 --kl-bc-end 0.0 --kl-bc-decay-end-update 120 "
                f"{base_v3} --registry-dir /kaggle/working/m4_arm_b_v3_klbc",
            ),
        ]
    if args.mode == "dual-slot2":
        return [
            (
                "arm_c_v3_critic",
                f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                f"--value-clip-eps 0.0 --critic-ortho-init "
                f"{base_v3} --registry-dir /kaggle/working/m4_arm_c_v3_critic",
            ),
            (
                "arm_d_v3_gradacc",
                f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 42 --bc-seed 7001 "
                f"--grad-accum-full-batch "
                f"{base_v3} --registry-dir /kaggle/working/m4_arm_d_v3_gradacc",
            ),
        ]
    return [
        (
            "train",
            (
                f"python3 training/train_m4_kaggle.py --device cuda:0 "
                f"{base_v3} --registry-dir /kaggle/working/m4_registry"
            ),
        )
    ]


def build_remote_script(args: argparse.Namespace) -> str:
    arms = _arm_commands(args)
    arms_json = json.dumps(arms)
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
run("python3 training/test_m4_smoke.py", cwd=str(repo_dir), env=env)

arms = json.loads({arms_json!r})
t_train = time.perf_counter()
arm_logs = []
if len(arms) == 1:
    name, cmd = arms[0]
    log_p = pathlib.Path(f"/kaggle/working/{{name}}.log")
    with open(log_p, "w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, shell=True, cwd=str(repo_dir), env=env, stdout=fh, stderr=subprocess.STDOUT)
    txt = log_p.read_text(encoding="utf-8", errors="replace")
    print(txt[-2500:], flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)
    arm_logs.append((name, log_p))
else:
    procs = []
    for name, cmd in arms:
        log_p = pathlib.Path(f"/kaggle/working/{{name}}.log")
        print(f"\\n>>> [PARALLEL {{name}}] {{cmd}}", flush=True)
        fh = open(log_p, "w", encoding="utf-8")
        p = subprocess.Popen(cmd, shell=True, cwd=str(repo_dir), env=env, stdout=fh, stderr=subprocess.STDOUT)
        procs.append((name, p, fh, log_p))
    rc_fail = 0
    for name, p, fh, log_p in procs:
        rc = p.wait()
        fh.close()
        print(f"\\n=== ARM {{name}} EXIT={{rc}} ===", flush=True)
        txt = log_p.read_text(encoding="utf-8", errors="replace")
        print(txt[-1800:], flush=True)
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
        if line.startswith(("M4_BC_WARMSTART", "M4_TRAJ")):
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
        "ammo0": ba.get("disabled_by_ammo_count"),
        "per_p": per_p,
    }}
    print(json.dumps(compact, sort_keys=True), flush=True)
print("TANKVEX_M4_KAGGLE_DONE", flush=True)
'''


def push_kernel(auth: Tuple[str, str], title: str, slug: str, script_code: str) -> Dict[str, Any]:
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
        "machineShape": "Gpu",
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


def main() -> None:
    p = argparse.ArgumentParser(description="Push & poll TankVex M4 Kaggle GPU T4 x2 job from Termux")
    p.add_argument("--mode", choices=["smoke", "dual-slot1", "dual-slot2", "train"], default="smoke")
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--bc-steps", type=int, default=1536)
    p.add_argument("--bc-epochs", type=int, default=15)
    p.add_argument("--draw-penalty", type=float, default=0.30)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--entropy-start", type=float, default=0.01)
    p.add_argument("--entropy-end", type=float, default=0.003)
    p.add_argument("--warmup-updates", type=int, default=15)
    p.add_argument("--total-updates", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-seeds", type=int, default=8)
    p.add_argument("--ghost-timeout", type=int, default=10)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    title_map = {
        "smoke": "TankVex M4 Smoke GPU",
        "dual-slot1": "TankVex M4 Dual Slot1 GPU",
        "dual-slot2": "TankVex M4 Dual Slot2 GPU",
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
    res = push_kernel(auth, title, full_slug, script_code)
    print(f"PUSHED {full_slug} v={res.get('versionNumber')} ref={res.get('ref')}", flush=True)

    time.sleep(5)
    queued_since: float | None = None
    repushes = 0
    while True:
        q = urllib.parse.urlencode({"userName": auth[0], "kernelSlug": kernel_slug})
        st = kaggle_req("GET", f"/kernels/status?{q}", auth)
        status = str(st.get("status", "unknown")).lower()
        msg = st.get("failureMessage") or ""
        print(f"[{time.strftime('%H:%M:%S')}] status={status} {msg}".strip(), flush=True)

        if status == "queued":
            if queued_since is None:
                queued_since = time.monotonic()
            elif time.monotonic() - queued_since > args.ghost_timeout and repushes < 3:
                repushes += 1
                print(f"Ghost queue >{args.ghost_timeout}s -> auto-repush #{repushes}", flush=True)
                push_kernel(auth, title, full_slug, script_code)
                queued_since = time.monotonic()
        else:
            queued_since = None

        if status in {"complete", "error", "cancel_acknowledged"}:
            time.sleep(5)
            log_text = fetch_log(auth, auth[0], kernel_slug, include_stderr=(status != "complete"))
            print("\n=== KAGGLE STDOUT LOG ===")
            print(log_text[-8000:])
            sys.exit(0 if status == "complete" else 1)

        time.sleep(10)


if __name__ == "__main__":
    main()
