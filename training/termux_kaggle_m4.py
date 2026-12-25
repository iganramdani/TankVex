#!/usr/bin/env python3
"""Pure-Python stdlib Termux launcher & poller for TankVex M4 on Kaggle GPU T4 x2.

Modes:
- smoke      : Fast benchmark re-smoke (BC + MAPPO + batched gauntlet)
- dual-slot1 : Parallel T4 x2 Dual-Arm (Arm A cuda:0 seed=42 + Arm B cuda:1 seed=137, BC + draw_penalty=0.35)
- dual-slot2 : Parallel T4 x2 Dual-Arm (Arm C cuda:0 draw_penalty=0.50 + Arm D cuda:1 bc_epochs=25 lr=2e-4)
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
                    "--num-envs 32 --rollout-steps 64 --bc-steps 32 --bc-epochs 2 "
                    "--draw-penalty 0.35 --warmup-updates 2 --total-updates 4 "
                    "--eval-every 4 --eval-seeds 2 --eval-batch-size 16 "
                    "--registry-dir /kaggle/working/m4_registry_smoke"
                ),
            )
        ]
    if args.mode == "dual-slot1":
        common = (
            f"--num-envs {args.num_envs} --rollout-steps {args.rollout_steps} "
            f"--bc-steps {args.bc_steps} --bc-epochs {args.bc_epochs} "
            f"--draw-penalty {args.draw_penalty} "
            f"--warmup-updates {args.warmup_updates} --total-updates {args.total_updates} "
            f"--eval-every {args.eval_every} --eval-seeds {args.eval_seeds} "
            "--eval-batch-size 16 --autosave-every 25"
        )
        return [
            (
                "arm_a_s42",
                f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 42 --bc-seed 7001 "
                f"{common} --registry-dir /kaggle/working/m4_arm_a_s42",
            ),
            (
                "arm_b_s137",
                f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 137 --bc-seed 7002 "
                f"{common} --registry-dir /kaggle/working/m4_arm_b_s137",
            ),
        ]
    if args.mode == "dual-slot2":
        common = (
            f"--num-envs {args.num_envs} --rollout-steps {args.rollout_steps} "
            f"--bc-steps {args.bc_steps} "
            f"--warmup-updates {args.warmup_updates} --total-updates {args.total_updates} "
            f"--eval-every {args.eval_every} --eval-seeds {args.eval_seeds} "
            "--eval-batch-size 16 --autosave-every 25"
        )
        return [
            (
                "arm_c_dp50",
                f"python3 training/train_m4_kaggle.py --device cuda:0 --seed 2026 --bc-seed 7003 "
                f"--bc-epochs {args.bc_epochs} --draw-penalty 0.50 "
                f"{common} --registry-dir /kaggle/working/m4_arm_c_dp50",
            ),
            (
                "arm_d_bc25_lr2e4",
                f"python3 training/train_m4_kaggle.py --device cuda:1 --seed 777 --bc-seed 7004 "
                f"--bc-epochs 25 --draw-penalty {args.draw_penalty} "
                "--actor-lr 0.0002 --critic-lr 0.0004 "
                f"{common} --registry-dir /kaggle/working/m4_arm_d_bc25_lr2e4",
            ),
        ]
    return [
        (
            "train",
            (
                f"python3 training/train_m4_kaggle.py --device cuda:0 "
                f"--num-envs {args.num_envs} --rollout-steps {args.rollout_steps} "
                f"--bc-steps {args.bc_steps} --bc-epochs {args.bc_epochs} "
                f"--draw-penalty {args.draw_penalty} "
                f"--warmup-updates {args.warmup_updates} --total-updates {args.total_updates} "
                f"--eval-every {args.eval_every} --eval-seeds {args.eval_seeds} "
                "--eval-batch-size 16 --autosave-every 25 "
                "--registry-dir /kaggle/working/m4_registry"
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
if len(arms) == 1:
    run(arms[0][1], cwd=str(repo_dir), env=env)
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
        print(txt[-4000:], flush=True)
        if rc != 0:
            rc_fail = rc
    if rc_fail != 0:
        sys.exit(rc_fail)

train_s = time.perf_counter() - t_train
print(f"M4_KAGGLE_TRAIN_WALL_S={{train_s:.2f}} TOTAL_WALL_S={{time.perf_counter() - t0:.2f}}", flush=True)

for p in sorted(pathlib.Path("/kaggle/working").glob("m4_*/**/manifest.json")):
    print(f"=== MANIFEST: {{p}} ===", flush=True)
    print(p.read_text(encoding="utf-8"), flush=True)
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
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--bc-steps", type=int, default=512)
    p.add_argument("--bc-epochs", type=int, default=15)
    p.add_argument("--draw-penalty", type=float, default=0.35)
    p.add_argument("--warmup-updates", type=int, default=5)
    p.add_argument("--total-updates", type=int, default=300)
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
