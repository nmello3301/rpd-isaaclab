"""Ablation evaluator for OctoVLA finetuned checkpoint on pick / push / pull tasks.

Runs tasks sequentially with multiple independent runs per task.
16 IsaacLab environments run in parallel; inference requests are dispatched
concurrently via a thread pool (one request per env per step).

Usage (from rpd_isaaclab/):
  python eval_octo.py [--config eval_octo.yaml] [--task push|pick|pull] [--headless]

--enable_cameras is injected automatically.
"""

import argparse
import sys

# Must be in sys.argv before scene_cfg.py is imported (reads at module level).
if "--enable_cameras" not in sys.argv:
    sys.argv.append("--enable_cameras")

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="eval_octo.yaml")
parser.add_argument("--task", default=None, choices=["push", "pick", "pull"])
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── post-sim-init imports ──────────────────────────────────────────────────────
import base64
import csv
import io
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
import yaml

import rpd_tasks  # noqa: F401 — registers gym envs
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

try:
    from PIL import Image as PILImage
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


# ── helpers ────────────────────────────────────────────────────────────────────

def _load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _encode_frame(rgb_tensor, quality: int) -> str:
    """(H, W, 3) uint8 tensor → base64 JPEG (or PNG fallback)."""
    frame = rgb_tensor.cpu().numpy()
    if _HAS_PIL:
        img = PILImage.fromarray(frame)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode()
    h, w, _ = frame.shape
    raw = b"".join(b"\x00" + frame[y].tobytes() for y in range(h))
    def _pack(d): return struct.pack(">I", len(d)) + d
    png = (b"\x89PNG\r\n\x1a\n"
           + _pack(b"IHDR" + struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + _pack(b"IDAT" + zlib.compress(raw))
           + _pack(b"IEND"))
    return base64.b64encode(png).decode()


def _query_single(server_url: str, b64: str, task_text: str,
                  unnorm: str, timeout: int) -> list:
    resp = requests.post(
        f"{server_url}/predict",
        json={"image_primary": b64, "task": task_text, "unnormalize_dataset": unnorm},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["actions"][0]


def _predict_batch(server_url: str, frames_b64: list, task_text: str,
                   unnorm: str, timeout: int) -> list:
    """Fire one /predict per env concurrently. Returns None for any failed env."""
    results = [None] * len(frames_b64)

    def _call(idx: int, b64: str):
        try:
            return idx, _query_single(server_url, b64, task_text, unnorm, timeout)
        except Exception:
            return idx, None

    with ThreadPoolExecutor(max_workers=len(frames_b64)) as pool:
        futures = [pool.submit(_call, i, b64) for i, b64 in enumerate(frames_b64)]
        for f in futures:
            idx, action = f.result()
            results[idx] = action

    return results


def _build_action_tensor(octo_actions: list, scale_xyz: float,
                         scale_rot: float, device: str) -> torch.Tensor:
    """List of N 7D octo actions (or None) → (N, 7) tensor. None → zero action."""
    rows = []
    for oa in octo_actions:
        if oa is None:
            rows.append(torch.zeros(7))
        else:
            xyz = torch.tensor(oa[:3], dtype=torch.float32) * scale_xyz
            rot = torch.tensor(oa[3:6], dtype=torch.float32) * scale_rot
            g = torch.tensor([1.0 if oa[6] > 0.5 else -1.0], dtype=torch.float32)
            rows.append(torch.cat([xyz, rot, g]))
    return torch.stack(rows).to(device)


# ── per-run collection ─────────────────────────────────────────────────────────

def _collect_run(run_idx: int, task_name: str, task_cfg: dict,
                 eval_cfg: dict, server_url: str, env) -> tuple:
    """
    Collect episodes_per_run completed episodes across all envs.
    Returns (n_successes, n_episodes, list[record_dict]).
    """
    num_envs = env.num_envs
    episodes_per_run = task_cfg["episodes_per_run"]
    task_text = task_cfg["task_text"]
    unnorm = task_cfg["unnormalize_dataset"]
    scale_xyz = task_cfg.get("action_scale_xyz", 1.0)
    scale_rot = task_cfg.get("action_scale_rot", 1.0)
    success_threshold = eval_cfg.get("success_reward_threshold", 100.0)
    req_timeout = eval_cfg.get("request_timeout_s", 10)
    jpeg_quality = eval_cfg.get("jpeg_quality", 85)
    log_interval = eval_cfg.get("log_interval", 100)

    total_episodes = 0
    total_successes = 0
    records = []

    # timing accumulators (seconds)
    t_encode = t_infer = t_sim = 0.0
    timing_steps = 0

    print(f"\n  Run {run_idx + 1}  |  target {episodes_per_run} ep  |  {num_envs} envs")

    while total_episodes < episodes_per_run and simulation_app.is_running():
        t0 = time.perf_counter()
        rgb = env.scene["camera"].data.output["rgb"]  # (N, 256, 256, 3) uint8
        frames_b64 = [_encode_frame(rgb[i], jpeg_quality) for i in range(num_envs)]
        t1 = time.perf_counter()

        octo_actions = _predict_batch(server_url, frames_b64, task_text, unnorm, req_timeout)
        t2 = time.perf_counter()

        actions = _build_action_tensor(octo_actions, scale_xyz, scale_rot, env.device)
        _, rewards, terminated, truncated, _ = env.step(actions)
        t3 = time.perf_counter()

        t_encode += t1 - t0
        t_infer  += t2 - t1
        t_sim    += t3 - t2
        timing_steps += 1

        for i in range(num_envs):
            if total_episodes >= episodes_per_run:
                break
            if terminated[i].item() or truncated[i].item():
                success = terminated[i].item() and rewards[i].item() >= success_threshold
                total_episodes += 1
                if success:
                    total_successes += 1
                records.append({
                    "task": task_name,
                    "run": run_idx + 1,
                    "episode": total_episodes,
                    "success": int(success),
                })
                if total_episodes % log_interval == 0:
                    rate = total_successes / total_episodes * 100
                    step_ms  = (t_encode + t_infer + t_sim) / timing_steps * 1000
                    infer_ms = t_infer / timing_steps * 1000
                    enc_ms   = t_encode / timing_steps * 1000
                    sim_ms   = t_sim / timing_steps * 1000
                    ctrl_hz  = 1000.0 / step_ms if step_ms > 0 else 0.0
                    print(f"    ep {total_episodes:5d}/{episodes_per_run}"
                          f"  {total_successes}/{total_episodes} ({rate:.1f}%)"
                          f"  |  step {step_ms:5.0f}ms"
                          f"  [enc {enc_ms:.0f}  infer {infer_ms:.0f}  sim {sim_ms:.0f}]"
                          f"  → {ctrl_hz:.2f} Hz")

    rate = total_successes / total_episodes * 100 if total_episodes > 0 else 0.0
    print(f"  Run {run_idx + 1} done  →  {total_successes}/{total_episodes} = {rate:.1f}%")
    return total_successes, total_episodes, records


# ── per-task driver ────────────────────────────────────────────────────────────

def run_task(task_name: str, task_cfg: dict, eval_cfg: dict,
             server_url: str) -> dict:
    num_runs = task_cfg.get("num_runs", 1)
    num_envs = eval_cfg.get("num_envs", 16)
    env_id = task_cfg["env_id"]
    eps = task_cfg["episodes_per_run"]

    print(f"\n{'='*64}")
    print(f"  TASK : {task_name.upper()}")
    print(f"  runs : {num_runs} × {eps} episodes  |  {num_envs} parallel envs")
    print(f"  env  : {env_id}")
    print(f"  text : {task_cfg['task_text']!r}")
    print(f"  unnorm: {task_cfg['unnormalize_dataset']}")
    print(f"{'='*64}")

    env_cfg = parse_env_cfg(env_id, num_envs=num_envs)
    env = ManagerBasedRLEnv(cfg=env_cfg)

    warmup = eval_cfg.get("warmup_steps", 2)
    zero = torch.zeros(env.action_space.shape, device=env.device)
    env.reset()
    for _ in range(warmup):
        env.step(zero)

    run_results = []
    all_records = []

    for run_idx in range(num_runs):
        n_suc, n_ep, records = _collect_run(
            run_idx, task_name, task_cfg, eval_cfg, server_url, env
        )
        rate = n_suc / n_ep * 100 if n_ep > 0 else 0.0
        run_results.append({"run": run_idx + 1, "successes": n_suc, "total": n_ep, "rate": rate})
        all_records.extend(records)

    env.close()

    rates = [r["rate"] for r in run_results]
    mean_rate = sum(rates) / len(rates)

    print(f"\n  {task_name.upper()} summary:")
    for r in run_results:
        print(f"    run {r['run']}: {r['successes']:>4}/{r['total']:<5} = {r['rate']:5.1f}%")
    if num_runs > 1:
        print(f"    mean:          {' ':>10}  {mean_rate:5.1f}%")

    return {"task": task_name, "runs": run_results, "mean_rate": mean_rate, "records": all_records}


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    script_dir = Path(__file__).parent
    cfg = _load_config(str(script_dir / args_cli.config))

    server_url = cfg["server"]["url"].rstrip("/")
    eval_cfg = cfg["eval"]

    if cfg["server"].get("load_checkpoint", False):
        print("[warn] load_checkpoint=true but hot-swap is disabled (causes server crash).")
        print("[warn] Launch docker with -e OCTO_CHECKPOINT=... instead.")

    task_order = ["push", "pick", "pull"]
    if args_cli.task:
        task_order = [args_cli.task]

    all_results = []
    all_records = []

    for name in task_order:
        task_cfg = cfg["tasks"].get(name, {})
        if not task_cfg.get("enabled", False):
            print(f"\n[skip] {name} disabled in config")
            continue
        result = run_task(name, task_cfg, eval_cfg, server_url)
        all_results.append(result)
        all_records.extend(result["records"])

    # ── final summary table ────────────────────────────────────────────────────
    if all_results:
        print(f"\n{'='*52}")
        print(f"  {'TASK':<8}  {'RUN':>3}  {'SUCCESSES':>12}  {'RATE':>7}")
        print(f"  {'-'*8}  {'-'*3}  {'-'*12}  {'-'*7}")
        for t in all_results:
            for r in t["runs"]:
                tag = f"  {t['task']:<8}  {r['run']:>3}  {r['successes']:>4}/{r['total']:<7}  {r['rate']:>6.1f}%"
                print(tag)
            if len(t["runs"]) > 1:
                print(f"  {'':8}  {'avg':>3}  {'':>12}  {t['mean_rate']:>6.1f}%")
        print(f"{'='*52}")

    # ── write CSV ──────────────────────────────────────────────────────────────
    csv_path = script_dir / eval_cfg.get("results_csv", "eval_octo_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "run", "episode", "success"])
        writer.writeheader()
        writer.writerows(all_records)
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
    sys.exit(0)
