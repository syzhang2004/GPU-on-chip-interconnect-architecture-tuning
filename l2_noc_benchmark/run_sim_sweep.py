#!/usr/bin/env python3
"""Launch & collect FlashGPU-Sim L2/NoC bandwidth sweep on le2mon server.

Follows lemon-sim-runner conventions:
  - Per-task isolated working directories (own gpgpusim.config / icnt / rules)
  - OMP_NUM_THREADS=8 per simulator task, parallel queue in detached tmux
  - Full source <sim_root>/setup_environment before launching binary
  - Parses both BENCH_JSON and FlashGPU-Sim internal L2/NoC counters

Usage on le2mon:
  1) Build simulator binary once:
       ./build.sh sim
  2) Launch sweep in detached tmux:
       python3 run_sim_sweep.py --launch --sim-root /home/zhangshuyi/FlashGPU_2GPU_HBM_Calibrated
  3) Check status / parse results:
       python3 run_sim_sweep.py --collect --run-root <run_root>
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

DEFAULT_SIM_ROOT = "/home/zhangshuyi/FlashGPU_2GPU_HBM_Calibrated"
DEFAULT_CASES = [
    "l2_ldg_read",
    "l2_ldg_write",
    "l2_ldg_rw",
    "l2_cpasync_read",
    "l2_tma_read",
    "l2_tma_reuse",
    "noc_broadcast_read",
    "noc_strided_read",
]
# (tag, icnt_mhz, l2_mhz)
DEFAULT_FREQS = [
    ("3660_3660", 3660, 3660),
    ("3660_3020", 3660, 3020),
    ("3300_3020", 3300, 3020),
    ("3000_3000", 3000, 3000),
    ("2800_2800", 2800, 2800),
    ("1980_1980", 1980, 1980),
]


def patch_config(src_cfg: str, dst_cfg: str, icnt_mhz: int, l2_mhz: int) -> None:
    txt = open(src_cfg, encoding="utf-8").read()
    new_clk = f"-gpgpu_clock_domains 1980:{icnt_mhz}:{l2_mhz}:2619"
    txt, n = re.subn(r"^-gpgpu_clock_domains\s+.*$", new_clk, txt, flags=re.M)
    assert n >= 1, f"Failed to patch -gpgpu_clock_domains in {src_cfg}"
    # Ensure memcpy does not artificially warm L2; our warmup launch does!
    txt, _ = re.subn(
        r"^-gpgpu_perf_sim_memcpy\s+.*$",
        "-gpgpu_perf_sim_memcpy 0",
        txt,
        flags=re.M,
    )
    with open(dst_cfg, "w", encoding="utf-8") as f:
        f.write(txt)


def prepare_and_launch(args: argparse.Namespace) -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    bin_path = os.path.join(script_dir, "l2_noc_bench_sim")
    dump_path = os.path.join(script_dir, "l2_noc_bench_sim.cuobjdump")
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"Missing {bin_path}; run './build.sh sim' first.")

    cfg_dir = os.path.join(args.sim_root, "configs", "SM90_H100")
    run_root = os.path.abspath(args.run_root)
    os.makedirs(os.path.join(run_root, "runs"), exist_ok=True)

    cases = args.cases.split(",") if args.cases else DEFAULT_CASES
    freqs = []
    if args.freqs:
        for item in args.freqs.split(","):
            ic, l2 = item.split(":")
            freqs.append((f"{ic}_{l2}", int(ic), int(l2)))
    else:
        freqs = DEFAULT_FREQS

    tasks = []
    for ftag, icnt_mhz, l2_mhz in freqs:
        for case in cases:
            tname = f"{case}__{ftag}"
            cwd = os.path.join(run_root, "runs", tname)
            os.makedirs(cwd, exist_ok=True)
            patch_config(
                os.path.join(cfg_dir, "gpgpusim.config"),
                os.path.join(cwd, "gpgpusim.config"),
                icnt_mhz,
                l2_mhz,
            )
            for fname in ("config_ampere_islip.icnt", "sass_primary_hints.rules"):
                src = os.path.join(cfg_dir, fname)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(cwd, fname))
            # Symlink cuobjdump for fast PTX/SASS loading
            dst_dump = os.path.join(cwd, "l2_noc_bench_sim.cuobjdump")
            if not os.path.exists(dst_dump) and os.path.exists(dump_path):
                os.symlink(dump_path, dst_dump)

            cmd = (
                f"export CUDA_INSTALL_PATH=/usr/local/cuda "
                f"&& export CUOBJDUMP_SIM_FILE={dst_dump} "
                f"&& source {args.sim_root}/setup_environment >/dev/null "
                f"&& {bin_path} --mode sim --case {case} --buf-mib {args.buf_mib} "
                f"--warmup 1 --repeats 1"
            )
            tasks.append({"name": tname, "cwd": cwd, "cmd": cmd, "timeout_sec": 0})

    tasks_json = os.path.join(run_root, "tasks.json")
    with open(tasks_json, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)

    # Write embedded self-contained parallel queue runner (OMP_NUM_THREADS=8)
    runner_py = os.path.join(run_root, "sim_queue.py")
    with open(runner_py, "w", encoding="utf-8") as f:
        f.write(QUEUE_RUNNER_SRC)

    status_json = os.path.join(run_root, "status.json")
    check_sh = os.path.join(run_root, "check_status.sh")
    with open(check_sh, "w", encoding="utf-8") as f:
        f.write(f"#!/usr/bin/env bash\npython3 {runner_py} --status {status_json}\n")
    os.chmod(check_sh, 0o755)

    session = args.session or f"sim_l2noc_{time.strftime('%Y%m%d_%H%M')}"
    launch_cmd = (
        f"python3 {runner_py} --tasks {tasks_json} --status-file {status_json} "
        f"--threads-per-task {args.threads} --max-parallel {args.max_parallel} "
        f"2>&1 | tee {os.path.join(run_root, 'runner.log')}"
    )
    subprocess.run(["tmux", "new-session", "-d", "-s", session, launch_cmd], check=True)
    print(f"LAUNCHED tmux session: {session}")
    print(f"Tasks: {len(tasks)} | threads/task={args.threads} | max_parallel={args.max_parallel}")
    print(f"Check progress: {check_sh}")
    print(f"Collect results: python3 {os.path.abspath(__file__)} --collect --run-root {run_root}")


def collect_results(args: argparse.Namespace) -> None:
    run_root = os.path.abspath(args.run_root)
    rows = []
    for log_path in sorted(glob.glob(os.path.join(run_root, "runs", "*", "run.log"))):
        tname = os.path.basename(os.path.dirname(log_path))
        parts = tname.split("__")
        case = parts[0]
        ftag = parts[1] if len(parts) > 1 else "unknown"
        icnt_mhz, l2_mhz = (int(x) for x in ftag.split("_")) if "_" in ftag else (0, 0)

        txt = open(log_path, encoding="utf-8", errors="ignore").read()
        bench = None
        for ln in txt.splitlines():
            if ln.startswith("BENCH_JSON:"):
                bench = json.loads(ln.split("BENCH_JSON:", 1)[1])

        # Capture the LAST kernel (the timed launch, after warmup launch #1)
        sim_cycs = [int(x) for x in re.findall(r"gpu_sim_cycle = (\d+)", txt)]
        l2_accs = [int(x) for x in re.findall(r"L2_total_cache_accesses = (\d+)", txt)]
        l2_miss = [int(x) for x in re.findall(r"L2_total_cache_misses = (\d+)", txt)]
        l2_mrate = [float(x) for x in re.findall(r"L2_total_cache_miss_rate = ([0-9.]+)", txt)]
        req_in = [float(x) for x in re.findall(r"Req_Network_injected_packets_num = (\d+)", txt)]
        rep_in = [float(x) for x in re.findall(r"Reply_Network_injected_packets_num = (\d+)", txt)]

        k_cyc = sim_cycs[-1] if sim_cycs else 0
        # Delta L2 accesses for the timed launch (totals are cumulative in GPGPU-Sim)
        if len(l2_accs) >= 2:
            d_acc = l2_accs[-1] - l2_accs[-2]
            d_miss = l2_miss[-1] - l2_miss[-2]
        elif l2_accs:
            d_acc = l2_accs[-1]
            d_miss = l2_miss[-1]
        else:
            d_acc, d_miss = 0, 0

        k_us = k_cyc / 1980.0 if k_cyc > 0 else 0.0
        k_us_nolaunch = max(0.01, (k_cyc - 1858) / 1980.0) if k_cyc > 1858 else k_us
        sim_l2_tbps = (d_acc * 32.0) / (k_us_nolaunch * 1e6) if k_us_nolaunch > 0 else 0.0
        nolaunch_bw_tbps = (
            (bench["total_bytes"] / (k_us_nolaunch * 1e-6)) / 1e12
            if bench and k_us_nolaunch > 0
            else 0.0
        )
        rows.append(
            {
                "task": tname,
                "case": case,
                "freq_tag": ftag,
                "icnt_mhz": icnt_mhz,
                "l2_mhz": l2_mhz,
                "bench_bw_tbps": bench["bw_tbps"] if bench else 0.0,
                "nolaunch_bw_tbps": round(nolaunch_bw_tbps, 4),
                "bench_median_ms": bench["median_ms"] if bench else 0.0,
                "total_bytes": bench["total_bytes"] if bench else 0.0,
                "timed_cycles": k_cyc,
                "timed_us_1980mhz": round(k_us, 4),
                "timed_l2_accesses": d_acc,
                "timed_l2_misses": d_miss,
                "timed_l2_miss_pct": round(100.0 * d_miss / max(1, d_acc), 3),
                "sim_counter_l2_tbps": round(sim_l2_tbps, 4),
                "req_packets_cum": req_in[-1] if req_in else 0,
                "rep_packets_cum": rep_in[-1] if rep_in else 0,
                "ok": bench is not None and k_cyc > 0,
            }
        )

    out_json = os.path.join(run_root, "sim_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"results": rows}, f, indent=2)

    print(f"\n=== FLASHGPU-SIM SWEEP SUMMARY ({len(rows)} tasks) ===")
    print(
        f"{'Case':20s} | {'ICNT:L2':9s} | {'Cycles':8s} | {'Raw TB/s':8s} | "
        f"{'NoLch TB/s':10s} | {'L2Ctr TB/s':10s} | {'Miss%':6s}"
    )
    print("-" * 86)
    for r in rows:
        print(
            f"{r['case']:20s} | {r['icnt_mhz']:4d}:{r['l2_mhz']:4d} | "
            f"{r['timed_cycles']:8d} | {r['bench_bw_tbps']:8.3f} | "
            f"{r['nolaunch_bw_tbps']:10.3f} | "
            f"{r['sim_counter_l2_tbps']:10.3f} | {r['timed_l2_miss_pct']:5.2f}%"
        )
    print(f"\nSaved: {out_json}")


QUEUE_RUNNER_SRC = r'''#!/usr/bin/env python3
import argparse, json, os, subprocess, sys, time

def write_status(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks")
    p.add_argument("--status-file")
    p.add_argument("--status")
    p.add_argument("--threads-per-task", type=int, default=8)
    p.add_argument("--max-parallel", type=int, default=10)
    a = p.parse_args()

    if a.status:
        st = json.load(open(a.status))
        counts = {}
        for t in st["tasks"]:
            counts[t["state"]] = counts.get(t["state"], 0) + 1
        print("SUMMARY:", counts)
        for t in st["tasks"]:
            print(f"  {t['name']:32s} {t['state']:8s} rc={t.get('rc')} elapsed={t.get('elapsed_s',0):.1f}s")
        return

    tasks = json.load(open(a.tasks))
    state = {"tasks": [{"name": t["name"], "state": "queued", "rc": None, "elapsed_s": 0.0} for t in tasks]}
    write_status(a.status_file, state)

    queue = list(enumerate(tasks))
    running = []

    while queue or running:
        while queue and len(running) < a.max_parallel:
            idx, t = queue.pop(0)
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(a.threads_per_task)
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            logf = open(os.path.join(t["cwd"], "run.log"), "w", encoding="utf-8")
            proc = subprocess.Popen(["bash", "-lc", t["cmd"]], cwd=t["cwd"], env=env, stdout=logf, stderr=subprocess.STDOUT)
            state["tasks"][idx]["state"] = "running"
            running.append((idx, t, proc, logf, time.time()))
            write_status(a.status_file, state)

        still = []
        for idx, t, proc, logf, t0 in running:
            rc = proc.poll()
            if rc is None:
                state["tasks"][idx]["elapsed_s"] = time.time() - t0
                still.append((idx, t, proc, logf, t0))
            else:
                logf.close()
                state["tasks"][idx]["rc"] = rc
                state["tasks"][idx]["elapsed_s"] = time.time() - t0
                state["tasks"][idx]["state"] = "done" if rc == 0 else "failed"
                write_status(a.status_file, state)
        running = still
        if running:
            time.sleep(1.0)

    print("ALL TASKS FINISHED")

if __name__ == "__main__":
    main()
'''


def main() -> None:
    ap = argparse.ArgumentParser(description="FlashGPU-Sim L2/NoC bandwidth sweep runner")
    ap.add_argument("--launch", action="store_true", help="Prepare and launch tmux sweep")
    ap.add_argument("--collect", action="store_true", help="Parse run logs into sim_results.json")
    ap.add_argument("--sim-root", default=DEFAULT_SIM_ROOT)
    ap.add_argument("--run-root", default="./sim_l2noc_runs")
    ap.add_argument("--cases", default="", help="Comma-separated cases (default: all 7)")
    ap.add_argument("--freqs", default="", help="Comma-separated icnt:l2 pairs (default: 6 presets)")
    ap.add_argument("--buf-mib", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-parallel", type=int, default=10)
    ap.add_argument("--session", default="")
    args = ap.parse_args()

    if args.launch:
        prepare_and_launch(args)
    elif args.collect:
        collect_results(args)
    else:
        ap.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
