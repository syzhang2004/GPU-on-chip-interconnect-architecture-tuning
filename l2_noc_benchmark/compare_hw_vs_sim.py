#!/usr/bin/env python3
"""Compare Real H100 (vast.ai) vs FlashGPU-Sim (le2mon) L2 & NoC bandwidth sweeps."""

import argparse
import json
import statistics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hw", required=True, help="Path to hw_results.json")
    ap.add_argument("--sim", required=True, help="Path to sim_results.json")
    args = ap.parse_args()

    hw_doc = json.load(open(args.hw, encoding="utf-8"))
    sim_doc = json.load(open(args.sim, encoding="utf-8"))

    hw_map = {r["case"]: r["bw_tbps"] for r in hw_doc.get("results_16mib", [])}
    sim_rows = sim_doc.get("results", [])

    freqs = sorted(
        {(r["icnt_mhz"], r["l2_mhz"], r["freq_tag"]) for r in sim_rows},
        reverse=True,
    )
    cases = [c for c in hw_map if any(r["case"] == c for r in sim_rows)]

    dev = hw_doc.get("device", {})
    clk = hw_doc.get("clock", {})
    print(
        f"Real H100: {dev.get('name')} | SMs={dev.get('sm_count')} | "
        f"L2={dev.get('l2_bytes', 0) / (1024 * 1024):.1f} MiB | "
        f"Measured SM={clk.get('est_sm_mhz', 0):.1f} MHz"
    )
    print()

    header = f"{'Case':20s} | {'Real H100':10s}"
    for ic, l2, _ in freqs:
        header += f" | {ic}:{l2} (err%)"
    print(header)
    print("-" * len(header))

    sim_lookup = {(r["case"], r["freq_tag"]): r for r in sim_rows}
    freq_abs_errs = {ft: [] for _, _, ft in freqs}

    for c in cases:
        hw_bw = hw_map[c]
        line = f"{c:20s} | {hw_bw:6.2f} TB/s"
        for ic, l2, ft in freqs:
            r = sim_lookup.get((c, ft))
            if r and r.get("ok"):
                sbw = r.get("nolaunch_bw_tbps") or r["bench_bw_tbps"]
                err = (sbw - hw_bw) / hw_bw * 100.0 if hw_bw > 0 else 0.0
                freq_abs_errs[ft].append(abs(err))
                line += f" | {sbw:5.2f} ({err:+5.1f}%)"
            else:
                line += f" | {'N/A':>14s}"
        print(line)

    print("-" * len(header))
    summary = f"{'Mean Abs Error (MAPE)':20s} | {'(baseline)':10s}"
    for ic, l2, ft in freqs:
        errs = freq_abs_errs[ft]
        mape = statistics.mean(errs) if errs else float("nan")
        summary += f" | {mape:11.2f}%  "
    print(summary)


if __name__ == "__main__":
    main()
