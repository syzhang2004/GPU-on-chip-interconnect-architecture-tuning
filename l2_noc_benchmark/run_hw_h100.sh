#!/usr/bin/env bash
# One-command real H100 measurement runner (for vast.ai H100 instance).
# Runs in ~15-40 seconds, saves hardware metadata, microbenchmark JSON, and
# optional Nsight Compute (ncu) L2/NoC silicon hardware counters.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/results_hw_h100}"
mkdir -p "${OUT_DIR}"

cd "${SCRIPT_DIR}"
echo "=== [1/4] Collecting H100 Hardware Metadata ==="
{
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  nvidia-smi
  echo "--- Detailed Query ---"
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.limit,driver_version --format=csv || true
  nvcc --version || true
} | tee "${OUT_DIR}/hw_info.txt"

echo "=== [2/4] Building l2_noc_bench_hw (sm_90a) ==="
bash "${SCRIPT_DIR}/build.sh" hw

echo "=== [3/4] Running Full L2 & NoC Bandwidth Suite (16 MiB L2-resident) ==="
./l2_noc_bench_hw --mode hw --case all --buf-mib 16 --warmup 2 --repeats 15 \
  | tee "${OUT_DIR}/raw_bench.log"

# Also run a 32 MiB sweep for l2_ldg_read & l2_tma_read to confirm flat L2 plateau
echo "=== [3b/4] Confirming 32 MiB L2 Plateau (LDG + TMA + CP.ASYNC) ==="
for c in l2_ldg_read l2_cpasync_read l2_tma_read; do
  ./l2_noc_bench_hw --mode hw --case "${c}" --buf-mib 32 --warmup 2 --repeats 11
done | tee "${OUT_DIR}/raw_bench_32mib.log"

echo "=== [4/4] Checking Optional Nsight Compute (ncu) Hardware Counters ==="
if command -v ncu >/dev/null 2>&1; then
  NCU_METRICS="lts__t_bytes.sum.per_second,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,lts__t_sector_hit_rate.pct,l1tex__m_xbar2l1tex_read_bytes.sum.per_second,l1tex__m_l1tex2xbar_write_bytes.sum.per_second,dram__bytes.sum.per_second"
  echo "[ncu] Found $(command -v ncu); probing permissions on l2_tma_read..."
  if ncu --metrics "${NCU_METRICS}" --launch-skip 2 --launch-count 1 --csv \
       ./l2_noc_bench_hw --mode hw --case l2_tma_read --buf-mib 16 --warmup 2 --repeats 1 \
       > "${OUT_DIR}/ncu_tma.csv" 2> "${OUT_DIR}/ncu_stderr.log"; then
    echo "[ncu] SUCCESS! Collecting silicon L2/XBAR counters for all core kernels..."
    for c in l2_ldg_read l2_ldg_write l2_ldg_rw l2_cpasync_read l2_tma_read noc_broadcast_read noc_strided_read; do
      ncu --metrics "${NCU_METRICS}" --launch-skip 2 --launch-count 1 --csv \
        ./l2_noc_bench_hw --mode hw --case "${c}" --buf-mib 16 --warmup 2 --repeats 1 \
        > "${OUT_DIR}/ncu_${c}.csv" 2>> "${OUT_DIR}/ncu_stderr.log" || true
    done
  else
    echo "[ncu] Container does not permit HW perf counters (expected on some vast.ai hosts); skipping gracefully."
  fi
else
  echo "[ncu] ncu not installed; skipping optional hardware counters."
fi

python3 - "${OUT_DIR}" << 'PY'
import json, os, sys

out_dir = sys.argv[1]
device = {}
clock = {}
results = []
results_32 = []

def parse_log(path):
    dev, clk, rows = {}, {}, []
    if not os.path.exists(path):
        return dev, clk, rows
    for line in open(path, encoding="utf-8", errors="ignore"):
        if line.startswith("DEVICE_JSON:"):
            dev = json.loads(line.split("DEVICE_JSON:", 1)[1])
        elif line.startswith("CLOCK_JSON:"):
            clk = json.loads(line.split("CLOCK_JSON:", 1)[1])
        elif line.startswith("BENCH_JSON:"):
            rows.append(json.loads(line.split("BENCH_JSON:", 1)[1]))
    return dev, clk, rows

device, clock, results = parse_log(os.path.join(out_dir, "raw_bench.log"))
_, _, results_32 = parse_log(os.path.join(out_dir, "raw_bench_32mib.log"))

payload = {
    "device": device,
    "clock": clock,
    "results_16mib": results,
    "results_32mib": results_32,
}
json_path = os.path.join(out_dir, "hw_results.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print("\n=== REAL H100 SUMMARY (16 MiB L2-Resident) ===")
print(f"GPU: {device.get('name')} | SMs: {device.get('sm_count')} | L2: {device.get('l2_bytes',0)/(1024*1024):.1f} MiB | Measured SM Clock: {clock.get('est_sm_mhz', 0):.1f} MHz")
print(f"{'Case':22s} | {'Blocks':6s} | {'WS (MiB)':8s} | {'Time (ms)':9s} | {'BW (TB/s)':9s}")
print("-" * 68)
for r in results:
    print(f"{r['case']:22s} | {r['blocks']:6d} | {r['working_set_bytes']/(1024*1024):8.2f} | {r['median_ms']:9.4f} | {r['bw_tbps']:9.3f}")
print(f"\nSaved structured JSON: {json_path}")
PY
