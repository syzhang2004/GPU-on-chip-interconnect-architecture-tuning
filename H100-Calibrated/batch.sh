#!/usr/bin/env bash
# Each simulator profile has its own measurements and resume locks.
set -euo pipefail
cd "$(dirname -- "$0")"
case ${1:-} in
    focus) shift; exec python3 focus.py "$@" ;;
    balance) shift; exec python3 focus.py --balance "$@" ;;
    refine) shift; exec python3 focus.py --refine "$@" ;;
    lanes) shift; exec python3 focus.py --lanes "$@" ;;
    overnight) shift; exec python3 overnight.py "$@" ;;
    credits) shift; exec python3 overnight.py --credits "$@" ;;
    cpasync) shift; exec python3 cpasync_pair.py "$@" ;;
    width) shift; exec python3 cpasync_width.py "$@" ;;
    model) shift; exec python3 cpasync_model.py "$@" ;;
    model-gemm) shift; exec python3 overnight.py --model "$@" ;;
    controls) shift; exec python3 cpasync_controls.py "$@" ;;
    morning) shift; exec python3 cpasync_morning.py "$@" ;;
    stages) shift; exec python3 cpasync_stages.py "$@" ;;
    warp8) shift; exec python3 cpasync_warp8.py "$@" ;;
    window) shift; exec python3 cpasync_window.py "$@" ;;
    floor4) shift; exec python3 overnight.py --floor4 "$@" ;;
    slices) shift; exec python3 cpasync_slices.py "$@" ;;
    tune) shift; exec python3 cpasync_tune.py "$@" ;;
    dawn) shift; exec python3 cpasync_dawn.py "$@" ;;
esac
run=$PWD/runs/all-baseline-1arvp818
source_run=$PWD/runs/anchors-baseline-f77rw3ef
hardware=$PWD/hardware-GTmDwRri/hardware.csv
export CALIBRATION_LIB=$PWD/runs/tma-shared-91j3kw8l/lib
profile=()
latencies=()
tma_grants=56
cp_reply=2
if [[ ${1:-} == memory || ${1:-} == uncapped || ${1:-} == cp1 ]]; then
    profile=("$1")
    run=$PWD/runs/all-$1-246-378
    if [[ $1 != memory ]]; then tma_grants=0; fi
    if [[ $1 == cp1 ]]; then cp_reply=1; fi
    shift
    probes=$PWD/runs/probes-baseline-4axp5c4n
    export CALIBRATION_LIB=$PWD/runs/idle-voq-alagj8vl/lib
    latencies=(--smem-latency 19 --l1-latency 29 --rop-latency 246 --dram-latency 378)
fi
log=$run/batch.log
report=$run/comparison.csv
workers=${WORKERS:-12}
if [[ ! -d $run && -z ${probes:-} ]]; then
    echo "找不到本轮运行目录：$run" >&2
    exit 1
fi

check_memory() {
    python3 - "$probes" "$hardware" "$CALIBRATION_LIB/libcudart.so" "$tma_grants" "$cp_reply" "${latencies[@]}" <<'PY'
import csv, fcntl, json, re, sys
from pathlib import Path
from summarize import measurements

probe, hw, lib = map(Path, sys.argv[1:4])
expected = {'latency_shared_4kib', 'latency_l1_16kib', 'latency_l2_1mib', 'latency_hbm_256mib'}
if not (probe/'.run.lock').exists():
    sys.exit(f'找不到四级延迟复测：{probe}')
with (probe/'.run.lock').open() as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        # A worker may still be writing its measurement; only report complete records.
        pending = set(expected)
        for label in sorted(expected):
            try:
                row = json.loads((probe/label/'measurement.json').read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            print(f"{label}: {row['latency_error_pct']:+.2f}%")
            pending.remove(label)
        print(f'四级延迟复测正在运行，已测 {len(expected)-len(pending)}/{len(expected)}。')
        if pending:
            print('待测：' + ', '.join(sorted(pending)))
        sys.exit(2)
    with hw.open(newline='') as f:
        refs = {r['name']: r for r in csv.DictReader(f)}
    rows = list(measurements(probe, {}, refs))
    if len(rows) != len(expected) or {r['name'] for r in rows} != expected:
        sys.exit('四级延迟复测不完整')
    configs = {(probe/r['name']/'gpgpusim.config').read_bytes() for r in rows}
    if len(configs) != 1:
        sys.exit('四级延迟复测配置不一致')
    errors = []
    for row in rows:
        log = probe/row['name']/'simulation.log'
        err = row['latency_error_pct']
        print(f"{row['name']}: {err:+.2f}%")
        if log.stat().st_mtime_ns < lib.stat().st_mtime_ns:
            sys.exit('模拟器已更新，请重新测量：' + row['name'])
        if not abs(err) < 5:
            errors.append(row['name'])
    if [rows[0][k] for k in ('smem_latency','l1_latency','rop','dram_delay')] != sys.argv[7::2]:
        sys.exit('复测延迟参数和 GEMM 不一致')
    if any(rows[0][k] != v for k,v in dict(cp_reply='2', tma_reply='2', tma_grants='56',
                                            wgmma_fp16='3597', dram_queue='32').items()):
        sys.exit('四级延迟复测的吞吐参数不匹配')
    # A response limit is irrelevant only when the probe never uses that path.
    change_tma = rows[0]['tma_grants'] != sys.argv[4]
    change_cp = rows[0]['cp_reply'] != sys.argv[5]
    if change_tma or change_cp:
        for name in expected:
            text = (probe/name/'simulation.log').read_text(errors='replace')
            if change_tma and re.search(r'L2_cache_stats_breakdown\[TMA_ACC_R\]\[TOTAL_ACCESS\]\s*=\s*[1-9]', text):
                sys.exit('不能跨 TMA 响应配置复用含 TMA 读的探针：' + name)
            if change_cp:
                counts = re.findall(r'^cp_async_debug_mf_responses\s*=\s*(\d+)', text, re.M)
                if not counts or any(map(int, counts)):
                    sys.exit('无法确认探针的 cp.async 响应数为零：' + name)
        print('已核对四级延迟探针未使用本次调整的响应通道。')
    if errors:
        print('延迟误差超标：' + ', '.join(errors), file=sys.stderr)
        sys.exit(3)
    print('四级延迟均通过 <5% 验收。')
PY
}

memory_for_collection() {
    local rc
    check_memory || {
        rc=$?
        if (( rc != 3 )); then return "$rc"; fi
        echo '延迟误差仅作记录，不阻止批量测量。'
    }
}

status() {
    python3 - "$run" <<'PY'
import fcntl, json, sys
from pathlib import Path
from calibrate import ANCHORS, layout, name
run = Path(sys.argv[1])
def busy(path):
    if not path.exists():
        return False
    with path.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False
keys = layout()[1]
completed = failed = 0
for key in keys:
    path = run / name(key) / 'measurement.json'
    if not path.is_file():
        continue
    row = json.loads(path.read_text())
    limit = 10 if key in ANCHORS else 15
    err = row['gate_error_pct']
    passed = row['reference'] == 'matched' and abs(err) < limit
    completed += 1
    failed += not passed
    if key in ANCHORS or not passed:
        print(f"{name(key)}: {err:+.2f}% ({'通过' if passed else '未通过'})")
print(f'已测 {completed}/{len(keys)}，通过 {completed-failed}，未通过 {failed}，待测 {len(keys)-completed}')
print('运行目录锁：', '占用中' if busy(run/'.run.lock') else '空闲')
print('批量脚本：', '运行中' if busy(run/'.batch.lock') else '未运行')
PY
    if [[ -s $log ]]; then tail -n 1 "$log"; fi
    if [[ -s $report ]]; then echo "误差表：$report"; fi
}

export_report() {
    local tmp
    tmp=$(mktemp "$run/.comparison.XXXXXX")
    if python3 summarize.py --hardware "$hardware" "$run" > "$tmp"; then
        mv -f -- "$tmp" "$report"
        echo "误差表：$report"
    else
        rm -f -- "$tmp"
        return 1
    fi
}

if (( ${#profile[@]} )); then
    case ${1:-start} in
        wait)
            [[ -f $probes/.run.lock ]] || { echo "找不到四级延迟复测：$probes" >&2; exit 1; }
            ;;
        status)
            memory_for_collection || {
                rc=$?
                if [[ -f $run/.batch.lock ]] && ! flock -n -s "$run/.batch.lock" true; then
                    echo '批量任务已提交，等待四级延迟验收。'
                fi
                exit "$rc"
            }
            ;;
        start) memory_for_collection ;;
        check) check_memory ;;
    esac
    if [[ ! -d $run ]]; then
        case ${1:-start} in
            start|run|wait) mkdir -p -- "$run" ;;
            status|check|report) echo '新配置的 GEMM 批次尚未启动。'; exit 2 ;;
        esac
    fi
fi
case ${1:-start} in
    status) status; exit 0 ;;
    check) exec python3 summarize.py --hardware "$hardware" --check "$PWD/runs/tma-shared-91j3kw8l/baseline-54.csv" "$run" ;;
    report) export_report; exit 0 ;;
    start|run) ;;
    wait) (( ${#profile[@]} )) || { echo '用法：bash batch.sh {memory|uncapped|cp1} wait' >&2; exit 2; } ;;
    *) echo '用法：bash batch.sh [memory|uncapped|cp1] [start|status|check|report|run|wait]' >&2; exit 2 ;;
esac
[[ $workers =~ ^[1-9][0-9]*$ ]] || { echo 'WORKERS 必须是正整数' >&2; exit 2; }
for input in "$hardware" "$source_run" "$CALIBRATION_LIB/libcudart.so"; do
    [[ -r $input ]] || { echo "缺少输入：$input" >&2; exit 1; }
done
if [[ ${1:-start} == start || ${1:-start} == wait ]]; then
    if [[ -f $run/.batch.lock ]] && ! flock -n -s "$run/.batch.lock" true; then
        echo '批量脚本已在运行，跳过重复启动。'
        exit 0
    fi
    nohup bash ./batch.sh "${profile[@]}" run >> "$log" 2>&1 </dev/null &
    echo "已提交后台任务 PID=$!，日志：$log"
    echo "查看进度：bash batch.sh ${profile[*]:+${profile[*]} }status"
    exit 0
fi
exec 9>"$run/.batch.lock"
if ! flock -n 9; then echo '批量脚本已在运行，跳过重复启动。'; exit 0; fi
if (( ${#profile[@]} )); then
    [[ -f $probes/.run.lock ]] || { echo "找不到四级延迟复测：$probes" >&2; exit 1; }
    echo "$(date -Is) 等待四级延迟复测结束：$probes"
    flock -s "$probes/.run.lock" true
    memory_for_collection
fi
echo "$(date -Is) 等待已有任务释放运行目录：$run"
# The simulator owns .run.lock; do not hold it across the resume call.
flock -s "$run/.run.lock" true
echo "$(date -Is) 校验已完成的测量，续跑缺项，并发数 $workers"
rc=0
bash run.sh all --continue-on-threshold --hardware "$hardware" --from-run "$source_run" --resume "$run" \
    --cp-reply "$cp_reply" --tma-reply 2 --tma-grants "$tma_grants" --wgmma-fp16 3597 --dram-queue 32 \
    "${latencies[@]}" --workers "$workers" || rc=$?
export_report || rc=1
if (( rc == 0 )); then
    echo "$(date -Is) 批量测量完成，超标项已保留。验收请运行：bash batch.sh ${profile[*]:+${profile[*]} }check"
else
    echo "$(date -Is) 批量测量或误差表导出失败，请查看日志：$log"
fi
exit "$rc"
