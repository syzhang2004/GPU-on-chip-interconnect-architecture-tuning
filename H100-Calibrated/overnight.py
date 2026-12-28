"""Validate matched candidates before resuming a full sweep with one profile."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from calibrate import ROOT, layout, name
from focus import (ANCHOR_NAMES, BALANCE, BASE, CREDITS, HW, RUNS, SOURCE, folder,
                   simulation_command)
from summarize import check_run, measurements



def save(text):
    with tempfile.NamedTemporaryFile('w', dir=STATE, delete=False) as f:
        f.write(text)
    os.replace(f.name, STATE/'state')
    print(text, flush=True)


def destination(label):
    return RUNS/('all-overnight-' + label)


def simulate(mode, path, label):
    cmd = simulation_command(mode, path, PLAN[label], 12, distinct_cta=PLAN is CREDITS)
    if mode == 'all':
        cmd.append('--continue-on-threshold')
    subprocess.run(cmd, cwd=ROOT, env={**os.environ, 'CALIBRATION_LIB': str(LIB)}, check=True)


def score(label):
    path = folder(label)
    # Replay verifies the binary, profile, event cycles and matched reference.
    cases = PLAN[label][-1]
    if any(not (path/k/'measurement.json').is_file() for k in cases):
        raise RuntimeError('缺少测量：' + label)
    simulate('replay', path, label)
    errors = {k: abs(json.loads((path/k/'measurement.json').read_text())['gate_error_pct'])
              for k in cases}
    anchors = sum(e >= 10 for k, e in errors.items() if k in ANCHOR_NAMES)
    total = anchors + sum(e >= 15 for k, e in errors.items() if k not in ANCHOR_NAMES)
    mae = sum(errors.values()) / len(errors)
    print(f'{label} 锚点超标 {anchors}，总超标 {total}，平均绝对误差 {mae:.3f}%', flush=True)
    return anchors, total, mae


def prepare():
    with (SCREEN/'lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        if not (SCREEN/'done').is_file():
            raise RuntimeError('候选测量中断，未启动全量仿真')
        scores = {label: score(label) for label in PLAN}
        if PLAN is CREDITS:
            scores = {k: v for k, v in scores.items() if v[1] == 0}
            if not scores:
                return None
        label = min(scores, key=scores.get)
        dest = destination(label)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
                staging = Path(tmp)/dest.name
                staging.mkdir()
                for k in PLAN[label][-1]:
                    shutil.copytree(folder(label)/k, staging/k, symlinks=True)
                staging.rename(dest)
        return label


def finish(dest, baseline=BASE/'comparison.csv'):
    refs = layout()[1]
    with HW.open(newline='') as f:
        hardware = {v['name']: v for v in csv.DictReader(f)}
    rows = list(measurements(dest, refs, hardware))
    if {v['name'] for v in rows} != {name(k) for k in refs}:
        raise RuntimeError('全量测量不完整')
    with tempfile.NamedTemporaryFile('w', dir=dest, newline='', delete=False) as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    os.replace(f.name, dest/'comparison.csv')
    result = check_run(dest, refs, hardware, baseline)
    save('测量完成，仍有超标项' if result else '测量完成，全部达标')


def run_model(floor4=False):
    label = 'floor4' if floor4 else 'cpasync-model'
    dest = destination(label)
    with (STATE/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if floor4:
            import cpasync_window as window
            options = window.options(label)
            if not dest.exists():
                saved = window.records(label, 'replay')
                with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
                    staging = Path(tmp)/dest.name
                    staging.mkdir()
                    for case in window.GEMMS:
                        shutil.copytree(saved[case], staging/case, symlinks=True)
                    staging.rename(dest)
        else:
            dest.mkdir(exist_ok=True)
            options = ['--cp-model', '--cp-credits', '384', '--tma-reply', '2',
                       '--tma-grants', '0', '--wgmma-fp16', '3597', '--dram-queue', '13',
                       '--smem-latency', '19', '--l1-latency', '29', '--rop-latency', '246',
                       '--dram-latency', '378']
        (STATE/'selected').write_text(label)
        save('全量仿真运行中')
        cmd = ['bash', 'run.sh', 'all', '--continue-on-threshold', '--resume', dest,
               '--hardware', HW, '--from-run', SOURCE, *options, '--workers', '12']
        subprocess.run(cmd, cwd=ROOT, env={**os.environ, 'CALIBRATION_LIB': str(LIB)}, check=True)
        save('正在复算全量误差')
        finish(dest, destination('cta-p1-q13-c384')/'comparison.csv')


def run(due):
    STATE.mkdir(exist_ok=True)
    with (STATE/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if PLAN is CREDITS:
            (STATE/'selected').unlink(missing_ok=True)
            save('正在测试四组在途请求上限')
            subprocess.run(['python3', 'focus.py', '--credits', 'run'], cwd=ROOT, check=True)
        else:
            save('定时等待，检查时间 ' + datetime.fromtimestamp(due).astimezone().isoformat())
            time.sleep(max(0, due - time.time()))
        save('等待复测完成并核验候选记录')
        label = prepare()
        if label is None:
            save('测量完成，四组均有超标项，未启动全量仿真')
            return
        (STATE/'selected').write_text(label)
        save('全量仿真运行中')
        simulate('all', destination(label), label)
        save('正在复算全量误差')
        finish(destination(label))


def status():
    if not (STATE/'state').exists():
        print('尚未启动')
        return
    with (STATE/'lock').open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            running = True
        else:
            running = False
        state = (STATE/'state').read_text()
    if not running and not state.startswith('测量完成'):
        print(f'任务出错或中断，最后阶段为 {state}，日志 {LOG}')
    else:
        print(state)
    if not (STATE/'selected').is_file():
        subprocess.run(['python3', 'focus.py', '--' + SCREEN.name.removeprefix('focus-'),
                        'status'], cwd=ROOT, check=True)
        return
    label = (STATE/'selected').read_text()
    dest = destination(label)
    rows = [json.loads(f.read_text()) for f in dest.glob('*/measurement.json')]
    missed = [v['name'] for v in rows if not abs(v['gate_error_pct']) <
              (10 if v['name'] in ANCHOR_NAMES else 15)]
    print(f"{label} 已测 {len(rows)}/{len(layout()[1])}，通过 {len(rows)-len(missed)}，超标 {len(missed)}")
    if missed:
        print('超标算子：' + ', '.join(sorted(missed)))
    if state.startswith('测量完成'):
        print('对照表：', dest/'comparison.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'run', 'status'), default='status', nargs='?')
    parser.add_argument('--at', type=int, default=int(time.time()) + 7200)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument('--credits', action='store_true')
    profile.add_argument('--model', action='store_true')
    profile.add_argument('--floor4', action='store_true')
    args = parser.parse_args()
    batch = 'floor4' if args.floor4 else 'model-gemm' if args.model else 'credits' if args.credits else 'overnight'
    PLAN = CREDITS if args.credits else BALANCE
    STATE = RUNS/batch
    SCREEN = RUNS/('focus-credits' if args.credits else 'focus-balance')
    LIB = RUNS/('cpasync-model' if args.model else 'cta-lanes' if args.credits else 'balanced')/'lib'
    if args.floor4:
        LIB = RUNS/'cpasync-window/lib'
    LOG = STATE/'batch.log'
    if args.action == 'status':
        status()
    elif args.action == 'run':
        if args.model or args.floor4:
            STATE.mkdir(exist_ok=True)
            run_model(args.floor4)
        else:
            run(args.at)
    else:
        STATE.mkdir(exist_ok=True)
        subprocess.run(['tmux', 'new-session', '-d', '-s', 'h100-' + batch, '-c', ROOT,
                        f'bash batch.sh {batch} run --at {args.at} >>runs/{batch}/batch.log 2>&1'],
                       check=True)
