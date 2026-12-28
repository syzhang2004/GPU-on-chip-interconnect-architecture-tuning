"""Start a single-lane control once both previous measurements are complete."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import math
import os
import subprocess
import tempfile
import time

import cpasync_pair as pair

ROOT = pair.ROOT
OUT = pair.RUNS/'cpasync-width'
GEMM = pair.RUNS/'credits'
LOG = OUT/'batch.log'


def stage(message):
    with tempfile.NamedTemporaryFile('w', dir=OUT, delete=False) as f:
        f.write(message)
    os.replace(f.name, OUT/'state')
    print(datetime.now().astimezone().isoformat(), message, flush=True)


def prior_results():
    with (GEMM/'lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        if not (GEMM/'state').read_text().startswith('测量完成'):
            raise RuntimeError('GEMM 未正常结束')
        selected = (GEMM/'selected').read_text().strip()
        dest = pair.RUNS/('all-overnight-' + selected)
        with (dest/'comparison.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        names = {v['name'] for v in rows}
        if len(rows) != 54 or len(names) != 54 or names != {p.parent.name for p in dest.glob('*/measurement.json')}:
            raise RuntimeError('GEMM 报告缺项或记录不一致')
    with (pair.OUT/'lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        with (pair.OUT/'comparison.csv').open(newline='') as f:
            entries = list(csv.DictReader(f))
        refs = pair.reference()
        if len(entries) != len(refs) or {v['name'] for v in entries} != refs.keys():
            raise RuntimeError('双通道报告缺项')
        for profile in pair.PROFILES:
            if pair.results(profile).keys() != refs.keys():
                raise RuntimeError('原始测量不完整：' + profile)
        return entries


def compare(entries):
    single = pair.results('width')
    if single.keys() != {v['name'] for v in entries}:
        raise RuntimeError('单通道测量不完整')
    with tempfile.NamedTemporaryFile('w', dir=OUT, newline='', delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=[*entries[0], 'single_GB_s', 'single_error_pct', 'single_L2_misses'])
        writer.writeheader()
        for v in entries:
            name = v['name']
            row = single[name]
            speed = row['GB_s']
            error = 100 * (speed / float(v['hardware_GB_s']) - 1)
            if not math.isclose(error, row['vs_measured_pct'], abs_tol=1e-6) or row['config'] != name:
                raise RuntimeError('计时或基准不匹配：' + name)
            writer.writerow(dict(v, single_GB_s=speed, single_error_pct=error,
                                 single_L2_misses=row['L2_misses']))
    os.replace(f.name, OUT/'comparison.csv')


def run(due):
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT/'comparison.csv').exists():
            return
        stage('定时等待，检查时间 ' + datetime.fromtimestamp(due).astimezone().isoformat())
        time.sleep(max(0, due - time.time()))
        stage('等待前序仿真结束并核验报告')
        entries = prior_results()
        stage('单通道仿真运行中')
        pair.replay('width')
        compare(entries)
        stage('测量完成')


def status():
    if not (OUT/'state').exists():
        print('尚未启动')
        return
    with (OUT/'lock').open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            active = True
        else:
            active = False
        state = (OUT/'state').read_text()
    print(state)
    if not active and state != '测量完成':
        print('任务中断或出错，请查看', LOG, pair.OUT/'width.log')
    print(f"单通道微基准：已测 {len(pair.results('width'))}/{len(pair.reference())}")
    if state == '测量完成':
        print('三组对照表：', OUT/'comparison.csv')
    subprocess.run(['bash','batch.sh','cpasync','status'], cwd=ROOT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=('status','start','run'), default='status')
    parser.add_argument('--at', type=int, default=int(time.time())+7200)
    args = parser.parse_args()
    if args.action == 'status':
        status()
    else:
        OUT.mkdir(exist_ok=True)
        if args.action == 'run':
            run(args.at)
        else:
            subprocess.run(['tmux','new-session','-d','-s','h100-cpasync-width','-c',ROOT,
                            f'bash batch.sh width run --at {args.at} >>runs/cpasync-width/batch.log 2>&1'], check=True)
