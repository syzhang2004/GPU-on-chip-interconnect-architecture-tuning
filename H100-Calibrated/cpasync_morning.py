"""One-shot handoff from the cp.async controls to a matched GEMM regression."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import math
import os
import shutil
from pathlib import Path
from statistics import mean
import subprocess
import tempfile
import time
from zoneinfo import ZoneInfo

import cpasync_controls as controls
import overnight
from calibrate import layout, name
from focus import HW, ROOT, RUNS, SOURCE
from summarize import measurements

STATE = RUNS/'cpasync-morning'
LOG = STATE/'batch.log'
TZ = ZoneInfo('Asia/Shanghai')
BASELINE = overnight.destination('cta-p1-q13-c384')/'comparison.csv'


def rank(errors):
    rows = []
    for label in controls.PLAN:
        gemm = [abs(errors[label,k]) for k in controls.GEMMS]
        probes = [abs(errors[label,k]) for k in controls.PROBES]
        misses = sum(e >= 15 for e in gemm) + sum(e >= 10 for e in probes)
        rows.append(dict(profile=label, misses=misses, gemm_mae=mean(gemm),
                         probe_mae=mean(probes), worst=max(gemm+probes)))
    return sorted(rows, key=lambda v: (v['misses'], v['gemm_mae'] + v['probe_mae'], v['worst']))


def audit():
    with controls.REPORT.open(newline='') as f:
        rows = list(csv.DictReader(f))
    expected = {(label,k) for label in controls.PLAN for k in controls.GEMMS+controls.PROBES}
    indexed = {(row['profile'],row['name']):row for row in rows}
    if len(rows) != len(expected) or indexed.keys() != expected:
        raise ValueError('对照报告缺项、重复或配置不符')
    errors = {}
    refs = layout()[1]
    for mode, names in controls.CASES.items():
        hw = HW if mode == 'replay' else controls.PROBE_HW
        with hw.open(newline='') as f:
            hardware = {v['name']:v for v in csv.DictReader(f)}
        for label in controls.PLAN:
            dest = controls.directory(label,mode)
            if dest is None:
                raise ValueError('找不到原始测量目录：' + label)
            for v in measurements(dest, refs, hardware):
                key = label, v['name']
                if v['name'] not in names or key in errors:
                    raise ValueError(f'非预期测量：{key}')
                row = indexed[key]
                if (row['directory'] != str(dest/v['name']) or int(row['cycles']) != v['cycles']
                        or not math.isclose(float(row['error_pct']),v['vs_measured_pct'],abs_tol=1e-6)):
                    raise ValueError(f'原始计时与报告不一致：{key}')
                errors[key] = v['vs_measured_pct']
    if errors.keys() != expected:
        raise ValueError('原始测量缺项')
    return rank(errors)


def prepare(label):
    dest = overnight.destination('controls-' + label)
    if not dest.exists():
        source = controls.directory(label,'replay')
        with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
            staging = Path(tmp)/dest.name
            staging.mkdir()
            for k in controls.GEMMS:
                shutil.copytree(source/k, staging/k, symlinks=True)
            staging.rename(dest)
    return dest


def run(due):
    with (STATE/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STATE/'state').exists() and (STATE/'state').read_text().startswith('测量完成'):
            return
        save = overnight.save
        save('定时等待，北京时间 ' + datetime.fromtimestamp(due,TZ).isoformat())
        time.sleep(max(0,due-time.time()))
        with (controls.OUT/'lock').open() as prior:
            save('已到检查时间，等待对照实验结束')
            fcntl.flock(prior,fcntl.LOCK_SH)
            if not controls.REPORT.is_file():
                raise RuntimeError('对照实验未正常结束，停止接续')
            save('核验对照实验原始计时')
            ranking = audit()
            with tempfile.NamedTemporaryFile('w',dir=STATE,newline='',delete=False) as f:
                writer = csv.DictWriter(f,fieldnames=ranking[0])
                writer.writeheader()
                writer.writerows(ranking)
            os.replace(f.name,STATE/'ranking.csv')
            label = ranking[0]['profile']
            dest = prepare(label)
        (STATE/'selected').write_text('controls-' + label)
        save('候选配置 ' + label + '，全量 GEMM 回归中')
        cmd = ['bash','run.sh','all','--resume',dest,'--from-run',SOURCE,'--hardware',HW,
               '--continue-on-threshold','--workers','12',*controls.options(label)]
        subprocess.run(cmd,cwd=ROOT,env={**os.environ,'CALIBRATION_LIB':str(controls.LIB)},check=True)
        save('正在复算全量误差')
        overnight.finish(dest,BASELINE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',default='status',choices=['status','run','start'])
    parser.add_argument('--at',type=int)
    args = parser.parse_args()
    overnight.STATE, overnight.LOG = STATE, LOG
    if args.action == 'status':
        if (STATE/'selected').exists():
            overnight.status()
        else:
            if (STATE/'state').exists():
                with (STATE/'lock').open() as f:
                    try:
                        fcntl.flock(f,fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        print((STATE/'state').read_text())
                    else:
                        print('接续中断，请检查',LOG)
            else:
                print('定时任务尚未启动')
            controls.status()
    elif args.at is None:
        parser.error('请用 --at 指定检查时间戳')
    elif args.action == 'run':
        run(args.at)
    else:
        STATE.mkdir(exist_ok=True)
        subprocess.run(['tmux','new-session','-d','-s','h100-cpasync-morning','-c',ROOT,
                        f'bash batch.sh morning run --at {args.at} >>runs/cpasync-morning/batch.log 2>&1'],check=True)
