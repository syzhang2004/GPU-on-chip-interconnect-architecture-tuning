"""One-shot local handoff after the floor4 and L2 slice batches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import tempfile
import time
from zoneinfo import ZoneInfo

import cpasync_slices as slices
import overnight
from calibrate import layout, name
from focus import ANCHOR_NAMES, HW, ROOT, RUNS, SOURCE
from summarize import measurements

STATE = RUNS/'dawn'
LOG = STATE/'batch.log'
FLOOR = overnight.destination('floor4')
ZONE = ZoneInfo('Asia/Shanghai')
EXTRA = {label: tuple(n for n in slices.GROUPS if n not in names)
         for label,names in slices.PLAN.items() if len(names) < len(slices.GROUPS)}


def until_complete(directory, report):
    with (directory/'lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        if not report.is_file():
            raise RuntimeError(f'{directory.name} 已停止但缺少完整报告：{report}')


def read_report(path, expected, fields):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(v[k] for k in fields):v for v in rows}
    if len(rows) != len(expected) or indexed.keys() != expected:
        raise ValueError(f'报告缺项、重复或配置不符：{path}')
    return indexed


def verify_floor():
    refs = layout()[1]
    expected = {(name(k),) for k in refs}
    report = read_report(FLOOR/'comparison.csv',expected,('name',))
    seen = set()
    for row in measurements(FLOOR,refs,slices.references(HW)):
        key = (row['name'],)
        if (row['cycles'] != int(report[key]['cycles']) or
                not math.isclose(row['gate_error_pct'],float(report[key]['gate_error_pct']),abs_tol=1e-6)):
            raise ValueError('floor4 原始数据不符：'+row['name'])
        seen.add(key)
    if seen != expected:
        raise ValueError('floor4 原始记录不全')


def additional(label):
    saved = {}
    for log in STATE.glob(label+'-*.log'):
        with log.open() as f:
            for line in f:
                path = Path(line.strip())
                if path.parent == RUNS and path.name.startswith('probes-'):
                    saved.update({q.parent.name:q.parent for q in path.glob('*/measurement.json')})
                    break
    return saved


def supplement(label):
    saved = additional(label)
    missing = [k for k in EXTRA[label] if k not in saved]
    if missing:
        cmd = ['bash','run.sh','probes',*slices.options(label),'--hardware',slices.GROUP_HW,
               '--workers','6','--only',*missing]
        with tempfile.NamedTemporaryFile('w',prefix=label+'-',suffix='.log',dir=STATE,delete=False) as log:
            print('补测',label,len(missing),log.name,flush=True)
            subprocess.run(cmd,cwd=ROOT,env={**os.environ,'CALIBRATION_LIB':str(slices.LIB)},
                           stdout=log,stderr=subprocess.STDOUT,check=True)


def audit(label, folder, reference, prior=None):
    row = json.loads((folder/'measurement.json').read_text())
    values = slices.counters(folder,label)
    cycles = values['main_cycles'] + values['reduction_cycles']
    err = 100*(float(reference['event_us'])/row['event_us']-1)
    if (row['name'] != folder.name or row['config'] != reference['config'] or
            row['measured_hw_us'] != float(reference['event_us']) or cycles != row['cycles'] or
            not math.isclose(row['MHz']*row['event_us'],cycles,rel_tol=1e-6,abs_tol=.1) or
            not math.isclose(row['vs_measured_pct'],err,abs_tol=1e-6) or
            (prior is not None and (prior['directory'] != str(folder) or
             not math.isclose(float(prior['error_pct']),err,abs_tol=1e-6)))):
        raise ValueError(f'计时或配置不匹配：{folder}')
    return dict(profile=label,name=folder.name,error_pct=err,hw_us=reference['event_us'],
                sim_us=row['event_us'],**values,directory=folder)


def verify_slices():
    expected = {(k,n) for k in slices.PLAN for mode in ('replay','probes') for n in slices.cases(k,mode)}
    report = read_report(slices.REPORT,expected,('profile','name'))
    rows = []
    for mode,path in [('replay', HW),('probes',slices.GROUP_HW)]:
        refs = slices.references(path)
        for label in slices.PLAN:
            saved = slices.records(label,mode)
            for n in slices.cases(label,mode):
                rows.append(audit(label,saved[n],refs[n],report[label,n]))
    return rows


def rank(rows):
    errors = {(v['profile'],v['name']):abs(v['error_pct']) for v in rows}
    gemms = slices.window.GEMMS
    if len(errors) != len(rows) or len(errors) != len(slices.PLAN)*(len(gemms)+len(slices.GROUPS)):
        raise ValueError('对照记录缺项或重复')
    result = []
    for label in slices.PLAN:
        gm = [errors[label,n] for n in gemms]
        probes = [errors[label,n] for n in slices.GROUPS]
        result.append(dict(profile=label,anchor_fail=sum(errors[label,n]>=10 for n in gemms if n in ANCHOR_NAMES),
                           gemm_fail=sum(errors[label,n]>=(10 if n in ANCHOR_NAMES else 15) for n in gemms),
                           probe_fail=sum(v>=10 for v in probes),gemm_mae=mean(gm),probe_mae=mean(probes)))
    return sorted(result,key=lambda v:(v['anchor_fail'],v['gemm_fail'],v['probe_fail'],v['gemm_mae']+v['probe_mae']))


def publish_table(path,rows):
    with tempfile.NamedTemporaryFile('w',dir=STATE,newline='',delete=False) as out:
        writer = csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(out.name,path)


def regression(label):
    if label == 'floor4':
        (STATE/'selected').write_text(label)
        overnight.save('测量完成，最佳候选为 floor4，复用已复核的全量结果')
        return
    key = 'slices-'+label
    dest = overnight.destination(key)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
            staging = Path(tmp)/dest.name
            staging.mkdir()
            for n in slices.window.GEMMS:
                shutil.copytree(slices.gemm_path(label)/n,staging/n,symlinks=True)
            staging.rename(dest)
    (STATE/'selected').write_text(key)
    overnight.save('候选配置 '+label+' 全量回归中')
    cmd = ['bash','run.sh','all','--resume',dest,'--from-run',SOURCE,'--hardware',HW,
           '--continue-on-threshold','--workers','12',*slices.options(label)]
    subprocess.run(cmd,cwd=ROOT,env={**os.environ,'CALIBRATION_LIB':str(slices.LIB)},check=True)
    overnight.finish(dest,FLOOR/'comparison.csv')


def run(due):
    with (STATE/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STATE/'state').exists() and (STATE/'state').read_text().startswith('测量完成'):
            return
        overnight.save('定时等待：北京时间 '+datetime.fromtimestamp(due,ZONE).isoformat())
        time.sleep(max(0,due-time.time()))
        overnight.save('已到检查时间，等待 floor4 全量回归')
        until_complete(RUNS/'floor4',FLOOR/'comparison.csv')
        if not (RUNS/'floor4/state').read_text().startswith('测量完成'):
            raise RuntimeError('floor4 未正常完成')
        overnight.save('等待分区带宽实验')
        until_complete(slices.OUT,slices.REPORT)
        overnight.save('复核两批原始测量和报告')
        verify_floor()
        rows = verify_slices()
        overnight.save('补齐四套配置的微基准')
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(supplement,EXTRA))
        refs = slices.references(slices.GROUP_HW)
        for label,names in EXTRA.items():
            saved = additional(label)
            rows.extend(audit(label,saved[n],refs[n]) for n in names)
        ranking = rank(rows)
        publish_table(STATE/'comparison.csv',rows)
        publish_table(STATE/'ranking.csv',ranking)
        regression(ranking[0]['profile'])


def status():
    if (STATE/'selected').exists():
        overnight.status()
        print('排名：',STATE/'ranking.csv')
        return
    if (STATE/'state').exists():
        with (STATE/'lock').open() as f:
            try:
                fcntl.flock(f,fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                print((STATE/'state').read_text(),flush=True)
            else:
                print('接续中断，最后阶段：',(STATE/'state').read_text(),'日志：',LOG,flush=True)
    else:
        print('定时任务尚未启动',flush=True)
    subprocess.run(['bash','batch.sh','slices','status'],cwd=ROOT,check=True)
    for label,names in EXTRA.items():
        print(f'{label} 补测：{len(additional(label).keys() & set(names))}/{len(names)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('start','run','status'),nargs='?',default='status')
    parser.add_argument('--at',type=int)
    args = parser.parse_args()
    overnight.STATE,overnight.LOG = STATE,LOG
    if args.action == 'status':
        status()
    elif args.at is None:
        parser.error('请用 --at 指定时间戳')
    elif args.action == 'run':
        run(args.at)
    else:
        STATE.mkdir(exist_ok=True)
        subprocess.run(['tmux','new-session','-d','-s','h100-dawn','-c',ROOT,
                        f'bash batch.sh dawn run --at {args.at} >>runs/dawn/batch.log 2>&1'],check=True)
