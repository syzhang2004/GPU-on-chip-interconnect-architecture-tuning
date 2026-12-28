"""Paired service-rate / sector-reuse sweep and coalescing cost controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from cpasync_slices import GROUP_HW, references, options as slice_options
from cpasync_stages import stats
from cpasync_window import GEMMS
from focus import ROOT, RUNS, HW, SOURCE

OUT = RUNS/'cpasync-tune'
REPORT = OUT/'comparison.csv'
LIB = OUT/'lib'
RATES = (40,44,46,48)
WINDOWS = (128,256,512,1024)
COSTS = (0,2,4,6,8)
PITCH = tuple(f'groups_layout_pitch_{i}' for i in (1,5,17))
SERVICE = tuple('groups_'+s for s in ('wave_16','wave_64','wave_90','wave_132',
                                        'depth_2','depth_4','window64_4','mma_4'))
# A group test uses disjoint source regions on different SMs. Only GEMM
# needs a full cross product of rate and cross-SM sector reuse interval.
PLAN = {}
for pct in RATES:
    PLAN[f'service{pct}'] = ('probes',pct,512,0,SERVICE)
for q in COSTS:
    PLAN[f'pitch{q}'] = ('probes',46,512,q,PITCH)
for ticks in WINDOWS:
    for pct in RATES:
        PLAN[f'grid{pct}w{ticks}'] = ('replay',pct,ticks,0,GEMMS)
for q in (4,8):
    PLAN[f'guard{q}'] = ('replay',46,512,q,GEMMS)


def options(label):
    _, pct,ticks,q,_ = PLAN[label]
    return [*slice_options('wide'),'--cp-slice-pct',str(pct),
            '--cp-reuse-ticks',str(ticks),'--cp-split-quarters',str(q)]


def directory(label):
    return RUNS/('replay-tune-'+label)


def records(label):
    if PLAN[label][0] == 'replay':
        sources = [directory(label)]
    else:
        sources = []
        for log in OUT.glob(label+'-*.log'):
            with log.open() as f:
                for line in f:
                    dest = Path(line.strip())
                    if dest.parent == RUNS and dest.name.startswith('probes-'):
                        sources.append(dest)
                        break
    return {q.parent.name:q.parent for folder in sources for q in folder.glob('*/measurement.json')}


def measure(label):
    mode,_,_,_,names = PLAN[label]
    args = ['bash','run.sh',mode,*options(label),'--workers','1']
    if mode == 'replay':
        dest = directory(label)
        dest.mkdir(exist_ok=True)
        args.extend(['--hardware',HW,'--resume',dest,'--from-run',SOURCE])
    else:
        saved = records(label)
        names = [name for name in names if name not in saved]
        if not names:
            return
        args.extend(['--hardware',GROUP_HW])
    with tempfile.NamedTemporaryFile('w',dir=OUT,prefix=label+'-',suffix='.log',delete=False) as log:
        print('START',label,log.name,flush=True)
        subprocess.run([*args,'--only',*names],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                       env={**os.environ,'CALIBRATION_LIB':str(LIB)},check=True)


def metrics(folder,label):
    mode,pct,ticks,q,_ = PLAN[label]
    config = dict(v.split()[:2] for v in (folder/'gpgpusim.config').read_text().splitlines()
                  if v.startswith('-gpgpu_cp_async_'))
    keys = ('slice_pct','reuse_ticks','split_quarters','response_bytes','response_width','warp_bytes')
    if tuple(int(config.get('-gpgpu_cp_async_'+k,0)) for k in keys) != (pct,ticks,q,96,3,16):
        raise ValueError(f'配置不符：{folder}')
    result = stats(folder,19,4)
    job = json.loads((folder/'job.json').read_text())
    row = json.loads((folder/'measurement.json').read_text())
    log = (folder/'simulation.log').read_text(errors='replace')
    kernels = job['kernels'] if isinstance(job,dict) else 1
    idx = kernels * row['warmup']
    def delta(key):
        vals = [int(v) for v in re.findall(r'^'+key+r' = (\d+)',log,re.M)]
        if len(vals) != idx+kernels:
            raise ValueError(f'缺失计数：{folder} {key}')
        return vals[idx] - (vals[idx-1] if idx else 0)
    served,reused,stalls = (delta('cp_slice_'+k) for k in ('served','reused','stalls'))
    replies,extra,blocked = (delta('cp_async_debug_'+k) for k in ('mf_responses','split_tx','split_stalls'))
    if served+reused != replies or (mode=='probes' and reused) or blocked*4 > extra*q:
        raise ValueError(f'计数不一致：{folder}')
    return dict(served=served,reused=reused,slice_stalls=stalls,extra_tx=extra,issue_stalls=blocked,**result)


def collect():
    refs = {'probes':references(GROUP_HW),'replay':references(HW)}
    rows = []
    for label,(mode,pct,ticks,q,names) in PLAN.items():
        saved = records(label)
        for n in names:
            folder = saved[n]
            ref = refs[mode][n]
            row = json.loads((folder/'measurement.json').read_text())
            err = 100*(float(ref['event_us'])/row['event_us']-1)
            if (row['name'] != n or row['config'] != ref['config'] or
                    row['measured_hw_us'] != float(ref['event_us']) or
                    not math.isclose(err,row['vs_measured_pct'],abs_tol=1e-6)):
                raise ValueError(f'真机对照不符：{folder}')
            rows.append(dict(profile=label,service_pct=pct,reuse_ticks=ticks,extra_cycles=q/4,
                             name=n,hw_us=ref['event_us'],sim_us=row['event_us'],error_pct=err,
                             **metrics(folder,label),directory=folder))
    with tempfile.NamedTemporaryFile('w',dir=OUT,newline='',delete=False) as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name,REPORT)


def run():
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = []
        with ThreadPoolExecutor(16) as pool:
            jobs = {pool.submit(measure,k):k for k in PLAN}
            for future in as_completed(jobs):
                try:
                    future.result()
                except subprocess.CalledProcessError as e:
                    failures.append(jobs[future])
                    print('FAILED',jobs[future],e,flush=True)
        if failures:
            raise SystemExit('中断：'+', '.join(failures))
        collect()


def status():
    if not (OUT/'lock').exists():
        print('尚未启动')
        return
    with (OUT/'lock').open() as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            state = '运行中'
        else:
            state = '测量完成' if REPORT.exists() else '中断或出错'
    done = total = 0
    for prefix,title in [('service','分区服务率'),('grid','服务率 × 复用窗口'),('pitch','地址步长'),('guard','GEMM 回退检查')]:
        tasks = [(k,v[-1]) for k,v in PLAN.items() if k.startswith(prefix)]
        count = sum(len(records(k).keys() & set(names)) for k,names in tasks)
        size = sum(len(names) for _,names in tasks)
        print(f'{title}：{count}/{size}')
        done += count
        total += size
    print(f'{state}：{done}/{total}')
    print(REPORT if REPORT.exists() else OUT/'batch.log')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('start','run','status'),nargs='?',default='status')
    action = parser.parse_args().action
    if action == 'status' or REPORT.exists():
        status()
    elif not (LIB/'libcudart.so').is_file():
        raise SystemExit(f'缺少独立运行库：{LIB}')
    elif action == 'run':
        run()
    else:
        subprocess.run(['tmux','new-session','-d','-s','h100-cpasync-tune','-c',ROOT,
                        'bash batch.sh tune run >>runs/cpasync-tune/batch.log 2>&1'],check=True)
