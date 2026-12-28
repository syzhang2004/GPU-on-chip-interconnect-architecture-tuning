"""Local cross-check of SM return width and shared L2 sector service."""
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

import cpasync_window as window
from cpasync_stages import stats
from focus import ROOT, RUNS, HW, SOURCE

OUT = RUNS/'cpasync-slices'
LIB = OUT/'lib'
GROUP_HW = ROOT/'hardware-VT0e75kE/hardware.csv'
REPORT = OUT/'comparison.csv'


def references(path):
    with path.open(newline='') as f:
        return {row['name']:row for row in csv.DictReader(f)}


GROUPS = tuple(k for k in references(GROUP_HW) if k.startswith('groups_'))
WIDTH = tuple('groups_wave_'+str(k) for k in (1,8,16,32,64,90,128,131,132))
# The group probes use disjoint addresses across CTAs. Include two negative
# controls for cross-cluster reuse, and test actual sharing on GEMMs.
PLAN = {'floor4': GROUPS, 'wide': WIDTH, 'slice40': GROUPS,
        'reuse512': ('groups_wave_132','groups_layout_cta')}


def options(label):
    args = window.options('floor4')
    if label != 'floor4':
        args[args.index('--cp-ports')+1] = '3'
        args[args.index('--cp-rate')+1] = '96'
    if label in ('slice40','reuse512'):
        args.extend(['--cp-slice-pct','40'])
    if label == 'reuse512':
        args.extend(['--cp-reuse-ticks','512'])
    return args


def cases(label,mode):
    return window.GEMMS if mode == 'replay' else PLAN[label]


def gemm_path(label):
    return RUNS/('replay-slices-'+label)


def records(label,mode):
    dirs = []
    if mode == 'replay':
        dirs.append(gemm_path(label))
    else:
        for log in OUT.glob(label+'-probes-*.log'):
            with log.open() as f:
                for line in f:
                    dest = Path(line.strip())
                    if dest.parent == RUNS and dest.name.startswith('probes-'):
                        dirs.append(dest)
                        break
    return {f.parent.name:f.parent for d in dirs for f in d.glob('*/measurement.json')}


def simulate(label,mode):
    names = cases(label,mode)
    args = ['bash','run.sh',mode,*options(label)]
    if mode == 'replay':
        dest = gemm_path(label)
        dest.mkdir(exist_ok=True)
        args.extend(['--resume',dest,'--from-run',SOURCE,'--hardware',HW,'--workers','1'])
    else:
        saved = records(label,mode)
        names = [n for n in names if n not in saved]
        if not names:
            return
        workers = 3 if label in ('floor4','slice40') else 1
        args.extend(['--hardware',GROUP_HW,'--workers',str(workers)])
    with tempfile.NamedTemporaryFile('w',dir=OUT,prefix=f'{label}-{mode}-',suffix='.log',delete=False) as log:
        print(label,mode,log.name,flush=True)
        subprocess.run([*args,'--only',*names],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                       env={**os.environ,'CALIBRATION_LIB':str(LIB)},check=True)


def counters(folder,label):
    cfg = dict(l.split()[:2] for l in (folder/'gpgpusim.config').read_text().splitlines()
               if l.startswith('-gpgpu_cp_async_'))
    values = tuple(int(cfg.get('-gpgpu_cp_async_'+k,0)) for k in
                   ('response_bytes','response_width','slice_pct','reuse_ticks'))
    expected = {'floor4': (48,2,0,0), 'wide': (96,3,0,0),
                'slice40': (96,3,40,0), 'reuse512': (96,3,40,512)}
    if values != expected[label]:
        raise ValueError(f'配置错误：{folder} {values}')
    timing = stats(folder,19,4)
    log = (folder/'simulation.log').read_text(errors='replace')
    job = json.loads((folder/'job.json').read_text())
    row = json.loads((folder/'measurement.json').read_text())
    kernels = job['kernels'] if isinstance(job,dict) else 1
    first = kernels*row['warmup']
    def delta(key):
        counts = [int(n) for n in re.findall(r'^'+key+r' = (\d+)',log,re.M)]
        if len(counts) != first+kernels:
            raise ValueError(f'{folder}: {key} 缺测')
        return counts[first] - (counts[first-1] if first else 0)
    served,reused,stalls = [delta('cp_slice_'+k) for k in ('served','reused','stalls')]
    replies = delta('cp_async_debug_mf_responses')
    if (values[2] and served+reused != replies) or (not values[3] and reused):
        raise ValueError(f'响应扇区计数不符：{folder}')
    if folder.name.startswith('groups_') and reused:
        raise ValueError(f'不相交的 CTA 发生扇区复用：{folder}')
    return dict(main_cycles=timing['main_cycles'],reduction_cycles=timing['reduction_cycles'],
                write_bytes=timing['write_bytes'],mean_queue_cycles=timing['mean_queue_cycles'],
                mean_group_cycles=timing['mean_group_cycles'],sectors=replies,
                served=served,reused=reused,slice_stalls=stalls,L2_misses=row['L2_misses'])


def collect():
    rows = []
    for mode,hw in [('replay',HW),('probes',GROUP_HW)]:
        refs = references(hw)
        for label in PLAN:
            saved = records(label,mode)
            for name in cases(label,mode):
                dest = saved[name]
                ref = refs[name]
                v = json.loads((dest/'measurement.json').read_text())
                err = 100*(float(ref['event_us'])/v['event_us']-1)
                if (name != v['name'] or ref['config'] != v['config'] or
                        float(ref['event_us']) != v['measured_hw_us'] or
                        not math.isclose(err,v['vs_measured_pct'],abs_tol=1e-6)):
                    raise ValueError(f'计时不匹配：{dest}')
                rows.append(dict(profile=label,name=name,hw_us=ref['event_us'],sim_us=v['event_us'],
                                 error_pct=err,hw_GB_s=ref.get('GB_s',''),sim_GB_s=v.get('GB_s',''),
                                 **counters(dest,label),directory=dest))
    with tempfile.NamedTemporaryFile('w',dir=OUT,delete=False,newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name,REPORT)


def run():
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(8) as pool:
            jobs = [pool.submit(simulate,k,mode) for k in PLAN for mode in ('replay','probes')]
            for job in as_completed(jobs):
                job.result()
        collect()


def status():
    if not (OUT/'lock').exists():
        print('分区带宽实验尚未启动')
        return
    with (OUT/'lock').open() as f:
        try:
            fcntl.flock(f,fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            state = '运行中'
        else:
            state = '测量完成' if REPORT.exists() else '中断或出错'
    done = total = 0
    for label in PLAN:
        parts = []
        for mode,title in [('replay','GEMM'),('probes','微基准')]:
            wanted = cases(label,mode)
            n = len(records(label,mode).keys() & set(wanted))
            done += n
            total += len(wanted)
            parts.append(f'{title} {n}/{len(wanted)}')
        print(label, *parts)
    print(f'分区带宽实验 {state}：{done}/{total}')
    print(REPORT if REPORT.exists() else OUT/'batch.log')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('start','run','status'),nargs='?',default='status')
    action = ap.parse_args().action
    if action == 'status' or REPORT.exists():
        subprocess.run(['bash','batch.sh','floor4','status'],cwd=ROOT,check=True)
        status()
    elif not (LIB/'libcudart.so').is_file():
        raise SystemExit('缺少独立运行库：'+str(LIB))
    elif action == 'run':
        run()
    else:
        subprocess.run(['tmux','new-session','-d','-s','h100-cpasync-slices','-c',ROOT,
                        'bash batch.sh slices run >>runs/cpasync-slices/batch.log 2>&1'],check=True)
