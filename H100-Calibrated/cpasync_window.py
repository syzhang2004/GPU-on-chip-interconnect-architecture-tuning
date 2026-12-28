"""Compare per-warp byte pricing, outstanding byte windows and SM write service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import cpasync_controls as controls
from cpasync_stages import stats
from focus import ROOT, RUNS, HW, SOURCE

OUT = RUNS/'cpasync-window'
LIB = OUT/'lib'
REPORT = OUT/'comparison.csv'
# Minimum warp interval, warp B/cycle, SM window bytes, SM write B/cycle.
PLAN = {'fixed': (8,0,0,0), 'bytes': (0,16,0,0), 'floor4': (4,16,0,0),
        'win8': (0,16,8192,0), 'win16': (0,16,16384,0), 'write28': (0,16,0,28)}
GROUPS = {'写入间隔': ('fixed','bytes','floor4'), '高并发': ('win8','win16','write28')}
GEMMS = ('cutlass_8_5760_2880','cutlass_32_5760_2880','cutlass_128_1024_2048',
         'triton_8_5760_2880','cutlass_128_3072_4096','cutlass_32_4096_7168')
PROBES = tuple('cpasync_'+k for k in ('warp_8','warp_16','depth_4','depth_8',
                                      'warp_4','warp_32','depth_1','depth_2','bytes_8','bank_8'))
CASES = {'replay': GEMMS, 'probes': PROBES}


def options(label):
    minimum, bandwidth, window, rate = PLAN[label]
    args = [*controls.options('rate48'),'--cp-write-latency','19','--cp-warp-interval',str(minimum)]
    for switch, value in (('--cp-warp-bytes',bandwidth),('--cp-window-bytes',window),('--cp-write-rate',rate)):
        if value:
            args.extend([switch,str(value)])
    return args


def records(label, mode):
    if mode == 'replay':
        dirs = [RUNS/('replay-window-'+label)]
    else:
        dirs = []
        for log in OUT.glob(label+'-probes-*.log'):
            with log.open() as f:
                for line in f:
                    path = Path(line.strip())
                    if path.parent == RUNS and path.name.startswith('probes-'):
                        dirs.append(path)
                        break
    return {f.parent.name:f.parent for path in dirs for f in path.glob('*/measurement.json')}


def measure(label, mode):
    names = CASES[mode]
    args = ['bash','run.sh',mode,*options(label),'--workers','1']
    if mode == 'replay':
        dest = RUNS/('replay-window-'+label)
        dest.mkdir(exist_ok=True)
        args.extend(['--from-run',SOURCE,'--resume',dest,'--hardware',HW])
    else:
        saved = records(label,mode)
        names = [k for k in names if k not in saved]
        if not names:
            return
        args.extend(['--hardware',controls.PROBE_HW])
    with tempfile.NamedTemporaryFile('w',dir=OUT,prefix=f'{label}-{mode}-',suffix='.log',delete=False) as log:
        result = subprocess.run([*args,'--only',*names],cwd=ROOT,env={**os.environ,'CALIBRATION_LIB':str(LIB)},
                                stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            print('测量失败：',log.name,flush=True)
            result.check_returncode()


def metrics(folder, label):
    minimum, bandwidth, window, rate = PLAN[label]
    values = stats(folder,19,minimum)
    cfg = dict(s.split()[:2] for s in (folder/'gpgpusim.config').read_text().splitlines()
               if s.startswith('-gpgpu_cp_async_'))
    params = ('warp_bytes','window_bytes','write_rate','response_bytes','response_width')
    if tuple(int(cfg.get('-gpgpu_cp_async_'+k,0)) for k in params) != (bandwidth,window,rate,48,2):
        raise ValueError('参数不符：'+str(folder))
    v = json.loads((folder/'measurement.json').read_text())
    job = json.loads((folder/'job.json').read_text())
    index = v['warmup'] * (job['kernels'] if isinstance(job,dict) else 1)
    log = (folder/'simulation.log').read_text(errors='replace')
    for key in ('window_stalls','write_rate_stalls','window_byte_cycles','tx_completed'):
        counts = [int(n) for n in re.findall(r'^cp_async_debug_'+key+r' = (\d+)',log,re.M)]
        values[key] = counts[index] - (counts[index-1] if index else 0)
    values['mean_inflight_bytes'] = values['window_byte_cycles']/values['active_sm_cycles']
    values['mean_tx_bytes'] = values['write_bytes']/values['tx_completed']
    if window and values['mean_inflight_bytes'] > window:
        raise ValueError('在途字节超过限制：'+str(folder))
    return values


def collect():
    rows = []
    for mode,names in CASES.items():
        with (HW if mode=='replay' else controls.PROBE_HW).open(newline='') as f:
            refs = {v['name']:v for v in csv.DictReader(f)}
        for label in PLAN:
            saved = records(label,mode)
            for name in names:
                folder = saved[name]
                ref = refs[name]
                v = json.loads((folder/'measurement.json').read_text())
                hw = float(ref['event_us'])
                error = 100*(hw/v['event_us']-1)
                if (v['name'] != name or v['config'] != ref['config'] or hw != v['measured_hw_us']
                        or not math.isclose(error,v['vs_measured_pct'],abs_tol=1e-6)):
                    raise ValueError('计时不匹配：'+str(folder))
                rows.append(dict(profile=label,name=name,hw_us=hw,sim_us=v['event_us'],error_pct=error,
                                 **metrics(folder,label),directory=folder))
    with tempfile.NamedTemporaryFile('w',dir=OUT,delete=False,newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name,REPORT)


def run():
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(12) as pool:
            jobs = [pool.submit(measure,label,mode) for label in PLAN for mode in CASES]
            for job in jobs:
                job.result()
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
    counts = {label:sum(len(records(label,m).keys() & set(names)) for m,names in CASES.items()) for label in PLAN}
    size = sum(map(len,CASES.values()))
    print(f'{state}：{sum(counts.values())}/{size*len(PLAN)}')
    for name,labels in GROUPS.items():
        print(f'{name}：{sum(counts[k] for k in labels)}/{size*len(labels)}',
              '  '.join(f'{k}={counts[k]}/{size}' for k in labels))
    if REPORT.exists():
        print('对照表：',REPORT)
    else:
        print('日志：',OUT/'batch.log')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('start','run','status'),nargs='?',default='status')
    action = ap.parse_args().action
    if action == 'status' or REPORT.exists():
        status()
    elif not (LIB/'libcudart.so').is_file():
        raise SystemExit('缺少独立运行库：'+str(LIB))
    elif action == 'run':
        run()
    else:
        subprocess.run(['tmux','new-session','-d','-s','h100-cpasync-window','-c',ROOT,
                        'bash batch.sh window run >>runs/cpasync-window/batch.log 2>&1'],check=True)
