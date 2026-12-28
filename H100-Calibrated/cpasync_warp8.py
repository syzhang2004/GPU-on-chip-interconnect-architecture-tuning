"""Run warp8 GEMMs and matched cp.async saturation curves independently."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import cpasync_controls as controls
import cpasync_pair as pair
import cpasync_stages as stages
import overnight
from focus import ROOT, RUNS, HW, SOURCE

STATE = RUNS/'warp8'
DEST = overnight.destination('warp8')
LIB = stages.OUT/'lib'
PAIR = tuple('cpasync_' + n for n in ('warp_4', 'warp_8', 'warp_16', 'warp_32',
                                     'depth_1', 'depth_2', 'depth_4', 'depth_8'))
REPORT = STATE/'saturation.csv'


def simulate(mode, rate, workers, args, log):
    latency, interval = stages.TIMING['warp8']
    command = ['bash','run.sh',mode,*controls.options(f'rate{rate}'),
               '--cp-write-latency',str(latency),'--cp-warp-interval',str(interval),
               '--workers',str(workers),*args]
    with log.open('w') as out:
        subprocess.run(command, cwd=ROOT, env={**os.environ, 'CALIBRATION_LIB':str(LIB)},
                       stdout=out, stderr=subprocess.STDOUT, check=True)


def gemm():
    if (DEST/'comparison.csv').exists() and (STATE/'state').read_text().startswith('测量完成'):
        return
    if not DEST.exists():
        with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
            saved = Path(tmp)/DEST.name
            saved.mkdir()
            for name in stages.GEMMS:
                shutil.copytree(controls.directory('warp8','replay')/name,saved/name,symlinks=True)
            saved.rename(DEST)
    (STATE/'selected').write_text('warp8')
    overnight.save('全量仿真运行中')
    simulate('all',48,10,['--continue-on-threshold','--resume',DEST,'--from-run',SOURCE,
                          '--hardware',HW], STATE/'gemm.log')
    overnight.finish(DEST,overnight.destination('cta-p1-q13-c384')/'comparison.csv')


def folders(rate):
    found = {}
    if rate == 48:
        with (stages.OUT/'comparison.csv').open(newline='') as f:
            found = {v['name']:Path(v['directory']) for v in csv.DictReader(f)
                     if v['profile']=='warp8' and v['name'] in stages.PROBES}
    for log in sorted(STATE.glob(f'rate{rate}-*.log')):
        with log.open() as stream:
            for line in stream:
                dest = Path(line.strip())
                if dest.parent == RUNS and dest.name.startswith('probes-'):
                    found.update({f.parent.name:f.parent for f in dest.glob('*/measurement.json')})
                    break
    return found


def curve(rate):
    refs = pair.reference()
    names = tuple(refs) if rate == 48 else PAIR
    saved = folders(rate)
    missing = [k for k in names if k not in saved]
    if missing:
        with tempfile.NamedTemporaryFile(dir=STATE,prefix=f'rate{rate}-',suffix='.log',delete=False) as f:
            log = Path(f.name)
        simulate('probes',rate,3,['--hardware',pair.HW,'--only',*missing],log)
        saved = folders(rate)
    rows = []
    for k in names:
        folder = saved[k]
        v = json.loads((folder/'measurement.json').read_text())
        cfg = dict(s.split()[:2] for s in (folder/'gpgpusim.config').read_text().splitlines()
                   if s.startswith('-gpgpu_cp_async_'))
        hw = float(refs[k]['GB_s'])
        err = 100*(v['GB_s']/hw-1)
        if (int(cfg['-gpgpu_cp_async_response_bytes']) != rate or cfg['-gpgpu_cp_async_response_width'] != '2'
                or v['name'] != k or v['config'] != refs[k]['config'] or v['warmup'] != 1
                or v['measured_hw_us'] != float(refs[k]['event_us'])
                or not math.isclose(err,v['vs_measured_pct'],abs_tol=1e-6)):
            raise ValueError(f'参考或配置不一致：{folder}')
        timing = stages.stats(folder,*stages.TIMING['warp8'])
        rows.append(dict(rate=rate,name=k,hw_GB_s=hw,sim_GB_s=v['GB_s'],error_pct=err,
                         bytes_per_sm_cycle=timing['write_bytes']/132/timing['main_cycles'],
                         **timing,directory=folder))
    return rows


def probes():
    if REPORT.exists():
        return
    with ThreadPoolExecutor(2) as pool:
        rows = [v for group in pool.map(curve,(48,28)) for v in group]
    with tempfile.NamedTemporaryFile('w',dir=STATE,newline='',delete=False) as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name,REPORT)


def locked(task):
    path = STATE/('lock' if task == gemm else 'probes.lock')
    with path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        task()


def status():
    print('GEMM：',end='')
    overnight.status()
    if REPORT.exists():
        state = '测量完成'
    elif not (STATE/'probes.lock').exists():
        state = '尚未启动'
    else:
        with (STATE/'probes.lock').open() as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                state = '运行中'
            else:
                state = '中断或出错，查看 ' + str(STATE/'batch.log')
    print('异步复制：',state)
    for rate, names in ((48,pair.reference()),(28,PAIR)):
        print(f'  {rate} B/周期：{len(folders(rate).keys() & set(names))}/{len(names)}')
    if REPORT.exists():
        print('饱和曲线：',REPORT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['start','run','status'],nargs='?',default='status')
    action = parser.parse_args().action
    overnight.STATE, overnight.LOG = STATE, STATE/'gemm.log'
    if action == 'status':
        status()
    elif action == 'run':
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(locked,(gemm,probes)))
    else:
        STATE.mkdir(exist_ok=True)
        subprocess.run(['tmux','new-session','-d','-s','h100-warp8','-c',ROOT,
                        'bash batch.sh warp8 run >>runs/warp8/batch.log 2>&1'],check=True)
