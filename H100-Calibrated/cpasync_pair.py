"""Paired cp.async measurements with and without CTA arbitration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
RUNS = ROOT/'runs'
OUT = RUNS/'cpasync-pair'
LIB = RUNS/'cta-lanes/lib'
HW = ROOT/'hardware-cScRszgJ/hardware.csv'
PROFILES = ('shared', 'distinct')


def reference():
    with HW.open(newline='') as f:
        return {v['name']: v for v in csv.DictReader(f) if v['name'].startswith('cpasync_')}


def replay(profile):
    # Use the GEMM candidate's memory parameters, but the clock and launch
    # floor from the same rental as the cp.async measurements.
    width = '1' if profile == 'width' else '2'
    args = ['bash','run.sh','probes','--hardware',HW,'--cp-reply',width,
            '--cp-credits','384','--tma-reply','2',
            '--tma-grants','0','--wgmma-fp16','3597','--dram-queue','13',
            '--smem-latency','19','--l1-latency','29','--rop-latency','246',
            '--dram-latency','378','--workers','4']
    if width == '2':
        args.extend(['--cp-lane-period','1'])
    if profile == 'distinct':
        args.append('--cp-distinct-cta')
    args.extend(['--only', *reference()])
    with (OUT/(profile+'.log')).open('w') as log:
        subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                       env={**os.environ,'CALIBRATION_LIB':str(LIB)},check=True)


def results(profile):
    log = OUT/(profile+'.log')
    if not log.exists():
        return {}
    with log.open() as stream:
        for line in stream:
            dest = Path(line.strip())
            if dest.parent == RUNS and dest.name.startswith('probes-'):
                return {f.parent.name: json.loads(f.read_text())
                        for f in dest.glob('*/measurement.json')}
    return {}


def report():
    refs = reference()
    data = {k: results(k) for k in PROFILES}
    if not refs or any(t.keys() != refs.keys() for t in data.values()):
        raise ValueError('异步复制测量记录不完整')
    with tempfile.NamedTemporaryFile('w',dir=OUT,delete=False,newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['name','hardware_GB_s','shared_GB_s','distinct_GB_s',
                         'shared_error_pct','distinct_error_pct','shared_L2_misses','distinct_L2_misses'])
        for name, ref in refs.items():
            pair = [data[k][name] for k in PROFILES]
            speed = float(ref['GB_s'])
            for v in pair:
                if (v['config'] != ref['config'] or v['measured_hw_us'] != float(ref['event_us'])
                        or not math.isclose(v['vs_measured_pct'],100*(v['GB_s']/speed-1),abs_tol=1e-6)):
                    raise ValueError('基准或带宽不匹配：' + name)
            writer.writerow([name,speed]+[v[key] for key in ('GB_s','vs_measured_pct','L2_misses') for v in pair])
    os.replace(f.name, OUT/'comparison.csv')


def status():
    if not (OUT/'lock').exists():
        print('微基准尚未启动')
        return
    with (OUT/'lock').open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            state = '运行中'
        else:
            state = '测量完成' if (OUT/'comparison.csv').exists() else '运行中断或出错'
    counts = [len(results(k)) for k in PROFILES]
    n = len(reference())
    print(f'异步复制{state}：{sum(counts)}/{2*n}，关闭 CTA 仲裁 {counts[0]}/{n}，开启 {counts[1]}/{n}')
    print('对照表：' + str(OUT/'comparison.csv') if state == '测量完成' else '日志目录：' + str(OUT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start','run','status'), nargs='?', default='status')
    action = parser.parse_args().action
    if action == 'status':
        status()
        subprocess.run(['bash','batch.sh','credits','status'],cwd=ROOT,check=True)
        return
    OUT.mkdir(exist_ok=True)
    if (OUT/'comparison.csv').exists():
        status()
        return
    if action == 'start':
        subprocess.run(['tmux','new-session','-d','-s','h100-cpasync-pair','-c',ROOT,
                        'bash batch.sh cpasync run >>runs/cpasync-pair/batch.log 2>&1'],check=True)
        return
    with (OUT/'lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('微基准正在运行')
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(replay,PROFILES))
        report()


if __name__ == '__main__':
    main()
