"""Isolated cp.async sweeps. Rate 28 with two ports is shared by all three experiments."""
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

from focus import ROOT, RUNS, HW, SOURCE
from cpasync_pair import HW as PROBE_HW

OUT = RUNS/'cpasync-controls'
LIB = OUT/'lib'
REPORT = OUT/'comparison.csv'
GEMMS = ('cutlass_128_3072_4096', 'cutlass_128_1024_2048', 'cutlass_32_1024_2048',
         'cutlass_32_3072_4096', 'triton_8_3072_4096', 'cutlass_32_4096_7168',
         'triton_128_34816_5120')
PROBES = tuple('cpasync_' + s for s in ('cta_1','cta_4','bytes_4','bank_8','depth_1','source_hbm'))
GROUPS = {'响应带宽': ('rate28','rate32','rate40','rate48'),
          '突发响应': ('burst128','burst512'),
          '阻塞来源': ('single','no-bank','credits256','credits768')}
# All isolation runs use the original single port as their reference;
# compare single vs rate28 to isolate port count at the same byte rate.
PLAN = {'rate28': (28,2,0,384,5), 'burst128': (28,2,128,384,5),
        'single': (28,1,0,384,5), 'rate32': (32,2,0,384,5),
        'burst512': (28,2,512,384,5), 'no-bank': (28,1,0,384,0),
        'rate40': (40,2,0,384,5), 'credits256': (28,1,0,256,5),
        'rate48': (48,2,0,384,5), 'credits768': (28,1,0,768,5)}
CASES = {'replay': GEMMS, 'probes': PROBES}


def options(label):
    rate, ports, burst, credits, bank = PLAN[label]
    opts = ['--cp-model', '--cp-rate', str(rate), '--cp-ports', str(ports),
            '--cp-credits', str(credits), '--tma-reply', '2', '--tma-grants', '0',
            '--wgmma-fp16', '3597', '--dram-queue', '13', '--smem-latency', '19',
            '--l1-latency', '29', '--rop-latency', '246', '--dram-latency', '378']
    if burst:
        opts.extend(['--cp-burst', str(burst)])
    if not bank:
        opts.append('--cp-no-bank')
    return opts


def logfile(label, mode):
    return OUT/f'{label}-{mode}.log'


def directory(label, mode):
    if mode == 'replay':
        return RUNS/('replay-controls-' + label)
    log = logfile(label, mode)
    if log.exists():
        with log.open() as stream:
            for line in stream:
                path = Path(line.strip())
                if path.parent == RUNS and path.name.startswith('probes-'):
                    return path
    return None


def count(label, mode):
    dest = directory(label, mode)
    return sum((dest/n/'measurement.json').exists() for n in CASES[mode]) if dest else 0


def simulate(label, mode):
    cmd = ['bash','run.sh',mode,'--workers','1',*options(label)]
    if mode == 'replay':
        dest = directory(label,mode)
        dest.mkdir(exist_ok=True)
        cmd.extend(['--from-run',SOURCE,'--resume',dest,'--hardware',HW])
    else:
        if count(label,mode) == len(PROBES):
            return True
        cmd.extend(['--hardware',PROBE_HW])
    log = logfile(label,mode)
    with log.open('w') as f:
        result = subprocess.run([*cmd,'--only',*CASES[mode]], cwd=ROOT,
                                env={**os.environ, 'CALIBRATION_LIB':str(LIB)},
                                stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        print('FAILED',log,flush=True)
    return result.returncode == 0


def collect():
    rows = []
    fields = ('response_bytes','response_width','burst_bytes','max_inflight','bank_quarters')
    for mode, names in CASES.items():
        with (HW if mode == 'replay' else PROBE_HW).open(newline='') as f:
            refs = {v['name']:v for v in csv.DictReader(f)}
        for label, params in PLAN.items():
            dest = directory(label,mode)
            for name in names:
                folder = dest/name
                row = json.loads((folder/'measurement.json').read_text())
                cfg = dict(line.split()[:2] for line in (folder/'gpgpusim.config').read_text().splitlines()
                           if line.startswith('-gpgpu_cp_async_'))
                actual = tuple(int(cfg.get('-gpgpu_cp_async_'+field, '0')) for field in fields)
                ref = refs[name]
                err = 100*(float(ref['event_us'])/row['event_us'] - 1)
                if (actual != params or row['name'] != name or row['config'] != ref['config']
                        or row['measured_hw_us'] != float(ref['event_us'])
                        or not math.isclose(err, row['vs_measured_pct'], abs_tol=1e-6)):
                    raise ValueError(f'配置或计时不匹配：{folder}')
                rows.append(dict(profile=label, **dict(zip(fields,params)), name=name,
                                 hw_us=ref['event_us'], sim_us=row['event_us'], error_pct=err,
                                 cycles=row['cycles'], L2_misses=row['L2_misses'], directory=folder))
    with tempfile.NamedTemporaryFile('w',dir=OUT,delete=False,newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name,REPORT)


def run():
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if REPORT.exists():
            return
        with ThreadPoolExecutor(12) as pool:
            jobs = [pool.submit(simulate,label,mode) for mode in CASES for label in PLAN]
            results = [job.result() for job in jobs]
        if not all(results):
            raise SystemExit('测量出错，详见上方日志')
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
        done = {label:sum(count(label,mode) for mode in CASES) for label in PLAN}
        total = sum(map(len,CASES.values()))
        print(f'{state}：{sum(done.values())}/{total*len(PLAN)}')
        for group, labels in GROUPS.items():
            print(f'{group}：{sum(done[k] for k in labels)}/{total*len(labels)}',
                  '  '.join(f'{k}={done[k]}/{total}' for k in labels))
        if state == '测量完成':
            print('对照表：',REPORT)
        else:
            print('日志目录：',OUT)
            for label in PLAN:
                for mode in CASES:
                    log = logfile(label,mode)
                    if log.exists() and 'FAILED' in log.read_text(errors='replace'):
                        print('测量失败：',log)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('start','run','status'),nargs='?',default='status')
    action = parser.parse_args().action
    if action == 'status' or REPORT.exists():
        status()
    elif not (LIB/'libcudart.so').is_file():
        raise SystemExit('缺少运行库：' + str(LIB))
    elif action == 'run':
        run()
    else:
        subprocess.run(['tmux','new-session','-d','-s','h100-cpasync-controls','-c',ROOT,
                        'bash batch.sh controls run >>runs/cpasync-controls/batch.log 2>&1'],check=True)
