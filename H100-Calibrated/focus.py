"""Run isolated cp1 sensitivity tests; only the full sweep can qualify for publication."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from calibrate import ANCHORS, ROOT, name

RUNS = ROOT/'runs'
BASE = RUNS/'all-cp1-246-378'
HW = ROOT/'hardware-GTmDwRri/hardware.csv'
SOURCE = RUNS/'anchors-baseline-f77rw3ef'
ANCHOR_NAMES = {name(k) for k in ANCHORS}
# Put the slowest cases first. Compare width at fixed credits, then vary credits.
COPIES = ('cutlass_128_3072_4096', 'cutlass_32_3072_4096', 'cutlass_32_1024_2048')
CONTROL = ('triton_128_28672_4096', 'cutlass_32_4096_7168', 'cutlass_8_5760_2880',
           'cutlass_128_1024_2048', 'cutlass_8_1024_2048')
STREAM = ('triton_32_59136_8192', 'cutlass_128_43008_5376', 'triton_128_4096_7168')
# Width, credits, DRAM queue, extra lane period, workers, cases.
FOCUS = {
    'dram16': (1, 256, 16, None, 3, STREAM),
    'dram8': (1, 256, 8, None, 3, STREAM),
    'cp2': (2, 256, 32, None, 2, COPIES + CONTROL[:1]),
    'cp2-192': (2, 192, 32, None, 2, COPIES + CONTROL),
    'cp2-128': (2, 128, 32, None, 2, COPIES + CONTROL),
}
CASES = (('cutlass_512_57344_8192',) + STREAM + COPIES + CONTROL +
         ('cutlass_8_3072_4096', 'triton_128_1024_2048', 'triton_128_3072_4096',
          'triton_8_3072_4096', 'triton_32_4096_7168', 'cutlass_32_57344_8192'))
BALANCE = {
    'p4-q12': (2, 256, 12, 4, 6, CASES),
    'p2-q14': (2, 256, 14, 2, 6, CASES),
}


# Isolate each change against p4-q12 before combining them in a full sweep.
HOT = ('cutlass_128_1024_2048', *COPIES, 'cutlass_8_1024_2048', 'cutlass_8_5760_2880')
COLD = ('cutlass_512_34816_5120', 'triton_128_43008_5376', 'triton_128_4096_7168')
REFINE = {
    **{f'p{period}-q12': (2, 256, 12, period, 2, HOT) for period in (8, 16, 32)},
    **{f'p4-q{depth}': (2, 256, depth, 4, 3, COLD) for depth in (13, 14)},
}


# Same cases and DRAM queue for the unrestricted control and CTA arbitration.
LANE_CASES = (*HOT, 'triton_128_43008_5376', 'cutlass_32_4096_7168',
              'cutlass_8_4096_7168', 'cutlass_8_3072_4096')
LANES = {
    'shared-p4-q13': (2, 256, 13, 4, 3, LANE_CASES),
    **{f'cta-p{period}-q13': (2, 256, 13, period, 3, LANE_CASES)
       for period in (1, 2, 4)},
}


CREDIT_CASES = tuple(sorted(LANE_CASES, key=lambda k: -int(k.split('_')[2])))
CREDITS = {f'cta-p1-q13-c{n}': (2, n, 13, 1, 3, CREDIT_CASES)
           for n in (272, 288, 320, 384)}


def folder(label):
    return RUNS/('replay-focus-' + label)


def simulation_command(mode, dest, profile, workers, *, distinct_cta=False):
    width, credits, queue, period, _, cases = profile
    cmd = ['bash', 'run.sh', mode, '--resume', dest, '--from-run', SOURCE,
           '--hardware', HW, '--cp-reply', str(width), '--cp-credits', str(credits),
           '--tma-reply', '2', '--tma-grants', '0', '--wgmma-fp16', '3597',
           '--dram-queue', str(queue), '--smem-latency', '19', '--l1-latency', '29',
           '--rop-latency', '246', '--dram-latency', '378', '--workers', str(workers)]
    if period is not None:
        cmd.extend(['--cp-lane-period', str(period)])
    if distinct_cta:
        cmd.append('--cp-distinct-cta')
    if mode == 'replay':
        cmd.extend(['--only', *cases])
    return cmd


def replay(label):
    dest = folder(label)
    dest.mkdir(exist_ok=True)
    distinct = PLAN is CREDITS or (PLAN is LANES and label != 'shared-p4-q13')
    cmd = simulation_command('replay', dest, PLAN[label], PLAN[label][-2], distinct_cta=distinct)
    with (OUT/(label+'.log')).open('a') as log:
        result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, 'CALIBRATION_LIB': str(LIB)})
    return result.returncode


def collect():
    rows = []
    for label, (*_, cases) in PLAN.items():
        for case in cases:
            path = folder(label)/case/'measurement.json'
            if not path.exists():
                continue
            row = json.loads(path.read_text())
            baseline = json.loads((BASE/case/'measurement.json').read_text())
            if (row['reference'] != 'matched' or baseline['reference'] != 'matched' or
                    any(row[k] != baseline[k] for k in ('config', 'warmup', 'measured_hw_us'))):
                sys.exit('真机基准或算子配置不一致：' + case)
            error = row['gate_error_pct']
            limit = 10 if case in ANCHOR_NAMES else 15
            rows.append(dict(profile=label, name=case, cp1_error_pct=baseline['gate_error_pct'],
                             error_pct=error, limit_pct=limit, passed=abs(error) < limit,
                             sim_us=row['event_us'], hw_us=row['measured_hw_us']))
    return rows


def status():
    running = False
    if (OUT/'lock').exists():
        with (OUT/'lock').open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                running = True
    rows = collect()
    total = sum(len(group[-1]) for group in PLAN.values())
    failed = sum(not row['passed'] for row in rows)
    if running:
        state = '运行中'
    elif (OUT/'done').exists() and len(rows) == total:
        state = '测量完成'
    elif (OUT/'lock').exists():
        state = '运行出错或中断，查看 ' + str(OUT/'batch.log')
    else:
        state = '尚未启动'
    print(f'{state}：已测 {len(rows)}/{total}，通过 {len(rows)-failed}，超标 {failed}')
    for label, (*_, cases) in PLAN.items():
        group = [row for row in rows if row['profile'] == label]
        print(f"{label}: {len(group)}/{len(cases)}，超标 {sum(not row['passed'] for row in group)}")
    if state == '测量完成':
        print('对照表：', OUT/'comparison.csv')


def run():
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('复测已在运行')
        (OUT/'done').unlink(missing_ok=True)
        with ThreadPoolExecutor(len(PLAN)) as pool:
            codes = dict(zip(PLAN, pool.map(replay, PLAN)))
        rows = collect()
        if rows:
            with tempfile.NamedTemporaryFile('w', dir=OUT, delete=False, newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            os.replace(f.name, OUT/'comparison.csv')
        if any(codes.values()) or len(rows) != sum(len(group[-1]) for group in PLAN.values()):
            sys.exit(f'复测失败，查看对应分组日志：{codes}')
        (OUT/'done').touch()
    status()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'run', 'start'), default='start', nargs='?')
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument('--balance', dest='batch', action='store_const', const='balance')
    profiles.add_argument('--refine', dest='batch', action='store_const', const='refine')
    profiles.add_argument('--lanes', dest='batch', action='store_const', const='lanes')
    profiles.add_argument('--credits', dest='batch', action='store_const', const='credits')
    args = parser.parse_args()
    action = args.action
    batch = args.batch or 'focus'
    PLAN = {'focus': FOCUS, 'balance': BALANCE, 'refine': REFINE, 'lanes': LANES,
            'credits': CREDITS}[batch]
    OUT = RUNS/('focus-cp1' if batch == 'focus' else 'focus-' + batch)
    LIB = RUNS/{'focus': 'idle-voq-alagj8vl', 'lanes': 'cta-lanes',
                'credits': 'cta-lanes'}.get(batch, 'balanced')/'lib'
    if action == 'status':
        status()
    elif action == 'run':
        run()
    else:
        OUT.mkdir(exist_ok=True)
        if not (LIB/'libcudart.so').is_file():
            sys.exit(f'缺少模拟器运行库：{LIB}')
        subprocess.run(['tmux', 'new-session', '-d', '-s', 'h100-' + OUT.name, '-c', ROOT,
                        f'bash batch.sh {batch} run >>runs/{OUT.name}/batch.log 2>&1'], check=True)
        print(f'已提交。查看进度：bash batch.sh {batch} status')
