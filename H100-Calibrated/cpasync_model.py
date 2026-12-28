"""Replay H100 cp.async probes in two waves using the isolated timing model."""
import argparse
import csv
import fcntl
import math
import os
import subprocess
import tempfile

import cpasync_pair as pair

OUT = pair.RUNS/'cpasync-model'
LIB = OUT/'lib'
LOG = OUT/'batch.log'
PRIOR = pair.RUNS/'cpasync-width/comparison.csv'


def waves():
    refs = pair.reference()
    focused = [k for k in refs if k.startswith(('cpasync_cta_', 'cpasync_bank_', 'cpasync_bytes_'))]
    return {'focus': focused, 'control': [k for k in refs if k not in focused]}


def compare(names, rows, dest):
    refs = pair.reference()
    with PRIOR.open(newline='') as f:
        prior = {v['name']: v for v in csv.DictReader(f)}
    if set(names) != rows.keys() or prior.keys() != refs.keys():
        raise ValueError('微基准记录缺失或重复')
    with tempfile.NamedTemporaryFile('w', dir=OUT, newline='', delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=[*prior[names[0]], 'model_GB_s', 'model_error_pct', 'model_L2_misses'])
        writer.writeheader()
        for name in names:
            v, ref = rows[name], refs[name]
            speed = float(ref['GB_s'])
            error = 100 * (v['GB_s']/speed - 1)
            if (v['name'] != name or v['config'] != ref['config'] or v['warmup'] != 1
                    or v['measured_hw_us'] != float(ref['event_us']) or speed != float(prior[name]['hardware_GB_s'])
                    or not math.isclose(v['vs_measured_pct'], error, abs_tol=1e-6)):
                raise ValueError('基准或计时不匹配：' + name)
            writer.writerow(dict(prior[name], model_GB_s=v['GB_s'], model_error_pct=error,
                                 model_L2_misses=v['L2_misses']))
    os.replace(f.name, dest)


def run():
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = {}
        for group, names in waves().items():
            key = 'model-' + group
            saved = pair.results(key)
            if saved.keys() != set(names):
                args = ['bash', 'run.sh', 'probes', '--hardware', pair.HW, '--cp-model',
                        '--cp-credits', '384', '--tma-reply', '2', '--tma-grants', '0',
                        '--wgmma-fp16', '3597', '--dram-queue', '13', '--smem-latency', '19',
                        '--l1-latency', '29', '--rop-latency', '246', '--dram-latency', '378',
                        '--workers', '8', '--only', *names]
                with (pair.OUT/(key+'.log')).open('w') as log:
                    subprocess.run(args, cwd=pair.ROOT, env={**os.environ, 'CALIBRATION_LIB':str(LIB)},
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                saved = pair.results(key)
            if group == 'focus':
                compare(names, saved, OUT/'focus.csv')
            rows.update(saved)
        compare(list(pair.reference()), rows, OUT/'comparison.csv')


def status():
    if not (OUT/'lock').exists():
        print('尚未启动')
        return
    with (OUT/'lock').open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            state = '运行中'
        else:
            state = '测量完成' if (OUT/'comparison.csv').exists() else '中断或出错'
        groups = waves()
        data = {k: pair.results('model-' + k) for k in groups}
        print(f"{state}：{sum(map(len, data.values()))}/{sum(map(len, groups.values()))}")
        for label, keys in [('CTA', 'cta'), ('Bank', 'bank'), ('搬运粒度', 'bytes')]:
            names = [n for n in groups['focus'] if n.startswith('cpasync_'+keys+'_')]
            print(f"{label}：{sum(n in data['focus'] for n in names)}/{len(names)}")
        print(f"其余对照：{len(data['control'])}/{len(groups['control'])}")
        for report in ('focus.csv', 'comparison.csv'):
            if (OUT/report).exists():
                print(OUT/report)
        if state == '中断或出错':
            print('日志：', LOG, pair.OUT/'model-focus.log', pair.OUT/'model-control.log')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'run', 'status'], nargs='?', default='status')
    action = parser.parse_args().action
    if action == 'status' or (OUT/'comparison.csv').exists():
        status()
    elif action == 'run':
        run()
    else:
        if not (LIB/'libcudart.so').is_file():
            raise SystemExit('缺少独立运行库：' + str(LIB))
        pair.OUT.mkdir(exist_ok=True)
        subprocess.run(['tmux', 'new-session', '-d', '-s', 'h100-cpasync-model', '-c', pair.ROOT,
                        'bash batch.sh model run >>runs/cpasync-model/batch.log 2>&1'], check=True)
