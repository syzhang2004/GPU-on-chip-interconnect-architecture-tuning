"""Write-pipeline timing sweeps against the existing matched H100 references."""
import argparse
import csv
import json
import os
import re
import subprocess
import tempfile

import cpasync_controls as batch
from focus import ROOT, RUNS

OUT = RUNS/'cpasync-stages'
TIMING = {'lat19': (19, 0), 'lat64': (64, 0), 'warp6': (19, 6),
          'warp8': (19, 8), 'warp10': (19, 10), 'warp12': (19, 12)}
GEMMS = ('cutlass_128_1024_2048', 'triton_8_5760_2880',
         *(k for k in batch.GEMMS if k != 'cutlass_128_1024_2048'))
PROBES = (*batch.PROBES, 'cpasync_warp_2', 'cpasync_warp_4')


def stats(folder, latency, interval):
    cfg = dict(line.split()[:2] for line in (folder/'gpgpusim.config').read_text().splitlines()
               if line.startswith('-gpgpu_cp_async_'))
    if (int(cfg['-gpgpu_cp_async_write_latency']), int(cfg['-gpgpu_cp_async_warp_interval'])) != (latency, interval):
        raise ValueError('写入参数不匹配：' + str(folder))
    job = json.loads((folder/'job.json').read_text())
    row = json.loads((folder/'measurement.json').read_text())
    log = (folder/'simulation.log').read_text(errors='replace')
    kernels = job['kernels'] if isinstance(job, dict) else 1
    index = row['warmup'] * kernels
    def series(key):
        vals = [int(n) for n in re.findall(r'^' + key + r' = (\d+)', log, re.M)]
        if len(vals) != index + kernels:
            raise ValueError(f'{folder}: {key} 缺测')
        return vals
    def delta(key):
        vals = series('cp_async_debug_' + key)
        return vals[index] - (vals[index-1] if index else 0)
    cycles = series('gpu_sim_cycle')[index:]
    writes = delta('write_active_sm_cycles')
    groups = delta('group_count')
    if (sum(cycles) != row['cycles'] or not writes or not groups or
            writes != delta('tx_completed') or delta('tx_started') != writes or
            delta('bytes_issued') != delta('bytes_completed') or delta('write_bytes') != delta('bytes_completed')):
        raise ValueError('事务或写入字节未守恒：' + str(folder))
    return dict(main_cycles=cycles[0], reduction_cycles=sum(cycles[1:]),
                write_bytes=delta('write_bytes'), active_sm_cycles=delta('copy_active_sm_cycles'),
                mean_queue_cycles=delta('write_queue_cycles')/writes,
                mean_group_cycles=delta('group_cycles')/groups,
                wait_warp_cycles=delta('waiting_warp_cycles'), rate_stalls=delta('rate_stalls'))


def run():
    # Reuse the control runner in this process, with a distinct namespace for
    # logs, replay directories and measurements. Publish only after validation.
    base_options = batch.options('rate48')
    batch.OUT = OUT
    batch.LIB = OUT/'lib'
    batch.REPORT = OUT/'comparison.csv'
    batch.PLAN = {key: (48, 2, 0, 384, 5) for key in TIMING}
    batch.GROUPS = {'固定写入延迟': ('lat19','lat64'), '同 Warp 写入间隔': tuple(TIMING)[2:]}
    batch.CASES = {'replay': GEMMS, 'probes': PROBES}
    batch.PROBES = PROBES
    def options(label):
        latency, interval = TIMING[label]
        return [*base_options, '--cp-write-latency', str(latency), '--cp-warp-interval', str(interval)]
    batch.options = options
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start','run','status'), nargs='?', default='status')
    action = parser.parse_args().action
    if action == 'status' or batch.REPORT.exists():
        batch.status()
    elif not (batch.LIB/'libcudart.so').is_file():
        raise SystemExit('缺少独立运行库：' + str(batch.LIB))
    elif action == 'start':
        subprocess.run(['tmux','new-session','-d','-s','h100-cpasync-stages','-c',ROOT,
                        'bash batch.sh stages run >>runs/cpasync-stages/batch.log 2>&1'], check=True)
    else:
        collect = batch.collect
        def report():
            rows = []
            for label, params in TIMING.items():
                for mode, names in batch.CASES.items():
                    dest = batch.directory(label, mode)
                    for name in names:
                        folder = dest/name
                        rows.append(dict(profile=label, name=name, latency=params[0], interval=params[1],
                                         **stats(folder, *params)))
            with tempfile.NamedTemporaryFile('w', dir=OUT, newline='', delete=False) as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            os.replace(f.name,OUT/'timing.csv')
            collect()
        batch.collect = report
        batch.run()


if __name__ == '__main__':
    run()
