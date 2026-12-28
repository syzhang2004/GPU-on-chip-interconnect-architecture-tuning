"""Recompute diagnostics for explicit run directories, never for publication."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

from calibrate import ANCHORS, compare_latency, layout, name, stats


def measurements(path, refs, hardware=None):
    probes = path/'probes/job.json'
    jobs = json.loads(probes.read_text()) if probes.exists() else []
    for key in refs:
        folder = path/name(key)
        if (folder/'measurement.json').is_file():
            job = json.loads((folder/'job.json').read_text())
            job.update(name=folder.name, shape=key[1:], hw_tflops=refs[key])
            jobs.append(job)
    for job in jobs:
        folder = path/job['name']
        saved = folder/'measurement.json'
        if not saved.exists():
            continue  # a timed-out or invalid run never gets a measurement
        measurement = json.loads(saved.read_text())
        job['warmup'] = measurement['warmup']
        config = dict(re.findall(r'^-(\S+)\s+(\S+)', (folder/'gpgpusim.config').read_text(), re.M))
        mhz = float(config['gpgpu_clock_domains'].split(':')[0])
        row = stats((folder/'simulation.log').read_text(errors='replace'), job, mhz)
        if 'shape' in job:
            row.update(hw_tflops=job['hw_tflops'], error_pct=100*(row['tflops']/job['hw_tflops']-1))
        us = measurement.get('measured_hw_us')
        if hardware is not None:
            ref = hardware[job['name']]
            if ref['config'] != row['config']:
                raise ValueError(f"Kernel configuration mismatch: {job['name']}")
            us = float(ref['event_us'])
            compare_latency(row, ref)
            if not 0 < us < float('inf'):
                raise ValueError(f"Invalid hardware time: {job['name']}")
        if us is not None:
            row.update(measured_hw_us=us, vs_measured_pct=100*(us/row['event_us']-1))
            if 'shape' in job:
                row['measured_tflops'] = row['tflops']*row['event_us']/us
            elif 'GB_s' in row:
                row['measured_GB_s'] = job['bytes']/us/1000
        if 'shape' in job:
            row['reference'] = 'matched' if 'vs_measured_pct' in row else 'historical'
            row['gate_error_pct'] = row.get('vs_measured_pct', row['error_pct'])
        yield dict(run=path.name, launch_cycles=config['gpgpu_kernel_launch_latency'],
                   stable_channels=config['gpgpu_ipoly_channel_stable_l2slice'],
                   hash_mode=config['gpgpu_ipoly_non_power2_balanced'],
                   clocks=config['gpgpu_clock_domains'], rop=config['gpgpu_l2_rop_latency'],
                   remote=config['gpgpu_l2_partition_extra_latency'],
                   cp_credits=config['gpgpu_cp_async_max_inflight'],
                   cp_issue=config['gpgpu_cp_async_request_width'],
                   cp_reply=config['gpgpu_cp_async_response_width'],
                   tma_reply=config['gpgpu_tma_response_width'],
                   tma_grants=config.get('icnt_tma_reply_grants', '0'),
                   tma_dual_reply=config.get('icnt_tma_dual_reply', '0'),
                   tma_latency=config['ptx_opcode_latency_tma'],
                   smem_latency=config['gpgpu_smem_latency'], l1_latency=config['gpgpu_l1_latency'],
                   dram_queue=config['gpgpu_frfcfs_dram_sched_queue_size'],
                   wgmma_fp16=config['ptx_opcode_compute_throughput_wgmma'].split(',')[0],
                   dram_delay=config['dram_latency'], int_latency=config['ptx_opcode_latency_int'],
                   multi_req=config['icnt_multi_grant_request'], multi_reply=config['icnt_multi_grant_reply'], **row)


def check_run(path, refs, hardware, baseline):
    with baseline.open(newline='') as f:
        prior = list(csv.DictReader(f))
    previous = {r['name']: r for r in prior}
    expected = {name(k) for k in refs}
    anchors = {name(k) for k in ANCHORS}
    if len(prior) != len(expected) or set(previous) != expected:
        sys.exit('基线清单与待验收算子不一致')
    for label, old in previous.items():
        ref = hardware.get(label)
        if not ref or ref['config'] != old['config'] or float(ref['event_us']) != float(old['measured_hw_us']):
            sys.exit(f'基线与真机记录不匹配：{label}')
    seen = set()
    failures = []
    regressions = []
    profile = None
    for row in measurements(path, refs, hardware):
        label = row['name']
        if label not in expected or label in seen:
            sys.exit(f'非预期或重复的测量：{label}')
        config = (path/label/'gpgpusim.config').read_bytes()
        if profile is None:
            profile = config
        elif config != profile:
            sys.exit(f'模拟器配置不一致：{label}')
        seen.add(label)
        limit = 10 if label in anchors else 15
        error = row['gate_error_pct']
        old_error = float(previous[label]['gate_error_pct'])
        if not abs(error) < limit:
            failures.append(label)
            if abs(old_error) < limit:
                regressions.append(label)
        if label in anchors or label in failures:
            print(f'{label}: {error:+.2f}%（基线 {old_error:+.2f}%，要求 <{limit}%）')
    missing = expected - seen
    print(f'已测 {len(seen)}/{len(expected)}，通过 {len(seen)-len(failures)}，超标 {len(failures)}，缺测 {len(missing)}，回退 {len(regressions)}')
    for title, labels in [('缺测锚点', missing & anchors), ('缺测其他算子', missing - anchors),
                          ('超标算子', failures), ('从达标变为超标', regressions)]:
        if labels:
            print(title + '：' + ', '.join(sorted(labels)))
    return 1 if failures else 2 if missing else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--hardware', type=Path, help='Recompare every validated run with this hardware.csv')
    parser.add_argument('--check', type=Path, metavar='BASELINE', help='check one GEMM run against matched hardware and a baseline CSV, without publishing')
    args = parser.parse_args()
    _,refs = layout()
    hardware = None
    if args.hardware:
        with args.hardware.open(newline='') as f:
            hardware = {}
            for record in csv.DictReader(f):
                label = record['name']
                if label in hardware:
                    parser.error(f'Duplicate hardware measurement: {label}')
                hardware[label] = record
    if args.check:
        if hardware is None or len(args.runs) != 1 or not args.runs[0].is_dir():
            parser.error('--check requires --hardware and one existing GEMM run directory')
        sys.exit(check_run(args.runs[0], refs, hardware, args.check))
    rows = [row for path in args.runs for row in measurements(path, refs, hardware)]
    if not rows:
        sys.exit('No validated measurements')
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
