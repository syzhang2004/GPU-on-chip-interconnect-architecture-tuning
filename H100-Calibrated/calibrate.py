"""Local FlashGPU calibration. Only 'publish' can replace result.csv."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
OP = ROOT/'operator'
sys.path.insert(0, str(OP))
from hardware import event_time, metrics, suite_jobs, timing_fields

CONFIG = ROOT/'simulator/configs/SM90_H100'
ANCHORS = [('cutlass', 8, 5760, 2880), ('triton', 32, 59136, 8192), ('cutlass', 512, 57344, 8192)]


def name(key):
    return '_'.join(map(str, key))


def layout():
    with (ROOT.parent/'model_weight.csv').open(encoding='utf-8-sig') as f:
        names, hidden, inter, kinds = csv.reader(f)
    models = {n: (t.lower(), int(i)*2, int(k)) for n,t,i,k in
              zip(names[1:], kinds[1:], inter[1:], hidden[1:], strict=True)}
    with (ROOT.parent/'h100/result_h100.csv').open() as f:
        header, *rows = csv.reader(f)
    refs, cells = {}, [header]
    for kind, m, fw, *rates in rows:
        if fw not in ('cutlass', 'triton'):
            continue
        row = [kind, m, fw]
        for model, value in zip(header[3:], rates, strict=True):
            typ, n, k = models[model]
            if typ != kind.lower():
                row.append('null')
                continue
            key = fw, int(m), n, k
            if refs.setdefault(key, float(value)) != float(value):
                raise ValueError(f'Inconsistent references: {key}')
            row.append(key)
        cells.append(row)
    if len(refs) != 54 or len(cells) != 13:
        raise ValueError('Incomplete hardware references')
    return cells, refs


def prepare(key, dest):
    fw,m,n,k = key
    dest.mkdir(exist_ok=True)
    subprocess.run([os.environ['TRITON_PYTHON'], OP/'gemm/prepare.py', '--out', dest,
                    '--framework', fw, '--m', str(m), '--n', str(n), '--k', str(k)], check=True)
    return load_job(key, dest)


def load_job(key, dest):
    _,m,n,k = key
    job = json.loads((dest/'job.json').read_text())
    # 160 slices x 128 sets x 20 ways x 128 B. Include both inputs and output.
    return dict(job, name=name(key), folder=dest.name, shape=[m,n,k],
                warmup=int(2*(m*k+n*k+m*n) <= 50*1024**2))


def replay_job(key, folder, args, *, resume=False):
    label = name(key)
    source = args.from_run/label
    job = load_job(key, source)
    if {k:v for k,v in job.items() if k != 'env'} != args.native_jobs[label]:
        raise ValueError(f'Hardware job differs: {label}')
    files = ['host', 'job.json']
    if key[0] == 'cutlass':
        files.append('cutlass.ptx')
    else:
        kernels = ['kernel' if job['config'].startswith('tma:') else 'matmul_kernel']
        if job['kernels'] == 2:
            kernels.append('reduce_splitk_kernel')
        files.extend(k+ext for k in kernels for ext in ('.cubin', '.ptx'))
    if not resume:
        folder.mkdir()
    for file in files:
        path = folder/file
        if not resume:
            shutil.copy2(source/file, path)
        if file == 'host' or file.endswith('.cubin'):
            expected = args.checksums.get(f'{label}/{file}')
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Hardware binary differs: {path}')
        elif resume and path.read_bytes() != (source/file).read_bytes():
            raise ValueError(f'Replay input changed: {path}')
    return job


def persistent_test(dest, args):
    # Three tiles on one CTA exercise reuse of the output tensor descriptor.
    from gemm.prepare import prepare_cutlass
    path = dest/'persistent'
    path.mkdir()
    dims = (256, 384, 128)
    row = {'cutlass_config':'TMA_128x256x64_swap1', 'cutlass_split_k':1}
    env, cfg, kernels = prepare_cutlass(path, row, *dims, single_sm=True)
    job = dict(name=path.name, folder=path.name, cmd=['./host'], env=env,
               config=cfg, kernels=kernels, warmup=0, bytes=0)
    simulate(job, dest, args)
    log = (path/'simulation.log').read_text(errors='replace')
    if not re.search(r'^gpu_tot_issued_cta = 1$', log, re.M):
        raise RuntimeError('persistent regression did not use one CTA')


def probes(dest):
    dest.mkdir(exist_ok=True)
    subprocess.run(['bash', OP/'probes/build.sh', dest], check=True)
    return [dict(j, folder=dest.name) for j in json.loads((dest/'job.json').read_text())]


TMA_PREFIXES = ('tma_load_', 'tma_latency_')


def suite_probes(dest, suite):
    transfer = suite == 'transfer'
    flag, prefixes = {
        'transfer': ('-DSIM_TMA_LOAD', TMA_PREFIXES),
        'memory': ('-DSIM_CHASE', ('latency_',)),
        'cpasync': ('-DSIM_CPASYNC', ('cpasync_',)),
        'groups': ('-DSIM_GROUPS', ('groups_',)),
    }[suite]
    dest.mkdir(exist_ok=True)
    cuda = Path(os.environ['CUDA_INSTALL_PATH'])
    binary = dest/'host'
    subprocess.run([cuda/'bin/nvcc', '-std=c++17', '-O3', '-lineinfo', '--cudart', 'shared',
                    flag, '-gencode', 'arch=compute_90,code=[sm_90,compute_90]',
                    '-L'+str(cuda/'lib64/stubs'), OP/'probes'/(suite+'.cu'), '-lcuda',
                    '-o', binary], check=True)
    subprocess.run([cuda/'bin/cuobjdump', '--extract-ptx', 'all', 'host'], cwd=dest, check=True)
    ptx, = dest.glob('*.ptx')
    ptx = ptx.replace(dest/(suite+'.ptx'))
    jobs = []
    # CUDA registration loads the simulator before main(), even for --list.
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        shutil.copytree(CONFIG, tmp, dirs_exist_ok=True)
        env = dict(os.environ, CUOBJDUMP_SIM_FILE=str(ptx))
        listing = subprocess.check_output([binary, '--list'], cwd=tmp, env=env, text=True)
    for line in listing.splitlines():
        if not line.startswith(prefixes):
            continue
        label, payload, work = line.split()
        # The pointer chase warms its own ring before reading clock64.
        jobs.append(dict(name=label, config=label, bytes=int(payload), kernels=1, suite=suite,
                         cmd=['./host', label], env={'CUOBJDUMP_SIM_FILE': ptx.name},
                         warmup=int(suite in ('cpasync','groups') or (transfer and '_l2_' in label)),
                         folder=dest.name))
        if suite == 'groups' and int(work):
            jobs[-1]['flops'] = int(work)
    (dest/'job.json').write_text(json.dumps(jobs, indent=2)+'\n')
    return jobs


def build_suite(path, label):
    cuda = Path(os.environ['CUDA_INSTALL_PATH'])
    binary = path/label
    subprocess.run([cuda/'bin/nvcc', '-std=c++17', '-O3', '-lineinfo', '-arch=sm_90a',
                    '--expt-relaxed-constexpr', '--cudart', 'shared',
                    '-I'+str(Path.home()/'cutlass/include'), '-L'+str(cuda/'lib64/stubs'),
                    OP/'probes'/(label+'.cu'), '-lcuda', '-Xlinker', '-rpath', '-Xlinker',
                    str(cuda/'lib64'), '-o', binary], check=True)
    return binary, suite_jobs(binary)


def copy_bundle(path, suite):
    jobs = [j for j in probes(path/'probes') if j['name'] in ('launch', 'clock_loaded')]
    for job in jobs:
        job.pop('env', None)
    binary, cases = build_suite(path/'probes', suite)
    files = {'hardware.py': OP/'hardware.py', 'probes/host': path/'probes/host',
             'probes/'+suite: binary}
    write_bundle(path, ROOT/f'h100-{suite}.tar.gz', files, jobs + cases)


def bundle(path, pool, source):
    jobs = probes(path/'probes')
    if source:
        # Replay even the GEMMs that failed output checks in simulation.
        # Package only the native launchers and cubins, never simulator code.
        for key in layout()[1]:
            folder = source/name(key)
            job = load_job(key, folder)
            if job['cmd'] != ['./host']:
                raise ValueError(f'Unexpected GEMM launcher: {folder}')
            jobs.append(job)
        output = ROOT/'h100-full.tar.gz'
    else:
        source = path
        jobs += list(pool.map(lambda key: prepare(key, path/name(key)), ANCHORS))
        output = ROOT/'h100.tar.gz'
    files = {'probes/host': path/'probes/host', 'hardware.py': OP/'hardware.py'}
    for job in jobs:
        job.pop('env', None)
        if 'shape' not in job:
            continue
        label = job['name']
        folder = source/label
        files[label+'/host'] = folder/'host'
        if label.startswith('triton_'):
            main = 'kernel' if job['config'].startswith('tma:') else 'matmul_kernel'
            for kernel in [main] + (['reduce_splitk_kernel'] if job['kernels'] == 2 else []):
                files[label+'/'+kernel+'.cubin'] = folder/(kernel+'.cubin')
    if output.name == 'h100-full.tar.gz':
        for binary, cases in pool.map(lambda label: build_suite(path/'probes', label),
                                      ('tensor', 'transfer', 'pipeline', 'memory')):
            files['probes/'+binary.name] = binary
            jobs.extend(cases)
            print(binary.name, len(cases), 'cases')
        if len({job['name'] for job in jobs}) != len(jobs):
            raise ValueError('Duplicate benchmark name')
    write_bundle(path, output, files, jobs)


def write_bundle(path, output, files, jobs):
    runtime = Path(os.environ['CUDA_INSTALL_PATH'])/'lib64/libcudart.so.12'
    files['lib/libcudart.so.12'] = runtime.resolve(strict=True)
    (path/'jobs.json').write_text(json.dumps(jobs, indent=2))
    files['jobs.json'] = path/'jobs.json'
    (path/'SHA256SUMS').write_text(''.join(
        hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + rel + '\n'
        for rel,p in files.items()))
    files['SHA256SUMS'] = path/'SHA256SUMS'
    with tarfile.open(path/output.name, 'w:gz', dereference=True) as tf:
        for rel,p in files.items():
            tf.add(p, arcname='h100/'+rel, recursive=False)
    shutil.move(path/output.name, output)
    print(output, len(jobs), 'jobs')


def config(args):
    text = (CONFIG/'gpgpusim.config').read_text()
    overrides = {'enable_ptx_file_line_stats':0, 'gpgpu_perf_sim_memcpy':0,
                 'gpgpu_flush_l2_cache':0, 'icnt_multi_grant_request':int(args.network in ('request','both')),
                 'icnt_multi_grant_reply':int(args.network in ('reply','both'))}
    if args.cp_model:
        overrides.update(gpgpu_cp_async_response_width=args.cp_ports or 1, gpgpu_cp_async_distinct_cta=0,
                         gpgpu_cp_async_response_bytes=args.cp_rate or 28,
                         gpgpu_cp_async_bank_quarters=0 if args.cp_no_bank else 5,
                         ptx_opcode_initiation_cp_async=4, ptx_opcode_initiation_cp_async_commit=3,
                         ptx_opcode_initiation_cp_async_wait=1)
        if args.cp_write_latency:
            overrides['gpgpu_cp_async_write_latency'] = args.cp_write_latency
            overrides['gpgpu_cp_async_warp_interval'] = args.cp_warp_interval
            for key in ('warp_bytes', 'window_bytes', 'write_rate'):
                value = getattr(args, 'cp_' + key)
                if value:
                    overrides['gpgpu_cp_async_' + key] = value
        if args.cp_split_quarters:
            overrides['gpgpu_cp_async_split_quarters'] = args.cp_split_quarters
        if args.cp_slice_pct:
            overrides['gpgpu_cp_async_slice_pct'] = args.cp_slice_pct
            overrides['gpgpu_cp_async_reuse_ticks'] = args.cp_reuse_ticks
        if args.cp_burst:
            overrides['gpgpu_cp_async_burst_bytes'] = args.cp_burst
    if args.cp_reply is not None:
        overrides['gpgpu_cp_async_response_width'] = args.cp_reply
    if args.cp_credits is not None:
        overrides['gpgpu_cp_async_max_inflight'] = args.cp_credits
    if args.cp_lane_period is not None:
        overrides['gpgpu_cp_async_extra_lane_period'] = args.cp_lane_period
    if args.cp_distinct_cta:
        overrides['gpgpu_cp_async_distinct_cta'] = 1
    if args.tma_reply is not None:
        overrides['gpgpu_tma_response_width'] = args.tma_reply
    if args.tma_grants is not None:
        overrides['icnt_tma_reply_grants'] = args.tma_grants
    if args.tma_dual_reply:
        overrides['icnt_tma_dual_reply'] = 1
    if args.tma_latency is not None:
        overrides['ptx_opcode_latency_tma'] = args.tma_latency
    if args.smem_latency is not None:
        overrides['gpgpu_smem_latency'] = args.smem_latency
    if args.l1_latency is not None:
        overrides['gpgpu_l1_latency'] = args.l1_latency
    if args.rop_latency is not None:
        overrides['gpgpu_l2_rop_latency'] = args.rop_latency
    if args.dram_latency is not None:
        overrides['dram_latency'] = args.dram_latency
    if args.wgmma_fp16 is not None:
        key = 'ptx_opcode_compute_throughput_wgmma'
        rates = re.search(rf'^-{key}\s+(\S+)', text, re.M)[1].split(',')
        rates[0] = str(args.wgmma_fp16)
        overrides[key] = ','.join(rates)
    if args.dram_queue is not None:
        overrides['gpgpu_frfcfs_dram_sched_queue_size'] = args.dram_queue
    if args.stable_channels:
        overrides['gpgpu_ipoly_channel_stable_l2slice'] = 1
    if args.launch_cycles is not None:
        overrides['gpgpu_kernel_launch_latency'] = args.launch_cycles
    if args.mhz:
        clocks = re.search(r'^-gpgpu_clock_domains\s+(\S+)', text, re.M)[1].split(':')
        clocks[0] = str(args.mhz)
        overrides['gpgpu_clock_domains'] = ':'.join(clocks)
    for k,v in overrides.items():
        line = f'-{k} {v}'
        text, count = re.subn(rf'^-{k}\s+\S+', line, text, flags=re.M)
        if not count:
            text += '\n'+line+'\n'
    return text


def stats(log, job, mhz):
    us = event_time(log)
    kernels = job['kernels']
    count = kernels*(1+job['warmup'])
    def counters(label):
        values = list(map(int, re.findall(rf'^{label} = (\d+)', log, re.M)))
        if len(values) != count:
            raise ValueError((label, count, values))
        return [0]+values
    def delta(label):
        values = counters(label)
        return values[-1]-values[-1-kernels]
    cycles = delta('gpu_tot_sim_cycle')
    if not math.isclose(cycles, us*mhz, abs_tol=0.1, rel_tol=1e-6):
        raise ValueError(f'CUDA events disagree with timed kernel cycles: {us} us vs {cycles}/{mhz}')
    row = dict(name=job['name'], config=job.get('config',''), warmup=job['warmup'],
               MHz=mhz, cycles=cycles, event_us=us, **metrics(job, us))
    if job['name'].startswith(('tma_latency_', 'latency_')):
        row['cycles_per_transfer'] = timing_fields(job, log)['cycles']
    if job['warmup'] and 'shape' in job:
        row['cold_tflops'] = metrics(job, counters('gpu_tot_sim_cycle')[kernels]/mhz)['tflops']
    clock = re.search(r'^CLOCK_MHZ=([\d.]+)', log, re.M)
    if clock:
        row['clock_MHz'] = float(clock[1])
    if job['warmup']:
        row['cold_cycles'] = counters('gpu_tot_sim_cycle')[kernels]
    for metric in ('accesses','misses','pending_hits'):
        values = counters('L2_total_cache_'+metric)
        row['L2_'+metric] = values[-1]-values[-1-kernels]
        if job['warmup']:
            row['cold_L2_'+metric] = values[kernels]
    outputs = re.findall(r'^Req_Network_output_pushes_top = (\d+):(\d+)', log, re.M)
    if outputs and counters('Req_Network_injected_packets_num')[-1]:
        # Lifetime maximum vs average across 80 channels x 2 subpartitions.
        row['slice_max_over_avg'] = 160*int(outputs[-1][1])/counters('Req_Network_injected_packets_num')[-1]
    for net in ('Req','Reply'):
        prefix = net+'_Network_'
        packets = delta(prefix+'injected_packets_num')
        row[net+'_packets'] = packets
        for stage in ('input','output'):
            if packets:
                row[net+'_'+stage+'_icnt_cycles'] = delta(prefix+stage+'_packet_cycles')/packets
    return row


def simulate(job, dest, args):
    folder = dest/job['name']
    folder.mkdir(exist_ok=True)
    if folder != dest/job['folder']:
        for p in (dest/job['folder']).iterdir():
            if p.is_file():
                os.link(p, folder/p.name)
    text = config(args)
    (folder/'gpgpusim.config').write_text(text)
    for p in CONFIG.iterdir():
        if p.name != 'gpgpusim.config':
            shutil.copyfile(p, folder/p.name)
    env = {**os.environ, **job['env'], 'WARMUP':str(job['warmup'])}
    deps = subprocess.check_output(['ldd',job['cmd'][0]], cwd=folder, env=env, text=True)
    # The simulator's driver and runtime are symlinks to the same ELF object.
    # ldd only displays the first dependency that loaded that object.
    libs = re.findall(r'^\s*libcuda(?:rt)?\.so[^ ]* => (\S+)', deps, re.M)
    runtime = Path(os.environ['SIMLIB'])/'libcudart.so'
    if 'not found' in deps or not libs or not all(runtime.samefile(lib) for lib in libs):
        raise RuntimeError(deps)
    path = folder/'simulation.log'
    print('START', job['name'], 'warmup', job['warmup'])
    with path.open('w') as log:
        subprocess.run(['stdbuf','-oL','-eL',*map(str,job['cmd'])], cwd=folder, env=env,
                       stdout=log, stderr=subprocess.STDOUT, timeout=args.seconds, check=True)
    row = evaluate(job, path, text, args)
    with tempfile.NamedTemporaryFile(mode='w', dir=folder, delete=False) as tmp:
        json.dump(row, tmp, indent=2)
    os.replace(tmp.name, folder/'measurement.json')
    print(row)
    return row


def compare_latency(row, reference):
    if 'cycles_per_transfer' in row:
        measured = float(reference['cycles'])
        if not math.isfinite(measured) or measured <= 0:
            raise ValueError(f"Invalid hardware latency: {row['name']}")
        row['measured_cycles_per_transfer'] = measured
        row['latency_error_pct'] = 100*(row['cycles_per_transfer']/measured-1)


def evaluate(job, path, text, args):
    mhz = float(re.search(r'^-gpgpu_clock_domains\s+([\d.]+):', text, re.M)[1])
    row = stats(path.read_text(errors='replace'), job, mhz)
    row.update(network=args.network, stable_channels=args.stable_channels,
               launch_cycles=int(re.search(r'^-gpgpu_kernel_launch_latency\s+(\d+)', text, re.M)[1]))
    if args.hardware:
        reference = args.hardware.get(job['name'])
        if reference:
            if reference['config'] != row['config']:
                raise ValueError('Different hardware and simulator kernel configurations')
            row['measured_hw_us'] = float(reference['event_us'])
            compare_latency(row, reference)
            row['vs_measured_pct'] = 100*(row['measured_hw_us']/row['event_us']-1)
    if 'shape' in job:
        key = (job['name'].split('_')[0], *job['shape'])
        row['hw_tflops'] = args.refs[key]
        row['error_pct'] = 100*(row['tflops']/args.refs[key]-1)
        # One reference per comparison. Retain the historical error for
        # diagnostics, but do not require two disjoint tolerance intervals.
        row['reference'] = 'matched' if 'vs_measured_pct' in row else 'historical'
        row['gate_error_pct'] = row.get('vs_measured_pct', row['error_pct'])
    return row


def resume_job(key, folder, args):
    # Only accept a completed job from this run, never a cell from result.csv.
    # Recompute timing, warmup, output validation and errors from the raw log.
    text = config(args)
    if (folder/'gpgpusim.config').read_text() != text:
        raise ValueError(f'Configuration changed: {folder.name}')
    path = folder/'simulation.log'
    if path.stat().st_mtime_ns < (Path(os.environ['SIMLIB'])/'libcudart.so').stat().st_mtime_ns:
        raise ValueError(f'Simulator rebuilt since {folder.name}')
    saved = json.loads((folder/'measurement.json').read_text())
    row = evaluate(load_job(key, folder), path, text, args)
    if row != saved:
        raise ValueError(f'Measurement or reference changed: {folder.name}')
    print('VERIFIED', folder.name, row['gate_error_pct'])
    return row


def publish(cells, values):
    # No old simulation data is loaded. Materialize all cells before writing.
    rows = [[f'{values[x]:.2f}' if isinstance(x,tuple) else x for x in row] for row in cells]
    with tempfile.NamedTemporaryFile(mode='w', dir=ROOT, delete=False, newline='') as f:
        csv.writer(f, lineterminator='\n').writerows(rows)
    os.replace(f.name, ROOT/'result.csv')


def run(args, dest, pool):
    cells, args.refs = layout()
    failures = []
    results = {}
    def measure(item):
        label = name(item) if isinstance(item,tuple) else item['name']
        try:
            folder = dest/label
            if args.resume and folder.exists():
                if (folder/'measurement.json').is_file():
                    if args.from_run:
                        replay_job(item, folder, args, resume=True)
                    return resume_job(item, folder, args)
                # Partial executions cannot contribute even if the log contains
                # an event. Keep their diagnostic files outside the active run.
                archive = Path(tempfile.mkdtemp(prefix='incomplete-', dir=dest))
                folder.rename(archive/label)
            if args.from_run:
                job = replay_job(item, folder, args)
            else:
                job = prepare(item,folder) if isinstance(item,tuple) else item
            return simulate(job,dest,args)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
            print('FAILED',label,err, file=sys.stderr)
            failures.append(label)
            return None
    if args.mode == 'probes':
        if args.only and all(n.startswith('cpasync_') for n in args.only):
            jobs = suite_probes(dest/'probes', 'cpasync')
        elif args.only and all(n.startswith('groups_') for n in args.only):
            jobs = suite_probes(dest/'probes', 'groups')
        elif args.only and all(n.startswith(TMA_PREFIXES) for n in args.only):
            jobs = suite_probes(dest/'probes', 'transfer')
        elif args.only and all(n.startswith('latency_') for n in args.only):
            jobs = suite_probes(dest/'probes', 'memory')
        else:
            jobs = probes(dest/'probes')
        if args.only:
            missing = set(args.only) - {job['name'] for job in jobs}
            if missing:
                sys.exit('Unknown probes (run TMA and pointer chases separately): '+', '.join(sorted(missing)))
            jobs = [j for j in jobs if j['name'] in args.only]
        else:
            jobs = [j for j in jobs if not j.get('hardware_only')]
        if not jobs:
            sys.exit('No selected probes')
        for _ in pool.map(measure,jobs):
            pass
        return not failures
    if args.mode == 'replay':
        keys = {name(k): k for k in args.refs}
        if not args.only or set(args.only) - keys.keys():
            sys.exit('replay requires known GEMM names via --only')
        for _ in pool.map(measure, (keys[n] for n in dict.fromkeys(args.only))):
            pass
        return not failures
    # Launch the largest shapes first to avoid a long tail on a parallel run.
    others = sorted((k for k in args.refs if k not in ANCHORS),
                    key=lambda k: math.prod(k[1:]), reverse=True)
    groups = (ANCHORS, others)
    if args.continue_on_threshold:
        # Check saved anchors first. New anchors have priority, but collection
        # need not wait for their timings before filling the other workers.
        saved = [k for k in ANCHORS if args.resume and
                 (dest/name(k)/'measurement.json').is_file()]
        groups = (saved, [k for k in ANCHORS if k not in saved] + others)
    for keys in groups:
        if args.only:
            keys = [k for k in keys if name(k) in args.only]
            if not keys:
                sys.exit('No selected anchors')
        over_limit = {10: [], 15: []}
        for key, row in zip(keys, pool.map(measure, keys)):
            if row is None:
                continue
            if args.mode == 'publish':
                results[key] = row['tflops']
            threshold = 10 if key in ANCHORS else 15
            if not abs(row['gate_error_pct']) < threshold:
                over_limit[threshold].append(name(key))
        for threshold, missed in over_limit.items():
            if not missed:
                continue
            print(f'Gate <{threshold}% failed:', missed)
            if not args.continue_on_threshold:
                return False
            print('性能误差超标，仅记录，不中止批量测量。')
        if failures:
            print('Measurement failed:', failures, file=sys.stderr)
            return False
        if args.mode == 'anchors':
            return True
    if args.mode == 'publish':
        # Run locks are per candidate. Serialize the final decision across runs.
        with (ROOT/'runs'/'.publish.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.wait_for_run and (ROOT/'result.csv').read_bytes() != (ROOT/'result_old.csv').read_bytes():
                print('Not published: result.csv has already changed')
                return True
            publish(cells, results)
            print('Published', len(results), 'validated operators from', dest)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['bundle','probes','persistent-test','anchors','all','publish','replay'])
    p.add_argument('--cp-model', action='store_true', help='H100 shared return port and destination bank timing')
    p.add_argument('--cp-write-latency', type=int, default=0, help='shared copy write pipeline cycles')
    p.add_argument('--cp-warp-bytes', type=int, choices=(16,), help='per-warp shared write bytes/cycle')
    p.add_argument('--cp-window-bytes', type=int, choices=(8192,16384), help='per-SM copy bytes in flight')
    p.add_argument('--cp-write-rate', type=int, choices=(28,), help='sustained shared write bytes/SM/cycle')
    p.add_argument('--cp-warp-interval', type=int, default=0, help='same-warp write spacing in cycles')
    p.add_argument('--cp-rate', type=int, choices=(28,32,40,48,96), help='return bytes per SM cycle')
    p.add_argument('--cp-ports', type=int, choices=(1,2,3), help='maximum sectors per SM cycle')
    p.add_argument('--cp-slice-pct', type=int, default=0, help='sectors per 100 ICNT ticks per L2 slice')
    p.add_argument('--cp-split-quarters', type=int, default=0, choices=range(17),
                   help='extra quarter cycles per non-coalesced copy transaction')
    p.add_argument('--cp-reuse-ticks', type=int, default=0, help='cross-cluster read replay interval')
    p.add_argument('--cp-burst', type=int, choices=(128,512), help='return token capacity in bytes')
    p.add_argument('--cp-no-bank', action='store_true', help='disable copy bank replay cost')
    p.add_argument('--cp-reply', type=int, choices=(1,2), help='cp.async responses per cycle')
    p.add_argument('--cp-credits', type=int, help='maximum in-flight cp.async requests per SM')
    p.add_argument('--cp-lane-period', type=int, help='enable the second cp.async lane every N cycles')
    p.add_argument('--cp-distinct-cta', action='store_true', help='only deliver two cp.async responses to distinct CTAs')
    p.add_argument('--tma-reply', type=int, choices=(1,2,4), help='TMA responses per SM cycle')
    p.add_argument('--tma-dual-reply', action='store_true', help='second TMA read grant per output with spare iSLIP capacity')
    p.add_argument('--tma-grants', type=int, help='shared TMA read replies per iSLIP cycle (0: unlimited)')
    p.add_argument('--tma-latency', type=int, help='TMA pipeline latency in SM cycles')
    p.add_argument('--smem-latency', type=int, help='shared memory pipeline latency in SM cycles')
    p.add_argument('--l1-latency', type=int, help='L1 data cache hit latency in SM cycles')
    p.add_argument('--rop-latency', type=int, help='L2 ingress delay in SM cycles, also paid on misses')
    p.add_argument('--dram-latency', type=int, help='additional DRAM queue delay in SM cycles')
    p.add_argument('--dram-queue', type=int, help='pending requests per FR-FCFS scheduler')
    p.add_argument('--wgmma-fp16', type=int, help='FP16/BF16 WGMMA operations per SM cycle')
    p.add_argument('--network', choices=['baseline','request','reply','both'], default='baseline')
    p.add_argument('--stable-channels', action='store_true', help='preserve DRAM channel, hash only the L2 slice')
    p.add_argument('--mhz', type=int, help='SM clock measured on the rented card')
    p.add_argument('--launch-cycles', type=int, help='per-node latency in SM cycles for graph replay experiments')
    p.add_argument('--hardware', type=Path, help='use matched measurements for clock, launch and gating; retain historical errors for comparison')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--continue-on-threshold', action='store_true',
                   help='all only: collect every GEMM despite performance misses; never publish')
    p.add_argument('--from-run', type=Path, help='reuse native GEMMs from this sweep for bundling or simulation')
    p.add_argument('--resume', type=Path, help='continue a matching run directory, rechecking completed logs')
    p.add_argument('--wait-for-run', action='store_true',
                   help='publish only: wait for --resume to finish and verify existing measurements without simulating')
    p.add_argument('--only', nargs='+', help='probe, anchor or replay names (diagnostic modes only)')
    p.add_argument('--seconds', type=int, help='per-process simulation timeout')
    copy = p.add_mutually_exclusive_group()
    copy.add_argument('--cpasync-only', dest='copy_suite', action='store_const', const='cpasync',
                      help='bundle the six cp.async sweeps plus clock and launch probes')
    copy.add_argument('--groups-only', dest='copy_suite', action='store_const', const='groups',
                      help='bundle copy group, overlap, reuse and partial-wave sweeps')
    args = p.parse_args()
    if args.copy_suite and (args.mode != 'bundle' or args.from_run):
        p.error('copy suites require bundle without --from-run')
    if args.continue_on_threshold and args.mode != 'all':
        p.error('--continue-on-threshold requires all')
    if not 0 <= args.cp_write_latency <= 512 or not 0 <= args.cp_warp_interval <= 128:
        p.error('invalid shared write timing')
    if (args.cp_warp_interval or args.cp_warp_bytes or args.cp_window_bytes or args.cp_write_rate) and not args.cp_write_latency:
        p.error('write timing controls require shared write latency')
    if args.cp_write_latency and not args.cp_model:
        p.error('shared write latency requires --cp-model')
    if not 0 <= args.cp_slice_pct <= 100 or not 0 <= args.cp_reuse_ticks <= 65535:
        p.error('invalid slice service or reuse interval')
    if args.cp_reuse_ticks and not args.cp_slice_pct:
        p.error('read replay requires a slice service budget')
    if not args.cp_model and (args.cp_rate or args.cp_ports or args.cp_burst or args.cp_no_bank
                              or args.cp_slice_pct or args.cp_split_quarters):
        p.error('copy port experiments require --cp-model')
    if (args.cp_rate or 28) > 32 * (args.cp_ports or 1):
        p.error('return byte rate exceeds the selected number of 32-byte ports')
    if args.cp_model and (args.cp_distinct_cta or args.cp_lane_period or args.cp_reply):
        p.error('--cp-model controls the response port; omit lane and CTA overrides')
    if args.cp_distinct_cta and args.cp_reply != 2:
        p.error('--cp-distinct-cta requires --cp-reply 2')
    if args.cp_lane_period is not None and (args.cp_lane_period < 1 or args.cp_reply != 2):
        p.error('--cp-lane-period requires a positive period and --cp-reply 2')
    if args.cp_credits is not None and args.cp_credits <= 0:
        p.error('--cp-credits must be positive')
    if args.smem_latency is not None and args.smem_latency < 2:
        p.error('--smem-latency must be at least 2 cycles')
    if args.l1_latency is not None and args.l1_latency < 1:
        p.error('--l1-latency must be positive')
    if args.rop_latency is not None and args.rop_latency < 0:
        p.error('--rop-latency must be nonnegative')
    if args.dram_latency is not None and args.dram_latency < 0:
        p.error('--dram-latency must be nonnegative')
    if args.tma_grants is not None and not 0 <= args.tma_grants <= 132:
        p.error('--tma-grants must be in 0..132 for the 132 H100 SMs')
    if args.tma_latency is not None:
        base = (CONFIG/'gpgpusim.config').read_text()
        interval = int(re.search(r'^-ptx_opcode_initiation_tma\s+(\d+)', base, re.M)[1])
        if not interval <= args.tma_latency < 512:
            p.error(f'TMA latency must be in {interval}..511 cycles')
    if args.dram_queue is not None and args.dram_queue <= 0:
        p.error('--dram-queue must be positive')
    if args.wgmma_fp16 is not None and not 0 < args.wgmma_fp16 <= 4096:
        p.error('H100 FP16 WGMMA throughput must be in 1..4096 FLOP/SM/cycle')
    if args.mode == 'replay' and not args.from_run:
        p.error('replay requires --from-run')
    if args.from_run and args.mode != 'bundle':
        if args.mode in ('probes','persistent-test') or not args.hardware:
            p.error('GEMM replay requires --hardware and a GEMM mode')
        profile = args.hardware.parent
        args.checksums = {}
        for line in (profile/'SHA256SUMS').read_text().splitlines():
            digest, file = line.split(maxsplit=1)
            args.checksums[file] = digest
        manifest = (profile/'jobs.json').read_bytes()
        if hashlib.sha256(manifest).hexdigest() != args.checksums.get('jobs.json'):
            p.error('hardware job manifest checksum mismatch')
        args.native_jobs = {j['name']:j for j in json.loads(manifest) if 'shape' in j}
    if args.resume:
        args.resume = args.resume.resolve()
        prefixes = ('replay-',) if args.mode == 'replay' else ('anchors-', 'all-', 'publish-')
        if (args.mode not in ('all','publish','replay') or args.resume.parent != ROOT/'runs'
                or not args.resume.is_dir() or not args.resume.name.startswith(prefixes)):
            p.error('--resume requires an existing GEMM run under runs/ and all, publish or replay')
        if args.from_run and args.resume == args.from_run.resolve():
            p.error('replay destination must differ from source')
    if args.only and args.mode not in ('anchors','probes','replay'):
        p.error('--only cannot bypass a full run')
    if args.mode == 'publish' and not args.hardware:
        p.error('publish requires --hardware for matched anchor comparisons')
    if args.wait_for_run and (args.mode != 'publish' or not args.resume):
        p.error('--wait-for-run requires publish --resume')
    if args.hardware:
        with args.hardware.open(newline='') as f:
            args.hardware = {}
            for record in csv.DictReader(f):
                label = record['name']
                if label in args.hardware:
                    p.error(f'duplicate hardware measurement: {label}')
                args.hardware[label] = record
        required = {'launch','clock_loaded'}
        if args.mode in ('all','publish'):
            required.update(map(name, layout()[1]))
        elif args.mode in ('anchors','replay'):
            required.update(args.only or map(name, ANCHORS))
        if args.from_run and args.mode != 'bundle':
            if missing := required - {'launch','clock_loaded'} - args.native_jobs.keys():
                p.error(f'missing native jobs: {sorted(missing)}')
        if missing := required - args.hardware.keys():
            p.error(f'missing hardware measurements: {sorted(missing)}')
        for label, record in args.hardware.items():
            us = float(record['event_us'])
            if not math.isfinite(us) or us <= 0:
                p.error(f'invalid hardware event time: {label}')
        if args.mhz is None:
            args.mhz = round(float(args.hardware['clock_loaded']['clock_MHz']))
        if args.launch_cycles is None:
            # launch_floor consumes 9 SM cycles with --launch-cycles 0 on this checkout.
            args.launch_cycles = round(float(args.hardware['launch']['event_us'])*args.mhz) - 9
        print('Measured profile:',args.mhz,'MHz;',args.launch_cycles,'launch cycles')
    if args.launch_cycles is not None and args.launch_cycles < 0:
        p.error('invalid launch latency')
    if args.mhz is not None and not 0 < args.mhz < 4000:
        p.error('invalid SM MHz')
    with ThreadPoolExecutor(args.workers) as pool:
        if args.mode == 'bundle':
            with tempfile.TemporaryDirectory() as tmp:
                if args.copy_suite:
                    copy_bundle(Path(tmp), args.copy_suite)
                else:
                    bundle(Path(tmp),pool,args.from_run)
            return
        (ROOT/'runs').mkdir(exist_ok=True)
        dest = args.resume or Path(tempfile.mkdtemp(dir=ROOT/'runs',prefix=args.mode+'-'+args.network+'-'))
        print(dest)
        if args.mode == 'persistent-test':
            persistent_test(dest, args)
            return
        with (dest/'.run.lock').open('a') as lock:
            if args.wait_for_run:
                print('Waiting for run lock:', dest, flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
                missing = [name(key) for key in layout()[1]
                           if not (dest/name(key)/'measurement.json').is_file()]
                if missing:
                    print('Not published: missing measurements:', missing)
                    return
            else:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not run(args,dest,pool):
                sys.exit(1)


if __name__ == '__main__':
    main()
