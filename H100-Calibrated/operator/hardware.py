"""Collect only hardware measurements. Run from the unpacked prebuilt bundle."""
import csv
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def event_time(log):
    values = re.findall(r'^EVENT_US=([\d.eE+-]+)', log, re.M)
    if len(values) != 1 or 'OUTPUT_VALID' not in log.splitlines():
        raise ValueError('missing event or output validation')
    us = float(values[0])
    if not math.isfinite(us) or us <= 0:
        raise ValueError('invalid event time')
    return us


def suite_jobs(binary):
    listing = subprocess.check_output([str(binary), '--list'], text=True)
    jobs = []
    for line in listing.splitlines():
        name, payload, work = line.split()
        if not re.fullmatch(r'[a-zA-Z0-9_]+', name):
            raise ValueError(f'Invalid case name {name}')
        jobs.append(dict(name=name, config=name, suite=binary.name, folder='probes',
                         cmd=['./'+binary.name, name], bytes=int(payload), flops=int(work)))
    if not jobs:
        raise ValueError(f'No cases: {binary}')
    return jobs


def timing_fields(job, log):
    if not job.get('suite'):
        return {}
    fields = {}
    for key in ('START_NS', 'STOP_NS', 'CYCLES'):
        values = re.findall('^'+key+r'=(.*)$', log, re.M)
        if key == 'CYCLES' and not values and 'latency' not in job['name']:
            continue
        if len(values) != 1:
            raise ValueError(f'Expected one {key} in {job["name"]}')
        value = float(values[0]) if key == 'CYCLES' else int(values[0])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid {key} in {job["name"]}')
        fields[key.lower()] = value
    if job['suite'] == 'groups':
        samples = [float(t) for t in re.findall(r'^SAMPLE_US=(\S+)', log, re.M)]
        valid = re.findall(r'^RESIDENT_LAUNCHES=(\S+)', log, re.M)
        if ('cycles' not in fields or valid != ['30/30'] * 3 or len(samples) != 3
                or not all(math.isfinite(t) and t > 0 for t in samples)
                or sorted(samples)[1] != event_time(log)):
            raise ValueError('Invalid group timing or SM residency: ' + job['name'])
    if fields['stop_ns'] < fields['start_ns']:
        raise ValueError('Invalid case timestamps')
    return fields


def metrics(job, us):
    if 'shape' in job:
        m, n, k = job['shape']
        return {'tflops': 2*m*n*k / us / 1e6}
    rates = {'GB_s': job['bytes'] / us / 1000} if job['bytes'] else {}
    if job.get('flops'):
        rates['tflops'] = job['flops'] / us / 1e6
    return rates


def verify_results(folder, jobs):
    if json.loads((folder/'jobs.json').read_text()) != jobs:
        raise ValueError('Returned job manifest differs from the local bundle')
    if 'H100' not in (folder/'device.txt').read_text():
        raise ValueError('Missing H100 device record')
    with (folder/'clocks.csv').open() as f:
        if not any(csv.DictReader(f)):
            raise ValueError('No clock samples')
    with (folder/'hardware.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if [r['name'] for r in rows] != [j['name'] for j in jobs]:
        raise ValueError('Missing, duplicate or misplaced hardware measurements')
    for job, row in zip(jobs, rows):
        name = job['name']
        log = (folder/(name+'.log')).read_text()
        us = event_time(log)
        if row['config'] != job.get('config','') or float(row['event_us']) != us:
            raise ValueError(f'Configuration or time mismatch: {name}')
        for key, value in timing_fields(job, log).items():
            if type(value)(row[key]) != value:
                raise ValueError(f'Incorrect {key}: {name}')
        for key, value in metrics(job, us).items():
            if not math.isclose(float(row[key]), value):
                raise ValueError(f'Incorrect {key}: {name}')
        if name in ('clock', 'clock_loaded'):
            mhz = re.search(r'^CLOCK_MHZ=([\d.]+)', log, re.M)
            if not mhz or not 0 < float(row['clock_MHz']) == float(mhz[1]):
                raise ValueError(f'Invalid clock sample: {name}')
    print(f'Validated {len(rows)} measurements against raw output')


def collect_batch(batch, env):
    # A CUDA error can poison the context. Save every finished case, report
    # the failed case and start a fresh process at the next unmeasured one.
    pos = 0
    while pos < len(batch):
        job = batch[pos]
        suite = job.get('suite')
        cmd = ['./'+suite, '--from', job['name']] if suite else list(map(str, job['cmd']))
        start = time.time_ns()
        try:
            proc = subprocess.run(cmd, cwd=ROOT/job['folder'], env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=90)
            log = proc.stdout.decode(errors='replace')
            error = f'exit {proc.returncode}' if proc.returncode else ''
        except subprocess.TimeoutExpired as err:
            log = (err.stdout or b'').decode(errors='replace')
            error = 'timeout'
        stop = time.time_ns()
        if not suite:
            yield job, log, error, start, stop
            return
        parts = re.split(r'(?m)(?=^CASE=)', log)
        if len(parts) == 1:
            # Failure before main (e.g. missing driver): retrying each case
            # would waste rental time and cannot recover this binary.
            yield job, log, error or 'no suite output', start, stop
            return
        for index, part in enumerate(parts[1:], 1):
            if pos >= len(batch) or part.splitlines()[0] != 'CASE='+batch[pos]['name']:
                raise ValueError(f'Unexpected case order: {suite}')
            last = index == len(parts)-1
            problem = error if last else ''
            if last and not error and pos+1 != len(batch):
                problem = 'incomplete suite'
            yield batch[pos], part, problem, start, stop
            pos += 1


def main():
    if sys.argv[1:2] == ['--verify']:
        import tarfile
        with tarfile.open(sys.argv[2]) as archive:
            jobs = json.load(archive.extractfile('h100/jobs.json'))
        verify_results(Path(sys.argv[3]), jobs)
        return
    if os.getenv('SIMLIB') or os.getenv('GPGPUSIM_ROOT'):
        sys.exit('Use a clean shell on the H100, not the simulator environment.')
    subprocess.run(['sha256sum','--check','--quiet','SHA256SUMS'], cwd=ROOT, check=True)
    jobs = json.loads((ROOT/'jobs.json').read_text())
    env = dict(os.environ, HARDWARE='1')
    env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, [str(ROOT/'lib'),env.get('LD_LIBRARY_PATH')]))
    env.pop('CUDA_LAUNCH_BLOCKING', None)
    if sys.argv[1:] == ['--check']:
        for suite, group in groupby(jobs, lambda j: j.get('suite')):
            if suite and suite_jobs(ROOT/'probes'/suite) != list(group):
                raise ValueError(f'Binary manifest mismatch: {suite}')
        print(f'Bundle checksums and {len(jobs)} jobs verified')
        return
    device = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version,clocks.max.sm,clocks.max.memory', '--format=csv'], text=True)
    print(device)
    if len(device.splitlines()) != 2 or 'H100' not in device:
        sys.exit('Expected exactly one visible H100')
    (ROOT/'device.txt').write_text(device)
    failed = []
    with (ROOT/'hardware.csv').open('w', newline='') as f, (ROOT/'clocks.csv').open('w') as clocks:
        out = csv.DictWriter(f, fieldnames=['name','config','event_us','tflops','GB_s','clock_MHz','start_ns','stop_ns','cycles','suite'])
        out.writeheader()
        query = 'timestamp,uuid,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_event_reasons.active'
        sample = subprocess.Popen(['nvidia-smi','--query-gpu='+query,'--format=csv','-lms','100'], stdout=clocks)
        try:
            for _, group in groupby(jobs, lambda j: j.get('suite', j['name'])):
                for job, log, error, start, stop in collect_batch(list(group), env):
                    name = job['name']
                    (ROOT/(name+'.log')).write_text(log)
                    try:
                        if error:
                            raise ValueError(error)
                        us = event_time(log)
                        times = dict(start_ns=start, stop_ns=stop)
                        times.update(timing_fields(job, log))
                    except ValueError as err:
                        print(name, err, log[-600:], flush=True)
                        failed.append(name)
                        continue
                    clock = re.search(r'^CLOCK_MHZ=([\d.]+)', log, re.M)
                    row = dict(name=name, config=job.get('config',''), event_us=us,
                               suite=job.get('suite',''), clock_MHz=clock[1] if clock else '',
                               **times, **metrics(job, us))
                    out.writerow(row)
                    f.flush()
                    print(name, us, 'us', flush=True)
        finally:
            sample.terminate()
            sample.wait()
    if failed:
        sys.exit('Check hardware logs: '+', '.join(failed))


if __name__ == '__main__':
    main()
