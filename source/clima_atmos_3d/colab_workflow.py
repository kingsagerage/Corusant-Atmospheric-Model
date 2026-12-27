"""Notebook resource guards and readable failures; no changes to native physics.

The GPU observation is a failed allocation, NOT a calibrated peak-memory model.
The colab profile is an explicit, separate spatial-resolution experiment.
"""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
import csv
import io
import math
import os
import re
import subprocess
import sys
import uuid

from configuration import default_config, fingerprint, resource_estimate, validate
import colab_runtime as native


def notebook_config(surface='high_density_residential', profile='colab', member=0):
    c = default_config(surface=surface, profile='climate' if profile == 'colab' else profile,
                       member=member)
    if profile == 'colab':
        # Keep the 63-layer climate column, time steps, precision and all physics.
        # 12/30 elements per cube face edge => 16% as many stored horizontal nodes.
        c['numerics']['h_elem'] = 12
    return validate(c)


def grid_options():
    rows = []
    for name in ('pilot', 'colab', 'climate', 'fine'):
        c = notebook_config(profile=name)
        estimate = resource_estimate(c)
        rows.append(dict(profile=name, node_spacing_km=round(estimate['approx_horizontal_spacing_km']),
            layers=c['numerics']['levels'], dt_seconds=c['numerics']['dt_seconds'],
            stored_3d_nodes=estimate['stored_3d_nodes'], gpu_fit='Unverified; benchmark required'))
    return rows


def planning_estimate(config):
    # A count of 200 fields was an illustration, not a full solver allocation.
    # Do not present that misleading figure as a GPU capacity recommendation.
    return {k: v for k, v in resource_estimate(config).items()
            if k not in ('memory_illustration_200_fields_gb', 'memory_is_a_measurement')}


def gpu_inventory(env=None):
    env = os.environ if env is None else env
    try:
        raw = subprocess.check_output(['nvidia-smi',
            '--query-gpu=index,uuid,name,memory.total,memory.free',
            '--format=csv,noheader,nounits'], text=True, env=env, timeout=15)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError('Cannot inspect the GPU. Select a GPU runtime and rerun this cell.') from error
    rows = []
    for row in csv.reader(io.StringIO(raw)):
        if not row: continue
        if len(row) != 5: raise RuntimeError('Unexpected nvidia-smi memory report: ' + raw[:600])
        index, gpu_uuid, name, total, free = (x.strip() for x in row)
        try:
            total_gib, free_gib = float(total)/1024, float(free)/1024
        except ValueError as error:
            raise RuntimeError('GPU memory telemetry is unavailable: ' + raw[:600]) from error
        if not all(math.isfinite(x) for x in (total_gib, free_gib)) or not 0 <= free_gib <= total_gib or total_gib <= 0:
            raise RuntimeError('Invalid GPU memory telemetry: ' + raw[:600])
        rows.append(dict(index=index, uuid=gpu_uuid, name=name,
                         total_gib=total_gib, free_gib=free_gib))
    # CUDA ordinal ordering and NVML ordering need not coincide on a multi-GPU
    # host. This notebook targets one visible physical GPU; do not guess there.
    if len(rows) != 1:
        raise RuntimeError('This Colab resource check requires one physical GPU. '
                           'Multiple GPUs need an explicitly configured device mapping.')
    visible = env.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and visible.strip() not in ('0', rows[0]['index'], rows[0]['uuid']):
        raise RuntimeError('CUDA_VISIBLE_DEVICES does not unambiguously select the inspected GPU.')
    return rows[0]


def gpu_preflight(config, *, report_dir=None, env=None):
    validate(config)
    if not config['run']['require_gpu']:
        return dict(status='cpu_requested', gpu_fit_verified=False)
    gpu = gpu_inventory(env)
    n = config['numerics']
    # Empirical exclusion, with modest headroom: h30/L63 exhausted 14.563 GiB
    # at initialization. Passing this guard is NOT proof that a model fits.
    known_risk = n['h_elem'] >= 30 and n['levels'] >= 63 and gpu['free_gib'] <= 16
    report = dict(time_utc=datetime.now(timezone.utc).isoformat(), gpu=gpu,
        config_fingerprint=fingerprint(config), numerics=n.copy(),
        source_digest=native.source_digest(), workflow_sha256=native.sha256(__file__),
        status='blocked_known_memory_risk' if known_risk else 'benchmark_required',
        gpu_fit_verified=False,
        observation='h30/L63 initialization exhausted 14.563 GiB in a user-reported Colab run; GPU model unknown')
    if report_dir is not None:
        path = Path(report_dir)/f'{uuid.uuid4().hex}.json'
        native.atomic_json(path, report)
        print('Resource record:', path)
    print(f"GPU: {gpu['name']} | {gpu['free_gib']:.2f} GiB free / {gpu['total_gib']:.2f} GiB total")
    if known_risk:
        raise RuntimeError(
            'This grid is at least h30 / 63 layers, which already exhausted a 14.56 GiB GPU. '
            'The notebook blocks it with 16 GiB or less free memory. '
            "Choose PROFILE='colab' (~256 km, 63 layers) and a NEW case name, or select a larger GPU "
            "to retain PROFILE='climate' (~102 km). A larger GPU still needs the benchmark. "
            'No resolution, precision or physics has been changed automatically.')
    print('Grid fit is unverified. Only a completed benchmark tests allocation and short-run integration.')
    return report


class _ReadableOutput:
    """Bound console line length only; the native runner retains the full log."""
    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        for line in text.splitlines(keepends=True):
            if len(line) > 1600:
                ending = '\n' if line.endswith('\n') else ''
                self.stream.write(line[:1600] + ' ... [full line in native.log]' + ending)
            else:
                self.stream.write(line)
        return len(text)

    def flush(self):
        self.stream.flush()


def error_excerpt(path, *, max_lines=12, width=700):
    """Stream even a huge Julia log, preserving the first exception and memory lines."""
    selected = []
    tail = []
    with Path(path).open(encoding='utf8', errors='replace') as stream:
        for line in stream:
            compact = line.rstrip('\r\n')[:width]
            if len(line.rstrip('\r\n')) > width: compact += ' ...'
            if selected or re.search(r'ERROR:|Out of GPU memory|CUDA error|signal \(', line):
                selected.append(compact)
                if len(selected) >= max_lines: break
            tail = (tail + [compact])[-max_lines:]
    return '\n'.join(selected or tail)


def _launch(config, runtime, scratch, archive_root, *, case_name):
    gpu_preflight(config, report_dir=Path(archive_root).parent/'resource_checks', env=runtime['env'])
    try:
        with redirect_stdout(_ReadableOutput(sys.stdout)):
            return native.launch_session(config, runtime, scratch, archive_root, case_name=case_name)
    except RuntimeError as error:
        match = re.fullmatch(r'Native model failed \((-?\d+)\)\. Read (.+)', str(error))
        if match is None: raise
        log = Path(match.group(2))
        if not log.is_file() or not log.resolve().is_relative_to((Path(scratch)/'sessions').resolve()):
            raise
        summary = error_excerpt(log)
        archived_log = Path(archive_root)/case_name/'logs'/f'{log.parent.name}.log'
        guidance = ''
        if 'Out of GPU memory' in summary:
            guidance = (
                "\nThe chosen grid did not fit this GPU. Select a smaller grid with a new case name "
                "or use a larger GPU, then repeat verification and the benchmark. "
                "The 4G Julia heap hint controls host memory, not GPU memory.")
        raise RuntimeError(f'Native model failed ({match.group(1)}).\n{summary}{guidance}'
                           f'\nFull scratch log: {log}\nArchived log: {archived_log}') from None


def benchmark_case_name(config, case_name):
    return case_name + '_benchmark_' + fingerprint(native.benchmark_config(config))[:10]


def require_completed_benchmark(config, archive_root, *, case_name):
    """Check actual committed output, not a notebook variable or success print."""
    from analysis import records
    bench = native.benchmark_config(config)
    path = Path(archive_root)/benchmark_case_name(config, case_name)
    if not (path/'latest.json').exists():
        raise RuntimeError('No completed benchmark for this configuration. Run the benchmark cell first.')
    identity = native.read_json(path/'identity.json')
    if identity['source_digest'] != native.source_digest() or identity['fingerprint'] != fingerprint(bench):
        raise RuntimeError('Benchmark source or configuration differs. Use the matching case and rerun.')
    actual, rows = records(path, verify=True)
    if fingerprint(actual) != fingerprint(bench) or [r['endpoint_seconds'] for r in rows] != [3600, 7200]:
        raise RuntimeError('Benchmark is incomplete or uses a different configuration. Both hours must finish.')
    if config['run']['require_gpu'] and any('CUDA' not in r.get('device', '') for r in rows):
        raise RuntimeError('This case requires a benchmark that actually ran on CUDA.')
    return path


def run_benchmark(config, runtime, scratch, archive_root, *, case_name):
    bench = native.benchmark_config(config)
    _launch(bench, runtime, scratch, archive_root, case_name=benchmark_case_name(config, case_name))
    return require_completed_benchmark(config, archive_root, case_name=case_name)


def run_century(config, runtime, scratch, archive_root, *, case_name):
    require_completed_benchmark(config, archive_root, case_name=case_name)
    return _launch(config, runtime, scratch, archive_root, case_name=case_name)
