"""Resource/error handling regressions. Hardware and success reports are mocked.

The failure-path test executes a real Python child, NOT a physical simulation.
It verifies that the real native runner archives logs before the wrapper raises.
"""
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
import io
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import colab_runtime as native
import colab_workflow as flow
from configuration import default_config, fingerprint, resource_estimate


class ResourceTests(unittest.TestCase):
    def test_colab_is_explicit_resolution_change_only(self):
        original = default_config()
        candidate = flow.notebook_config()
        self.assertEqual(candidate['numerics']['h_elem'], 12)
        self.assertAlmostEqual(resource_estimate(candidate)['stored_3d_nodes'] /
                               resource_estimate(original)['stored_3d_nodes'], .16)
        self.assertNotEqual(fingerprint(original), fingerprint(candidate))
        candidate['numerics']['h_elem'] = 30
        self.assertEqual(original, candidate)

    def test_existing_profiles_unchanged(self):
        for profile in ('smoke', 'pilot', 'climate', 'fine'):
            self.assertEqual(flow.notebook_config(profile=profile), default_config(profile=profile))

    def test_known_failed_grid_stops_before_native_launch(self):
        config = flow.notebook_config(profile='climate')
        before = deepcopy(config)
        with tempfile.TemporaryDirectory() as tmp, patch.object(flow, 'gpu_inventory', return_value={
                'name':'TEST GPU','free_gib':14.559,'total_gib':14.563}), \
                patch.object(native, 'launch_session') as launch, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, '14.56 GiB'):
                flow.run_benchmark(config, {'env':{}}, tmp, Path(tmp)/'cases', case_name='test')
            launch.assert_not_called()
            reports = list((Path(tmp)/'resource_checks').glob('*.json'))
            self.assertEqual(len(reports), 1)
            self.assertEqual(native.read_json(reports[0])['status'], 'blocked_known_memory_risk')
        self.assertEqual(before, config)

    def test_larger_gpu_is_not_certified_by_preflight(self):
        with patch.object(flow, 'gpu_inventory', return_value={
                'name':'TEST GPU','free_gib':39.,'total_gib':40.}), redirect_stdout(io.StringIO()):
            report = flow.gpu_preflight(flow.notebook_config(profile='climate'))
        self.assertFalse(report['gpu_fit_verified'])
        self.assertEqual(report['status'], 'benchmark_required')

    def test_single_gpu_query_units(self):
        with patch.object(subprocess, 'check_output', return_value='0, GPU-test, TEST GPU, 15360, 14336\n'):
            hardware = flow.gpu_inventory({})
        self.assertEqual(hardware['total_gib'], 15)
        self.assertEqual(hardware['free_gib'], 14)

    def test_missing_gpu_and_bad_telemetry(self):
        with patch.object(subprocess, 'check_output', side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, 'Select a GPU'): flow.gpu_inventory({})
        for value in ('N/A', 'nan', '-1', '999999'):
            with patch.object(subprocess, 'check_output', return_value=f'0, GPU-test, TEST, 15360, {value}'):
                with self.assertRaises(RuntimeError): flow.gpu_inventory({})

    def test_device_mapping_is_not_guessed(self):
        row = '0, GPU-test, TEST, 15360, 14336\n'
        with patch.object(subprocess, 'check_output', return_value=row):
            with self.assertRaisesRegex(RuntimeError, 'CUDA_VISIBLE_DEVICES'):
                flow.gpu_inventory({'CUDA_VISIBLE_DEVICES':'-1'})
        with patch.object(subprocess, 'check_output', return_value=row + row):
            with self.assertRaisesRegex(RuntimeError, 'one physical GPU'): flow.gpu_inventory({})


class FailureTests(unittest.TestCase):
    def test_real_child_failure_keeps_full_log_and_repeats_reason(self):
        # Only the process executable is substituted. The pipe, native runner,
        # archive copy and workflow exception path execute for real.
        original_popen = subprocess.Popen
        children = []
        child = "import sys; print('ERROR: LoadError: Out of GPU memory trying to allocate 42.847 MiB'); print('Effective GPU memory usage: 99.97% (14.559 GiB/14.563 GiB)'); print('T'*20000); sys.exit(1)"
        def fake_solver(*args, **kwargs):
            process = original_popen([sys.executable, '-c', child], **kwargs)
            children.append(process)
            return process
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = flow.notebook_config(); c['run']['require_gpu'] = False
            runtime = dict(julia=sys.executable, project=tmp, env=os.environ.copy())
            output = io.StringIO()
            with patch.object(subprocess, 'Popen', side_effect=fake_solver), redirect_stdout(output):
                with self.assertRaisesRegex(RuntimeError, 'Out of GPU memory') as caught:
                    flow.run_benchmark(c, runtime, root/'scratch', root/'cases', case_name='failed')
            message = str(caught.exception)
            self.assertIn('14.559 GiB/14.563 GiB', message)
            self.assertIn('Archived log:', message)
            self.assertIn('new case name', message)
            self.assertLess(len(message), 3500)
            self.assertLess(len(output.getvalue()), 4000)
            name = flow.benchmark_case_name(c, 'failed')
            logs = list((root/'cases'/name/'logs').glob('*.log'))
            self.assertEqual(len(logs), 1)
            self.assertIn('T'*20000, logs[0].read_text())
            self.assertFalse((root/'cases'/name/'latest.json').exists())
            for process in children:
                process.stdout.close()

    def test_error_excerpt_streams_past_oversized_preamble(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/'log.txt'
            log.write_text('preamble'*10000 + '\nERROR: another cause\ncontext\n' + 'long'*10000)
            result = flow.error_excerpt(log)
        self.assertTrue(result.startswith('ERROR: another cause'))
        self.assertLess(len(result), 1000)

    def test_unknown_error_is_preserved(self):
        c = flow.notebook_config(); c['run']['require_gpu'] = False
        with patch.object(native, 'launch_session', side_effect=RuntimeError('Unrelated failure')):
            with self.assertRaisesRegex(RuntimeError, '^Unrelated failure$'):
                flow._launch(c, {'env':{}}, 'unused', 'unused', case_name='test')


class BenchmarkGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = flow.notebook_config()
        self.path = self.root/flow.benchmark_case_name(self.config, 'test')
        self.bench = native.benchmark_config(self.config)

    def tearDown(self): self.temp.cleanup()

    def prepare_stub(self):
        # Mock-reader inputs only. No fabricated native report is written.
        self.path.mkdir()
        native.atomic_json(self.path/'latest.json', {})
        native.atomic_json(self.path/'identity.json', dict(source_digest=native.source_digest(),
            fingerprint=fingerprint(self.bench)))

    def test_failed_benchmark_blocks_century(self):
        with patch.object(flow, '_launch') as launch:
            with self.assertRaisesRegex(RuntimeError, 'benchmark cell first'):
                flow.run_century(self.config, {}, 'unused', self.root, case_name='test')
            launch.assert_not_called()

    def test_both_hours_and_gpu_are_required(self):
        self.prepare_stub()
        for rows, message in [
            ([dict(endpoint_seconds=3600, device='CUDADevice()')], 'incomplete'),
            ([dict(endpoint_seconds=t, device='CPUSingleThreaded()') for t in (3600,7200)], 'CUDA')]:
            with patch('analysis.records', return_value=(self.bench, rows)):
                with self.assertRaisesRegex(RuntimeError, message):
                    flow.require_completed_benchmark(self.config, self.root, case_name='test')

    def test_matching_benchmark_must_use_verified_archive_reader(self):
        self.prepare_stub()
        rows = [dict(endpoint_seconds=t, device='CUDADevice()') for t in (3600,7200)]
        with patch('analysis.records', return_value=(self.bench, rows)) as reader:
            result = flow.require_completed_benchmark(self.config, self.root, case_name='test')
        self.assertEqual(result, self.path)
        reader.assert_called_once_with(self.path, verify=True)

    def test_stale_source_and_changed_physics_block(self):
        self.prepare_stub()
        native.atomic_json(self.path/'identity.json', dict(source_digest='stale', fingerprint=fingerprint(self.bench)))
        with self.assertRaisesRegex(RuntimeError, 'source or configuration differs'):
            flow.require_completed_benchmark(self.config, self.root, case_name='test')
        self.config['urban']['waste_heat'] += 1
        with self.assertRaisesRegex(RuntimeError, 'benchmark cell first'):
            flow.require_completed_benchmark(self.config, self.root, case_name='test')


if __name__ == '__main__': unittest.main(verbosity=2)
