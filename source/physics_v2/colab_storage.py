"""Local working archive, periodic durable bundles, and bounded Drive operations."""
from pathlib import Path
import builtins
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid


class DriveTimeout(RuntimeError):
    pass


def bounded_job(command, logfile, timeout=300, progress_path=None, tick_seconds=1):
    """Never wait indefinitely, even if a killed FUSE reader cannot exit."""
    with Path(logfile).open('wb') as log:
        process = subprocess.Popen([str(x) for x in command], stdout=log, stderr=subprocess.STDOUT)
        try:
            if progress_path is None:
                code = process.wait(timeout=timeout)
            else:
                started=last_progress=last_notice=time.monotonic()
                details={}
                while True:
                    try:
                        latest=json.loads(Path(progress_path).read_text())
                        stamp=latest['monotonic']
                        if started<=stamp<=time.monotonic() and stamp>last_progress:
                            last_progress=stamp
                            details=latest
                            outer=os.environ.get('CORUSCANT_PROGRESS_PATH')
                            if outer:
                                from colab_drive_io import write_json
                                write_json(outer,dict(phase='Drive: '+latest['phase'],monotonic=stamp))
                    except (OSError,ValueError,KeyError): pass
                    now=time.monotonic()
                    if now-last_notice>=15:
                        print(f"Drive transfer: {details.get('files',0)} file operations; "
                              f"{details.get('bytes',0)/1024**2:.1f} MiB copied/verified; "
                              f"{details.get('phase','waiting for first file')}; "
                              f"{now-last_progress:.0f}s since progress.",flush=True)
                        last_notice=now
                    remaining=timeout-(now-last_progress)
                    if remaining<=0: raise subprocess.TimeoutExpired(command,timeout)
                    try:
                        code=process.wait(timeout=min(tick_seconds,remaining))
                        break
                    except subprocess.TimeoutExpired: pass
        except subprocess.TimeoutExpired as error:
            process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise DriveTimeout(f'Drive made no transfer progress for {timeout:g} seconds. No new cloud save was acknowledged. '
                'Existing bundles and local checkpoints remain intact. Rerun all cells; if the Drive mount '
                'is still stuck, use a fresh Colab runtime. Details: ' + str(logfile)) from error
        except BaseException:
            process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise
    if code:
        raise RuntimeError('Drive operation failed:\n' + Path(logfile).read_text(errors='replace')[-8000:])


class Storage:
    def __init__(self, scratch, persistent, interval=120, timeout=300):
        self.campaign = hashlib.sha256(str(Path(persistent).absolute()).encode()).hexdigest()[:20]
        self.area = Path(scratch) / ('storage_v3_' + self.campaign)
        self.area.mkdir(parents=True, exist_ok=True)
        self.local = self.area / 'working'
        self.remote = Path(persistent) / 'checkpoint_bundles_v3'
        self.legacy = Path(persistent)
        self.receipt = self.area / 'receipt.json'
        self.interval, self.timeout = interval, timeout
        self.last_saved = time.monotonic()
        self.failed = False

    def job(self, action):
        token = uuid.uuid4().hex
        request, response = self.area / (token + '.request.json'), self.area / (token + '.response.json')
        values = dict(action=action, local=str(self.local), remote=str(self.remote), legacy=str(self.legacy),
            receipt=str(self.receipt), campaign=self.campaign, response=str(response), io_lock=str(self.area/'io.lock'),
            progress=str(self.area/(token+'.progress.json')))
        request.write_text(json.dumps(values), encoding='utf8')
        print(f'DRIVE {action}: resumable transfer; timeout only after {self.timeout:g}s without progress.', flush=True)
        try:
            bounded_job([sys.executable, '-I', Path(__file__).with_name('colab_drive_io.py'), request],
                        self.area / (token + '.log'), self.timeout, values['progress'])
        except BaseException:
            self.failed = True
            raise
        return json.loads(response.read_text())

    def restore(self):
        result = self.job('restore')
        print('Restored:', result['restored'], '; files:', result['files'], flush=True)
        if result['rejected']:
            print('RECOVERY: rejected damaged newer bundles:', json.dumps(result['rejected']), flush=True)
        return self.local

    def publish(self, force=False):
        if self.failed or (not force and time.monotonic() - self.last_saved < self.interval):
            return
        log = os.environ.get('CORUSCANT_LOG_PATH')
        if log and Path(log).exists():
            target = self.local / 'launcher_logs' / Path(log).name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(Path(log).read_bytes())
        result = self.job('publish')
        self.last_saved = time.monotonic()
        if result['changed']:
            points = []
            for pointer in sorted((self.local/'cases').glob('*/latest.json')):
                record = json.loads(pointer.read_text())
                identity = json.loads((pointer.parent/'identity.json').read_text())
                day = record['step'] * identity['config']['dt'] / 86400
                points.append(f'{pointer.parent.name.split("_")[0]}: day {day:g}')
            print('DRIVE CHECKPOINT VERIFIED:', '; '.join(points), '|', result['bundle'], flush=True)
        else:
            print('SKIP cloud save: no files changed.', flush=True)

    def install_hooks(self):
        # Only output timing/storage hooks; original scientific files remain exact.
        import month_archive as archive
        import month_runner as runner
        original_commit = archive.Archive.commit
        original_sealed = runner.sealed_save
        original_heartbeat = runner.heartbeat
        from contextlib import contextmanager
        from colab_drive_io import write_json
        progress = Path(os.environ.get('CORUSCANT_PROGRESS_PATH', self.area/'progress.json'))

        def mark(phase):
            write_json(progress, dict(phase=phase, monotonic=time.monotonic()))

        @contextmanager
        def phase(message):
            mark(message.replace('on Google Drive', 'on local disk'))
            with original_heartbeat(message.replace('on Google Drive', 'on local disk')):
                yield
            mark('Local bookkeeping and validation')

        def commit(instance, *args, **kwargs):
            mark('Writing local checkpoint')
            record = original_commit(instance, *args, **kwargs)
            mark('Checkpoint accepted; checking cloud save interval')
            self.publish(force=record['step'] == instance.final_step)
            mark('Local checkpoint complete')
            return record

        def sealed(path, report):
            result = original_sealed(path, report)
            if Path(path).parent.name == 'qualification':
                self.publish(force=True)
            return result

        last_print = [0.]
        def message(*args, **kwargs):
            if args and isinstance(args[0], str) and args[0].startswith('SAVED '):
                if time.monotonic() - last_print[0] < 30 and '100.00%' not in args[0]:
                    return
                last_print[0] = time.monotonic()
                args = (args[0].replace('SAVED ', 'LOCAL CHECKPOINT ', 1) +
                        f' Last verified Drive transfer {time.monotonic()-self.last_saved:.0f}s ago.', *args[1:])
            builtins.print(*args, **kwargs)

        archive.Archive.commit = commit
        runner.sealed_save = sealed
        runner.heartbeat = phase
        runner.print = message
        mark('Storage ready')
