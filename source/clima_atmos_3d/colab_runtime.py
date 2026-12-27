"""Local model execution plus verified, incremental persistent archives.

No cloud account API keys, keepalive tricks, or GPU-to-CPU fallback.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import uuid
import zipfile

from configuration import (MODEL_COMMIT, JULIA_VERSION, LINUX_JULIA_SHA256,
                           validate, fingerprint, scientific_payload)

SOURCE = Path(__file__).resolve().parent

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    with tmp.open('w',encoding='utf8') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def read_json(path): return json.loads(Path(path).read_text(encoding='utf8'))

def verified_copy(src,dst):
    src,dst=Path(src),Path(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    expected=sha256(src)
    tmp=dst.with_name(dst.name+'.'+uuid.uuid4().hex+'.partial')
    shutil.copyfile(src,tmp)
    if sha256(tmp)!=expected: raise IOError(f'Archive checksum mismatch: {dst}')
    os.replace(tmp,dst)
    return expected

def safe_child(root, relative):
    root=Path(root).resolve(); path=(root/relative).resolve()
    if not path.is_relative_to(root) or path==root: raise ValueError('Path escapes case archive')
    return path

def source_digest():
    names=['configuration.py','UrbanPlanet.jl','model_driver.jl','colab_runtime.py',
           'native_checks.jl','phase_checks.jl','verify_all.jl','Project.toml','Manifest.toml']
    return hashlib.sha256(json.dumps({n:sha256(SOURCE/n) for n in names},sort_keys=True).encode()).hexdigest()

def checked_run(cmd, *, env=None, cwd=None):
    print('Running:', ' '.join(str(x) for x in cmd),flush=True)
    subprocess.run([str(x) for x in cmd],check=True,env=env,cwd=cwd)

def prepare_runtime(scratch, persistent, *, require_gpu=True):
    """Use an isolated Julia executable/depot; leave the Colab Python kernel intact."""
    scratch=Path(scratch).resolve(); persistent=Path(persistent).resolve()
    scratch.mkdir(parents=True,exist_ok=True); persistent.mkdir(parents=True,exist_ok=True)
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
        raise RuntimeError('Automatic bootstrap targets Linux x86-64 Colab. Local authoring uses a separate test environment.')
    if require_gpu:
        if shutil.which('nvidia-smi') is None: raise RuntimeError('Select a GPU in Runtime > Change runtime type, then rerun.')
        checked_run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'])
        hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version',
            '--format=csv'],text=True)
        atomic_json(persistent/'environment'/'last_gpu.json',dict(nvidia_smi=hardware))
    executable=scratch/'runtime'/f'julia-{JULIA_VERSION}'/'bin/julia'
    if not executable.exists():
        archive=scratch/'julia.tar.gz'
        url=f'https://julialang-s3.julialang.org/bin/linux/x64/1.11/julia-{JULIA_VERSION}-linux-x86_64.tar.gz'
        print('Downloading official Julia:',url,flush=True)
        urllib.request.urlretrieve(url,archive)
        if sha256(archive)!=LINUX_JULIA_SHA256: raise IOError('Julia archive checksum mismatch')
        with tarfile.open(archive) as tf:
            tf.extractall(scratch/'runtime',filter='data')
    env=os.environ.copy()
    env.update(JULIA_DEPOT_PATH=str(scratch/'julia-depot'),JULIA_NUM_THREADS='2',
               JULIA_NUM_PRECOMPILE_TASKS='2',JULIA_PKG_PRECOMPILE_AUTO='0',
               CLIMACOMMS_DEVICE='CUDA' if require_gpu else 'CPU')
    project=scratch/'environment'; project.mkdir(exist_ok=True)
    for name in ('Project.toml','Manifest.toml'):
        verified_copy(SOURCE/name,project/name)
    checked_run([executable,'--startup-file=no',f'--project={project}','-e',
        'import Pkg; Pkg.instantiate(); Pkg.precompile()'],env=env)
    if require_gpu:
        checked_run([executable,'--startup-file=no',f'--project={project}','-e',
            'import CUDA; CUDA.functional() || error("CUDA is not functional"); CUDA.allowscalar(false); CUDA.versioninfo()'],env=env)
    runtime=dict(julia=str(executable),project=str(project),env=env)
    for name in ('Project.toml','Manifest.toml'):
        verified_copy(project/name,persistent/'environment'/name)
    atomic_json(persistent/'environment'/'provenance.json',dict(model_commit=MODEL_COMMIT,
        source_digest=source_digest(),julia_version=JULIA_VERSION,
        manifest_sha256=sha256(project/'Manifest.toml')))
    snapshot=persistent/'source_snapshots'/source_digest()
    for source_file in SOURCE.iterdir():
        if source_file.is_file() and source_file.suffix in ('.py','.jl','.toml','.md','.txt'):
            verified_copy(source_file,snapshot/source_file.name)
    return runtime

def run_native_checks(config,runtime,scratch,persistent):
    """Run physics, native restart and output checks on the currently selected device."""
    validate(config)
    root=Path(scratch)/'native_checks'/uuid.uuid4().hex
    root.mkdir(parents=True)
    cfg=root/'configuration.json'; atomic_json(cfg,config)
    checked_run([runtime['julia'],'--startup-file=no','-O1','--heap-size-hint=4G',f"--project={runtime['project']}",
        SOURCE/'verify_all.jl',cfg,root/'run'],env=runtime['env'])
    report=read_json(root/'run'/'verification.json')
    if not report['passed']: raise RuntimeError('Native checks did not pass')
    if config['run']['require_gpu'] and not report['gpu_verified']:
        raise RuntimeError('Native checks did not run on a CUDA GPU')
    report.update(config_fingerprint=fingerprint(config),source_digest=source_digest())
    atomic_json(Path(persistent)/'validation'/f'{fingerprint(config)}.json',report)
    return report

def benchmark_config(config,segment_seconds=3600):
    c=deepcopy(config)
    c['run'].update(years=2*segment_seconds/(c['planet']['year_days']*86400),
        segment_seconds=segment_seconds,start_seconds=0,session_hours=12.)
    c['run'].pop('restart_file',None); c['run'].pop('baseline',None)
    return validate(c)

class Archive:
    def __init__(self,root,config):
        self.root=Path(root).resolve(); self.config=deepcopy(config)
        self.identity=dict(fingerprint=fingerprint(config),source_digest=source_digest(),
                           model_commit=MODEL_COMMIT)
        self.root.mkdir(parents=True,exist_ok=True)
        lock=self.root/'identity.json'
        if lock.exists() and read_json(lock)!=self.identity:
            raise ValueError('Code or physics differs from the archive. Use a new case name; do not mix results.')
        if not lock.exists():
            atomic_json(lock,self.identity)
            atomic_json(self.root/'configuration.json',config)

    def restore(self,run_dir):
        latest=self.root/'latest.json'
        if not latest.exists(): return None
        pointer=read_json(latest)
        record_path=safe_child(self.root,pointer['record'])
        if sha256(record_path)!=pointer['record_sha256']: raise IOError('Invalid latest record checksum')
        record=read_json(record_path)
        if record['fingerprint']!=self.identity['fingerprint']: raise ValueError('Checkpoint case mismatch')
        archive=safe_child(self.root,record['data_archive'])
        if sha256(archive)!=record['data_sha256']: raise IOError('Diagnostic archive is damaged')
        checkpoint=safe_child(self.root,record['checkpoint_path'])
        if sha256(checkpoint)!=record['checkpoint_sha256']: raise IOError('Restart checkpoint is damaged')
        destination=Path(run_dir)/'restored'/checkpoint.name
        verified_copy(checkpoint,destination)
        return dict(start_seconds=record['endpoint_seconds'],restart_file=str(destination),baseline=record['baseline'])

    def commit(self,segment_dir):
        segment=Path(segment_dir).resolve(); report=read_json(segment/'READY.json')
        if report['config_fingerprint']!=self.identity['fingerprint']: raise ValueError('Unexpected segment identity')
        endpoint=report['endpoint_seconds']; seconds=self.config['run']['segment_seconds']
        prev=read_json(self.root/'latest.json') if (self.root/'latest.json').exists() else None
        if prev and endpoint==prev['endpoint_seconds']:
            # Idempotent retry only after the full committed record verifies.
            self.restore(segment/'retry-verification')
            (segment/'ARCHIVED').write_text('verified\n'); return
        expected=(prev['endpoint_seconds'] if prev else 0)+seconds
        if endpoint!=expected: raise ValueError(f'Noncontiguous segment: expected {expected}, received {endpoint}')
        year=int((endpoint-1)//(self.config['planet']['year_days']*86400))+1
        data_rel=f'data/year_{year:04d}/{endpoint:012d}.zip'
        record_rel=f'records/year_{year:04d}/{endpoint:012d}.json'
        ckpt_rel=f'checkpoints/{endpoint:012d}.hdf5'
        zip_path=segment/'archive.zip'
        files={}
        with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p in sorted(segment.iterdir()):
                if p.is_file() and p.suffix in ('.nc','.json','.toml','.log'):
                    z.write(p,p.name); files[p.name]=sha256(p)
        data_sha=verified_copy(zip_path,self.root/data_rel)
        ckpt_sha=verified_copy(segment/report['checkpoint'],self.root/ckpt_rel)
        record=report | dict(fingerprint=self.identity['fingerprint'],
            data_archive=data_rel,data_sha256=data_sha,files=files,
            checkpoint_path=ckpt_rel,checkpoint_sha256=ckpt_sha)
        atomic_json(self.root/record_rel,record)
        atomic_json(self.root/'latest.json',dict(record=record_rel,
            record_sha256=sha256(self.root/record_rel),endpoint_seconds=endpoint))
        # Retain the two newest restart states plus each annual state. No user files
        # or diagnostic archives are removed. Paths are generated under this case.
        annual=self.config['planet']['year_days']*86400
        generated=sorted((self.root/'checkpoints').glob('[0-9]'*12+'.hdf5'))
        for old in generated[:-2]:
            t=int(old.stem)
            annual_boundary=int(t//annual)>int((t-seconds)//annual)
            if not annual_boundary and old.resolve().is_relative_to((self.root/'checkpoints').resolve()):
                old.unlink()
        zip_path.unlink()
        (segment/'ARCHIVED').write_text('verified\n',encoding='utf8')
        return record

def prune_committed_scratch(run_dir,keep=2):
    """Only remove generated bulk files after persistent commit; keep recent restarts."""
    root=(Path(run_dir)/'segments').resolve()
    done=sorted(p.parent for p in root.glob('*/ARCHIVED'))
    for directory in done[:-keep]:
        if directory.resolve().parent!=root or not directory.name.isdigit():
            raise ValueError('Unexpected scratch segment path')
        for p in directory.iterdir():
            if p.is_file() and not p.is_symlink() and p.suffix in ('.nc','.hdf5','.log'):
                p.unlink()


def launch_session(config,runtime,scratch,archive_root,*,case_name='uniform_high_density'):
    validate(config)
    if not case_name or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for ch in case_name):
        raise ValueError('Use a simple case name')
    archive=Archive(Path(archive_root)/case_name,config)
    # Long runs require an explicit verification record for this exact configuration.
    if config['run']['years'] >= 1:
        proof=Path(archive_root).parent/'validation'/f'{fingerprint(config)}.json'
        if not proof.exists(): raise RuntimeError('Run the native verification cell for this exact configuration first.')
        evidence=read_json(proof)
        if evidence.get('source_digest')!=source_digest() or not evidence.get('passed'):
            raise RuntimeError('Verification is stale or failed; rerun the native checks.')
        if config['run']['require_gpu'] and not evidence.get('gpu_verified'):
            raise RuntimeError('This case requires actual GPU verification.')
    run_dir=Path(scratch).resolve()/'sessions'/uuid.uuid4().hex
    run_dir.mkdir(parents=True)
    c=deepcopy(config); c['run_dir']=str(run_dir); c['fingerprint']=fingerprint(c)
    restored=archive.restore(run_dir)
    if restored: c['run'].update(restored)
    total=round(c['run']['years']*c['planet']['year_days']*86400)
    if c['run']['start_seconds']>=total:
        print('This case has completed its configured integration.'); return archive.root
    atomic_json(run_dir/'config.json',c)
    cmd=[runtime['julia'],'--startup-file=no','-O1','--heap-size-hint=4G',f"--project={runtime['project']}",
         str(SOURCE/'model_driver.jl'),str(run_dir/'config.json')]
    print('Persistent case:',archive.root,'\nScratch session:',run_dir,flush=True)
    log_path=run_dir/'native.log'
    messages=queue.Queue()
    process=subprocess.Popen(cmd,env=runtime['env'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
        text=True,encoding='utf8',errors='replace',bufsize=1)
    def read_output():
        with log_path.open('w',encoding='utf8') as log:
            for line in process.stdout:
                log.write(line); log.flush(); messages.put(line)
    reader=threading.Thread(target=read_output,daemon=True); reader.start()
    committed=set(); started=time.monotonic(); last_status=0
    try:
        while process.poll() is None or reader.is_alive() or not messages.empty():
            try: print(messages.get(timeout=.5),end='',flush=True)
            except queue.Empty: pass
            for ready in sorted((run_dir/'segments').glob('*/READY.json')):
                if ready.parent in committed: continue
                record=archive.commit(ready.parent); committed.add(ready.parent)
                prune_committed_scratch(run_dir)
                if record:
                    simulated=record['endpoint_seconds']/86400
                    cost=record['solver_wall_seconds']
                    left=(total-record['endpoint_seconds'])/c['run']['segment_seconds']*cost
                    print(f'ARCHIVED day {simulated:g}; provisional remaining solver time {left/86400:.2f} wall days.',flush=True)
            if time.monotonic()-last_status>60:
                print(f'Session active ({(time.monotonic()-started)/60:.1f} minutes); {len(committed)} segments archived.',flush=True)
                last_status=time.monotonic()
    except KeyboardInterrupt:
        (run_dir/'STOP').write_text('stop after current segment\n')
        print('Stop requested. Interrupt again to terminate immediately; only archived segments will survive.')
        try:
            while process.poll() is None:
                for ready in sorted((run_dir/'segments').glob('*/READY.json')):
                    if ready.parent not in committed:
                        archive.commit(ready.parent); committed.add(ready.parent)
                time.sleep(1)
        except KeyboardInterrupt:
            process.terminate(); process.wait(timeout=30)
        raise
    finally:
        if process.poll() is None:
            process.terminate()
            try: process.wait(timeout=30)
            except subprocess.TimeoutExpired: process.kill()
        reader.join(timeout=5)
        if log_path.exists(): verified_copy(log_path,archive.root/'logs'/f'{run_dir.name}.log')
    if process.returncode: raise RuntimeError(f'Native model failed ({process.returncode}). Read {log_path}')
    if not (run_dir/'SESSION_DONE.json').exists(): raise RuntimeError('Native process exited without a completion record')
    return archive.root
