"""Checksummed, recoverable Drive commits. The latest pointer is a hint, not authority."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import uuid
import zipfile
import numpy as np
from month_config import canonical, digest, DAY, members, validate

SOURCE_FILES=('month_config.py','month_physics.py','month_archive.py','month_runner.py','month_analysis.py','spectral_radiation.py','physics_checks.py')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def source_digest():
    return digest({name:sha(Path(__file__).parent/name) for name in SOURCE_FILES})

def utc():
    return datetime.now(timezone.utc).isoformat()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def child(root,relative):
    root=Path(root).resolve(); p=(root/relative).resolve()
    if p==root or not p.is_relative_to(root): raise ValueError('Archive path escapes case directory')
    return p

def atomic_bytes(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial.'+uuid.uuid4().hex)
    try:
        with temporary.open('xb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        expected=hashlib.sha256(data).hexdigest()
        if sha(temporary)!=expected: raise IOError('Written file checksum differs')
        os.replace(temporary,path)
        if sha(path)!=expected: raise IOError('Published file checksum differs')
        return expected
    finally:
        if temporary.exists(): temporary.unlink()

def atomic_json(path,value):
    return atomic_bytes(path,(canonical(value)+'\n').encode())

def npz_bytes(**arrays):
    stream=io.BytesIO(); np.savez_compressed(stream,**arrays); return stream.getvalue()

def sealed_save(path,report):
    report=dict(report); report.pop('seal',None); report['seal']=digest(report)
    atomic_json(path,report)
    return report

def sealed_read(path):
    r=read_json(path); seal=r.pop('seal',None)
    if seal!=digest(r): raise IOError('JSON checksum mismatch')
    return r

class Archive:
    def __init__(self,root,config,*,allow_fixtures=False):
        self.root=Path(root); self.config=validate(config); self.current=None
        self.identity=dict(config=config,source=source_digest(),artifact_kind=
            'software_fixture' if allow_fixtures else 'reduced_physics')
        self.fingerprint=digest(self.identity)
        self.root.mkdir(parents=True,exist_ok=True)
        identity=self.root/'identity.json'
        if identity.exists():
            if read_json(identity)!=self.identity: raise ValueError('Saved case uses different equations or assumptions')
        else:
            if list(self.root.glob('commits/*.json')): raise IOError('Missing identity for existing checkpoint archive')
            atomic_json(identity,self.identity)

    @property
    def final_step(self):
        return self.config['years']*360*DAY//self.config['dt']

    def _verify(self,path,verify_months=True):
        record=sealed_read(path)
        if record['fingerprint']!=self.fingerprint: raise ValueError('Different case fingerprint')
        step=record['step']; seconds=step*self.config['dt']
        if type(step) is not int or not 0<=step<=self.final_step or seconds % DAY:
            raise ValueError('Invalid saved endpoint')
        checkpoint=child(self.root,record['checkpoint'])
        if sha(checkpoint)!=record['checkpoint_sha256']: raise IOError('Checkpoint checksum mismatch')
        with np.load(checkpoint,allow_pickle=False) as f:
            arrays={k:f[k].copy() for k in f.files}
        count=len(members(self.config)); nlat=self.config['nlat']
        from month_physics import DIAGNOSTICS, NSTATE
        if arrays['state'].shape!=(NSTATE,count,nlat) or arrays['pending'].shape!=(len(DIAGNOSTICS),count,nlat):
            raise ValueError('Checkpoint array shape mismatch')
        if any(a.dtype!=np.float64 or not np.all(np.isfinite(a)) for a in arrays.values()):
            raise ValueError('Invalid checkpoint precision or nonfinite values')
        for k in ('baseline_energy','baseline_water','baseline_external'):
            if arrays[k].shape!=(count,): raise ValueError('Invalid initial inventory shape')
        months=record['months']
        if len(months)!=seconds//(30*DAY): raise ValueError('Monthly history is incomplete')
        for index,item in enumerate(months,1):
            if item['month']!=index: raise ValueError('Noncontiguous monthly history')
            data=child(self.root,item['path'])
            if verify_months and sha(data)!=item['sha256']: raise IOError('Monthly history checksum mismatch')
        if record['pending_seconds']!=seconds%(30*DAY): raise ValueError('Partial-month duration mismatch')
        return record,arrays

    def load(self):
        candidates=sorted((self.root/'commits').glob('*.json'),reverse=True)
        if not candidates:
            if (self.root/'latest.json').exists(): raise IOError('Latest pointer exists but all commit records are missing')
            return None
        # Scan immutable commits newest first. This also recovers a completely
        # written commit if disconnection interrupted the final pointer update.
        rejected=[]
        for path in candidates:
            try:
                record,arrays=self._verify(path)
            except (OSError,ValueError,KeyError,TypeError,EOFError,zipfile.BadZipFile) as error:
                rejected.append((path.name,str(error))); continue
            self.current=record
            pointer=dict(record=path.relative_to(self.root).as_posix(),record_sha256=sha(path),step=record['step'])
            try: unchanged=read_json(self.root/'latest.json')==pointer
            except (OSError,ValueError): unchanged=False
            if not unchanged: atomic_json(self.root/'latest.json',pointer)
            if rejected:
                atomic_json(self.root/'recovery_report.json',dict(time=utc(),rejected=rejected,resumed_step=record['step']))
                print(f"RECOVERED an older verified checkpoint at model day {record['step']*self.config['dt']/DAY:g}; "
                      f"{len(rejected)} damaged/incomplete candidate(s) rejected.",flush=True)
            return record,arrays
        raise IOError('No valid committed checkpoint remains. See the case files; nothing was restarted silently. '+str(rejected[:3]))

    def commit(self,step,state,pending,baseline,*,month_mean=None,checks=None):
        previous=self.current
        old_step=previous['step'] if previous else 0
        if step<old_step or (previous is not None and step==old_step):
            raise ValueError('Commit would repeat or rewind accepted computation')
        seconds=step*self.config['dt']
        old_seconds=old_step*self.config['dt']
        if step>self.final_step or seconds%DAY or seconds-old_seconds>5*DAY:
            raise ValueError('Commit must advance by at most five whole model days')
        months=list(previous['months']) if previous else []
        expected_months=seconds//(30*DAY)
        if expected_months==len(months)+1:
            if month_mean is None or seconds%(30*DAY): raise ValueError('Month boundary needs a complete mean')
            data=npz_bytes(mean=np.asarray(month_mean,dtype=np.float64))
            hashed=hashlib.sha256(data).hexdigest()
            name=f'monthly/{expected_months:04d}_{hashed[:16]}.npz'
            target=self.root/name
            if not target.exists() or sha(target)!=hashed: atomic_bytes(target,data)
            months.append(dict(month=expected_months,path=name,sha256=hashed))
        elif expected_months!=len(months) or month_mean is not None:
            raise ValueError('Noncontiguous monthly output')
        raw=npz_bytes(state=np.asarray(state,dtype=np.float64),pending=np.asarray(pending,dtype=np.float64),
            **{'baseline_'+k:np.asarray(v,dtype=np.float64) for k,v in baseline.items()})
        stamp=f'{step:012d}_{uuid.uuid4().hex[:12]}'
        checkpoint='checkpoints/'+stamp+'.npz'
        hashed=atomic_bytes(self.root/checkpoint,raw)
        record=dict(step=int(step),fingerprint=self.fingerprint,checkpoint=checkpoint,
            checkpoint_sha256=hashed,months=months,pending_seconds=int(seconds%(30*DAY)),
            checks=checks or {},saved_utc=utc())
        path=self.root/'commits'/(stamp+'.json')
        sealed_save(path,record)
        # Validate newly published state before acknowledging completion.
        self._verify(path,verify_months=False)
        atomic_json(self.root/'latest.json',dict(record=path.relative_to(self.root).as_posix(),
            record_sha256=sha(path),step=int(step)))
        self.current=record
        self._prune()
        return record

    def _prune(self):
        paths=sorted((self.root/'commits').glob('*.json'),reverse=True)
        keep=set(paths[:24])
        # Keep genesis and every annual boundary, plus the most recent 24.
        for path in paths:
            try: record=sealed_read(path)
            except (OSError,ValueError): continue  # retain damaged evidence
            if record['step']*self.config['dt']%(360*DAY)==0: keep.add(path)
        for path in paths:
            if path in keep: continue
            try:
                record=sealed_read(path)
                checkpoint=child(self.root,record['checkpoint'])
            except (OSError,ValueError,KeyError): continue
            # Only our generated files under this case can be removed.
            if checkpoint.parent!=self.root.resolve()/'checkpoints': raise ValueError('Unexpected checkpoint path')
            path.unlink()
            if checkpoint.exists(): checkpoint.unlink()

def case_path(root,label,config):
    if not label or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for ch in label):
        raise ValueError('Unsafe case label')
    return Path(root)/'cases'/(label+'_'+digest(dict(config=config,source=source_digest()))[:16])
