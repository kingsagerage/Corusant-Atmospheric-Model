"""Colab-only integration, qualification, wall-time estimates and automatic resume."""
from pathlib import Path
from contextlib import contextmanager
import importlib.metadata
import json
import platform
import subprocess
import threading
import time
import uuid
import numpy as np
from month_config import DAY, JAX_VERSION, digest, members, refinement_configs, validate
from month_archive import (Archive, atomic_bytes, atomic_json, case_path, npz_bytes,
    sealed_read, sealed_save, source_digest, utc, child, sha)
from month_physics import DIAGNOSTICS, initial_state, inventories, compile_chunk, verify_chunk

def qualification_key(config):
    return digest(dict(source=source_digest(),config=config,protocol='two_year_ssprk2_dt_grid_v1'))

def saved_qualification(root,config):
    path=Path(root)/'qualification'/(qualification_key(config)+'.json')
    try: r=sealed_read(path)
    except (OSError,ValueError): return None
    return r if r.get('key')==qualification_key(config) and r.get('passed') is True else None

def status(root,config):
    archive=Archive(case_path(root,'century',config),config)
    saved=archive.load()
    step=saved[0]['step'] if saved else 0
    return dict(case=str(archive.root),model_days=step*config['dt']/DAY,
        target_days=config['years']*360,percent=100*step/archive.final_step,
        complete=step==archive.final_step,qualification_saved=saved_qualification(root,config) is not None)

def backend():
    import jax
    if jax.__version__!=JAX_VERSION:
        raise RuntimeError(f'This notebook pins JAX {JAX_VERSION}; restart after the install cell')
    jax.config.update('jax_enable_x64',True)
    devices=jax.devices('gpu')
    if not devices: raise RuntimeError('Select a GPU runtime. CPU execution is disabled for this notebook.')
    gpu=devices[0]
    check=jax.device_put(np.ones(1,dtype=np.float64),gpu)
    if str(check.dtype)!='float64': raise RuntimeError('Float64 was not enabled')
    try:
        hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total',
            '--format=csv,noheader'],text=True).strip()
    except (OSError,subprocess.CalledProcessError): hardware=str(gpu)
    versions={name:importlib.metadata.version(name) for name in ('jax','jaxlib','numpy','scipy')}
    return jax,gpu,dict(hardware=hardware,device_kind=gpu.device_kind,versions=versions,python=platform.python_version())

class Budget:
    """Recorded active notebook wall time, not provider billing or disconnected idle time."""
    def __init__(self,root,days=30.,safety_factor=1.5):
        if not 0<days<=30 or safety_factor<1: raise ValueError('Invalid month budget')
        self.root=Path(root); self.days=days; self.safety=safety_factor
        self.started=time.monotonic(); self.session=uuid.uuid4().hex
        self.path=self.root/'runtime'/(self.session+'.json')
        self.previous=0.
        for p in self.path.parent.glob('*.json'):
            self.previous+=sealed_read(p)['elapsed_seconds']
        self.update()

    @property
    def used(self): return self.previous+time.monotonic()-self.started

    def update(self):
        sealed_save(self.path,dict(elapsed_seconds=time.monotonic()-self.started,updated_utc=utc()))

    def check(self,remaining_steps=None,seconds_per_step=None):
        self.update()
        remaining=self.days*DAY-self.used
        forecast=None if seconds_per_step is None else self.safety*remaining_steps*seconds_per_step
        if remaining<=0 or (forecast is not None and forecast>remaining):
            estimate='unknown' if forecast is None else f'{forecast/DAY:.2f} days including the safety factor'
            raise RuntimeError(f'Month-budget gate: {remaining/DAY:.2f} recorded compute days remain; '
                f'forecast for this unfinished case is {estimate}. Accepted checkpoints are saved. '
                'No timesteps, years or physical checks were silently skipped.')
        return forecast

@contextmanager
def heartbeat(message):
    stop=threading.Event(); begin=time.monotonic()
    def notify():
        while not stop.wait(45): print(f'{message} ({(time.monotonic()-begin)/60:.1f} real minutes)',flush=True)
    thread=threading.Thread(target=notify,daemon=True); thread.start()
    try: yield
    finally: stop.set(); thread.join(timeout=1)

def baseline_arrays(arrays):
    return {k:arrays['baseline_'+k] for k in ('energy','water','external')}

def run_experiment(root,label,config,budget):
    archive=Archive(case_path(root,label,config),config)
    with heartbeat('Verifying saved checkpoints and monthly data'):
        saved=archive.load()
    if saved and saved[0]['step']==archive.final_step:
        print(f'SKIP {label}: all {config["years"]} model years and monthly outputs are already verified.',flush=True)
        return archive
    if saved:
        record,arrays=saved; step=record['step']; state=arrays['state']; pending=arrays['pending']
        baseline=baseline_arrays(arrays)
        print(f'RESUME {label}: model day {step*config["dt"]/DAY:g}; earlier days will not be recomputed.',flush=True)
    else:
        state=initial_state(config); baseline=inventories(state); step=0
        pending=np.zeros((len(DIAGNOSTICS),len(members(config)),config['nlat']),dtype=np.float64)
        archive.commit(0,state,pending,baseline)
        print(f'START {label}: a new reduced-model experiment, {len(members(config))} simultaneous cases.',flush=True)
    budget.check()
    jax,gpu,environment=backend()
    atomic_json(archive.root/'environments'/(uuid.uuid4().hex+'.json'),dict(time=utc(),**environment))
    device_state=jax.device_put(state,gpu)
    compiled={}; rates=[]; chunks_this_session=0
    while step<archive.final_step:
        budget.check()
        model_day=step*config['dt']//DAY
        days_to_month=30-model_day%30
        # First three days on each newly allocated runtime give a fresh timing;
        # these are accepted production days, not discarded repeat benchmarks.
        days=1  # CPU spectral calls: archive every model day, with existing wall-time Drive sync
        days=min(days,(archive.final_step-step)*config['dt']//DAY)
        if days not in compiled:
            print(f'Compiling {label} ({days}-day checkpoint block); this does not advance model time.',flush=True)
            with heartbeat('GPU compilation in progress'):
                compiled[days]=compile_chunk(config,days)
            budget.update()
        start=time.monotonic()
        with heartbeat(f'Computing {label} from model day {model_day}'):
            result=compiled[days](device_state,np.asarray(step,dtype=np.int64))
            result=jax.tree.map(lambda a:a.block_until_ready(),result)
        after,integral,bad,low,high,min_water=[np.asarray(v) for v in result]
        duration=days*DAY; new_step=step+duration//config['dt']
        try:
            checks=verify_chunk(state,after,bad,config,baseline,new_step*config['dt'],duration)
        except RuntimeError as error:
            failed=archive.root/'rejected'/f'{new_step:012d}_{uuid.uuid4().hex[:10]}'
            atomic_bytes(failed.with_suffix('.npz'),npz_bytes(state=after,bad_stage_count=bad,
                minimum_temperature=low,maximum_temperature=high,minimum_water=min_water))
            atomic_json(failed.with_suffix('.json'),dict(reason=str(error),step=new_step,
                members=members(config),accepted=False,time=utc()))
            budget.update()
            raise RuntimeError(f'{error}. Evidence: {failed}. Latest accepted checkpoint is unchanged.') from error
        pending=pending+integral
        monthly=None
        if new_step*config['dt']%(30*DAY)==0:
            monthly=pending/(30*DAY); pending=np.zeros_like(pending)
        with heartbeat('Saving and verifying checkpoint on Google Drive'):
            archive.commit(new_step,after,pending,baseline,month_mean=monthly,checks=checks)
        elapsed=time.monotonic()-start
        rates.append(elapsed/(new_step-step)); rates=rates[-6:]
        step=new_step; state=after; device_state=result[0]; chunks_this_session+=1
        budget.update()
        # Use the slowest of the six most recent accepted chunks, including Drive
        # writes, plus 50% reserve. Recalculate after each checkpoint.
        forecast=None
        if chunks_this_session>=3:
            forecast=budget.check(archive.final_step-step,max(rates))
        eta='measuring this GPU' if forecast is None else f'{forecast/DAY:.2f} real compute days with reserve'
        print(f'SAVED {label}: model year {step*config["dt"]/(360*DAY):.3f}/{config["years"]}; '
            f'{100*step/archive.final_step:.2f}% overall; this session added {chunks_this_session} checkpoints; '
            f'remaining estimate {eta}.',flush=True)
        atomic_json(archive.root/'performance_latest.json',dict(environment=environment,updated_utc=utc(),
            seconds_per_step=max(rates),forecast_seconds_with_reserve=forecast,
            total_recorded_campaign_seconds=budget.used,step=step))
    return archive

def monthly_data(archive):
    saved=archive.load()
    if saved is None: raise RuntimeError('No committed data')
    record,_=saved; means=[]
    for item in record['months']:
        p=child(archive.root,item['path'])
        if sha(p)!=item['sha256']: raise IOError('Monthly diagnostic checksum mismatch')
        with np.load(p,allow_pickle=False) as data: means.append(data['mean'].copy())
    if not means: raise RuntimeError('No complete model month is saved yet')
    return np.stack(means)

def comparison_metrics(reference,candidate):
    # Both have equal-area latitude cells. Pair-average the doubled grid.
    if candidate.shape[-1]==2*reference.shape[-1]:
        candidate=candidate.reshape(*candidate.shape[:-1],reference.shape[-1],2).mean(axis=-1)
    if reference.shape!=candidate.shape: raise ValueError('Refinement data shapes differ')
    # Last model year; these are numerical comparisons, not equilibrium claims.
    r=reference[-12:]; c=candidate[-12:]; difference=c[:,0]-r[:,0]
    metrics=dict(max_monthly_global_temperature_difference_k=float(np.max(np.abs(difference.mean(axis=-1)))),
        zonal_temperature_rms_difference_k=float(np.sqrt(np.mean(difference**2))),
        mean_surface_water_difference_kg_m2=float(np.mean(np.abs(c[:,5]-r[:,5]))))
    metrics['max_monthly_global_asr_difference_w_m2']=float(np.max(np.abs((c[:,11]-r[:,11]).mean(axis=-1))))
    metrics['max_monthly_global_olr_difference_w_m2']=float(np.max(np.abs((c[:,12]-r[:,12]).mean(axis=-1))))
    metrics['max_monthly_global_cloud_difference_kg_m2']=float(np.max(np.abs((c[:,14]-r[:,14]).mean(axis=-1))))
    metrics['passed']=bool(metrics['max_monthly_global_asr_difference_w_m2']<=2. and metrics['max_monthly_global_olr_difference_w_m2']<=2. and metrics['max_monthly_global_cloud_difference_kg_m2']<=.05 and metrics['max_monthly_global_temperature_difference_k']<=.5 and
        metrics['zonal_temperature_rms_difference_k']<=1. and metrics['mean_surface_water_difference_kg_m2']<=5.)
    return metrics

def qualify(root,config,budget):
    cached=saved_qualification(root,config)
    if cached:
        print('SKIP numerical comparison runs: matching successful report is already saved.',flush=True)
        return cached
    cases={}; data={}; results={}
    pairs=[('radiation_grid_comparison','reference','double_radiation_levels'),
           ('timestep_comparison','reference','half_dt'),
           ('latitude_comparison','half_dt','double_latitude'),
           ('radiation_interval_comparison','reference','half_radiation_interval')]
    path=Path(root)/'qualification'/(qualification_key(config)+'.json')
    for name,settings in refinement_configs(config):
        cases[name]=run_experiment(root,'numerical_'+name,settings,budget)
        data[name]=monthly_data(cases[name])
        for label,left,right in pairs:
            if label in results or left not in data or right not in data: continue
            metrics=comparison_metrics(data[left],data[right]); results[label]=metrics
            print(label+': '+json.dumps(metrics,sort_keys=True),flush=True)
            report=dict(key=qualification_key(config),passed=len(results)==len(pairs) and all(r['passed'] for r in results.values()),
                source=source_digest(),time=utc(),**results,
                case_paths={n:str(a.root) for n,a in cases.items()},
                interpretation='Two-year central-case numerical comparisons; not physical validation or century stability.')
            sealed_save(path,report)
            if not metrics['passed']:
                raise RuntimeError('Numerical refinement gate failed: '+label+'. Metrics are printed above; report: '+str(path)+
                    '. Completed experiments remain saved. Production and remaining refinements were not launched; thresholds were not relaxed.')
    print('All numerical comparisons passed. This checks numerical sensitivity, not real-world accuracy.',flush=True)
    return report

def run_campaign(root,config,compute_budget_days=30.):
    validate(config)
    budget=Budget(root,days=compute_budget_days)
    try:
        from physics_checks import qualify_physics
        qualify_physics(root,config)
        qualify(root,config,budget)
        return run_experiment(root,'century',config,budget).root
    except KeyboardInterrupt:
        print('Interrupted. Rerun all cells to recover the last verified checkpoint; the unfinished block may repeat.',flush=True)
        raise
    finally:
        budget.update()
