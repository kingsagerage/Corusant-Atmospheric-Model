from pathlib import Path
import os,sys,json,subprocess
sys.stdout.reconfigure(encoding='utf8',errors='replace')
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'outputs/Coruscant_Colab/source'))
from colab_runtime import launch_session,Archive,read_json
from configuration import default_config
from analysis import records,history,read_field,mean_map,volume_snapshot_mean
# Test harness only: reuse native compilation for the delivered verifier and
# driver; launch_session and its actual archive/ACK protocol remain unchanged.
real_popen=subprocess.Popen
def authoring_popen(command,*args,**kwargs):
    command=list(command)
    for i,item in enumerate(command):
        if str(item).endswith('model_driver.jl'):
            command[i]=str(root/'work/verify_and_run_day.jl')
    return real_popen(command,*args,**kwargs)
subprocess.Popen=authoring_popen
c=default_config(profile='smoke')
c['run'].update(years=86400/(360*86400),segment_seconds=3600,require_gpu=False,wait_for_archive=True)
c['output'].update(nlon=24,nlat=12)
env=os.environ.copy()
env.update(JULIA_DEPOT_PATH=str(root/'work/julia-depot'),JULIA_NUM_THREADS='4',CLIMACOMMS_DEVICE='CPU')
runtime=dict(julia=str(root/'work/julia-runtime/julia-1.11.8/bin/julia.exe'),
    project=str(root/'work/julia-env'),env=env)
case=launch_session(c,runtime,root/'work/driver-scratch',root/'work/notebook-archive/cases',case_name='native_final_16_day_v2')
cfg,recs=records(case,verify=True)
assert len(recs)==24
_,df=history(case)
for name in ('ts','pr','prsn','evspsbl','rsdt','rsut','rlut','rsutcs','rlutcs','clt','citywater','cityice','citydeep'):
    a=mean_map(case,name)
    assert bool(a.notnull().all()),name
for name in ('ta','ua','va','hus','pfull'):
    a=volume_snapshot_mean(case,name)
    assert bool(a.notnull().all()),name
assert Archive(case,c).restore(root/'work/actual-restored-day-checkpoint')['start_seconds']==86400
assert launch_session(c,runtime,root/'work/driver-scratch',root/'work/notebook-archive/cases',case_name='native_final_16_day_v2')==case
log=max((case/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime)
verification=root/'work/driver-scratch/sessions'/log.stem/'authoring_verification'
report=dict(passed=True,scope='Delivered verify_all and main in authoring wrapper → actual launch/archive ACK protocol → 24 hourly commits → checkpoint restoration → all 18 diagnostic readers',
    model_seconds=86400,device=recs[-1]['device'],final_stats=recs[-1]['stats'],case=str(case),
    native_log=str(log),authoring_verification=str(verification))
(root/'work/native-day-pipeline-report.json').write_text(json.dumps(report,indent=2))
print('NATIVE_PIPELINE_PASSED')
