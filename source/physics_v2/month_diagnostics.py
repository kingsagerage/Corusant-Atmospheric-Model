"""Read-only diagnostics of saved zonal-model output; never imports a GPU backend."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from month_config import DAY, members, digest
from month_archive import Archive, read_json, sealed_read, sha, child, source_digest
from month_physics import inventories, DIAGNOSTICS, UNITS

REVISION = 'PHYSICS_V2_DIAGNOSTICS'

def series(ax, x, y, **kwargs):
    """Markers keep single saved endpoints visible; missing data stays missing."""
    x, y = np.asarray(x), np.asarray(y)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.any():
        return ax.plot(x, y, marker='o', markersize=3 if ok.sum()<15 else 1.8,
                       linewidth=1.2, **kwargs)
    ax.text(.5,.5,'No saved observations for this quantity',ha='center',va='center',transform=ax.transAxes)
    return []

def residuals(arrays, seconds, config):
    inv = inventories(arrays['state'])
    energy = ((inv['energy']-arrays['baseline_energy']) -
              (inv['external']-arrays['baseline_external']))
    water = inv['water']-arrays['baseline_water']
    return dict(energy_residual_j_m2=energy,
        energy_residual_w_m2=energy/seconds if seconds else np.full_like(energy,np.nan),
        energy_gate_fraction=np.abs(energy)/(1.+config['energy_tolerance_w_m2']*seconds),
        water_error_kg_m2=water,
        water_gate_fraction=np.abs(water)/(config['water_tolerance']*np.maximum(arrays['baseline_water'],1.)))

def open_case(root, name):
    case = child(Path(root)/'cases', name)
    if not (case/'identity.json').is_file():
        choices = [p.parent.name for p in (Path(root)/'cases').glob('*/identity.json')]
        raise FileNotFoundError(f'No saved case {name}. Available cases: {choices}. No simulation was started.')
    identity = read_json(case/'identity.json')
    if identity.get('artifact_kind')!='reduced_physics' or identity.get('source')!=source_digest():
        raise ValueError('This is not the matching latitude-band archive from Notebook 2. Native ClimaAtmos output is incompatible.')
    archive = Archive(case,identity['config'])
    saved = archive.load()
    if saved is None: raise RuntimeError('No verified committed state. Run Notebook 2 first.')
    record, arrays = saved
    paths = sorted((case/'commits').glob('*.json'))
    signature = digest(dict(revision=sha(__file__),identity=identity,step=record['step'],
        months=record['months'],commits={p.name:sha(p) for p in paths}))
    return archive, record, arrays, paths, signature

def valid_report(out, signature):
    try:
        m=read_json(Path(out)/'report_manifest.json')
        return m['signature']==signature and all(sha(child(out,n))==h for n,h in m['files'].items())
    except (OSError,ValueError,KeyError): return False

def unpack_report(bundle,out,signature):
    if not Path(bundle).exists(): return False
    try:
        with zipfile.ZipFile(bundle) as z:
            manifest=json.loads(z.read('report_manifest.json'))
            if manifest['signature']!=signature: return False
            import hashlib
            contents={n:z.read(n) for n in manifest['files']}
            if any(hashlib.sha256(v).hexdigest()!=manifest['files'][n] for n,v in contents.items()):
                return False
            for n in contents: child(out,n)  # validate every path before writing
            Path(out).mkdir(parents=True,exist_ok=True)
            for n,v in contents.items(): child(out,n).write_bytes(v)
            (Path(out)/'report_manifest.json').write_text(json.dumps(manifest),encoding='utf8')
        return valid_report(out,signature)
    except (OSError,ValueError,KeyError,zipfile.BadZipFile): return False

def savefig(fig,out,name):
    fig.savefig(Path(out)/name,dpi=150,bbox_inches='tight')
    plt.close(fig)

def build(archive,record,latest,paths,signature,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if valid_report(out,signature):
        print('SKIP analysis: verified figures and tables already match this saved run.')
        return read_json(out/'provenance.json')
    config=archive.config; rows=members(config); n=len(rows)
    central=[i for i,r in enumerate(rows) if r['variant']=='central' and r['heated']]
    labels=[rows[i]['surface'].replace('_',' ') for i in central]
    colors=['#2364aa','#d55e00','#009e73']
    months=record['months']; count=len(months)
    if not count: raise RuntimeError('No complete 30-day model month is saved yet; climate plots cannot be populated.')
    globals_=np.empty((count,len(DIAGNOSTICS),n))
    zonal=np.empty((count,len(DIAGNOSTICS),len(central),config['nlat']))
    print(f'Reading {count} verified monthly means for {n} scenarios; no timesteps are being run.',flush=True)
    for j,item in enumerate(months):
        with np.load(child(archive.root,item['path']),allow_pickle=False) as f: a=f['mean']
        if a.shape!=(len(DIAGNOSTICS),n,config['nlat']) or a.dtype!=np.float64 or not np.isfinite(a).all():
            raise ValueError(f'Invalid monthly array {item["path"]}')
        globals_[j]=a.mean(axis=-1); zonal[j]=a[:,central,:]
        if (j+1)%120==0: print(f'Monthly means read: {j+1}/{count}',flush=True)
    budgets=[]; audits=[]; rejected=[]; seen=set()
    for path in paths:
        try:
            rec,arrays=archive._verify(path,verify_months=False)
            if rec['step']>record['step'] or rec['step'] in seen: continue
            if any(not np.array_equal(arrays['baseline_'+k],latest['baseline_'+k]) for k in ('energy','water','external')):
                raise ValueError('Initial inventory differs from the final checkpoint')
        except (OSError,ValueError,KeyError,TypeError,EOFError,zipfile.BadZipFile) as error:
            rejected.append(dict(file=path.name,error=str(error))); continue
        seen.add(rec['step']); sec=rec['step']*config['dt']; year=sec/(360*DAY)
        values=residuals(arrays,sec,config)
        for i,row in enumerate(rows):
            budgets.append(dict(model_year=year,label=row['label'],**{k:float(v[i]) for k,v in values.items()}))
        checks=rec.get('checks',{})
        audits.append(dict(model_year=year,
            max_interval_energy_residual_w_m2=checks.get('max_interval_energy_residual_w_m2',np.nan)))
    budget=pd.DataFrame(budgets).sort_values(['model_year','label'])
    audit=pd.DataFrame(audits).sort_values('model_year')
    if budget.empty: raise RuntimeError('No valid checkpoint budget endpoints remain')
    budget.to_csv(out/'checkpoint_budgets.csv',index=False)
    audit.to_csv(out/'saved_interval_audits.csv',index=False)
    yearly=count//12
    annual=globals_[:yearly*12].reshape(yearly,12,len(DIAGNOSTICS),n).mean(axis=1)
    t=np.arange(1,yearly+1) if yearly else (np.arange(count)+.5)/12
    climate=annual if yearly else globals_
    period='Annual means' if yearly else 'Saved monthly means (no full year yet)'
    global_rows=[]
    for j in range(yearly):
        for i,r in enumerate(rows):
            global_rows.append(dict(model_year=j+1,label=r['label'],**{k:float(annual[j,d,i]) for d,k in enumerate(DIAGNOSTICS)}))
    if global_rows: pd.DataFrame(global_rows).to_csv(out/'annual_global.csv',index=False)
    pd.DataFrame([dict(name=k,units=u) for k,u in zip(DIAGNOSTICS,UNITS)]).to_csv(out/'variable_units.csv',index=False)
    fig,axes=plt.subplots(3,2,figsize=(14,12),constrained_layout=True)
    for ci,i in enumerate(central):
        for ax,d,offset in [(axes[0,0],0,273.15),(axes[0,1],2,273.15),(axes[1,0],13,0)]:
            series(ax,t,climate[:,d,i]-offset,label=labels[ci],color=colors[ci%len(colors)])
    axes[0,0].set(title=period+': central heated cases',ylabel='Global surface temperature (°C)')
    axes[0,1].set(title='Deep urban heat storage adjustment',ylabel='Deep temperature (°C)')
    axes[1,0].set(title='Absorbed solar − outgoing infrared + waste heat',ylabel='Net planetary heating (W/m²)')
    axes[1,0].axhline(0,color='gray',ls='--')
    bytime=budget.groupby('model_year')
    e=bytime.energy_residual_w_m2.apply(lambda v:v.abs().max())
    w=bytime.water_error_kg_m2.apply(lambda v:v.abs().max())
    series(axes[1,1],e.index,e.values,color='#6a3d9a')
    axes[1,1].set(title='Cumulative numerical energy error / elapsed time',ylabel='Maximum absolute residual (W/m²)')
    series(axes[2,0],w.index,w.values,color='#2364aa')
    axes[2,0].set(title='Total water conservation (surface + vapor + cloud)',ylabel='Maximum absolute error (kg/m²)')
    series(axes[2,1],audit.model_year,audit.max_interval_energy_residual_w_m2,color='#6a3d9a')
    axes[2,1].set(title='Saved check of the preceding accepted block',ylabel='Maximum interval energy residual (W/m²)')
    for ax in axes.flat: ax.grid(alpha=.25); ax.set_xlabel('Elapsed model years')
    for ax in axes.flat[:3]: ax.legend(fontsize=8)
    fig.suptitle('Budget closure and adjustment — saved 100-year model output' if record['step']==archive.final_step
                 else 'Budget closure and adjustment — partial saved model output')
    savefig(fig,out,'budget_closure.png')
    lat_edges=np.degrees(np.arcsin(np.linspace(-1,1,config['nlat']+1)))
    lat=np.degrees(np.arcsin(-1+(np.arange(config['nlat'])+.5)*2/config['nlat']))
    time_edges=np.arange(count+1)/12
    fig,axes=plt.subplots(len(central),2,figsize=(14,3.2*len(central)),squeeze=False,constrained_layout=True)
    for ci,label in enumerate(labels):
        for col,d,offset,cmap,unit in [(0,0,273.15,'inferno','°C'),(1,5,0,'viridis','kg/m²')]:
            ax=axes[ci,col]; im=ax.pcolormesh(time_edges,lat_edges,(zonal[:,d,ci,:]-offset).T,shading='flat',cmap=cmap)
            fig.colorbar(im,ax=ax,label=unit)
            ax.set(title=label+(': surface temperature' if col==0 else ': surface water (liquid + ice)'),
                xlabel='Elapsed model years',ylabel='Latitude (degrees)')
    fig.suptitle('Saved monthly zonal means — longitude is not resolved')
    savefig(fig,out,'latitude_history.png')
    window=min(120,count); averaged=globals_[-window:].mean(axis=0); pairs=[]
    for i in range(0,n,2):
        if rows[i]['heated'] or not rows[i+1]['heated'] or any(rows[i][k]!=rows[i+1][k] for k in ('surface','variant')):
            raise ValueError('Invalid heated/control pairing')
        pairs.append(dict(surface=rows[i]['surface'],variant=rows[i]['variant'],
            window_start_year=(count-window)/12,window_end_year=count/12,
            warming_k=averaged[0,i+1]-averaged[0,i],
            precipitation_change_mm_day=(averaged[9,i+1]-averaged[9,i])*DAY))
    pairs=pd.DataFrame(pairs); pairs.to_csv(out/'heated_minus_control.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
    for ci,i in enumerate(central):
        series(axes[0],t,climate[:,0,i]-climate[:,0,i-1],label=labels[ci],color=colors[ci%len(colors)])
        p=pairs[pairs.surface==rows[i]['surface']]
        axes[1].plot(p.variant,p.warming_k,'o-',label=labels[ci],color=colors[ci%len(colors)])
    axes[0].set(title='Central cases: paired waste-heat response',xlabel='Model year',ylabel='Heated − control temperature (K)')
    axes[1].set(title=f'Last {window/12:g} years: assumption sensitivity',ylabel='Heated − control temperature (K)')
    axes[1].tick_params(axis='x',rotation=60)
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.25)
    savefig(fig,out,'paired_response.png')
    fig,axes=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
    for ci,i in enumerate(central):
        color=colors[ci%len(colors)]; label=labels[ci]
        series(axes[0,0],t,climate[:,3,i]-273.15,label=label+' lower',color=color)
        series(axes[0,0],t,climate[:,4,i]-273.15,label=label+' upper',color=color,ls='--')
        z=zonal[-window:,:,ci,:].mean(axis=0)
        for ax,d,factor in [(axes[0,1],7,1),(axes[1,0],6,1),(axes[1,1],9,DAY)]:
            series(ax,lat,z[d]*factor,label=label,color=color)
    axes[0,0].set(title='Two bulk atmospheric layers',xlabel='Model year',ylabel='Global air temperature (°C)')
    for ax,title,unit in [(axes[0,1],'Column water vapor','kg/m²'),(axes[1,0],'Surface ice','kg/m²'),(axes[1,1],'Precipitation','mm/day')]:
        ax.set(title=f'{title}: last {window/12:g} years',xlabel='Latitude (degrees)',ylabel=unit)
    for ax in axes.flat: ax.legend(fontsize=7); ax.grid(alpha=.25)
    savefig(fig,out,'atmosphere_water.png')
    report=dict(revision=REVISION,case=archive.root.name,source_digest=source_digest(),
        model='RRTMG zonal two-layer climate/water model',model_years=record['step']*config['dt']/(360*DAY),
        complete=record['step']==archive.final_step,monthly_means=count,scenarios=n,latitude_bands=config['nlat'],
        retained_budget_endpoints=len(seen),rejected_budget_records=rejected,
        max_cumulative_energy_gate_fraction=float(budget.energy_gate_fraction.max()),
        max_water_gate_fraction=float(budget.water_gate_fraction.max()),
        energy_gate='abs((E-E0)-(external-external0)) <= 1 J/m² + tolerance * elapsed seconds',
        water_gate='abs(W-W0) <= tolerance * max(W0,1 kg/m²)',
        budget_sampling='Retained checkpoints only, usually annual boundaries and the latest 24. Lines join sampled endpoints.',
        interval_sampling='Stored audit of the immediately preceding 1- or 5-day accepted block, not the gap between retained checkpoints.',
        dry_air='Fixed parameter; no prognostic dry-air conservation diagnostic exists in this reduced model.',
        averaging='Equal-area latitude bands; saved 30-day time means; 360-day years.',
        interpretation='Numerical conservation does not validate the physical closures or demonstrate climate equilibrium.')
    (out/'provenance.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='report_manifest.json'}
    (out/'report_manifest.json').write_text(json.dumps(dict(signature=signature,files=files),indent=2),encoding='utf8')
    print(f'Built diagnostics: {count} months; {len(seen)} retained budget endpoints.',flush=True)
    return report

def bundle_report(out,bundle):
    out,bundle=Path(out),Path(bundle)
    m=read_json(out/'report_manifest.json')
    if not valid_report(out,m['signature']): raise IOError('Report checksum failed before export')
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for name in [*m['files'],'report_manifest.json']: z.write(out/name,name)
    return bundle
