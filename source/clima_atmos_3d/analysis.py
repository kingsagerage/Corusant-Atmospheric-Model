"""Read committed real solver output without loading a century of 3-D fields."""
from pathlib import Path
import io
import json
import zipfile
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from colab_runtime import read_json, sha256, safe_child
from configuration import fingerprint

def records(case, verify=True):
    case=Path(case)
    identity=read_json(case/'identity.json')
    cfg=read_json(case/'configuration.json')
    if fingerprint(cfg)!=identity['fingerprint']: raise ValueError('Case configuration is damaged or changed')
    if not (case/'latest.json').exists():
        raise FileNotFoundError('No completed native segments have been committed yet.')
    pointer=read_json(case/'latest.json')
    latest_path=safe_child(case,pointer['record'])
    if sha256(latest_path)!=pointer['record_sha256']: raise IOError('Invalid latest record checksum')
    out=[]
    for path in sorted((case/'records').glob('year_*/*.json')):
        # A crash may leave a record written before the atomic commit pointer.
        if int(path.stem)>pointer['endpoint_seconds']: continue
        row=read_json(path)
        if row['fingerprint']!=identity['fingerprint']: raise ValueError('Mixed experiment archive')
        archive=safe_child(case,row['data_archive'])
        if verify:
            if sha256(archive)!=row['data_sha256']: raise IOError(f'Damaged data: {archive}')
            # Each immutable archive retains its original native READY record.
            # Verify historical metadata too, not only the latest pointer.
            with zipfile.ZipFile(archive) as z:
                native=json.loads(z.read('READY.json'))
            if any(row.get(k)!=v for k,v in native.items()):
                raise IOError(f'Record differs from archived native report: {path.name}')
        if row.get('synthetic_fixture',False): raise ValueError('Synthetic software fixtures are not climate output')
        out.append(row)
    if not out: raise FileNotFoundError('No completed native segments have been archived yet.')
    endpoints=np.array([r['endpoint_seconds'] for r in out])
    if (endpoints[-1]!=pointer['endpoint_seconds'] or endpoints[0]!=cfg['run']['segment_seconds']
        or np.any(np.diff(endpoints)!=cfg['run']['segment_seconds'])):
        raise ValueError('Archive contains missing or overlapping intervals')
    return cfg,out

def history(case,verify=True):
    cfg,recs=records(case,verify)
    frame=pd.DataFrame([r['stats'] | {'wall_seconds':r['wall_seconds']} for r in recs])
    frame['model_year']=frame.time_seconds/(cfg['planet']['year_days']*86400)
    dt=frame.time_seconds.diff().fillna(frame.time_seconds.iloc[0]-recs[0]['baseline']['time_seconds'])
    de=frame.external_energy_j.diff().fillna(frame.external_energy_j.iloc[0]-recs[0]['baseline']['external_energy_j'])
    frame['net_external_heating_w_m2']=de/dt/frame.area_m2
    return cfg,frame

def read_field(case,record,short_name):
    path=safe_child(case,record['data_archive'])
    with zipfile.ZipFile(path) as z:
        candidates=[]
        for name in z.namelist():
            if not name.endswith('.nc'): continue
            # Each native diagnostic normally has its own file. Check variables
            # rather than silently relying on a filename convention.
            if not (name.startswith(short_name+'_') or name==short_name+'.nc'): continue
            with xr.open_dataset(io.BytesIO(z.read(name)),engine='h5netcdf',decode_times=False) as ds:
                if short_name in ds:
                    a=ds[short_name].load()
                    if 'time' in a.dims:
                        # Instant writers may also emit the starting state. A
                        # final snapshot means the final saved time, not its mean.
                        a=a.mean('time',keep_attrs=True) if '_average' in name else a.isel(time=-1,drop=True)
                    candidates.append(a)
        if len(candidates)!=1:
            raise KeyError(f'Expected exactly one {short_name} diagnostic; found {len(candidates)} in {path.name}')
        return candidates[0]

def mean_map(case,variable,*,start_year=0,end_year=None,verify=True):
    cfg,recs=records(case,verify)
    year_seconds=cfg['planet']['year_days']*86400
    # Each map is a segment mean; use fully contained intervals only.
    selected=[r for r in recs if r['endpoint_seconds']-cfg['run']['segment_seconds']>=start_year*year_seconds
              and (end_year is None or r['endpoint_seconds']<=end_year*year_seconds)]
    if not selected: raise ValueError('No complete archived segments inside the requested analysis window')
    total=None; count=0; metadata={}
    for r in selected:
        a=read_field(case,r,variable)
        if total is None: metadata=dict(a.attrs)
        total=a.astype('float64') if total is None else total+a
        count+=1
    result=total/count
    result.attrs=metadata
    if variable in ('pr','prsn'):
        result=-result*86400
        result.attrs['units']='mm day-1 (positive downward)'
    result.attrs.update(number_of_segments=count,
        window_start_year=(selected[0]['endpoint_seconds']-cfg['run']['segment_seconds'])/year_seconds,
        window_end_year=selected[-1]['endpoint_seconds']/year_seconds)
    return result

def plot_map(field,title=None):
    fig,ax=plt.subplots(figsize=(11,4.5),constrained_layout=True)
    lat=next((d for d in field.dims if d.lower() in ('lat','latitude')),None)
    lon=next((d for d in field.dims if d.lower() in ('lon','long','longitude')),None)
    if lat is None or lon is None: raise ValueError(f'Unexpected map dimensions: {field.dims}')
    a=field.transpose(lat,lon)
    image=ax.pcolormesh(a[lon],a[lat],a,shading='auto',cmap='viridis')
    fig.colorbar(image,ax=ax,label=field.attrs.get('units',''))
    ax.set(xlabel='Longitude (degrees)',ylabel='Latitude (degrees)',title=title or str(field.name))
    ax.set_xlim(float(a[lon].min()),float(a[lon].max())); ax.set_ylim(-90,90)
    return fig


def volume_snapshot_mean(case,variable,*,start_year=0,end_year=None,verify=True):
    """Equal-weight mean of saved instantaneous 3-D snapshots, not a time mean."""
    cfg,recs=records(case,verify)
    year=cfg['planet']['year_days']*86400
    chosen=[r for r in recs if r['endpoint_seconds']>=start_year*year
        and (end_year is None or r['endpoint_seconds']<=end_year*year)
        and any(n.startswith(variable+'_') and n.endswith('.nc') for n in r['files'])]
    if not chosen: raise ValueError('No saved 3-D snapshots in this window yet.')
    total=None; metadata={}
    for r in chosen:
        a=read_field(case,r,variable)
        if total is None: metadata=dict(a.attrs)
        total=a.astype('float64') if total is None else total+a
    result=total/len(chosen)
    result.attrs=metadata | dict(number_of_snapshots=len(chosen),averaging='Equal-weight instantaneous snapshots',
        snapshot_start_year=chosen[0]['endpoint_seconds']/year,snapshot_end_year=chosen[-1]['endpoint_seconds']/year)
    return result


def plot_zonal_section(field,title=None):
    lat=next((d for d in field.dims if d.lower() in ('lat','latitude')),None)
    lon=next((d for d in field.dims if d.lower() in ('lon','long','longitude')),None)
    vertical=[d for d in field.dims if d not in (lat,lon)]
    if lat is None or lon is None or len(vertical)!=1:
        raise ValueError(f'Unexpected 3-D coordinates: {field.dims}')
    z=vertical[0]
    # Native remaps include both -180 and +180; count the seam only once.
    sample=field
    if np.isclose(float(field[lon][-1]-field[lon][0]),360.):
        sample=field.isel({lon:slice(None,-1)})
    a=sample.mean(lon,keep_attrs=True).transpose(z,lat)
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    height=a[z]/1000 if a[z].attrs.get('units')=='m' else a[z]
    label='Height (km)' if a[z].attrs.get('units')=='m' else f'{z} ({a[z].attrs.get("units","")})'
    wind=field.name in ('ua','va')
    options={}
    if wind:
        limit=max(float(abs(a).max()),1e-12); options=dict(vmin=-limit,vmax=limit)
    artist=ax.pcolormesh(a[lat],height,a,shading='auto',cmap='RdBu_r' if wind else 'inferno',**options)
    fig.colorbar(artist,ax=ax,label=field.attrs.get('units',''))
    ax.set(xlabel='Latitude (degrees)',ylabel=label,title=title or str(field.name))
    ax.set_xlim(-90,90)
    if a[z].attrs.get('units')=='m': ax.set_ylim(bottom=0)
    return fig

def budget_plots(case,*,verify=True):
    cfg,df=history(case,verify)
    fig,axs=plt.subplots(4,1,figsize=(10,11),sharex=True,constrained_layout=True)
    axs[0].plot(df.model_year,df.segment_mean_surface_temperature_k)
    axs[0].set_ylabel('Surface temperature (K)\n(time and area mean)')
    axs[1].plot(df.model_year,df.net_external_heating_w_m2)
    axs[1].axhline(0,color='gray',ls='--')
    axs[1].set_ylabel('Net planetary heating (W/m²)')
    axs[2].plot(df.model_year,df.energy_residual_w_m2)
    tol=cfg['checks']['energy_tolerance_w_m2']
    axs[2].axhline(tol,color='r',ls='--'); axs[2].axhline(-tol,color='r',ls='--')
    axs[2].set_ylabel('Numerical energy residual (W/m²)')
    water_norm=pd.to_numeric(df.water_relative_error)/cfg['checks']['water_relative_tolerance']
    if water_norm.isna().any():
        water_norm=water_norm.fillna(df.water_absolute_error_kg_m2/cfg['checks']['dry_water_absolute_tolerance_kg_m2'])
    axs[3].plot(df.model_year,water_norm,label='Water')
    axs[3].plot(df.model_year,df.dry_air_relative_error/cfg['checks']['dry_air_relative_tolerance'],label='Dry air')
    axs[3].axhline(1,color='r',ls='--'); axs[3].axhline(-1,color='r',ls='--')
    axs[3].legend(); axs[3].set(ylabel='Inventory error /\nacceptance threshold',xlabel='Elapsed model years')
    return fig,df

def annual_statistics(case,spinup_years=0,verify=True):
    cfg,df=history(case,verify)
    step=cfg['run']['segment_seconds']; year=cfg['planet']['year_days']*86400
    ends=df.time_seconds.to_numpy(); starts=ends-step
    eligible=[]
    for i in range(int(np.floor((ends[-1]+1e-6)/year))):
        if i<spinup_years: continue
        weights=np.maximum(0,np.minimum(ends,(i+1)*year)-np.maximum(starts,i*year))
        if not np.isclose(weights.sum(),year,rtol=0,atol=1e-6): continue
        mean=lambda values: float(np.dot(weights,values)/year)
        eligible.append(dict(year=int(i+1),surface_temperature_k=mean(df.segment_mean_surface_temperature_k),
            water_air_kg=mean(df.water_air_kg),surface_ice_kg=mean(df.surface_ice_kg)))
    result=pd.DataFrame(eligible)
    if result.empty: raise ValueError('No full post-spin-up model years. Short smoke runs cannot establish climate.')
    return result

def compare_cases(case_paths,spinup_years=10):
    rows=[]
    reference=None
    reference_years=None
    for case in case_paths:
        cfg,recs=records(case,verify=False)
        controlled={k:cfg[k] for k in ('planet','numerics','output','model_commit')}
        controlled['source_digest']=read_json(Path(case)/'identity.json')['source_digest']
        if reference is None: reference=controlled
        elif controlled!=reference: raise ValueError('Planet/grid/output/model source differ; this is not a controlled surface comparison')
        stats=annual_statistics(case,spinup_years,verify=False)
        years=stats.year.tolist()
        if reference_years is None: reference_years=years
        elif years!=reference_years: raise ValueError('Cases must contain the same complete post-spin-up years')
        rows.append(dict(case=Path(case).name,member=cfg['member'],years=len(stats),
            waste_heat_w_m2=cfg['urban']['waste_heat'],
            mean_surface_temperature_k=stats.surface_temperature_k.mean(),
            year_to_year_std_k=stats.surface_temperature_k.std(ddof=1)))
    return pd.DataFrame(rows)

def century_progress(case):
    cfg,recs=records(case,verify=False)
    done=recs[-1]['endpoint_seconds']; total=cfg['run']['years']*cfg['planet']['year_days']*86400
    # Exclude the first segment, where compilation/setup overhead is largest.
    warm=recs[1:] or recs
    costs=np.array([r['wall_seconds'] for r in warm[-10:]])
    segments_left=(total-done)/cfg['run']['segment_seconds']
    return dict(model_years_completed=done/(cfg['planet']['year_days']*86400),
        percent_complete=100*done/total,measured_segments=len(warm),
        remaining_wall_days_at_median=float(np.median(costs)*segments_left/86400),
        remaining_wall_days_at_p90=float(np.quantile(costs,.9)*segments_left/86400),
        estimate_excludes_queue_time_reinstalls_checkpoint_io_and_archiving=True)
