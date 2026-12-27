"""Monthly and annual climate diagnostics; sensitivity ranges are not confidence intervals."""
from pathlib import Path
import csv
import json
import os
import uuid
import numpy as np
from month_config import members, digest, canonical
from month_archive import Archive, child, sha, sealed_read, sealed_save, atomic_json, source_digest
from month_physics import DIAGNOSTICS, UNITS
from month_runner import monthly_data

def cache_valid(root,signature):
    try:
        manifest=sealed_read(Path(root)/'analysis_manifest.json')
        return manifest if manifest['signature']==signature and all(
            sha(child(root,item['path']))==item['sha256'] for item in manifest['files']) else None
    except (OSError,ValueError,KeyError): return None

def write_csv(path,rows):
    with Path(path).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def analyze(case,config):
    archive=Archive(case,config); saved=archive.load()
    if saved is None: raise RuntimeError('Run the campaign first')
    record,_=saved
    signature=digest(dict(source=source_digest(),months=record['months'],step=record['step']))
    out=Path(case)/'analysis'; out.mkdir(exist_ok=True)
    cached=cache_valid(out,signature)
    if cached:
        print('SKIP analysis: matching verified tables, NetCDF and figures are already saved.')
        return out
    import matplotlib.pyplot as plt
    import xarray as xr
    data=monthly_data(archive)
    count=data.shape[0]; rows=members(config); n=len(rows)
    lat=np.degrees(np.arcsin(-1+(np.arange(config['nlat'])+.5)*2/config['nlat']))
    month_year=(np.arange(count)+.5)/12
    global_data=data.mean(axis=-1)
    complete_years=count//12
    annual=global_data[:complete_years*12].reshape(complete_years,12,len(DIAGNOSTICS),n).mean(axis=1)
    # Deliberately report a named finite window, not a claim of equilibrium.
    window=min(120,count); climate=global_data[-window:].mean(axis=0)
    summary=[]
    for i,r in enumerate(rows):
        summary.append(dict(label=r['label'],surface=r['surface'],variant=r['variant'],heated=r['heated'],
            window_start_year=(count-window)/12,window_end_year=count/12,
            surface_temperature_c=climate[0,i]-273.15,precipitation_mm_day=climate[9,i]*86400,
            surface_water_kg_m2=climate[5,i],surface_ice_kg_m2=climate[6,i],
            column_vapor_kg_m2=climate[7,i],net_external_energy_w_m2=climate[13,i]))
    pairs=[]
    for i in range(0,n,2):
        control=summary[i]; heated=summary[i+1]
        if rows[i]['surface']!=rows[i+1]['surface'] or rows[i]['variant']!=rows[i+1]['variant']:
            raise ValueError('Heated/control pairing differs')
        pairs.append(dict(surface=control['surface'],variant=control['variant'],
            warming_k=heated['surface_temperature_c']-control['surface_temperature_c'],
            precipitation_change_mm_day=heated['precipitation_mm_day']-control['precipitation_mm_day'],
            water_change_kg_m2=heated['surface_water_kg_m2']-control['surface_water_kg_m2']))
    # Stage artifacts separately. The manifest is published only when all outputs
    # exist and have checksums; interrupted analysis will be regenerated safely.
    staging=out/('build_'+uuid.uuid4().hex); staging.mkdir()
    write_csv(staging/'climate_summary.csv',summary)
    write_csv(staging/'heated_minus_control.csv',pairs)
    annual_rows=[]
    for year in range(complete_years):
        for i,r in enumerate(rows):
            annual_rows.append(dict(year=year+1,label=r['label'],surface_temperature_c=annual[year,0,i]-273.15,
                precipitation_mm_day=annual[year,9,i]*86400,surface_water_kg_m2=annual[year,5,i],
                surface_ice_kg_m2=annual[year,6,i],energy_imbalance_w_m2=annual[year,13,i]))
    if annual_rows: write_csv(staging/'annual_global.csv',annual_rows)
    ds=xr.Dataset({name:(('model_month','member','latitude'),data[:,j],{'units':unit})
        for j,(name,unit) in enumerate(zip(DIAGNOSTICS,UNITS))},coords={
            'model_month':np.arange(1,count+1),'member':[r['label'] for r in rows],'latitude':lat,
            'model_year':('model_month',month_year)},attrs={
            'model':'Idealized zonal two-layer energy/water model; NOT ClimaAtmos 3D output',
            'configuration':canonical(config),'source_digest':source_digest(),
            'averaging':'30-day time means on equal-area sin(latitude) cells; 360-day circular orbit',
            'uncertainty':'One-at-a-time sensitivity brackets, not probabilistic confidence intervals',
            'validation':'Numerical checks only; no observational validation of this fictional planet'})
    ds.to_netcdf(staging/'monthly_climate.nc',engine='scipy')
    fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    for surface in config['surfaces']:
        control=next(i for i,r in enumerate(rows) if r['surface']==surface and r['variant']=='central' and not r['heated'])
        heated=control+1; label=surface.replace('_',' ')
        if complete_years:
            axes[0,0].plot(np.arange(1,complete_years+1),annual[:,0,heated]-273.15,label=label)
            axes[0,1].plot(np.arange(1,complete_years+1),annual[:,0,heated]-annual[:,0,control],label=label)
        axes[1,0].plot(lat,data[-window:,0,heated].mean(axis=0)-273.15,label=label)
        axes[1,1].plot(lat,data[-window:,9,heated].mean(axis=0)*86400,label=label)
    for ax in axes.flat: ax.grid(alpha=.25); ax.legend(fontsize=8)
    axes[0,0].set(xlabel='Model year',ylabel='Global surface temperature (°C)',title='Central assumptions: heated planets')
    axes[0,1].set(xlabel='Model year',ylabel='Heated − control (K)',title='Paired waste-heat response')
    axes[1,0].set(xlabel='Latitude (degrees)',ylabel='Surface temperature (°C)',title=f'Last {window/12:g} model years')
    axes[1,1].set(xlabel='Latitude (degrees)',ylabel='Precipitation (mm/day)',title='Zonal mean; no resolved storms')
    fig.suptitle('Coruscant: reduced climate scenarios — RRTMG with idealized bulk atmosphere')
    fig.savefig(staging/'climate_overview.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,6),constrained_layout=True)
    for surface in config['surfaces']:
        p=[r for r in pairs if r['surface']==surface]
        ax.plot([r['variant'] for r in p],[r['warming_k'] for r in p],'o-',label=surface.replace('_',' '))
    ax.set(ylabel='Heated − control, global surface temperature (K)',
        title=f'Last {window/12:g} years: assumption sensitivity (not confidence intervals)')
    ax.tick_params(axis='x',rotation=35); ax.grid(alpha=.25); ax.legend()
    fig.savefig(staging/'assumption_sensitivity.png',dpi=160); plt.close(fig)
    atomic_json(staging/'interpretation.json',dict(complete=record['step']==archive.final_step,
        saved_model_years=count/12,averaging_window_years=window/12,
        note='Energy closure is a numerical check, not evidence that the radiation/transport closures predict a real planet. '
             'Net energy imbalance and deep temperature trends must be inspected before claiming equilibrium. '
             'Surface water can migrate through the atmosphere; there is no external replenishment.'))
    files=[]
    for p in sorted(staging.iterdir()):
        # Same Drive filesystem. fsync and checksums precede final manifest.
        with p.open('rb') as f: os.fsync(f.fileno())
        checksum=sha(p); dest=out/p.name; os.replace(p,dest)
        if sha(dest)!=checksum: raise IOError('Analysis publication checksum mismatch')
        files.append(dict(path=dest.name,sha256=checksum))
    staging.rmdir()
    sealed_save(out/'analysis_manifest.json',dict(signature=signature,files=files))
    print('Saved monthly NetCDF, annual CSV, paired comparisons and figures:',out)
    return out
