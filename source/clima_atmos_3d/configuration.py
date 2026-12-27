"""Explicit fictional-planet assumptions, numerical controls and run identity."""
from copy import deepcopy
import hashlib
import json
import math

MODEL_COMMIT = '352fe9846d309c55ff3183f2fab76a3df2a8c62c'
JULIA_VERSION = '1.11.8'
LINUX_JULIA_SHA256 = '26ad9031b0c9857cde8c89aced86990d1842a551940bfb275e8372108e57cc50'

SURFACES = {
    'low_density_residential': dict(material_albedo=.20, roof_fraction=.35,
        building_height_m=12., canyon_width_m=24., capacity_skin=600_000.,
        capacity_middle=2_000_000., capacity_deep=6_000_000.,
        conductance_skin=4., conductance_deep=.5, waste_heat=20., evaporation_efficiency=.30),
    'high_density_residential': dict(material_albedo=.18, roof_fraction=.50,
        building_height_m=30., canyon_width_m=20., capacity_skin=900_000.,
        capacity_middle=3_000_000., capacity_deep=9_000_000.,
        conductance_skin=5., conductance_deep=.5, waste_heat=40., evaporation_efficiency=.20),
    'commercial': dict(material_albedo=.22, roof_fraction=.65,
        building_height_m=50., canyon_width_m=25., capacity_skin=1_200_000.,
        capacity_middle=4_000_000., capacity_deep=12_000_000.,
        conductance_skin=6., conductance_deep=.5, waste_heat=60., evaporation_efficiency=.10),
}

PROFILES = {
    'smoke': dict(h_elem=1, levels=12, dt_seconds=20, radiation_seconds=60,
                  top_m=40000., bottom_layer_m=200.),
    'pilot': dict(h_elem=6, levels=31, dt_seconds=120, radiation_seconds=600,
                 top_m=50000., bottom_layer_m=150.),
    'climate': dict(h_elem=30, levels=63, dt_seconds=60, radiation_seconds=600,
                   top_m=55000., bottom_layer_m=100.),
    'fine': dict(h_elem=60, levels=80, dt_seconds=30, radiation_seconds=300,
                top_m=55000., bottom_layer_m=75.),
}

def default_config(surface='high_density_residential', profile='climate', member=0):
    u = deepcopy(SURFACES[surface])
    u.update(name=surface, initial_temperature=295., initial_water_kg_m2=500.,
             water_scale_kg_m2=150., roughness_height_fraction=.05, roughness_scalar_m=.02,
             ice_albedo=.55, ice_cover_scale_kg_m2=10., longwave_emissivity=.95)
    return dict(schema='coruscant-clima-v2', model_commit=MODEL_COMMIT, member=member,
        planet=dict(radius_m=6_371_000., gravity_m_s2=9.81, rotation_seconds=86164.,
            year_days=360., obliquity_degrees=23.44, eccentricity=0.,
            solar_constant_w_m2=1361., pressure_pa=100000., co2_ppm=400.,
            initial_air_temperature_k=280., initial_upper_temperature_k=210.,
            initial_specific_humidity=2e-6),
        urban=u, numerics=dict(**deepcopy(PROFILES[profile]), precision='float64'),
        run=dict(years=100, segment_seconds=86400, session_hours=3.,
            require_gpu=True, start_seconds=0, wait_for_archive=True),
        output=dict(nlon=144, nlat=72, volume_snapshot_days=30),
        checks=dict(water_relative_tolerance=1e-7, dry_air_relative_tolerance=1e-7,
            dry_water_absolute_tolerance_kg_m2=1e-12, energy_tolerance_w_m2=.1))

def validate(c):
    def positive(v, label):
        if not isinstance(v, (int,float)) or not math.isfinite(v) or v<=0:
            raise ValueError(f'{label} must be finite and positive')
    p,n,u,r = (c[k] for k in ('planet','numerics','urban','run'))
    if c['model_commit'] != MODEL_COMMIT: raise ValueError('Unsupported model source revision')
    for k in ('radius_m','gravity_m_s2','rotation_seconds','year_days','solar_constant_w_m2','pressure_pa','co2_ppm'):
        positive(p[k],k)
    if not 0 <= p['eccentricity'] < .5: raise ValueError('Eccentricity outside reviewed range [0,.5)')
    if not 0 <= p['obliquity_degrees'] <= 90: raise ValueError('Obliquity outside [0,90]')
    for k in ('initial_air_temperature_k','initial_upper_temperature_k'):
        if not 150 <= p[k] <= 330: raise ValueError(f'{k} outside reviewed range')
    if not 0 <= p['initial_specific_humidity'] <= .01: raise ValueError('Invalid initial humidity')
    for k in ('h_elem','levels','dt_seconds','radiation_seconds'):
        if type(n[k]) is not int or n[k]<1: raise ValueError(f'{k} must be a positive integer')
    if n['levels']<10 or n['h_elem']>240: raise ValueError('Grid outside configured review limits')
    positive(n['top_m'],'top_m'); positive(n['bottom_layer_m'],'bottom_layer_m')
    if n['top_m'] <= n['levels']*n['bottom_layer_m']:
        raise ValueError('Model top must exceed levels × bottom-layer thickness for the stretched grid')
    if n['precision'] != 'float64':
        raise ValueError('This century workflow requires float64; a float32 port needs a separate precision study')
    if n['radiation_seconds'] % n['dt_seconds']: raise ValueError('Radiation cadence must be divisible by dt')
    for k in ('capacity_skin','capacity_middle','capacity_deep','conductance_skin','conductance_deep',
              'water_scale_kg_m2','building_height_m','canyon_width_m','roughness_scalar_m','ice_cover_scale_kg_m2'):
        positive(u[k],k)
    for k in ('material_albedo','roof_fraction','evaporation_efficiency','ice_albedo'):
        if not 0<=u[k]<1: raise ValueError(f'{k} must be in [0,1)')
    if not 0 < u['longwave_emissivity'] <= 1: raise ValueError('Emissivity must be in (0,1]')
    for k in ('waste_heat','initial_water_kg_m2'):
        if not math.isfinite(u[k]) or u[k]<0: raise ValueError(f'{k} must be finite and nonnegative')
    if not 150<=u['initial_temperature']<=350: raise ValueError('Initial surface temperature outside range')
    positive(u['roughness_height_fraction'],'roughness_height_fraction')
    if n['bottom_layer_m']/2 <= 10*u['building_height_m']*u['roughness_height_fraction']:
        raise ValueError('Lowest air level too close to roughness; review the effective-boundary assumption')
    for k in ('years','session_hours'): positive(r[k],k)
    if type(r['segment_seconds']) is not int or r['segment_seconds']<=0: raise ValueError('Invalid segment length')
    if r['segment_seconds'] % n['radiation_seconds']: raise ValueError('Segment and radiation boundaries must align')
    duration = r['years']*p['year_days']*86400
    if not math.isclose(duration,round(duration),rel_tol=0,abs_tol=1e-6): raise ValueError('Duration must be whole seconds')
    if round(duration)<r['segment_seconds']: raise ValueError('Duration must contain at least one segment')
    if round(duration)%r['segment_seconds']: raise ValueError('Total duration must be divisible by segment length')
    for k in ('nlon','nlat','volume_snapshot_days'):
        if type(c['output'][k]) is not int or c['output'][k]<1: raise ValueError(f'Invalid output {k}')
    if c['output']['volume_snapshot_days']*86400 % r['segment_seconds']:
        raise ValueError('Snapshot cadence must align with segment boundaries')
    for k,v in c['checks'].items(): positive(v,k)
    return c

def scientific_payload(c):
    # Run location, resume position and session duration never alter scientific identity.
    return {k:deepcopy(c[k]) for k in ('schema','model_commit','member','planet','urban','numerics','output','checks')} | {
        'years':c['run']['years'], 'segment_seconds':c['run']['segment_seconds']}

def fingerprint(c):
    validate(c)
    return hashlib.sha256(json.dumps(scientific_payload(c),sort_keys=True,allow_nan=False).encode()).hexdigest()

def resource_estimate(c):
    validate(c)
    p,n,r=c['planet'],c['numerics'],c['run']
    unique_columns=6*(3*n['h_elem'])**2+2
    stored_columns=6*n['h_elem']**2*16  # element-local GLL nodes include shared edges
    cells=stored_columns*n['levels']
    area=4*math.pi*p['radius_m']**2
    years=r['years']; days=years*p['year_days']
    seconds=round(days*86400); period=c['output']['volume_snapshot_days']*86400
    snapshots=seconds//period + int(r['segment_seconds']%period!=0) + int(seconds%period!=0 and seconds!=r['segment_seconds'])
    return dict(approx_horizontal_spacing_km=math.sqrt(area/unique_columns)/1000,
        stored_3d_nodes=cells, one_float64_3d_field_gb=cells*8/1e9,
        memory_illustration_200_fields_gb=cells*8*200/1e9,
        memory_is_a_measurement=False, model_days=days,
        time_steps=round(days*86400/n['dt_seconds']),
        two_dimensional_output_gb=days*86400/r['segment_seconds']*13*c['output']['nlon']*c['output']['nlat']*8/1e9,
        volume_snapshot_output_gb=snapshots*5*
            c['output']['nlon']*c['output']['nlat']*n['levels']*8/1e9,
        globally_deposited_power_w=area*c['urban']['waste_heat'])
