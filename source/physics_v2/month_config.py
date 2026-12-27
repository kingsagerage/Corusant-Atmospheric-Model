"""Explicit assumptions for the reduced century experiment; no solver imports."""
from copy import deepcopy
import hashlib
import json
import math

MODEL = 'coruscant-rrtmg-condensate-snow-v2'
JAX_VERSION = '0.8.0'
DAY = 86400
YEAR_DAYS = 360
SURFACES = {
    'low_density_residential': dict(albedo=.20, roof=.35, height=12., width=24.,
        cs=600000., cm=2000000., cd=6000000., gsm=4., gmd=.5, waste=20., beta=.30),
    'high_density_residential': dict(albedo=.18, roof=.50, height=30., width=20.,
        cs=900000., cm=3000000., cd=9000000., gsm=5., gmd=.5, waste=40., beta=.20),
    'commercial': dict(albedo=.22, roof=.65, height=50., width=25.,
        cs=1200000., cm=4000000., cd=12000000., gsm=6., gmd=.5, waste=60., beta=.10),
}
# These are deliberately chosen sensitivity brackets, NOT a probability sample.
VARIANTS = {
    'central': {},
    'transport_low': {'transport_scale': .5},
    'transport_high': {'transport_scale': 1.5},
    'co2_low': {'co2_scale': .5},
    'co2_high': {'co2_scale': 2.},
    'droplet_small': {'droplet_scale': .75},
    'droplet_large': {'droplet_scale': 1.5},
    'water_low': {'initial_water': 100.},
    'water_high': {'initial_water': 1000.},
    'storage_low': {'storage_scale': .5},
    'storage_high': {'storage_scale': 2.},
    'reservoir_exposure_low': {'exposure_scale': .5},
    'reservoir_exposure_high': {'exposure_scale': 2.},
}

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def default_config():
    return dict(model=MODEL, years=100, nlat=72, dt=900, year_days=360,
        solar_constant=1361., obliquity=23.44, pressure=100000., gravity=9.81,
        co2_ppm=400., initial_surface_temperature=295., initial_lower_temperature=280.,
        initial_upper_temperature=235., initial_vapor=10.,
        radiation_seconds=10800, radiation_levels=24,
        condensation_seconds=7200., cloud_rain_seconds=14400.,
        cloud_cover_water=.1, cloud_droplet_radius_um=10., cloud_ice_radius_um=30.,
        reservoir_exposed_fraction=.15, bare_ice_albedo=.35,
        snow_albedo_cold=.80, snow_albedo_melting=.55, snow_cover_mass=10.,
        
        methane_ppm=1.8, nitrous_oxide_ppm=.33, oxygen_mole_fraction=.2095,
        surface_emissivity=.95, ice_cover_mass=10., water_availability_mass=150.,
        heat_diffusivity=.6, upper_transport_fraction=.2, moisture_transport_fraction=.5,
        sensible_exchange=10., convection_exchange=20., convection_temperature_gap=40.,
        lower_air_mass_fraction=.75, evaporation_days=5., surfaces=list(SURFACES), variants=list(VARIANTS),
        temperature_min=140., temperature_max=400., maximum_vapor_mass_fraction=.10,
        water_tolerance=1e-8, energy_tolerance_w_m2=1e-5)

def members(config):
    rows=[]
    for surface in config['surfaces']:
        for variant in config['variants']:
            for heated in (False, True):
                p=dict(SURFACES[surface], surface=surface, variant=variant,
                    heated=heated, transport_scale=1., opacity_scale=1., cloud_scale=1., co2_scale=1., droplet_scale=1., exposure_scale=1.,
                    storage_scale=1., initial_water=500.)
                p.update(VARIANTS[variant])
                if not heated: p['waste']=0.
                p['label']=surface+'__'+variant+('__heated' if heated else '__control')
                rows.append(p)
    return rows

def validate(config):
    if any(k in config for k in ('dry_optical_depth', 'vapor_opacity', 'cloud_optical_depth', 'clear_sw_reflection', 'cloud_sw_reflection', 'atmospheric_sw_absorption', 'ice_albedo', 'precipitation_hours', 'precipitation_rh', 'vapor_column_fraction')):
        raise ValueError('V1 grey-radiation options are not valid for RRTMG')
    if config['radiation_seconds'] % config['dt'] or DAY % config['radiation_seconds']:
        raise ValueError('Radiation interval must divide a day and contain whole timesteps')
    if config['radiation_levels'] not in (24,48,96,192): raise ValueError('Use 24, 48, 96 or 192 radiation levels')
    for k in ('condensation_seconds','cloud_rain_seconds','cloud_cover_water','snow_cover_mass'):
        if config[k]<=0: raise ValueError('Positive closure times/masses required')
    if not 0 < config['reservoir_exposed_fraction'] <= .5: raise ValueError('Reservoir exposure must be in (0,.5]')
    if not 0 <= config['bare_ice_albedo'] <= config['snow_albedo_melting'] <= config['snow_albedo_cold'] < 1: raise ValueError('Invalid ice/snow albedos')
    if config['model'] != MODEL: raise ValueError('Unknown reduced model')
    if config['year_days'] != 360: raise ValueError('This release uses a 360-day circular orbit')
    for key in ('years','nlat','dt'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(key+' must be a positive integer')
    if not 12 <= config['nlat'] <= 288 or config['nlat'] % 2:
        raise ValueError('Use an even number of latitude bands between 12 and 288')
    if DAY % config['dt'] or config['dt'] > 900:
        raise ValueError('dt must divide a day and be at most 900 seconds')
    for key, value in config.items():
        if isinstance(value, (int,float)) and not math.isfinite(value):
            raise ValueError('Nonfinite parameter '+key)
    if not 0 <= config['obliquity'] <= 45: raise ValueError('Obliquity outside reviewed range')
    if not 100 <= config['co2_ppm'] <= 2000: raise ValueError('CO2 outside grey-closure range')
    if not 50000 <= config['pressure'] <= 200000: raise ValueError('Pressure outside reviewed range')
    positive=['solar_constant','gravity',
        'ice_cover_mass','water_availability_mass','heat_diffusivity','sensible_exchange',
        'convection_exchange','convection_temperature_gap','evaporation_days',
        'water_tolerance','energy_tolerance_w_m2']
    for key in positive:
        if config[key] <= 0: raise ValueError(key+' must be positive')
    for key in (
                'surface_emissivity','lower_air_mass_fraction',
                'maximum_vapor_mass_fraction'):
        if not 0 < config[key] < 1: raise ValueError(key+' must be in (0,1)')
    if config['initial_vapor'] < 0: raise ValueError('Negative initial atmospheric water')
    if config['upper_transport_fraction'] < 0 or config['moisture_transport_fraction'] < 0:
        raise ValueError('Transport fractions must be nonnegative')
    for name, options in [('surfaces',SURFACES), ('variants',VARIANTS)]:
        values=config[name]
        if not values or len(set(values)) != len(values) or any(v not in options for v in values):
            raise ValueError('Unknown, empty or duplicated '+name)
    if 'central' not in config['variants']: raise ValueError('Keep the central variant for paired diagnostics')
    # Explicit finite-volume transport: positive coefficients and sufficient margin
    # for vapor removal by dew and precipitation in the same Euler stage.
    ca=1004.*config['pressure']/config['gravity']
    dx=2./config['nlat']
    largest=max(p['transport_scale'] for p in members(config))*config['heat_diffusivity']
    lower=2*config['dt']*largest/(ca*config['lower_air_mass_fraction']*dx*dx)
    upper=2*config['dt']*largest*config['upper_transport_fraction']/(ca*(1-config['lower_air_mass_fraction'])*dx*dx)
    moisture=2*config['dt']*largest*config['moisture_transport_fraction']/(ca*dx*dx)
    if max(lower,upper) > .8 or moisture > .4:
        raise ValueError('Transport CFL bound exceeded: reduce dt for this grid/transport')
    if not 100 <= config['temperature_min'] < config['temperature_max'] <= 450:
        raise ValueError('Invalid temperature review bounds')
    for k in ('initial_surface_temperature','initial_lower_temperature','initial_upper_temperature'):
        if not config['temperature_min'] < config[k] < config['temperature_max']:
            raise ValueError('Initial temperature outside review bounds')
    return config

def refinement_configs(config):
    base=deepcopy(config)
    base.update(years=2, variants=['central'])
    half=deepcopy(base); half['dt'] //= 2
    fine=deepcopy(half); fine['nlat'] *= 2
    rad=deepcopy(base); rad['radiation_seconds'] //= 2
    levels=deepcopy(base); levels['radiation_levels'] *= 2
    return [(name,validate(c)) for name,c in [('reference',base),('double_radiation_levels',levels),('half_dt',half),('double_latitude',fine),('half_radiation_interval',rad)]]
