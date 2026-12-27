"""CliMT 0.31.0 RRTMG. Deterministic clear/overcast subcolumns; no grey fallback.

Radiation levels discretize two isothermal bulk air layers, not resolved weather.
SW is evaluated at 60 degrees and linearly normalized to daily-mean insolation.
"""
import numpy as np
from datetime import datetime
from month_physics import (parameters,temperatures,thermal_state,surface_albedo,
    daily_insolation,TF,LF,LV,CV,CLOUD,SNOW,UL,V)

class SpectralRadiation:
    interface_cap_pa=.01
    def __init__(self,config):
        import climt
        self.config=config; self.p=parameters(config)
        self.lw=climt.RRTMGLongwave(mcica=False,cloud_overlap_method='maximum',
            cloud_optical_properties='liquid_and_ice_clouds',calculate_interface_temperature=False)
        self.sw=climt.RRTMGShortwave(mcica=False,cloud_overlap_method='maximum',ignore_day_of_year=True,
            cloud_optical_properties='liquid_and_ice_clouds')
        self.nz=config['radiation_levels']; self.split=3*self.nz//4

    def inputs(self,ts,tl,tu,vapor,condensate,cloud_liquid,albedo,co2,droplet):
        c=self.config; n=ts.size; k=self.split
        sizes={'mid_levels':self.nz,'interface_levels':self.nz+1,'*':n,
            'num_longwave_bands':16,'num_shortwave_bands':14,'num_ecmwf_aerosols':6}
        props={**self.lw.input_properties,**self.sw.input_properties}
        s={key:np.zeros(tuple(sizes[d] for d in prop['dims']),dtype=np.float64) for key,prop in props.items()}
        s['time']=datetime(2000,1,1)
        boundary=c['pressure']*(1-c['lower_air_mass_fraction'])
        # RRTMG integrates a linear Planck source between interfaces. Automatic
        # interpolation wrongly couples skin temperature to a thick air layer,
        # and smears our two-layer temperature jump over a grid-dependent mass.
        # Keep each bulk layer isothermal, with a fixed 0.01 Pa one-sided cap
        # resolving the jump. The split interface remains exactly at boundary;
        # no mass is added and the caps shrink neither with nz nor temperature.
        cap=self.interface_cap_pa
        edge=np.r_[np.linspace(c['pressure'],boundary+cap,k),boundary,
            boundary-cap,np.geomspace(boundary-cap,10.,self.nz-k)[1:]]
        s['air_pressure_on_interface_levels'][:]=edge[:,None]/100
        s['air_pressure'][:]=(.5*(edge[:-1]+edge[1:]))[:,None]/100
        s['air_temperature'][:k]=tl; s['air_temperature'][k:]=tu
        s['air_temperature_on_interface_levels'][:k]=tl
        s['air_temperature_on_interface_levels'][k]=.5*(tl+tu)
        s['air_temperature_on_interface_levels'][k+1:]=tu
        s['surface_temperature'][:]=ts
        lower_mass=(c['pressure']-boundary)/c['gravity']
        s['specific_humidity'][:k]=vapor/(lower_mass+vapor)
        for name,val in [('carbon_dioxide',co2*1e-6),('methane',c['methane_ppm']*1e-6),
                         ('nitrous_oxide',c['nitrous_oxide_ppm']*1e-6),('oxygen',c['oxygen_mole_fraction'])]:
            s['mole_fraction_of_'+name+'_in_air'][:]=val
        # No invented ozone or aerosol climatology for an unspecified fictional planet.
        s['surface_longwave_emissivity'][:]=c['surface_emissivity']
        for name in s:
            if name.startswith('surface_albedo_for_'): s[name][:]=albedo
        s['zenith_angle'][:]=np.pi/3
        s['flux_adjustment_for_earth_sun_distance'][...]=1.
        s['cloud_water_droplet_radius'][:]=droplet
        s['cloud_ice_particle_size'][:]=c['cloud_ice_radius_um']
        layer=int(np.argmin(abs(.5*(edge[:-1]+edge[1:])-.7*c['pressure'])))
        # Caller supplies IN-CLOUD condensate; zero/one cloud fraction only.
        cloudy=condensate>0
        s['cloud_area_fraction_in_atmosphere_layer'][layer]=cloudy.astype(float)
        s['mass_content_of_cloud_liquid_water_in_atmosphere_layer'][layer]=1000*cloud_liquid
        s['mass_content_of_cloud_ice_in_atmosphere_layer'][layer]=1000*(condensate-cloud_liquid)
        return s

    def solve(self,s,sun):
        _,lw=self.lw.array_call(s); _,sw=self.sw.array_call(s)
        ldn=lw['downwelling_longwave_flux_in_air']; lup=lw['upwelling_longwave_flux_in_air']
        sdn=sw['downwelling_shortwave_flux_in_air']; sup=sw['upwelling_shortwave_flux_in_air']
        if np.any(sdn[-1]<=0): raise RuntimeError('RRTMG returned invalid incoming solar flux')
        scale=sun/sdn[-1]
        short=(sdn-sup)*scale[None,:]; long=ldn-lup
        net=short+long; k=self.split
        result=np.stack([net[0],net[k]-net[0],net[-1]-net[k],lup[-1]-ldn[-1],short[-1]])
        if not np.isfinite(result).all(): raise RuntimeError('Nonfinite spectral radiation; no grey fallback allowed')
        if not np.allclose(result[:3].sum(axis=0),result[4]-result[3],atol=1e-8,rtol=0):
            raise RuntimeError('Spectral atmosphere/surface/TOA flux divergence mismatch')
        return result

    def __call__(self,state,seconds):
        c=self.config;p=self.p
        (ts,tm,td,tl,tu),_,_=temperatures(state,p)
        _,liq,_=thermal_state(state[UL]-state[V]*(LF+LV),state[CLOUD],p['clower']+state[V]*CV)
        frac=-np.expm1(-np.maximum(state[CLOUD],0)/c['cloud_cover_water'])
        denom=np.maximum(frac,1e-12)
        shape=ts.shape; n=ts.size
        # Two deterministic subcolumns avoid stochastic McICA restart differences.
        twice=lambda a:np.tile(np.broadcast_to(a,shape).reshape(-1),2)
        condensate=np.r_[np.zeros(n),(state[CLOUD]/denom).reshape(-1)]
        liquid=np.r_[np.zeros(n),(liq/denom).reshape(-1)]
        s=self.inputs(twice(ts),twice(tl),twice(tu),twice(state[V]),condensate,liquid,
            twice(surface_albedo(state,p,c)),twice(c['co2_ppm']*p['co2_scale']),
            twice(c['cloud_droplet_radius_um']*p['droplet_scale']))
        sun=twice(daily_insolation(p['x'],seconds,c))
        flux=self.solve(s,sun)
        f=frac.reshape(-1)
        return (flux[:,:n]*(1-f)+flux[:,n:]*f).reshape((5,)+shape)
