"""Two-layer, zonally averaged energy/water model. Algebra works with NumPy or JAX.

No fitting to the failed 3-D run, no annual extrapolation, no hidden relaxation
to an Earth climatology. Closure coefficients are explicit scenario assumptions.
"""
import numpy as np
from month_config import DAY, members, validate

TF=273.15
SIGMA=5.670374419e-8
LF=334000.
LV=2500000.
CI=2100.
CL=4180.
CV=1850.
CP=1004.
RV=461.5
HS,HM,HD,UL,UU,W,V,EXT,CLOUD,SNOW=range(10)
NSTATE=10
DIAGNOSTICS=('surface_temperature','middle_temperature','deep_temperature',
    'lower_air_temperature','upper_air_temperature','surface_water','surface_ice',
    'column_vapor','evaporation','precipitation','cloud_fraction','absorbed_solar',
    'outgoing_longwave','net_external_energy','cloud_condensate','snow_water','surface_albedo')
UNITS=('K','K','K','K','K','kg m-2','kg m-2','kg m-2','kg m-2 s-1',
       'kg m-2 s-1','1','W m-2','W m-2','W m-2','kg m-2','kg m-2','1')

def parameters(config, xp=np):
    validate(config)
    rows=members(config)
    p={k:xp.asarray([r[k] for r in rows],dtype=xp.float64)[:,None]
       for k in ('cs','cm','cd','gsm','gmd','waste','beta','initial_water',
                 'transport_scale','opacity_scale','cloud_scale','storage_scale','co2_scale','droplet_scale','exposure_scale')}
    for k in ('cs','cm','cd'): p[k]=p[k]*p['storage_scale']
    effective=[]
    for r in rows:
        ratio=r['height']/r['width']; sky=1/(np.sqrt(1+ratio*ratio)+ratio)
        a=r['albedo']; f=r['roof']
        effective.append(f*a+(1-f)*a*sky/(1-a*(1-sky)))
    p['albedo']=xp.asarray(effective,dtype=xp.float64)[:,None]
    edges=xp.linspace(-1.,1.,config['nlat']+1,dtype=xp.float64)
    p['x']=(edges[:-1]+edges[1:])/2
    p['edge_factor']=(1-edges[1:-1]**2)/(2/config['nlat'])**2
    p['dry_mass']=config['pressure']/config['gravity']
    p['clower']=CP*p['dry_mass']*config['lower_air_mass_fraction']
    p['cupper']=CP*p['dry_mass']*(1-config['lower_air_mass_fraction'])
    return p

def surface_enthalpy(temp, water, cs, xp=np):
    delta=temp-TF
    return cs*delta+water*xp.where(temp>=TF,LF+CL*delta,CI*delta)

def thermal_state(heat, water, cs, xp=np):
    # max protects only evaluation of an already rejected state. No accepted
    # prognostic mass or enthalpy is clipped or renormalized.
    w=xp.maximum(water,0.)
    liquid=xp.clip(heat/LF,0.,w)
    temperature=xp.where(heat<0.,TF+heat/(cs+w*CI),
        xp.where(heat>w*LF,TF+(heat-w*LF)/(cs+w*CL),TF))
    return temperature,liquid,w-liquid

def vapor_enthalpy(temperature):
    return LF+LV+CV*(temperature-TF)

def air_temperature(energy,vapor,capacity):
    return TF+(energy-vapor*(LF+LV))/(capacity+vapor*CV)

def initial_state(config, xp=np):
    p=parameters(config,xp)
    shape=(len(members(config)),config['nlat'])
    ones=xp.ones(shape,dtype=xp.float64)
    w=ones*p['initial_water']; v=ones*config['initial_vapor']
    ts=config['initial_surface_temperature']; tl=config['initial_lower_temperature']
    tu=config['initial_upper_temperature']
    return xp.stack((surface_enthalpy(ts,w,p['cs'],xp),ones*p['cm']*(ts-TF),
        ones*p['cd']*(ts-TF),ones*p['clower']*(tl-TF)+v*vapor_enthalpy(tl),
        ones*p['cupper']*(tu-TF),w,v,xp.zeros(shape,dtype=xp.float64),xp.zeros(shape,dtype=xp.float64),xp.zeros(shape,dtype=xp.float64)))

def temperatures(state,p,xp=np):
    ts,liquid,ice=thermal_state(state[HS],state[W],p['cs'],xp)
    tl,_,_=thermal_state(state[UL]-state[V]*(LF+LV),state[CLOUD],p['clower']+state[V]*CV,xp)
    tu=TF+state[UU]/p['cupper']
    return (ts,TF+state[HM]/p['cm'],TF+state[HD]/p['cd'],tl,tu),liquid,ice

def saturation_specific_humidity(temp, pressure, xp=np):
    # Constant-latent-heat Clausius-Clapeyron approximation, ice below freezing.
    # Numerical safeguards are diagnostic only: excessive vapor/temperature
    # causes the separate acceptance gate to reject the entire chunk.
    safe=xp.clip(temp,100.,450.)
    latent=xp.where(safe<TF,LV+LF,LV)
    es=611.2*xp.exp(latent/RV*(1/TF-1/safe))
    es=xp.minimum(es,.8*pressure)
    return .622*es/(pressure-.378*es)

def daily_insolation(x,seconds,config,xp=np):
    phase=2*xp.pi*(seconds % (config['year_days']*DAY))/(config['year_days']*DAY)
    decl=xp.arcsin(xp.sin(config['obliquity']*xp.pi/180)*xp.sin(phase))
    coslat=xp.sqrt(1-x*x)
    h=xp.arccos(xp.clip(-x/coslat*xp.tan(decl),-1.,1.))
    shape=(h*xp.sin(decl)*x+coslat*xp.cos(decl)*xp.sin(h))/xp.pi
    # Finite-volume quadrature normalization enforces known global S0/4;
    # it is a discretization of the prescribed forcing, not an energy repair.
    return shape*(config['solar_constant']/4)/xp.mean(shape)

def divergence(edge_flux,xp=np):
    zeros=xp.zeros_like(edge_flux[...,:1])
    return xp.concatenate((edge_flux,zeros),axis=-1)-xp.concatenate((zeros,edge_flux),axis=-1)

def transport_fluxes(tl,tu,vapor,p,config,xp=np):
    d=config['heat_diffusivity']*p['transport_scale']*p['edge_factor']
    fv=d*config['moisture_transport_fraction']/(CP*p['dry_mass'])*(vapor[:,1:]-vapor[:,:-1])
    donor=xp.where(fv>=0,tl[:,1:],tl[:,:-1])
    lower=d*(tl[:,1:]-tl[:,:-1])+fv*vapor_enthalpy(donor)
    upper=d*config['upper_transport_fraction']*(tu[:,1:]-tu[:,:-1])
    return divergence(lower,xp),divergence(upper,xp),divergence(fv,xp)

def surface_albedo(state,p,config,xp=np):
    temps,_,ice=temperatures(state,p,xp)
    exposed=xp.clip(config['reservoir_exposed_fraction']*p['exposure_scale'],0.,1.)
    # Frozen reservoirs cover only their area; deposited snow can cover the city.
    ice_cover=-xp.expm1(-ice/xp.maximum(exposed*config['ice_cover_mass'],1e-12))
    base=p['albedo']*(1-exposed*ice_cover)+config['bare_ice_albedo']*exposed*ice_cover
    cover=-xp.expm1(-xp.minimum(state[SNOW],ice)/config['snow_cover_mass'])
    snow_a=config['snow_albedo_melting']+(config['snow_albedo_cold']-config['snow_albedo_melting'])*xp.clip((TF-temps[0])/10,0,1)
    return base*(1-cover)+snow_a*cover

def snow_partition(state,p,xp):
    # SNOW is an optical subset of W, not additional water/energy. Melt removes
    # its snow label; frozen deposited water retains coverage until melt/sublimation.
    _,_,ice=thermal_state(state[HS],state[W],p['cs'],xp)
    return state.at[SNOW].set(xp.minimum(state[SNOW],ice))

def tendency(state,seconds,p,config,xp,rad):
    temps,liquid,ice=temperatures(state,p,xp)
    ts,tm,td,tl,tu=temps
    sat_air=config['lower_air_mass_fraction']*p['dry_mass']*saturation_specific_humidity(tl,.85*config['pressure'],xp)
    sat_surface=config['lower_air_mass_fraction']*p['dry_mass']*saturation_specific_humidity(ts,config['pressure'],xp)
    cloud=-xp.expm1(-xp.maximum(state[CLOUD],0.)/config['cloud_cover_water'])
    # Condensation/evaporation changes phase inside UL, retaining latent energy.
    cond=xp.clip((state[V]-sat_air)/config['condensation_seconds'],
        -.25*xp.maximum(state[CLOUD],0.)/config['dt'],.25*xp.maximum(state[V],0.)/config['dt'])
    beta=p['beta']*xp.clip(state[W]/config['water_availability_mass'],0.,1.)
    difference=sat_surface-state[V]
    evaporation=xp.where(difference>0,beta,1.)*difference/(config['evaporation_days']*DAY)
    # Bound outward mass FLUXES using donor inventories, before applying identical
    # transfers to both reservoirs. No post-update mass correction is performed.
    evaporation=xp.clip(evaporation,-.25*xp.maximum(state[V],0)/config['dt'],
        .5*xp.maximum(state[W],0)/config['dt'])
    precipitation=xp.minimum(xp.maximum(state[CLOUD],0.)/config['cloud_rain_seconds'],
        .25*xp.maximum(state[CLOUD],0.)/config['dt'])
    _,cliquid,cice=thermal_state(state[UL]-state[V]*(LF+LV),state[CLOUD],p['clower']+state[V]*CV,xp)
    liquid_fraction=cliquid/xp.maximum(state[CLOUD],1e-30)
    precip_enthalpy=liquid_fraction*(LF+CL*(tl-TF))+(1-liquid_fraction)*CI*(tl-TF)
    water_energy=evaporation*vapor_enthalpy(ts)-precipitation*precip_enthalpy
    sensible=config['sensible_exchange']*(ts-tl)
    convection=config['convection_exchange']*xp.maximum(tl-tu-config['convection_temperature_gap'],0.)
    sm=p['gsm']*(ts-tm); md=p['gmd']*(tm-td)
    sun=daily_insolation(p['x'],seconds,config,xp)
    rs,rl,ru,olr,asr=rad
    trl,tru,trv=transport_fluxes(tl,tu,state[V],p,config,xp)
    external=asr-olr+p['waste']
    rhs=xp.stack((rs+p['waste']-sensible-sm-water_energy,sm-md,md,
        rl+sensible-convection+water_energy+trl,ru+convection+tru,
        precipitation-evaporation,evaporation-cond+trv,external,cond-precipitation,
        precipitation*(1-liquid_fraction)-xp.maximum(evaporation,0.)*state[SNOW]/xp.maximum(state[W],1e-30)))
    diag=xp.stack((*temps,state[W],ice,state[V],evaporation,precipitation,cloud,asr,olr,external,
        state[CLOUD],state[SNOW],surface_albedo(state,p,config,xp)))
    return rhs,diag

def audit_values(state,p,config,xp):
    temps,_,_=temperatures(state,p,xp)
    t=xp.stack(temps)
    finite=xp.all(xp.isfinite(state),axis=(0,2)) & xp.all(xp.isfinite(t),axis=(0,2))
    low=xp.min(t,axis=(0,2)); high=xp.max(t,axis=(0,2))
    water=xp.min(state[xp.asarray([W,V,CLOUD,SNOW])],axis=(0,2))
    vapor_fraction=xp.max(state[V]/(p['dry_mass']+state[V]),axis=1)
    ok=finite & (low>=config['temperature_min']) & (high<=config['temperature_max']) & \
        (water>=-1e-10) & (vapor_fraction<=config['maximum_vapor_mass_fraction'])
    return ok,low,high,water

def compile_chunk(config,days=1):
    """Spectral radiation on CPU every radiation_seconds; conservative GPU substeps."""
    import jax
    import jax.numpy as jnp
    from spectral_radiation import SpectralRadiation
    p=parameters(config,jnp); count=len(members(config))
    n=config['radiation_seconds']//config['dt']
    shape=(len(DIAGNOSTICS),count,config['nlat'])
    def segment(state,start_step,rad):
        def step(carry,index):
            s,sums,bad,minimum,maximum,min_water=carry
            time=(start_step+index)*config['dt']
            k1,d1=tendency(s,time,p,config,jnp,rad)
            trial=snow_partition(s+config['dt']*k1,p,jnp)
            k2,d2=tendency(trial,time+config['dt'],p,config,jnp,rad)
            nxt=snow_partition(.5*s+.5*(trial+config['dt']*k2),p,jnp)
            a=audit_values(trial,p,config,jnp); b=audit_values(nxt,p,config,jnp)
            return (nxt,sums+.5*(d1+d2)*config['dt'],bad+(~(a[0]&b[0])).astype(jnp.int64),
                jnp.minimum(minimum,jnp.minimum(a[1],b[1])),jnp.maximum(maximum,jnp.maximum(a[2],b[2])),
                jnp.minimum(min_water,jnp.minimum(a[3],b[3]))),None
        carry=(state,jnp.zeros(shape),jnp.zeros(count,dtype=jnp.int64),jnp.full(count,jnp.inf),
               jnp.full(count,-jnp.inf),jnp.full(count,jnp.inf))
        return jax.lax.scan(step,carry,jnp.arange(n,dtype=jnp.int64))[0]
    compiled=jax.jit(segment).lower(jax.ShapeDtypeStruct((NSTATE,count,config['nlat']),jnp.float64),
        jax.ShapeDtypeStruct((),jnp.int64),jax.ShapeDtypeStruct((5,count,config['nlat']),jnp.float64)).compile()
    radiation=SpectralRadiation(config)
    def block(state,start_step):
        totals=None
        for offset in range(0,days*DAY//config['dt'],n):
            at=int(start_step)+offset
            flux=radiation(np.asarray(state),at*config['dt']+config['radiation_seconds']/2)
            result=compiled(state,np.asarray(at,dtype=np.int64),jax.device_put(flux))
            result=jax.tree.map(lambda a:a.block_until_ready(),result)
            state=result[0]
            if totals is None: totals=list(result)
            else:
                totals=[state,totals[1]+result[1],totals[2]+result[2],jnp.minimum(totals[3],result[3]),
                        jnp.maximum(totals[4],result[4]),jnp.minimum(totals[5],result[5])]
            if np.any(np.asarray(result[2])>0): break
        return tuple(totals)
    return block

def inventories(state):
    """Area-weighted global inventories: x=sin(latitude) gives equal-area cells."""
    return dict(energy=np.mean(np.sum(state[:5],axis=0),axis=-1),
        water=np.mean(state[W]+state[V]+state[CLOUD],axis=-1),external=np.mean(state[EXT],axis=-1))

def verify_chunk(before,after,bad,config,baseline,end_seconds,duration):
    if not np.all(np.isfinite(after)) or np.any(np.asarray(bad)>0):
        raise RuntimeError('A stage left the reviewed temperature/water domain; see rejected-state evidence')
    a=inventories(before); b=inventories(after)
    water_error=np.abs(b['water']-baseline['water'])
    if np.any(water_error>config['water_tolerance']*np.maximum(baseline['water'],1.)):
        raise RuntimeError('Global total-water conservation gate failed')
    interval=np.abs((b['energy']-a['energy'])-(b['external']-a['external']))
    cumulative=np.abs((b['energy']-baseline['energy'])-(b['external']-baseline['external']))
    tol=config['energy_tolerance_w_m2']
    if np.any(interval>1.+tol*duration) or np.any(cumulative>1.+tol*end_seconds):
        raise RuntimeError('Global energy conservation gate failed')
    return dict(max_water_error_kg_m2=float(water_error.max()),
        max_interval_energy_residual_w_m2=float((interval/duration).max()),
        max_cumulative_energy_residual_w_m2=float((cumulative/max(end_seconds,1)).max()))
