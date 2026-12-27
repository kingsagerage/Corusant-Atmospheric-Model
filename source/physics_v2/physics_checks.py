"""Colab-only reference checks, no tuning to a desired planetary temperature."""
from pathlib import Path
import numpy as np
from month_archive import source_digest,sealed_save,sealed_read
from month_config import digest

def qualify_physics(root,config):
    from spectral_radiation import SpectralRadiation
    from month_physics import SIGMA
    key=digest(dict(source=source_digest(),config=config,protocol='rrtmg_explicit_interfaces_v4'))
    path=Path(root)/'physical_checks'/(key+'.json')
    try:
        old=sealed_read(path)
        if old.get('passed') and old.get('key')==key:
            print('SKIP spectral reference checks: matching verified results saved.',flush=True)
            return old
    except (OSError,ValueError): pass
    r=SpectralRadiation(config); one=lambda v:np.array([v],dtype=np.float64)
    def column(vapor=15.,cloud=0.,co2=400.,albedo=.15):
        return r.inputs(one(288),one(275),one(225),one(vapor),one(cloud),one(cloud),
                        one(albedo),one(co2),one(10.))
    # Zero listed trace gases is NOT a vacuum: RRTMG retains dry-air/N2
    # continuum absorption (rrtmg_lw_rad.inatm / rrtmg_lw_taumol).
    # Test the black surface boundary, where sigma*T**4 applies regardless
    # of atmospheric opacity; then an isothermal column, where Kirchhoff's
    # law gives the same upward flux at every interface. These are genuine
    # analytical limits and do not require disabling physical absorption.
    s=column(vapor=0,co2=0)
    s['surface_longwave_emissivity'][:]=1
    for k in s:
        if k.startswith('mole_fraction_'): s[k][:]=0
    dry=r.solve(s,one(340.25))[:,0]
    _,boundary=r.lw.array_call(s)
    blackbody=float(boundary['upwelling_longwave_flux_in_air'][0,0])
    expected_blackbody=SIGMA*288**4
    s['air_temperature'][:]=288.
    s['air_temperature_on_interface_levels'][:]=288.
    _,isothermal=r.lw.array_call(s)
    isothermal_up=isothermal['upwelling_longwave_flux_in_air'][:,0].copy()
    isothermal_error=float(np.max(np.abs(isothermal_up-expected_blackbody)))
    # Include reflected downwelling LW when checking a nonblack surface.
    s['surface_longwave_emissivity'][:]=.6
    _,reflecting=r.lw.array_call(s)
    reflected_expected=.6*blackbody+.4*float(reflecting['downwelling_longwave_flux_in_air'][0,0])
    reflection_error=abs(float(reflecting['upwelling_longwave_flux_in_air'][0,0])-reflected_expected)
    clear=r.solve(column(),one(340.25))[:,0]
    wet=r.solve(column(vapor=30),one(340.25))[:,0]
    co2=r.solve(column(co2=800),one(340.25))[:,0]
    cloudy=r.solve(column(cloud=.1),one(340.25))[:,0]
    bright=r.solve(column(albedo=.8),one(340.25))[:,0]
    night=r.solve(column(),one(0))[:,0]
    def grid_columns(solver):
        a=lambda x:np.asarray(x,dtype=np.float64)
        return solver.inputs(a([288,295,320]),a([275,280,290]),a([225,235,240]),
            a([15,10,30]),a([0,.1,.1]),a([0,.1,.1]),a([.15,.2,.2]),
            a([400,400,800]),a([10,10,10]))
    solar=np.full(3,340.25)
    coarse=r.solve(grid_columns(r),solar)
    finer=SpectralRadiation(dict(config,radiation_levels=2*config['radiation_levels']))
    fine=finer.solve(grid_columns(finer),solar)
    thin=SpectralRadiation(config); thin.interface_cap_pa=r.interface_cap_pa/2
    thin_flux=thin.solve(grid_columns(thin),solar)
    grid_error=float(np.max(np.abs(coarse-fine)))
    cap_error=float(np.max(np.abs(coarse-thin_flux)))
    # 0.1 W/m2 permits finite spectral coverage/tabulated Planck quadrature
    # (RRTMG covers 10--3250 cm^-1), not atmospheric greenhouse absorption.
    checks=dict(surface_blackbody=abs(blackbody-expected_blackbody)<.1,
        isothermal_blackbody=isothermal_error<.1,
        surface_emission_and_reflection=reflection_error<1e-5,
        fixed_column_vertical_refinement=grid_error<2.,
        interface_cap_refinement=cap_error<.01,
        water_vapor_reduces_clear_sky_olr=wet[3]<clear[3],
        co2_reduces_clear_sky_olr=co2[3]<clear[3],
        condensate_reflects_sunlight=cloudy[4]<clear[4],
        brighter_surface_reduces_absorption=bright[4]<clear[4],
        no_solar_energy_at_night=abs(night[4])<1e-10,
        clear_column_broad_sanity_range=100<clear[3]<400 and 100<clear[4]<340.25)
    report=dict(key=key,passed=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
        boundary_metrics=dict(expected_blackbody_w_m2=expected_blackbody,
            surface_upwelling_w_m2=blackbody,isothermal_max_error_w_m2=isothermal_error,
            surface_reflection_error_w_m2=reflection_error,
            fixed_column_grid_max_flux_difference_w_m2=grid_error,
            interface_cap_max_flux_difference_w_m2=cap_error),
        reference_fluxes={k:v.tolist() for k,v in dict(dry_background=dry,clear=clear,wet=wet,
            doubled_co2=co2,cloudy=cloudy,bright=bright,night=night).items()},
        scope='Analytical limit and directional spectral response checks, NOT observational validation of the two-layer planet.')
    sealed_save(path,report)
    if not report['passed']:
        failed=', '.join(k for k,v in checks.items() if not v)
        print('Failed spectral checks: '+failed+'; metrics='+str(report['boundary_metrics']),flush=True)
        raise RuntimeError('Spectral reference checks failed ('+failed+'); production blocked. See '+str(path))
    print('Spectral reference checks passed; numerical refinements still required.',flush=True)
    return report
