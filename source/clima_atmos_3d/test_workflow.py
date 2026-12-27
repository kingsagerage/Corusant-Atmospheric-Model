"""Software tests use labeled temporary fixtures, never research output."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from configuration import default_config,validate,fingerprint,resource_estimate
from colab_runtime import Archive,atomic_json,safe_child,read_json,sha256,prune_committed_scratch

class ConfigurationTests(unittest.TestCase):
    def test_century(self):
        c=default_config(); validate(c)
        self.assertEqual(resource_estimate(c)['model_days'],36000)
    def test_session_is_not_science(self):
        c=default_config(); a=fingerprint(c); c['run']['session_hours']=1
        self.assertEqual(a,fingerprint(c))
    def test_parameter_changes_identity(self):
        c=default_config(); a=fingerprint(c); c['urban']['waste_heat']=0
        self.assertNotEqual(a,fingerprint(c))
    def test_no_cpu_precision_fallback(self):
        c=default_config(); c['numerics']['precision']='float32'
        with self.assertRaises(ValueError): validate(c)
    def test_bad_steps(self):
        c=default_config(); c['numerics']['dt_seconds']=47
        with self.assertRaises(ValueError): validate(c)
    def test_nonphysical_parameters(self):
        for key,value in [('initial_water_kg_m2',-1),('capacity_skin',0),('material_albedo',1)]:
            c=default_config(); c['urban'][key]=value
            with self.assertRaises(ValueError): validate(c)
    def test_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError): safe_child(tmp,'../foreign')

class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.cfg=default_config(); self.a=Archive(self.root/'case',self.cfg)
    def tearDown(self): self.tmp.cleanup()
    def fixture(self,day=1):
        p=self.root/f'seg{day}'; p.mkdir(); (p/'state.hdf5').write_bytes(b'SOFTWARE FIXTURE')
        atomic_json(p/'READY.json',dict(endpoint_seconds=day*86400,checkpoint='state.hdf5',
            config_fingerprint=fingerprint(self.cfg),baseline={'energy_j':1},stats={},
            device='SOFTWARE_FIXTURE',wall_seconds=1,solver_wall_seconds=1,synthetic_fixture=True))
        return p
    def test_commit_restore(self):
        p=self.fixture(); self.a.commit(p); result=self.a.restore(self.root/'resume')
        self.assertEqual(result['start_seconds'],86400)
        self.assertEqual(Path(result['restart_file']).read_bytes(),b'SOFTWARE FIXTURE')
    def test_incomplete_ignored(self):
        (self.a.root/'uncommitted.partial').write_text('broken')
        self.assertIsNone(self.a.restore(self.root/'resume'))
    def test_no_skipped_interval(self):
        with self.assertRaises(ValueError): self.a.commit(self.fixture(2))
    def test_idempotent_commit(self):
        p=self.fixture(); self.a.commit(p); self.a.commit(p)
        self.assertTrue((p/'ARCHIVED').exists())
    def test_reject_corrupt_checkpoint(self):
        p=self.fixture(); r=self.a.commit(p)
        (self.a.root/r['checkpoint_path']).write_bytes(b'corrupt')
        with self.assertRaises(IOError): self.a.restore(self.root/'resume')
    def test_reject_corrupt_diagnostics(self):
        p=self.fixture(); r=self.a.commit(p)
        (self.a.root/r['data_archive']).write_bytes(b'corrupt')
        with self.assertRaises(IOError): self.a.restore(self.root/'resume')
    def test_reject_mixed_physics(self):
        c=copy.deepcopy(self.cfg); c['urban']['waste_heat']=0
        with self.assertRaises(ValueError): Archive(self.a.root,c)
    def test_retention_only_generated_checkpoints(self):
        for i in range(1,4): self.a.commit(self.fixture(i))
        self.assertEqual(len(list((self.a.root/'checkpoints').glob('*.hdf5'))),2)
        self.assertEqual(len(list((self.a.root/'data').glob('year_*/*.zip'))),3)
    def test_reject_corrupt_record(self):
        self.a.commit(self.fixture())
        latest=read_json(self.a.root/'latest.json')
        (self.a.root/latest['record']).write_text('{}')
        with self.assertRaises(IOError): self.a.restore(self.root/'resume')
    def test_analysis_rejects_historical_record_corruption(self):
        from analysis import records
        self.a.commit(self.fixture(1)); self.a.commit(self.fixture(2))
        path=self.a.root/'records/year_0001/000000086400.json'
        row=read_json(path); row['stats']={'damaged':1}; atomic_json(path,row)
        with self.assertRaisesRegex(IOError,'archived native report'): records(self.a.root)
    def test_analysis_rejects_changed_configuration(self):
        from analysis import records
        self.a.commit(self.fixture())
        cfg=read_json(self.a.root/'configuration.json'); cfg['urban']['waste_heat']=0
        atomic_json(self.a.root/'configuration.json',cfg)
        with self.assertRaisesRegex(ValueError,'configuration'): records(self.a.root)
    def test_analysis_ignores_uncommitted_record(self):
        from analysis import records
        self.a.commit(self.fixture(1))
        (self.a.root/'records/year_0001/000000172800.json').write_text('INCOMPLETE TRANSFER')
        # It reaches the intentional research-output prohibition on the committed
        # fixture, without trying to parse the uncommitted, malformed next row.
        with self.assertRaisesRegex(ValueError,'Synthetic software fixtures'): records(self.a.root)
    def test_scratch_retention_requires_commit(self):
        for i in range(4):
            p=self.root/'segments'/f'{i:012d}';p.mkdir(parents=True)
            (p/'data.nc').write_bytes(b'SOFTWARE FIXTURE')
            (p/'keep.txt').write_text('unrecognized file')
            if i: (p/'ARCHIVED').write_text('verified')
        prune_committed_scratch(self.root)
        self.assertTrue((self.root/'segments'/'000000000000'/'data.nc').exists())
        self.assertFalse((self.root/'segments'/'000000000001'/'data.nc').exists())
        self.assertTrue((self.root/'segments'/'000000000001'/'keep.txt').exists())
        self.assertTrue((self.root/'segments'/'000000000002'/'data.nc').exists())
    def test_fractional_year_checkpoint_retention(self):
        self.cfg['planet']['year_days']=2.5
        self.a=Archive(self.root/'fractional_calendar_case',self.cfg)
        for i in range(1,6): self.a.commit(self.fixture(i))
        # Day 3 is the first checkpoint after the 2.5-day anniversary.
        self.assertTrue((self.a.root/'checkpoints'/'000000259200.hdf5').exists())

class AnalysisTests(unittest.TestCase):
    def test_empty_water_plot_uses_absolute_error(self):
        import pandas as pd
        import matplotlib.pyplot as plt
        from analysis import budget_plots
        cfg=default_config()
        frame=pd.DataFrame(dict(model_year=[.01,.02],segment_mean_surface_temperature_k=[295.,295.],
            net_external_heating_w_m2=[0.,0.],energy_residual_w_m2=[0.,0.],
            water_relative_error=[None,None],water_absolute_error_kg_m2=[1e-25,-1e-25],
            dry_air_relative_error=[0.,0.]))
        with patch('analysis.history',return_value=(cfg,frame)):
            fig,_=budget_plots('SOFTWARE_FIXTURE_ONLY')
        self.assertAlmostEqual(fig.axes[3].lines[0].get_ydata()[0],1e-13,places=25)
        plt.close(fig)
    def test_comparison_rejects_different_model_sources(self):
        import pandas as pd
        from analysis import compare_cases
        stats=pd.DataFrame(dict(year=[1,2],surface_temperature_k=[290.,291.]))
        with patch('analysis.records',return_value=(default_config(),[])), \
             patch('analysis.annual_statistics',return_value=stats), \
             patch('analysis.read_json',side_effect=[{'source_digest':'FIXTURE_A'},{'source_digest':'FIXTURE_B'}]):
            with self.assertRaisesRegex(ValueError,'model source'):
                compare_cases(['SOFTWARE_FIXTURE_A','SOFTWARE_FIXTURE_B'],spinup_years=0)
    def test_duration_weighted_fractional_year(self):
        import pandas as pd
        from analysis import annual_statistics
        cfg=default_config();cfg['planet']['year_days']=2.5
        fixture=pd.DataFrame(dict(time_seconds=[86400,172800,259200],
            segment_mean_surface_temperature_k=[280.,282.,286.],water_air_kg=[1.,2.,3.],surface_ice_kg=[0.,0.,0.]))
        with patch('analysis.history',return_value=(cfg,fixture)):
            result=annual_statistics('SOFTWARE_FIXTURE_ONLY')
        self.assertEqual(len(result),1)
        self.assertAlmostEqual(result.surface_temperature_k.iloc[0],282.)

if __name__=='__main__': unittest.main(verbosity=2)
