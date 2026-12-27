# Authoring evidence

These files document local CPU checks. They are **not GPU, Colab, century or equilibrium-climate validation**. The native version and numerical settings are recorded in the reports and in the sample case configuration.

The memory-handling revision adds `colab_workflow_tests.log` (14 local resource/error/gating tests) and `user_reported_gpu_oom.json` (the user's failed Colab initialization, with unknown GPU model). The new tests mock GPU telemetry; their failure-path exercise uses a real Python subprocess, not Julia or CUDA. The new ~256 km `colab` grid is unverified on a GPU. The native source digest remains identical to the CPU-tested source, while the new notebook adapter's checksum is recorded separately in `provenance.json`.

`provenance.json` records the scientific source digest, sample identity and Python package versions used for local authoring checks. The Julia package versions are pinned in `source/Manifest.toml`; Python package versions in a future Colab session can differ.

`native_verification.json` records short continuous/restarted tests of the selected initial state plus wet, frozen and completely dry stress cases. `one_day_pipeline.json` records the longer archive/checkpoint exercise. `native_fresh_process_restart.json` records an actual continuation in a newly started Julia process, compared against the uninterrupted state. The notebook reports distinguish cells actually executed from GPU setup and century execution that could not be tested locally. `software_tests.log` records archive and analysis regression tests using clearly labeled temporary fixtures. No fixtures are included as model output.

`solver_iteration_comparison.json` is an exploratory eight-versus-sixteen Newton-iteration comparison on wet and frozen states. It supported the solver choice; the final verification report is the check of the delivered formulation.

The `authoring_*` scripts are records of local test harnesses, not Colab entry points. The primary harness ran the delivered Julia verifier followed by the delivered model driver in one process to reuse compilation. It printed the first occurrence and counted repeats of one specifically identified upstream CPU zero-mass limiter diagnostic, retaining other warnings and all physics checks. See the final count in `native_authoring.log` and the explanation in the bundle's `TESTING.md`. The separate fresh-process restart log retains the upstream logging unchanged.

The `native_final_16_day_v2/` directory is a genuine **one-day numerical-test archive** with hourly output, an extremely coarse global grid and CPU execution. Its plots illustrate that the diagnostics read actual solver output. They do not represent a plausible equilibrated planetary climate, and they must not be substituted for the requested research-resolution century.

To inspect this sample with Notebook 03, place the entire `native_final_16_day_v2` directory under the notebook's persistent `cases/` directory, set `CASE_NAME = 'native_final_16_day_v2'`, and run the diagnostic cells. No GPU is needed for reading it. The annual-statistics cell will correctly refuse to invent annual climate statistics from a single day. Keep the sample's name and configuration separate from your research cases.
