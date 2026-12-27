# Verification record

The delivered model passes local CPU numerical tests and a one-model-day archive/checkpoint exercise. **No NVIDIA GPU or live Google Colab runtime was available during authoring. No century integration, equilibrium climate, spatial convergence or observational validation has been completed.**

## Colab memory failure and notebook revision

The user subsequently reported a real Colab initialization failure: `Out of GPU memory trying to allocate 42.847 MiB`, with effective usage 14.559 / 14.563 GiB and pool usage 14.435 GiB (14.438 GiB reserved). The provided stack tail identifies CUDA, 63 layers, the original source bundle and the benchmark initialization. No segment was archived. The exact GPU model was not supplied. This is **failure evidence**, not a successful GPU verification; the horizontal grid is inferred from the notebook's unchanged default, not from a supplied configuration file.

The revised notebook defaults to the explicitly separate `colab` profile, about 256 km with 63 layers, and retains the original `climate` profile as an option for larger GPUs. All native scientific source files and the source digest used by existing numerical evidence remain unchanged. `colab_workflow.py` is a new notebook-facing adapter for configuration selection, resource checks, compact error presentation and a required completed benchmark. The effective grid is part of the configuration fingerprint. The workflow file has its own checksum in saved resource reports and the delivery manifest; it is not part of the unchanged native-source digest.

**14 additional local regression tests pass.** They exercise the known-memory exclusion before a process launch, units and invalid hardware telemetry, explicit grid identity without physical-parameter changes, missing/incomplete/stale/CPU benchmark rejection and bounded error display. A real Python child emits a labeled test failure through the actual subprocess/archive path, proving the first exception is repeated while the full log is preserved. GPU inventory and successful benchmark reader inputs in these tests are mocked. These tests do **not** establish that the new grid fits a GPU. The existing 24 workflow tests were rerun, the rebuilt notebook setup cells were executed, and all diagnostic cells were rerun against the unchanged one-day CPU archive.

No native solver rerun was needed for this notebook-only revision: its equations and original numerical test configurations are byte-for-byte unchanged. Neither the new `colab` grid nor the original `climate` grid has a completed GPU benchmark in the delivered evidence. The Colab verification and benchmark cells must still pass on the user's assigned hardware.

## Environment and what was actually executed

Authoring used Windows, Julia 1.11.8, Float64 and ClimaAtmos commit `352fe9846d309c55ff3183f2fab76a3df2a8c62c`. The final native suite and one-day run used four CPU threads. The portable manifest was separately instantiated from its public pinned Git revision, independently of the development checkout.

The Colab bootstrap targets Linux x86-64. It verifies the official Julia archive SHA-256, actual CUDA functionality and the model device. Local CPU execution does not certify installation or custom GPU kernels on a particular Colab image. The notebooks require passing native tests on the assigned device before permitting a century integration, then provide a benchmark of the selected research grid. A rejected native test is a failure to investigate, not a reason to remove the assertion or fabricate substitute fields.

## Executed notebook and software checks

- All three notebooks pass nbformat schema validation and compilation of every Python code cell.
- Actual cells execute for workspace creation, embedded-source checksum/extraction, imports, 100-year configuration, resource estimation, experiment enumeration and timestep-refinement planning. Local tests do not execute the Colab GPU installer or century launch cells.
- **24 workflow tests pass**, covering parameter validation, century duration, experiment identity, precision requirements, path containment, contiguous/idempotent commits, interrupted transfers, corrupted checkpoints/diagnostics/records, changed-physics rejection, historical-record integrity, persistent checkpoint retention, fractional-year weighting, empty-inventory plots, rejection of mixed-source comparisons and scratch cleanup only after commit.
- Every code cell of Notebook 03 executes against the genuine one-day CPU archive, including PNG/NetCDF/history export and the refusal to invent annual statistics from one day. Budget, surface-map and zonal-section figures were inspected.
- Additional native checks cover first/regular/monthly/final output scheduling, analytic perihelion/aphelion irradiance, and integer-time arithmetic plus an HDF5 timestamp round trip near the end of year 100. The timestamp check is a format test, not a century simulation.

Software fixtures are explicitly labeled and rejected by the research-analysis reader. No fixture fields are distributed as scientific output. The small sample archive in `evidence/` contains real solver output on a numerical test grid.

## Coupled native verification

The native suite uses the same coupled atmosphere, cloud, microphysics, radiation and city equations on an explicit test grid: `h_elem=1`, 12 layers, 20-second timestep and 60-second radiation cadence. This tiny grid is **not the research resolution**.

Each of four cases compares a continuous 1,200-second integration with 600 seconds followed by checkpoint/restart and another 600 seconds. Cases include the selected high-density initial state, a wetter cloudy state, a cold/icy state and a completely dry state. The wet and frozen cases must actually produce cloud and precipitation; the frozen case must retain ice; the dry case must remain within the explicit 10⁻¹² kg m⁻² absolute water bound and produce no cloud or precipitation.

The suite passes **420 assertions**: 78 enthalpy/phase/dry-inventory assertions, eight astronomy/internal-exchange assertions and 17 coupled integration/interface/restart assertions in each case, plus eight checks that the stress cases exercise their intended regimes. Independent accepted-state checks also reject nonfinite arrays, invalid density, negative water, inconsistent condensate partitions and grid-mean atmospheric temperatures that would rely on the solver's internal temperature floor. This temperature check does not independently audit every internal subgrid thermodynamic state.

| Case | Continuous energy residual (W m⁻²) | Resumed-interval residual (W m⁻²) | Maximum restarted-state difference (mixed native units) |
|---|---:|---:|---:|
| Selected high-density state | -9.1441e-11 | 2.2945e-10 | 0 |
| wet | 3.1762e-09 | -1.9398e-09 | 0 |
| frozen | -1.2025e-09 | -4.9779e-09 | 0 |
| dry | 3.2312e-10 | 1.622e-10 | 0 |

The suite also compares the native sedimentation energy/water tendency directly with the custom surface deposition flux. Tolerances are 10⁻⁸ W m⁻² for that energy interface and 10⁻¹² kg m⁻² s⁻¹ for its water flux. Integrated short tests require relative water error below 10⁻⁹ (or the stated absolute bound for effectively empty inventories) and energy residual below 0.01 W m⁻². Full machine-readable inventories and results are in `evidence/native_verification.json`.

## One-day execution and recovery

The final model completes **86,400 model seconds in 24 hourly segments** on the same tiny test grid. The actual Python launcher verifies and archives every segment, acknowledges each commit to the model, reads every diagnostic type, restores a real HDF5 checkpoint and recognizes a completed case without starting it again. The driver restarts from its checkpoint between segments. All 18 diagnostic readers execute, including the selected 3-D snapshots.

At the end of that day, the cumulative numerical energy residual is **-3.1277e-06 W m⁻²**, the relative water-inventory error is **-1.2547e-15**, and the relative dry-air error is **-1.6503e-14**. Cumulative and per-segment acceptance gates pass. These values measure numerical closure, not how accurately the assumed planet represents Coruscant.

The authoring harness ran the delivered verifier and delivered model driver in one Julia process to reuse compilation; the production notebooks launch them as separate processes. It used the actual production archive/acknowledgment functions. The harness is included for transparency. This local exercise is not a test of Drive disconnects, Colab VM destruction or GPU execution.

A separate, freshly started Julia process also loads the genuine 600-second checkpoint and advances it to 1,200 seconds. Its full prognostic state differs from the earlier process's uninterrupted result by at most **0** in mixed native units, with an interval energy residual of **2.2945e-10 W m⁻²**. This tests actual cross-process continuation, in addition to copying/restoring checkpoint files. It remains a local CPU check, not a Colab reconnection test. See `evidence/native_fresh_process_restart.json`.

That fresh process emitted the upstream `different AtmosModel` hash warning despite unchanged configuration/source and the exact state match. The native implementation hashes its physics objects with Julia's `hash`; this is separate from the persistent SHA-256 scientific identity enforced by the Python archive. The warning remains in the log. An archive identity mismatch is still a hard error and must not be bypassed. The development checkout was verified clean at the pinned commit.

## Defects found during development

The original replacement candidate was not accepted merely because a short default case ran. Expanded tests exposed a double-counted surface vapor-energy term, an omitted precipitation kinetic-energy interface flux and inadequate nonlinear convergence in wet/frozen cases. The corrected local flux uses the same boundary mass transport and kinetic energy as the atmosphere. It does not adjust global states to force a budget to close.

A completely dry regression also exposed an invalid exact-zero/relative-error assertion: the coupled floating-point solve left signed water densities of order 10⁻²⁷ kg m⁻³, with exactly zero cloud, precipitation and surface water. Relative error cannot describe an initially empty reservoir. The final check uses a documented absolute bound for that regime, reports the actual residual and leaves the state unchanged. Positive-inventory relative tolerances were not relaxed.

An earlier one-iteration/explicit-split candidate failed during a longer run at roughly 2.64 model hours with an invalid intermediate thermodynamic state. That failed candidate is not the delivered configuration. Eight versus sixteen implicit iterations were then compared; sixteen reduced the short wet-case water error from about 1.4 × 10⁻¹⁰ to 2.5 × 10⁻¹⁵ in magnitude. The final expanded suite and full-day exercise use sixteen iterations. These comparisons are useful numerical evidence, but do not establish convergence at every future climate state or timestep.

The pinned upstream CPU limiter emits repetitive convergence diagnostics containing `NaN`/`Inf` for zero-mass tracers. Its relative diagnostic divides by tracer mass, and its CPU minimum accumulator starts at infinity but is updated with `max`. The relevant implementation was inspected in the pinned ClimaCore source. The local authoring harness prints the first exact matching diagnostic and counts repeats, forwarding other warnings and errors. All finite-state and conservation checks remain active. The production model retains the upstream logger. This explanation is not permission to ignore arbitrary future limiter warnings.

## Checks still required on the intended machine and for scientific use

1. Complete the Linux Colab installation, CUDA checks and native verification cell. Inspect the actual model device and assigned GPU.
2. Benchmark the selected research grid. A tiny-grid check cannot show that a larger model fits GPU memory or runs efficiently. There is no automatic resolution reduction.
3. Run several days and then longer pilots, inspecting cumulative and individual-segment energy closure, water/dry-air inventories, surface extremes, clouds, winds and vertical structure. A one-day test cannot certify a century.
4. Repeat timestep, radiation-cadence and spatial refinements. Compare common states over short deterministic windows and climate statistics over long chaotic runs.
5. Compare members, matched zero-heat controls and sensitivities to water, thermal properties, emissivity, albedo and roughness. Determine spin-up from drift and decade-scale changes, rather than assuming ten years is sufficient.
6. Treat century results as conditional model experiments with the omissions documented in `MODEL.md`.

Production gates are 10⁻⁷ relative water and dry-air error and 0.1 W m⁻² cumulative **and segment** energy residual. For water inventories at or below 10⁻¹² kg m⁻², relative error is undefined and a 10⁻¹² kg m⁻² absolute change bound applies instead. This is comparable to Float64 roundoff relative to the atmospheric mass column, not an added water supply; undefined relative values are saved as `null`. Native short tests use tighter relative-water and energy bounds. These thresholds are numerical criteria, not observational error bars. A failure leaves diagnostic information and the last committed checkpoint intact. Scientific or numerical changes require a new case identity.

## Re-running checks

With Python dependencies installed, run `python source/test_workflow.py` and `python source/test_colab_workflow.py` from the bundle directory. Notebook 01 or 02 invokes `run_native_checks` using the embedded pinned Julia environment. Notebook 03 reads only committed native archives. The evidence directory documents authoring checks and contains a clearly labeled one-day CPU sample for inspecting the diagnostics.
