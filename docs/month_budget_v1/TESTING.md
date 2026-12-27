# Authoring verification and remaining validation

The user's instruction not to run the simulation locally was retained.
No physical trajectory, notebook cell, JAX integration, Julia solver, GPU
benchmark or live Colab/Drive session was run during authoring.

Local tests evaluate algebraic identities on prescribed arrays, initial-state
construction, configuration validation, temporary archive fixtures and mocked
solver calls. They do not advance the physical equations in time. In particular,
`compile_chunk` is never invoked except as a mock in the software tests.

Checks cover:

- Phase enthalpy inversion, melting plateau and atmospheric energy inversion.
- Discrete radiative energy closure, conservative face-flux divergence and
  vapor-enthalpy transport cancellation.
- Daily solar normalization, season periodicity and polar night.
- Explicit diffusion CFL limits and paired experiment assumptions.
- State/conservation rejection on fabricated arrays.
- Checksums, immutable commits, missing/corrupt pointers, damaged checkpoint or
  monthly data recovery, configuration identity, retained checkpoints, path
  safety and incomplete partial files.
- Completed-work skipping before GPU setup, mocked continuation from a saved
  endpoint, rejected-state preservation, cached numerical reports, numerical
  comparison calculations, runtime budget accounting and analysis caching.

The notebook itself is checked with nbformat, all code cells are parsed without
execution, and the embedded source payload is unpacked in memory and compared
byte-for-byte to the source bundle. The Downloads copy must match the workspace
copy. Exact test output and static verification results are alongside the notebook.

In Colab, the notebook requires an actual GPU and Float64. It executes reference,
half-timestep and doubled-latitude runs and checks their second-year differences
before launching the full campaign. Per-stage state checks and per-checkpoint
energy/water checks remain enabled throughout the century. A real A100 timing
and century stability are not yet measured. Passing these checks would establish
numerical evidence for this approximation, not physical validation of Coruscant.
