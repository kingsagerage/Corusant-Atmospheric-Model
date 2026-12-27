# Coruscant century experiment within a month budget

Open `02_Coruscant_100yr_MONTH_BUDGET.ipynb` in Google Colab, select an A100,
and Run all. Authorize the usual Google Drive mount. If the dependency cell
asks for one runtime restart, do that and Run all again. Later disconnects
require reconnecting and Run all; no manual checkpoint filename is needed.

This is a NEW reduced climate model. It does not resume or modify the old
ClimaAtmos simulation. Its output is in
`MyDrive/Coruscant Atmosphere/Coruscant_Month_Budget_v1`.

The default campaign advances all 100 model years for 66 simultaneous cases:
three urban materials, heated/unheated pairs, and eleven explicit assumption
sets. There is no skipping of simulated years, repeating of one year to fill
a century, machine-learning emulator, or inferred replacement for missing data.

The main computational saving is replacing millions of 3-D atmospheric grid
values and iterative microphysics with 72 equal-area latitude bands and two
bulk atmospheric layers. Seasons, conserved heat and water, ice phase change,
three structural heat stores and prescribed waste heat remain. Winds, storms,
longitude, the day/night cycle and detailed radiation/cloud physics are absent
or replaced by explicit closures. Read MODEL.md before interpreting results.

## Runtime and budget

The implementation is designed to be much smaller than the 3-D calculation.
There is no measured A100 completion time for this new version. It may finish
well before a month; it does not intentionally consume the full allowance.

JAX compiles the time loop and batches cases on the GPU in Float64. The first
three accepted model days on each run of an unfinished case supply a fresh
timing. Subsequent checkpoints update a forecast using the slowest of the six
latest chunks, including checkpoint I/O, and a 50% reserve. If the forecast
exceeds the remainder of the 30-day recorded runtime budget, the notebook saves
progress and stops with a clear message. It never quietly reduces physics,
resolution or the century duration to pass the gate.

The budget counts active time inside the campaign, including compilation,
numerical checks and checkpoint writes. It is not Colab billing: installation,
analysis, disconnected/idle allocation time and the unrecorded tail of an abrupt
termination are not fully accounted for. Availability and future performance
cannot be guaranteed. Thirty continuous compute days also does not mean thirty
calendar days when using interrupted Colab sessions.

## Saved work

Every one or five completed model days is copied to Drive, flushed and checked
with SHA256. Monthly diagnostic means and partial-month sums are restartable.
The last 24 checkpoints, the initial state and every model-year boundary are
retained. The tiny pointer is published last. Recovery scans complete manifests
if a disconnect interrupts that pointer update, and falls back to an older
verified checkpoint if needed. Only a verified checkpoint is resumed; a damaged
or unfinished computation may be repeated. Drive's own remote synchronization
still depends on the mounted service.

Each checkpoint contains the physical state, original energy/water inventories,
integrated external energy, partial-month integrals and exact integer timestep.
Source/configuration hashes prevent mixing different assumptions. Completed
verification runs, century cases and matching analysis artifacts are skipped.
On a changed GPU, fresh timing uses NEW accepted production days, not a rerun of
completed model time. There is no per-session wall-clock cap or keepalive bypass.

Numerical comparison runs use two model years, six central heated/control cases,
and reference/half-timestep/double-latitude settings. They resume and skip in the
same way. A failed state, conservation check or refinement check is reported and
retained separately. It is never counted as a successful experiment.

## Results

The final cells display plots and save monthly NetCDF, annual global CSV,
heated-minus-control CSV, climate-window summaries and PNG figures. All maps
are zonal/latitude information, not invented longitude detail. Sensitivity
brackets are not statistical confidence intervals. The central 100-year run
has 3,456,000 SSPRK2 timesteps; the year is exactly 360 model days.

At the defaults, monthly Float64 arrays contain about 0.64 GB of raw diagnostic
values; NetCDF, checkpoint copies and analysis make total storage larger. This
is substantially smaller than the old hourly 3-D archive. Only the notebook's
own rolling checkpoint files are pruned; old ClimaAtmos files are untouched.

## Validation status

Only static notebook checks, algebraic identities, archive recovery tests and
mocked orchestration tests were run during authoring. No local physical
integration, Julia run, JAX GPU execution or live Drive test was performed.
Numerical integration and GPU verification occur in your Colab session.
The custom physical closures are uncalibrated and are not a validated prediction
of a real or fictional planet. See TESTING.md and MODEL.md.
