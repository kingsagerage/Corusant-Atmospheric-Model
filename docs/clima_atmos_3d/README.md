# Coruscant: a homogeneous urban planet on Colab

This bundle replaces the supplied Isca notebooks with a native GPU atmospheric model and a custom finite-water urban boundary. It is a **research prototype**, not a complete digital replica of a planet. The default integration is 100 years of 360 reference days each. The physical meaning, assumptions and omitted processes are described in [MODEL.md](MODEL.md); executed checks and untested parts are in [TESTING.md](TESTING.md).

## Start here

1. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and upload `01_Coruscant_GPU_Planet.ipynb`.
2. Choose **Runtime → Change runtime type → GPU**. Use a sufficiently large NVIDIA GPU; performance of double precision varies considerably by GPU. Availability is controlled by Colab.
3. If replacing the previous notebook, restart the Python runtime once to unload the old source. Run the cells in order and authorize your own Google Drive mount when Colab asks. The notebook creates its archive directory automatically.
4. Inspect the configuration. The revised default is `PROFILE = 'colab'`: about 256 km node spacing, 63 layers. A memory check runs before installation. Execute the native numerical checks, then the two-hour model-time benchmark at your chosen grid. Both benchmark segments must be committed before the century cell will launch. Installation and first compilation can take many minutes.
5. Run the session cell. Repeat it, or reopen the same notebook after a disconnect, to continue the same case. Keep its configuration and case name unchanged. Scientific changes require a new case name.
6. Open `03_Coruscant_GPU_Diagnostics.ipynb` to inspect actual output. It uses a normal CPU Colab runtime. Open `02_Coruscant_GPU_Experiments.ipynb` for whole-planet surface-type, zero-waste-heat and timestep experiments.

Each notebook embeds the readable Python/Julia source, these model/testing notes and a pinned Julia package manifest. **No repository upload, access token, separate source upload, or Python kernel replacement is required.** The extraction cell prints the directory containing the readable files. The accompanying `source/` folder contains the same code for inspection. Internet access is needed to download Julia, packages and official radiation data. Julia uses optimization level 1 and a 4 GB soft garbage-collection hint to moderate host compilation memory; that hint is not a GPU-memory limit. First model compilation took roughly 15–30 minutes in the local CPU verification runs and will differ on Colab. Each newly launched Julia process pays a compilation cost; installation and compilation are separate from the measured steady simulation speed.

## What gets saved

The default persistent directory is `MyDrive/Coruscant Atmosphere/ClimaUrbanPlanetV2`. It contains the pinned environment, verification reports, GPU resource checks, case configurations, daily diagnostic archives, checksummed checkpoints, logs and reports. The latest two restart states and annual restart states are retained. All diagnostic archives are retained. Scratch files and an unfinished model day can be lost when Colab destroys a runtime.

The runner verifies both code and configuration identity. A changed timestep, water supply, heat source, material, output specification, model version or custom source cannot silently resume an existing case. Checksums detect damaged transfers. Failed conservation or nonfinite state stops a run before committing it. Keep an independent backup of important results; a mounted Drive is not a transactional database.

In the local fresh-process test, the upstream engine emitted an `AtmosModel` hash warning even though the configuration and custom source were unchanged and the resumed result matched the uninterrupted state exactly. That engine hash is separate from this bundle's persistent SHA-256 case/source checks. The runner's identity checks remain mandatory; never bypass an archive mismatch to continue with changed physics. The testing notes record this warning and the measured continuation result.

Run one session per case at a time. The session duration is checked between model-day segments; the current day finishes before a requested stop. One keyboard interruption requests a boundary stop, and a second terminates immediately. On reconnection, rerun setup and resume; the notebook does not circumvent Colab's session limits or keepalive policy.

## Compute and storage

The original default `climate` configuration has approximately 102 km horizontal node spacing, 63 layers and a 60-second timestep. The user reported that initialization exhausted a GPU with **14.563 GiB total memory**, with no benchmark segment completed. The old 200-field memory illustration omitted much of the complete solver's allocation; it was not a capacity requirement and has been removed from notebook planning displays.

The revised notebook default, `colab`, explicitly uses approximately **256 km** spacing (`h_elem=12`), retaining the climate profile's 63 layers, timestep, Float64 precision and physical equations. This reduces the stored horizontal node count to 16% of `climate`; actual peak memory does not necessarily scale by that factor. **Its GPU fit has not been verified during authoring.** It is a different resolution experiment, not evidence that the coarser grid captures the same climate. Its default case name is `uniform_high_density_colab_member0`.

To retain approximately 102 km spacing, set `PROFILE = 'climate'` and select a larger GPU. No specific GPU capacity is certified: the benchmark remains required. The guard blocks grids with at least 30 elements per face edge and 63 layers when free memory is 16 GiB or less, based on the reported failure plus headroom. It does not estimate the full memory demand of other configurations or guarantee their fit. `pilot` is approximately 512 km with 31 layers; `fine` approximately 51 km with 80 layers. There is no automatic resolution reduction after an error.

These grids do not resolve buildings, and effective atmospheric resolution is coarser than node spacing. A century with either `colab` or `climate` requires 51,840,000 timesteps. The default saved map is a 144 × 72 remap to limit output volume. Setting `CONFIG['output'].update(nlon=360, nlat=180)` preserves more spatial detail in exported maps and multiplies those array sizes by 6.25; use a new case name. This changes output sampling, not the native model grid or budget quadrature.

Planning estimates are printed before installation. The default diagnostic arrays alone are roughly 70 GB before compression and NetCDF overhead, with restart archives additional. The benchmark measures checkpoint size and projects both annual/recent checkpoint storage and total checkpoint upload volume. Uploading a full state every model day can move tens of terabytes across a century even though older daily states are removed; verification also reads back each transfer. This can be an important runtime and Drive-limit constraint. Actual memory, file sizes and throughput must be measured. Do not infer a completion date from a GPU label. The two-hour model-time benchmark gives an extrapolation, not a guarantee of long-run stability or sustained speed. A high-resolution century or ensemble may be more practical on dedicated GPU compute. See [Colab's resource-limit documentation](https://research.google.com/colaboratory/faq.html#resource-limits).

If a native run fails, the revised notebook repeats its first exception and GPU-memory lines at the end of the cell and supplies both scratch and persistent log paths. Long type signatures are shortened only on screen; the archived log remains complete. Increasing Julia's host heap hint does not add VRAM. CUDA.jl already attempts to release cached pool allocations under pressure, so clearing a cache is not a demonstrated remedy for this model's allocation failure; see [CUDA.jl memory management](https://cuda.juliagpu.org/stable/usage/memory/).

## Changes from the supplied notebooks

The supplied implementation used CPU/MPI Isca despite the intended GPU workflow, defaulted to 360 days, and lacked end-to-end native execution evidence. This replacement uses pinned [ClimaAtmos](https://github.com/CliMA/ClimaAtmos.jl), includes GPU device assertions, all-sky radiation, cloud/precipitation microphysics, a prognostic finite-water/ice surface, three heat stores, explicit 100-year timing, restart verification and incremental output. It preserves the central scenario: one uniform urban material class covers the entire sphere while weather develops spatially.

This is a new model formulation, not a backward-compatible patch to Isca. Old Isca checkpoints cannot be resumed or mixed with these results. The shared conversation required login when accessed; the supplied notebooks and README supplied the available scenario specification.

The important remaining scientific work is calibration, resolution/timestep/radiation-cadence studies, longer stability experiments, ensemble comparisons and assessment of spin-up. Passing software tests is not a substitute for that work.
