# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Under 0.x, a breaking change bumps the minor version (`0.2.0` → `0.3.0`).

The only git tag in the repository is `v0.1.0`. `Project.toml` currently
reads `0.2.0` but that string was never tagged, and later breaking PRs did not
bump it. **The next release must be `0.3.0`.** Do not land another breaking
change under `0.2.0`.

## [Unreleased]

### Changed

- **Breaking:** `step!` and `ensemble_step!` now default to `plasticity=:none`.
  Both opt-in plasticity modes use a signed, neuron-centered readout update
  instead of monotonically increasing weights (RM-1494).

### Added

- Machine Interoception Benchmark v1 (`examples/interoception/`, `docs/machine-interoception.md`):
  a deterministic, session-split replay of telemetry through persistence / ridge / MLP baselines
  and readout-only `SparseBrain` / `EnsembleBrain` readouts (plus a reflex-gated online-readout
  and a recurrent pair-STDP ablation), with an explicit timebase contract and a machine-readable
  JSON result. Example code only; the core package is unchanged. Tests in
  `test/interoception_tests.jl`.

- `ReferenceLSM` owns reference-reservoir weights and membrane state. Two
  instances do not share arrays; construction is deterministic given `rng`.
  `run_lsm_step!` steps an instance. `run_lsm_step` / `run_lsm_step_str` /
  `_init_ref_lsm!` still use a process-wide default GPU instance.
- Deprecated `_ref_W` / `_ref_Win` / `_ref_Wout` / `_ref_x` / `_ref_n_in` /
  `_ref_n_out` / `_ref_initialized` accessors (they now wrap the default
  instance).

- `BrainConfig` for reservoir size, connectivity, spectral radius, LIF/STDP
  knobs, and a host RNG. `SparseBrain` and `EnsembleBrain` take `cfg`;
  `tau_m` accepts any `Real`.
- `CHANGELOG.md`, TagBot, and CompatHelper (Julia `[compat]` scanner).
- Dependabot `julia` ecosystem (Dependabot now supports Julia; `#64` noted the
  previous gap). Deprecated Dependabot `reviewers:` key removed in favor of
  `CODEOWNERS`.
- Documenter.jl site (`docs/make.jl`, `docs/src/`) and a docs CI workflow.
- Root `LICENSE` (dual MIT / Apache-2.0) so registry AutoMerge can find an
  OSI-approved license file. `LICENSE-MIT` and `LICENSE-APACHE` remain.
- Stdlib `[compat]` entries required by AutoMerge (`LinearAlgebra`, `Printf`,
  `Random`, `SparseArrays`, `Statistics`).
- `CODEOWNERS`, PR template (the `REVIEW.md` checklist), issue templates,
  `CONTRIBUTING.md`, `SECURITY.md`, and `.JuliaFormatter.toml`.
- CI-only Manifest at `.github/ci-manifest/Manifest.toml` (Julia 1.13). Root
  `Manifest.toml` stays gitignored so library consumers are not pinned.

### Changed

- README/docs describe LiquidCortex as an experimental GPU sparse LSM, add "Where LiquidCortex
  Fits", and separate recurrent pair-STDP from read-only covariance analysis in the wording.
  Documenter `authors` updated to `rmems`.

### Removed

- Sentry integration (`Sentry.jl`, `enable_telemetry!`, CI preflight/release
  workflows, and related env/docs).

### Fixed

- **Spectral-radius scaling now measures ρ(W)** (`#53`, RM-1112). The
  constructor previously scaled `W` by `norm(W)/sqrt(nnz(W))` — the RMS of the
  nonzeros (≈ the 0.02 init std), not a spectral radius — and then logged the
  target `0.9`. At the shipped `N=65_536`, `conn_prob=0.01` the reservoir
  actually had ρ ≈ 23 (sparse circular law ρ ≈ s·√k_eff). `W` is now rescaled
  by an implicitly restarted Arnoldi estimate of ρ (new dependency
  ArnoldiMethod.jl, `partialschur`, residual criterion) computed in Float32
  on a host copy of the CSC, the
  value re-measured on the final Float16 matrix is stored in
  `brain.spectral_radius_measured`, logged at `@debug`, and a `@warn` fires if
  it is more than 5 % off `cfg.spectral_radius`. New exported helper
  `estimate_spectral_radius(W; max_iters, rel_tol, rng, krylov_dim)` works on
  host `SparseMatrixCSC`, dense matrices, `CuSparseMatrixCSC`, and `CuMatrix`
  (device inputs are copied to the host). Sparse-device dispatch uses CUDA's
  `CuSparseMatrix` union, including CSC/CSR types whose CUDA 6 supertypes no
  longer inherit from `AbstractCuSparseMatrix`, avoiding scalar GPU indexing.
  **Any result produced with earlier versions used a reservoir ~25× over the
  documented spectral radius and should be considered invalid.** Internal
  `_generate_recurrent_cpu(cfg)` now returns `(W, rho_measured)`.
  Docstrings/README no longer claim the echo state property follows from
  ρ ≈ 0.9 (necessary, not sufficient — Yildiz, Jaeger & Kiebel 2012; and a
  linearisation statistic only for a hard-threshold spiking LSM —
  Legenstein & Maass 2007).
- Fake doctest rerun and coverage-artifact gitignore: `#66`.
- Folding the duplicate Codecov workflow into `ci.yml`: `#69` (landed).
- Restore the GPU "failed step! does not commit tick" clock assertions that
  `#70` overwrote with ensemble `reset!`/`free!` checks (`UndefVarError: ensemble`).
  Those lifecycle checks now run on the existing 4-lobe construction.

## [0.2.0] - untagged

`Project.toml` was bumped `0.1.0` → `0.2.0` for the `SpikenautLSM` →
`LiquidCortex` rename (`#4`, 2026-05-17). No `v0.2.0` tag exists. The breaking
changes below also shipped under this version string.

### Breaking

- Rename `SpikenautLSM` → `LiquidCortex` (`#4`).
- `#12`: removed `MarketPulse`, `decode_market_pulse`, and `pulse_to_input`;
  `step!` / `ensemble_step!` take keyword-only `inhibition`; relicensed GPL-3.0 →
  MIT OR Apache-2.0; deleted `monte_carlo_paths!`.
- `#45`: CUDA compat `5` → `6`; experimental `step!` kwargs (`plasticity`,
  `sync`, `record_history`, `use_device_noise`, `recurrent_eta`); new
  `LiquidCortexValidationError`.

### Added

- Configurable `n_in` / `n_out` on `SparseBrain` and `EnsembleBrain`.
- Generic inhibition interface (caller-supplied stress signal).
- Opt-in Sentry capture via `LIQUIDCORTEX_SENTRY_DSN` / `enable_telemetry!`
  (`#32`, `#67` — does not read process-wide `SENTRY_DSN`).
- Public API docstrings (`#52`).
- Reference LSM test coverage (`#33`, `#50`).
- PrecompileTools workload for the SparseBrain hot path (`#51`).
- Constructor rejection of non-positive `tau_m` (`#65`).

## [0.1.0] - 2026-03-23

Initial packaging as `SpikenautLSM.jl` (tagged `v0.1.0`).
