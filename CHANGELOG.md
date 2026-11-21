# Changelog

All notable changes to the `dpsynth` library will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-11-29

### Added

-   **Curated public API and subpackage layout**: Exported the core API at
    top-level `dpsynth` (`MechanismConfig`, `CalibratedMechanism`, `Schema`,
    `TabularSynthesizer`, `TabularMechanism`, `TabularCodec`,
    `DataGenerationResult`, `DiscreteSynthesizer`, `DiscreteMechanism`,
    `AIMConfig`, `DirectConfig`, `IndependentConfig`, `MSTConfig`,
    `SWIFTConfig`, `calibrate`, `checkpoint`, `to_yaml`, `from_yaml`,
    `with_group_size`, `generate_synthetic_data_from_marginals`) alongside
    dedicated public subpackages `dpsynth.relational`, `dpsynth.pipeline`,
    `dpsynth.training`, and `dpsynth.adapters` (`pydantic`, `protobuf`,
    `pandas`, `beam`).
-   **API stabilization (`MechanismConfig` / `CalibratedMechanism`)**: Unified
    the mechanism lifecycle into a predictable two-stage workflow: construct a
    configuration recipe (`MechanismConfig`), bind privacy parameters via
    `dpsynth.calibrate(config, schema, epsilon=..., delta=...)` to produce an
    immutable `CalibratedMechanism`, and run on data. Added `dpsynth.Schema`
    for attribute specs and cross-attribute constraints, and `Workload` for
    configuring target marginal queries at calibration time.
-   **Privacy and auditing reports**: Added `dpsynth.PrivacyReport`,
    `dpsynth.AuditReport`, and `dpsynth.TradeOffCurve` for computing formal
    privacy profiles (`epsilon`/`delta`, GDP estimate, trade-off curves) and
    empirical canary auditing summaries.
-   **Relational (multi-table) synthesis**: Exposed `MultiTableSynthesizer`,
    `MultiTableMechanism`, and `ForeignKeyRelation` at top-level `dpsynth` and
    `dpsynth.relational` for synthesizing multi-table databases with foreign-key
    integrity, including an end-to-end California Census housing example.
-   **Nested tabular synthesis (experimental)**: Added
    `NestedTabularSynthesizer` and `NestedTabularMechanism` in
    `dpsynth.experimental.nested` for typed/nested tabular data with shared and
    per-type schemas.
-   **YAML serialization**: Added `dpsynth.to_yaml()` and `dpsynth.from_yaml()`
    for human-readable serialization of domains, schemas, mechanism configs,
    calibrated mechanisms, privacy reports, and `dp_accounting.DpEvent` objects.
-   **Composition-over-inheritance architecture**: Refactored base discrete
    mechanism implementations into self-contained modules under
    `dpsynth/statistical/base/` to improve readability and simplify DP auditing.
-   **`calibrate()` enhancements**: `dpsynth.calibrate()` now supports
    `poisson_sampling_prob` (subsampling amplification via PLD/RDP),
    `group_size` (group/user-level sensitivity scaling via
    `dpsynth.with_group_size`), and `delta_split`.
-   **Training and text synthesis (`dpsynth.training`)**: Consolidated DP-SGD
    training APIs (`DPTrainer`, `DPTrainerConfig`, `DPFineTuner`,
    `DPFineTunerConfig`, and `TabularTransformerConfig`) backed by JAX Privacy,
    plus runnable examples (`examples/finetune_text.py`,
    `examples/tabular_transformer.py`, `examples/annotate_text.py`).
-   **Scalable pipeline and post-processing examples**: Curated the
    `dpsynth.pipeline` subpackage and added standalone example scripts
    (`examples/tabular_synthesis.py`, `examples/discrete_synthesis.py`,
    `examples/postprocess_marginals.py`,
    `examples/pipeline_tabular_synthesis.py`).
-   **Domain adapters**: Added `dpsynth.adapters.pandas.infer_domain` and
    `dpsynth.adapters.beam.execute` alongside `dpsynth.adapters.pydantic` and
    `dpsynth.adapters.protobuf`.
-   **JAX acceleration and column compression**: Added `use_jax_for_bincount`,
    `use_jax_for_generation`, and `compress_columns` options to
    `TabularSynthesizer` / `DiscreteSynthesizer`.

### Changed

-   **Synthesizer naming and `base_mechanism` field**: Renamed top-level
    synthesizer classes to `*Synthesizer` (`TabularSynthesizer`,
    `DiscreteSynthesizer`, `MultiTableSynthesizer`, `NestedTabularSynthesizer`)
    and unified their inner mechanism field to `base_mechanism` (replacing
    `discrete_mechanism` on `TabularSynthesizer` / `MultiTableSynthesizer` and
    `mechanism` on `DiscreteSynthesizer`), retaining `*Config` aliases for
    backwards compatibility.
-   **Breaking**: Reorganized internal modules into `dpsynth.core` and
    `dpsynth.statistical` (removing `dpsynth.local_mode`,
    `dpsynth.discrete_mechanisms`, `dpsynth.data_generation_v3`, and
    `dpsynth.data_generation`). Callers should import from top-level `dpsynth`
    or the curated public subpackages (`dpsynth.pipeline`, `dpsynth.relational`,
    `dpsynth.training`, `dpsynth.adapters.*`).
-   **PyPI packaging**: Replaced VCS `git+https://` dependency URLs in
    `pyproject.toml` with PyPI release constraints for `dp-accounting`, `mbi`,
    `jax-privacy`, and `google-tunix`, removed unused `fancyflags`, relaxed the
    `jax` pin, and restricted wheel discovery to `dpsynth*`.

### Removed

-   **Breaking**: Removed deprecated pre-0.5.0 shims and legacy helpers:
    `dpsynth.text` (use `dpsynth.training`), `MechanismConfig.calibrate()` (use
    `dpsynth.calibrate()`), `TabularSynthesizer.domains` (pass schema to
    `configure()` / `calibrate()`), `dpsynth.core.domain.{to,from}_yaml_file`
    (use `dpsynth.{to,from}_yaml`), the `dpsynth.domain` module alias, stale
    pre-0.5.0 example notebooks, and unused v2 domain-compression helpers.

### Fixed

-   **Checkpoint RNG isolation**: `_checkpoint.get_or_compute` now requires an
    explicit `rng` argument and spawns an independent child
    `np.random.Generator` upfront for each randomized stage, ensuring caller RNG
    progression is identical whether stages are computed from scratch or loaded
    from a checkpoint ([#287](https://github.com/google-parfait/dpsynth/issues/287)).
-   **Checkpoint run scoping and cleanup**: `dpsynth.checkpoint` now requires a
    `run_id` parameter (storing checkpoints under `checkpoint_dir / run_id`) and
    deletes `checkpoint_dir / run_id` upon normal exit by default
    (`cleanup=True`, [#289](https://github.com/google-parfait/dpsynth/issues/289)).
-   **Non-numeric cells in numerical columns**: Vectorized numerical
    initialization and discretization in `dpsynth.statistical` and
    `dpsynth.relational` now standardize object-dtype arrays containing
    non-numeric strings or `None` instead of raising a data-dependent
    `ValueError` or `TypeError`
    ([#288](https://github.com/google-parfait/dpsynth/issues/288)).

### Internal / Cleanups

-   **Decoupled initializers from MBI**: Removed MBI and JAX dependencies from
    `adapters/beam.py` worker execution paths.
-   **Dependency management with `uv` and `pylock.toml`**: Added PEP 751
    lockfile and `uv` setup for contributors, enforced in CI.

## [0.4.0] - 2026-08-26

### Removed

-   **Breaking**: Removed deprecated `zcdp_rho` argument from
    `MechanismConfig.calibrate()`. Use `MechanismConfig.configure(zcdp_rho=...)`
    directly instead.
-   **Breaking**: Removed deprecated `dpsynth.data_generation_v2` module.
    Use `dpsynth.TabularConfig` instead.

### Changed

-   **Breaking**: The base install now contains only the dependencies required
    for in-memory synthesis via `dpsynth.TabularSynthesizer`. Heavyweight and
    feature-specific dependencies moved to optional extras to keep the base
    install small:
    -   `[pipeline]` — scalable Apache Beam / `pipeline_dp` execution path and
        its TensorFlow-based TFRecord I/O.
    -   `[training]` — model training and fine-tuning features
        (`dpsynth.training`): GenAI batch feature extraction and DP fine-tuning
        of Gemma. `google-genai` moved here from the base install.
    -   `[examples]` — dependencies used only by the example notebooks
        (`kagglehub`, `scikit-learn`, `sdmetrics`).
    -   `[all]` — the `pipeline` and `training` feature extras.

    DPSynth is installed from GitHub rather than PyPI, so request extras with
    the direct-reference syntax, e.g.:

    ```
    pip install "dpsynth[pipeline] @ git+https://github.com/google-parfait/dpsynth.git"
    ```

    Users of the Beam pipeline should include the `pipeline` extra.

## [0.1.0] - 2026-06-15

Initial public release of DP Synth — a library for generating differentially
private synthetic data.

### Added

This first release contains code for generating differentially private synthetic
tabular data using marginal measurement and Private-PGM inference, including:

-   **Two execution modes**: In-memory local mode
    (via `dpsynth.TabularSynthesizer`, tested up to ~100M rows) and a
    workloads.
-   **Marginal-based mechanisms**: AIM, MST, Independent, and Direct mechanisms
    for selecting and measuring marginals under differential privacy.
-   **Closed-domain categorical attributes**: Standard categorical columns
    where the full domain is known upfront.
-   **Open-domain categorical attributes**: DP partition selection to privately
    discover significant categories when the domain is not known in advance.
-   **Numerical attributes**: Discretization with configurable
    `interval_handling` to control how intervals are converted back to values
    (`midpoint`, `sample`, or raw `pd.Interval`).
-   **Quickstart notebook**: Interactive Colab notebook demonstrating basic
    usage of the library.
-   **Documentation**: README with architecture overview, module-level READMEs,
    and work-in-progress notice.

[0.1.0]: https://github.com/google-parfait/dpsynth/releases/tag/v0.1.0
