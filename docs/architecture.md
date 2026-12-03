<!-- Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

# Architecture

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

Synthesizing data under differential privacy spans a wide range of algorithmic
regimes, from estimating discrete graphical models over noisy marginal tables to
training billion-parameter language models with DP-SGD-style mechanisms. In many
differential privacy codebases, supporting these regimes alongside practical
infrastructure (such as privacy budget calibration, YAML serialization,
checkpointing, and distributed execution) leads to deep class hierarchies where
privacy-critical logic is entangled with systems plumbing across multiple files,
making privacy guarantees difficult to verify.

In DPSynth, we organize the codebase around a three-layer mechanism hierarchy
paired with standalone orthogonal modules. Specifically, each mechanism layer
builds on the one below it through *composition* (rather than inheritance),
while infrastructure modules interact with mechanisms from the outside so
individual algorithms remain small, self-contained, and straightforward to
audit.

![DPSynth Architecture](images/dpsynth_architecture.png)

## Layered Mechanism Hierarchy

Differential privacy routines in DPSynth are divided into three layers, where
each layer directly builds on the ones below it.

**Primitives.** At the bottom of the stack, foundational building blocks like
the Gaussian mechanism, the exponential mechanism, and the Gaussian thresholding
mechanism are implemented in a single module as stateless functions. At this
level, the natural privacy parameters ($\sigma$ or $\varepsilon$) and
pre-aggregated summary statistics (histograms or candidate quality scores) are
already known. Centralizing low-level noise addition and private selection in
one place avoids ad-hoc random number generation scattered across the codebase
and makes sensitivity assumptions explicit at every call site.

**Base Mechanisms.** The middle layer implements complete differentially private
algorithms over a single data representation using the two-class [Mechanism
API](mechanism_api.md) (`MechanismConfig` and `CalibratedMechanism`). In
particular, this layer includes:

*   *Column Initializers*, which can be used to map arbitrary tabular attributes
    to a discrete domain (in a DP manner) for downstream synthesis.
*   *Discrete Mechanisms*, which implement marginal-based
    select-measure-reconstruct loops backed by MBI.
*   *DP Training*, which provides a general-purpose way to train arbitrary
    (generative) models with DP-SGD-style mechanisms backed by JAX Privacy.

Each base mechanism is self-contained within a single module and delegates noise
addition to Layer 1 primitives; as a result, a reviewer can inspect a single
file to verify that a mechanism's execution matches its reported privacy
guarantee.

**Composite Mechanisms.** At the top of the hierarchy, composite mechanisms
combine multiple base mechanisms across stages or modalities while satisfying
the exact same Mechanism API contract. Specifically, Tabular Synthesis pairs
per-column initializers with a discrete marginal-based mechanism to synthesize
heterogeneous single-table datasets, Relational Synthesis composes multiple
tabular mechanisms across a foreign-key graph to synthesize relational
databases, and Nested Synthesis pairs a shared tabular mechanism with per-type
tabular mechanisms to synthesize datasets with typed records. On the training
side, the Tabular Transformer builds on DP Training to fit an autoregressive
transformer over discretized tables, and can be used in place of a
marginal-based mechanism within Tabular Synthesis, while DP Fine-Tuning wraps
tokenization, model loading, LoRA adaptation, and prompt sampling around the
same trainer. Because composite mechanisms satisfy the same contract as base
mechanisms, they can themselves be composed further. For example,
attribute-conditioned text generation ([ACTG](https://arxiv.org/abs/2510.18232))
composes Tabular Synthesis with DP Fine-Tuning, and users can build more complex
mechanisms on top of this foundation in exactly the same way.

## Composition Over Inheritance

We favor **composition over inheritance** across all mechanism implementations.
In particular, the two Mechanism API classes are minimal interfaces defining
only budget configuration, privacy accounting, and execution, rather than
stateful base classes with deep inheritance hierarchies.

Higher-level mechanisms never subclass lower-level mechanisms to customize their
behavior. Instead, a composite configuration stores its sub-mechanism
configurations as standard dataclass fields. When configured with a scalar
budget, the parent configuration allocates budget slices across its children and
constructs a composite calibrated mechanism that holds the calibrated
sub-mechanisms. Privacy accounting and execution then follow directly from
composition: the parent mechanism forms its privacy event by composing the exact
privacy events of its children, and its execution method invokes those children
sequentially as subroutines while delegating non-private encoding and decoding
to small helper functions.

Thus, conditioned on each sub-mechanism satisfying its reported privacy
guarantee, verifying the end-to-end privacy guarantee of a composite mechanism
requires inspecting only a few lines of code. Furthermore, any new base
mechanism can be used within higher-level pipelines without modifying existing
composite mechanisms.

## Orthogonal Modules

Infrastructure for calibration, serialization, checkpointing, privacy reporting,
and external data formats is implemented in standalone modules that interact
with mechanisms purely through their public interfaces. Consequently, low-level
details of numerical root-finding, YAML formatting, filesystem persistence,
trade-off curve evaluation, and distributed execution never leak into core
mechanism implementations:

**Calibration.** Privacy calibration is implemented in a single module exposing
`dpsynth.calibrate`. Given a mechanism configuration and a target $(\varepsilon,
\delta)$ privacy budget, calibration treats the mechanism as a black box that
maps a scalar budget parameter to a privacy event (see [Privacy Accounting
Philosophy](accounting_philosophy.md)), using numerical root-finding and Privacy
Loss Distribution (PLD) accountants from
[DP Accounting](https://github.com/google/differential-privacy/tree/main/python/dp_accounting)
to solve for the tightest noise
scale. Individual mechanisms do not need to account for group-size lifting,
Poisson subsampling amplification, or accountant internals.

**Serialization.** Configuration and report persistence are handled in a
standalone module exposing `dpsynth.to_yaml` and `dpsynth.from_yaml`. Because
all mechanism configurations, domains, and reports are plain frozen dataclasses
parameterized by primitive types, serialization is implemented generically in
one place without requiring custom save or load methods on individual
mechanisms.

**Checkpointing.** Preemption recovery for multi-stage pipelines and long
training runs is isolated in a single module exposing the `dpsynth.checkpoint`
context manager. Rather than threading checkpoint paths through mechanism
signatures across the library, mechanisms wrap expensive stage boundaries or
training loops in a lightweight checkpoint helper that executes normally when no
checkpoint context is active.

**Reporting.** Privacy profiles and empirical auditing summaries live in a
standalone reporting module exposing privacy reports and audit reports. After
calibration or execution, these utilities evaluate $(\varepsilon, \delta)$
curves, hypothesis-testing trade-off curves, and bootstrap confidence intervals
directly from a mechanism's privacy event or canary auditor, keeping reporting
logic separate from mechanism execution.

**Adapters.** In practice, data often arrives in a different form than DPSynth
expects: records are structured objects such as Pydantic models or Protocol
Buffers, whereas DPSynth mechanisms operate on flat tables (pandas DataFrames)
described by a public domain. Leaf adapter modules bridge both gaps.
Specifically, `infer_domain` derives the DPSynth domain from the external
schema, while `to_tuple` and `from_tuple` convert records to and from flat
tuples, which map directly onto the rows of a table. Thus, these data formats
integrate with the standard APIs without bloating the core library abstractions.

## Public API and Dependencies

While internal module organization can evolve freely, users interact with
DPSynth through a small, curated public API. The top-level `dpsynth` package
exposes the core abstractions and tabular mechanisms, while model training lives
in the optional `dpsynth.training` subpackage. Distributed pipeline workflows
(installed via `dpsynth[pipeline]`) are organized separately from the mechanism
hierarchy above and are described in the
[Scalable Beam API](scalable_beam_api.md)
page. Adapters are imported individually on demand, so importing one never pulls
in the dependencies of another.

We are selective about the dependencies required by the default installation so
the core library remains lightweight. By default, DPSynth depends only on
standard scientific Python packages alongside
[DP Accounting](https://github.com/google/differential-privacy/tree/main/python/dp_accounting)
and
[MBI](https://github.com/ryan112358/mbi).
Heavy machine
learning frameworks and
[JAX Privacy](https://github.com/google-parfait/jax_privacy)
are isolated behind the training extra, while
distributed execution engines (Apache Beam and PipelineDP) are isolated behind
the pipeline extra.

Moreover, DPSynth abstracts away the complexities of its underlying privacy
libraries so users do not need to learn their lower-level APIs. Specifically,
while calibrated mechanisms expose a privacy event to support exact composition,
users can convert it directly into a human-readable privacy report without
interacting with DP Accounting event types or privacy accountants. Similarly,
marginal-based mechanisms encapsulate MBI graphical model estimation and
sampling behind the standard mechanism interface, and training mechanisms use
JAX Privacy as an internal subroutine without leaking its low-level details into
the DPSynth codebase or public API.
