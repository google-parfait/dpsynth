# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""General-purpose differentially private training for JAX models.

``DPTrainerConfig`` and ``DPTrainer`` wrap ``jax_privacy`` in DPSynth's
configure / calibrate / run lifecycle, operating on arbitrary JAX parameter
pytrees and loss functions without depending on Flax or model-specific logic.

Example usage::

  trainer = DPTrainerConfig(
      init_params=my_params,
      loss_fn=my_loss_fn,
      iterations=100,
      epochs=1.0,
  ).configure(budget=0.5)

  result = trainer(rng=np.random.default_rng(42), data=dataset)
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
import dataclasses
import functools
import itertools
import json
import math
import typing

from absl import logging
import dp_accounting
from dpsynth.core import _checkpoint
from dpsynth.core import _mechanism as api
from dpsynth.training import _callbacks as callbacks
from dpsynth.training import _optimizers
import grain.python as grain
import jax
from jax.experimental import multihost_utils
from jax_privacy import auditing
from jax_privacy import execution_plan
from jax_privacy import optimizers as aug_optimizers
from jax_privacy import training
from jax_privacy.experimental import training as experimental_training
import numpy as np
import optax


@dataclasses.dataclass(frozen=True, slots=True)
class TrainingResult:
  """Result of running ``DPTrainer``.

  Attributes:
    params: Final trained parameter pytree.
    auditor: Optional ``CanaryScoreAuditor`` when ``canaries`` are provided.
  """

  params: training.Params
  auditor: auditing.CanaryScoreAuditor | None = None


def _l2_clip_norm(config: execution_plan.ExecutionPlanConfig) -> float | None:
  """Returns the scalar clipping threshold of known configs, else ``None``."""
  # ExecutionPlanConfig is a protocol that only guarantees make(), so read the
  # threshold only from configs known to clip with a scalar l2_clip_norm.
  if isinstance(config, execution_plan.BandMFConfig):
    return config.l2_clip_norm
  if isinstance(config, execution_plan.NonPrivateConfig):
    return math.inf
  return None


def _scan_lengths(
    dataset: grain.MapDataset, length_fn: Callable[[typing.Any], int]
) -> np.ndarray:
  """Returns the integer length of every example in ``dataset``."""
  # Batches give each Grain reader thread a run of examples instead of one.
  flat = itertools.chain.from_iterable(dataset.map(length_fn).batch(256))
  return np.fromiter(flat, np.int32, len(dataset))


def bucket_dataset(
    data: Sequence[typing.Any] | grain.MapDataset,
    buckets: Sequence[int],
    *,
    length_fn: Callable[[typing.Any], int],
    pad_fn: Callable[[typing.Any, int], typing.Any],
    cache_name: str | None = 'example_lengths',
) -> tuple[grain.MapDataset, np.ndarray]:
  """Lazily pads examples to the smallest fitting bucket and returns bucket IDs.

  Scans example lengths once across JAX processes (caching each host's share in
  the active ``dpsynth.checkpoint`` directory when ``cache_name`` is set) and
  maps each example to the smallest boundary in ``buckets`` that fits it
  (truncating to ``buckets[-1]``).

  Args:
    data: Sequence or ``grain.MapDataset`` of unpadded examples.
    buckets: Strictly increasing bucket length boundaries.
    length_fn: Maps an example to its unpadded integer length.
    pad_fn: ``(example, target_length) -> padded_example`` padding/truncation.
    cache_name: Checkpoint cache prefix per host, or ``None`` to skip caching.

  Returns:
    ``(dataset, bucket_ids)`` for ``DPTrainer(..., bucket_ids=bucket_ids)``.
  """
  buckets = tuple(buckets)
  if not buckets or list(buckets) != sorted(set(buckets)):
    raise ValueError('buckets must be non-empty and strictly increasing.')
  if not isinstance(data, grain.MapDataset):
    data = grain.MapDataset.source(data)
  # Each host scans every num_hosts-th example; the checkpoint caches its share.
  host, num_hosts = jax.process_index(), jax.process_count()
  shard = data[host::num_hosts]
  if cache_name is None:
    local = _scan_lengths(shard, length_fn)
  else:
    local = _checkpoint.get_or_compute(
        f'{cache_name}_{host}_of_{num_hosts}',
        functools.partial(_scan_lengths, length_fn=length_fn),
        shard,
        rng=None,
    )
  # Row h of the gathered rows holds examples h, h + num_hosts, ...
  row = np.zeros(math.ceil(len(data) / num_hosts), np.int32)
  row[: len(local)] = local
  rows = np.asarray(multihost_utils.process_allgather(row))
  lengths = rows.T.reshape(-1)[: len(data)]
  bucket_ids = np.searchsorted(buckets, np.minimum(lengths, buckets[-1]))

  def pad_to_bucket(example):
    length = min(length_fn(example), buckets[-1])
    target = buckets[bisect.bisect_left(buckets, length)]
    return pad_fn(example, target)

  return data.map(pad_to_bucket), bucket_ids


def _setup_canaries(
    data: optax.ArrayTree | grain.MapDataset,
    canaries: optax.ArrayTree,
    rng: np.random.Generator,
    repeats: int = 1,
) -> tuple[
    optax.ArrayTree | grain.MapDataset, optax.ArrayTree, optax.ArrayTree
]:
  """Randomly splits canaries 50/50 and appends held-in canaries to data."""
  # Permute the candidate pool using rng and split 50/50 into held-in and
  # held-out sets so membership assignment is exchangeable by construction.
  n = jax.tree.leaves(canaries)[0].shape[0]
  if n < 2:
    raise ValueError(f'canaries must have >= 2 examples, got {n}.')
  perm = rng.permutation(n)
  in_idx, out_idx = np.array_split(perm, 2)
  in_canaries = jax.tree.map(lambda x: x[in_idx], canaries)
  out_canaries = jax.tree.map(lambda x: x[out_idx], canaries)
  if isinstance(data, grain.MapDataset):
    get_row = lambda i: jax.tree.map(lambda x: x[i], in_canaries)
    in_data = grain.MapDataset.range(len(in_idx)).map(get_row)
    data = grain.MapDataset.concatenate([data] + [in_data] * repeats)
  else:
    fn = lambda a, b: np.concatenate([a] + [b] * repeats, axis=0)
    data = jax.tree.map(fn, data, in_canaries)
  return data, in_canaries, out_canaries


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class DPTrainerConfig(api.MechanismConfig):
  """General-purpose differentially private training via DP-SGD.

  Wraps ``DPTrainer`` in the ``DPMechanism`` protocol, providing calibration,
  privacy accounting, and a clean ``(rng, data)`` call signature.

  The caller is responsible for preparing ``init_params`` and ``loss_fn``. For
  Flax NNX models, this means splitting the model into trainable and frozen
  state and closing over the frozen state in the loss function. For pure JAX
  code, the params and loss function can be used directly.

  Note: Step-level metrics logged when ``log_every`` is set (such as loss,
  batch size, and gradient norms) are un-noised and not accounted for in the
  formal ``(epsilon, delta)`` privacy guarantee. Leave ``log_every=None`` when
  strict end-to-end DP accounting of all outputs is required.

  Attributes:
    init_params: Initial trainable parameter pytree.
    loss_fn: ``(params, batch, prng) -> (scalar_loss, aux_dict)`` loss function.
    iterations: Total number of training iterations.
    epochs: Expected number of times each example participates across training.
    num_bands: Number of bands in the BandMF strategy matrix.
    clipping_norm: Maximum L2 norm of per-example gradients.
    learning_rate: Learning rate for the default optimizer. To use a custom
      optimizer, call ``dataclasses.replace(mechanism, optimizer=...)`` on the
      calibrated mechanism returned by ``configure`` or ``dpsynth.calibrate``.
    microbatch_size: Physical microbatch size for per-example gradient clipping.
    minibatch_size: Optional minibatch size (or one per bucket).
    precompile: Whether the minibatched trainer AOT-compiles every known bucket
      before step 0 (requires ``minibatch_size``; without it, the default
      trainer already precompiles in the background).
    log_every: Optional step interval for logging un-noised training metrics.
    checkpoint_every: Step interval for saving mid-training Orbax checkpoints.
    canary_repeats: Held-in canary repetitions for empirical group privacy.
  """

  init_params: training.Params
  loss_fn: training.LossFn
  iterations: int
  epochs: float
  num_bands: int = 1
  clipping_norm: float = 1.0
  learning_rate: float = 1e-3
  microbatch_size: int | None = None
  minibatch_size: int | Sequence[int] | None = None
  precompile: bool = False
  log_every: int | None = None
  checkpoint_every: int = 100
  canary_repeats: int = 1

  def __post_init__(self):
    if self.log_every and self.checkpoint_every % self.log_every != 0:
      raise ValueError('checkpoint_every must be a multiple of log_every.')
    if self.canary_repeats < 1:
      raise ValueError('canary_repeats must be >= 1.')
    if self.precompile and self.minibatch_size is None:
      raise ValueError('precompile requires minibatch_size.')

  def configure(self, _=None, *, budget, delta=0.0) -> DPTrainer:
    """Returns a ``DPTrainer`` with noise calibrated to the zCDP budget.

    Uses a loose upper bound ignoring subsampling amplification:
    ``sigma = sqrt(T / (2 * budget))``. The ``dp_event`` property returns the
    full event with amplification for tight downstream accounting.

    Args:
      budget: Dummy calibration budget (roughly on a zCDP rho scale).
      delta: Unused. Accepted for interface compatibility.

    Returns:
      A new ``DPTrainer`` with calibrated ``mechanism_config.noise_multiplier``.
    """
    del delta
    rounds = math.ceil(self.iterations / self.num_bands)
    noise_multiplier = math.sqrt(rounds / (2.0 * budget))
    mechanism_config = execution_plan.BandMFConfig.default(
        num_bands=self.num_bands,
        iterations=self.iterations,
        expected_participations=self.epochs,
        l2_clip_norm=self.clipping_norm,
        rescale_to_unit_norm=True,
        noise_multiplier=noise_multiplier,
    )
    perf = execution_plan.PerformanceFlags(microbatch_size=self.microbatch_size)
    return DPTrainer(
        init_params=self.init_params,
        loss_fn=self.loss_fn,
        mechanism_config=mechanism_config,
        optimizer=_optimizers.denoised_adamw(self.learning_rate),
        performance_flags=perf,
        minibatch_size=self.minibatch_size,
        precompile=self.precompile,
        log_every=self.log_every,
        checkpoint_every=self.checkpoint_every,
        canary_repeats=self.canary_repeats,
    )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class DPTrainer(api.CalibratedMechanism):
  """Calibrated differentially private trainer via DP-SGD."""

  init_params: training.Params
  loss_fn: training.LossFn
  mechanism_config: execution_plan.ExecutionPlanConfig
  optimizer: (
      optax.GradientTransformation
      | aug_optimizers.AugmentedGradientTransformation
  )
  performance_flags: execution_plan.PerformanceFlags | None = None
  minibatch_size: int | Sequence[int] | None = None
  precompile: bool = False
  log_every: int | None = None
  checkpoint_every: int = 100
  canary_repeats: int = 1

  def __post_init__(self):
    if self.log_every and self.checkpoint_every % self.log_every != 0:
      raise ValueError('checkpoint_every must be a multiple of log_every.')
    if self.canary_repeats < 1:
      raise ValueError('canary_repeats must be >= 1.')
    if getattr(self.mechanism_config, 'noise_multiplier', 0.0) is None:
      raise ValueError('noise_multiplier is not set on mechanism_config.')
    if self.precompile and self.minibatch_size is None:
      raise ValueError('precompile requires minibatch_size.')

  @property
  def dp_event(self) -> dp_accounting.DpEvent:
    """The DpEvent characterizing the privacy cost of DP-SGD training."""
    return self.mechanism_config.make().dp_event

  def __call__(
      self,
      rng: np.random.Generator,
      data: optax.ArrayTree | grain.MapDataset,
      *,
      metrics_callback_fn: callbacks.MetricsCallbackFn | None = None,
      canaries: optax.ArrayTree | None = None,
      bucket_ids: np.typing.ArrayLike | None = None,
      bucket_fn: Callable[[typing.Any], int] | None = None,
      bucket_examples: Sequence[typing.Any] | None = None,
  ) -> TrainingResult:
    """Runs DP-SGD training on the given dataset.

    Args:
      rng: A numpy random number generator.
      data: Training dataset as either (1) an ``ArrayTree`` (e.g. dict or tuple
        of arrays) where all leaves share leading example dimension ``(N, ...)``
        or (2) a ``grain.MapDataset`` whose elements ``data[i]`` are single
        unbatched example PyTrees of shape ``(...)``. In both cases, ``loss_fn``
        always receives a batched PyTree with leading axis ``(B, ...)``.
      metrics_callback_fn: Optional ``(step, metrics) -> None`` callback invoked
        every ``log_every`` steps with scalar summary metrics. Usually used to
        write metrics to a persistent store.
      canaries: Optional batched ``ArrayTree`` of public canary candidates with
        a leading dimension of at least 2 examples (``N >= 2``) and the same
        per-example PyTree structure and leaf shapes as ``data``. Half are
        randomly assigned as held-in (appended to ``data``, potentially with
        repetition) and half as held-out for empirical privacy auditing in
        ``TrainingResult.auditor``.
      bucket_ids: Optional per-example bucket IDs (requires ``minibatch_size``),
        grouping each step's examples by bucket.
      bucket_fn: Optional per-example callable returning a bucket ID on the fly
        (requires ``minibatch_size``; mutually exclusive with ``bucket_ids``).
        Also called on held-in ``canaries``.
      bucket_examples: Optional per-bucket padding templates (one single-example
        PyTree or ``jax.ShapeDtypeStruct`` per bucket; requires
        ``minibatch_size``). With ``bucket_fn``, ``precompile`` only covers
        every bucket when these are given.

    Returns:
      A ``TrainingResult`` containing the trained parameters and optional
      canary score auditor.
    """
    canary_bucket = None
    if self.minibatch_size is None:
      if any(x is not None for x in (bucket_ids, bucket_fn, bucket_examples)):
        raise ValueError('Bucketing requires minibatch_size.')
    elif bucket_ids is not None and canaries is not None:
      if isinstance(self.minibatch_size, int):
        raise ValueError(
            'canaries with bucket_ids requires per-bucket minibatch_size.'
        )
      canary_bucket = len(self.minibatch_size) - 1
    if bucket_ids is not None:
      bucket_ids = np.asarray(bucket_ids)
    cfg = typing.cast(typing.Any, self.mechanism_config)
    d = dataclasses.asdict(cfg)
    if hasattr(cfg, 'strategy') and cfg.strategy is not None:
      d['strategy'] = [float(x) for x in cfg.strategy]
    logging.info('DPTrainer config:\n%s', json.dumps(d, indent=2))

    if jax.process_index() == 0:
      seed = _checkpoint.get_or_compute(
          'rng_seed', lambda r: r.integers(2**31), rng=rng
      )
    else:
      seed = 0  # Dummy placeholder; overwritten by broadcast_one_to_all below.
    seed = multihost_utils.broadcast_one_to_all(np.asarray(seed, np.int32))
    # Persist and broadcast seed so multi-host and resumed runs share the same
    # canary split, audit key, and pre-first-checkpoint seed.
    rng = np.random.default_rng(int(seed))

    in_canaries = out_canaries = {}
    if canaries is not None:
      data, in_canaries, out_canaries = _setup_canaries(
          data, canaries, rng, self.canary_repeats
      )
      if bucket_ids is not None and canary_bucket is not None:
        num_held_in = len(jax.tree.leaves(in_canaries)[0]) * self.canary_repeats
        bucket_ids = np.concatenate(
            [bucket_ids, np.full(num_held_in, canary_bucket)]
        )

    perf = self.performance_flags or execution_plan.PerformanceFlags()
    if self.minibatch_size is None:
      trainer = training.DPTrainer(
          config=self.mechanism_config,
          performance_flags=perf,
          loss_fn=self.loss_fn,
          optimizer=self.optimizer,
      )
      fit = trainer.fit
    else:
      trainer = experimental_training.DPTrainer(
          config=self.mechanism_config,
          performance_flags=perf,
          loss_fn=self.loss_fn,
          optimizer=self.optimizer,
          minibatch_size=self.minibatch_size,
          bucket_examples=bucket_examples,
      )
      fit = functools.partial(
          trainer.fit,
          bucket_ids=bucket_ids,
          bucket_fn=bucket_fn,
          precompile=self.precompile,
      )
    callback = callbacks.DefaultCallbackFn(
        self.log_every,
        metrics_callback_fn,
        reduce_fn=functools.partial(
            callbacks.summarize_aux,
            l2_clip_norm=_l2_clip_norm(self.mechanism_config),
        ),
    )
    # auditing below.
    init_params = jax.tree.map(jax.numpy.copy, self.init_params)
    with _checkpoint.orbax_session(
        functools.partial(trainer.init, rng=rng),
        init_params,
        checkpoint_every=self.checkpoint_every,
        # Additional callback, called on each step:
        callback=callback,
    ) as (initial_state, step_callback):
      state = fit(data, initial_state, callback=step_callback)

    # Restore init_params leaf dtypes (e.g. bfloat16) from float32 master params
    # before canary auditing and returning TrainingResult.
    params = jax.tree.map(jax.numpy.astype, state.params, state.param_dtypes)

    auditor = None
    if canaries is not None:
      auditor = training.audit(
          self.loss_fn,
          params,
          in_canaries,
          out_canaries,
          self.init_params,
          microbatch_size=perf.microbatch_size,
          prng_key=int(rng.integers(2**31)),
      )
    return TrainingResult(params=params, auditor=auditor)
