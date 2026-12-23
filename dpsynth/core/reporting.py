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

"""Privacy reporting utilities for DP Synth."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import functools
import math
from typing import TYPE_CHECKING, TypeAlias, TypeVar

from absl import logging
import dp_accounting
from dpsynth.core import _calibration
import numpy as np

# Guarded by TYPE_CHECKING so jax_privacy remains an optional dependency.
if TYPE_CHECKING:
  import jax_privacy  # pylint: disable=g-import-not-at-top

FloatPair: TypeAlias = tuple[float, float]

DEFAULT_TARGET_DELTAS = (1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
DEFAULT_TARGET_EPSILONS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_TARGET_FPRS = (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
DEFAULT_AUDIT_FPRS = (0.01, 0.1)
_AUROC_EPSILON_GRID_SIZE = 200
_MAX_ENVELOPE_EPSILON = 50.0


@dataclasses.dataclass(frozen=True)
class TradeOffCurve:
  """Hypothesis testing trade-off curve (TPR vs. FPR) and optional AUROC.

  Attributes:
    points: List of ``(tpr, fpr)`` pairs evaluated at target FPRs.
    auroc: Optional area under the receiver operating characteristic curve.
  """

  points: list[FloatPair]
  auroc: float | None = None


@dataclasses.dataclass(frozen=True)
class PrivacyReport:
  """Privacy guarantees computed from a differential privacy event.

  This dataclass is intended to provide a comprehensive summary of the privacy
  guarantees of a given mechanism, rather than distilling the guarantees to a
  single (epsilon, delta) pair. This dataclass is likely to expand over time to
  include additional metrics, trade-off curves, and other information that is
  helpful to characterize the privacy properties of a mechanism.
  """

  dp_event: dp_accounting.DpEvent
  epsilon_deltas: list[FloatPair]
  delta_epsilons: list[FloatPair] | None = None
  gdp_estimate: float | None = None
  trade_off_curve: TradeOffCurve | None = None
  rdp_profile: list[FloatPair] | None = None
  notes: str | None = None
  neighboring_relation: str = 'ADD_OR_REMOVE_ONE'
  privacy_unit: str | None = None
  group_size: int = 1

  @classmethod
  def from_dp_event(
      cls,
      event: dp_accounting.DpEvent,
      *,
      target_deltas: float | Sequence[float] = DEFAULT_TARGET_DELTAS,
      target_epsilons: Sequence[float] | None = DEFAULT_TARGET_EPSILONS,
      target_false_positive_rates: Sequence[float] | None = DEFAULT_TARGET_FPRS,
      orders: Sequence[float] | None = None,
      value_discretization_interval: float | None = None,
      include_rdp_profile: bool = False,
      neighboring_relation: dp_accounting.NeighboringRelation = (
          dp_accounting.NeighboringRelation.ADD_OR_REMOVE_ONE
      ),
      privacy_unit: str | None = None,
      group_size: int = 1,
      notes: str | None = None,
  ) -> 'PrivacyReport':
    """Computes a PrivacyReport from a DpEvent.

    Evaluates privacy guarantees across multiple evaluation points taking the
    tightest (minimum) epsilon across supported accountants (PLD and RDP), as
    well as optional delta(epsilon) points and Renyi DP profile values.
    Computes the Gaussian Differential Privacy (GDP) parameter estimate,
    hypothesis testing trade-off curve (TPR vs. FPR), and a theoretical upper
    bound on AUROC.

    Example:
      >>> event = dp_accounting.GaussianDpEvent(noise_multiplier=10.0)
      >>> report = PrivacyReport.from_dp_event(
      ...     event,
      ...     notes='Column bounds were computed from raw data without DP.',
      ... )
      >>> report.notes
      'Column bounds were computed from raw data without DP.'

    Args:
      event: The DpEvent to analyze.
      target_deltas: Evaluation delta(s) for (epsilon, delta)-DP.
      target_epsilons: Optional epsilons for ``(delta, epsilon)`` profile pairs.
      target_false_positive_rates: Optional evaluation FPRs for hypothesis
        testing trade-off curve (TPR vs. FPR).
      orders: Optional Renyi differential privacy orders for RdpAccountant.
      value_discretization_interval: Optional discretization interval for
        PLDAccountant.
      include_rdp_profile: If ``True``, include ``(order, rdp)`` pairs when
        ``event`` has no nonzero approximate-DP delta.
      neighboring_relation: Neighboring relation assumed by the accountants.
      privacy_unit: Optional human-readable privacy unit label (e.g.
        ``'user'``).
      group_size: Positive bound on base units per group (lifts ``event`` if >
        1).
      notes: Optional string capturing custom notes or non-DP disclosures about
        the privacy guarantee.

    Returns:
      A PrivacyReport containing computed privacy guarantees.
    """

    if isinstance(target_deltas, (int, float)):
      target_deltas = [float(target_deltas)]

    assert all(0 < d <= 1 for d in target_deltas), 'target_deltas not in (0, 1]'

    parsed_epsilons: list[float] | None = None
    if target_epsilons is not None:
      parsed_epsilons = [float(e) for e in target_epsilons]
      assert all(e >= 0 for e in parsed_epsilons), 'target_epsilons < 0'

    if group_size < 1:
      raise ValueError(f'group_size must be >= 1, got {group_size}.')
    if group_size > 1:
      event = _calibration.with_group_size(event, group_size)

    rdp_acc = functools.partial(
        dp_accounting.rdp.RdpAccountant,
        neighboring_relation=neighboring_relation,
    )
    if orders is not None:
      rdp_acc = functools.partial(rdp_acc, orders=orders)

    pld_acc = functools.partial(
        dp_accounting.pld.PLDAccountant,
        neighboring_relation=neighboring_relation,
    )
    if value_discretization_interval is not None:
      pld_acc = functools.partial(
          pld_acc, value_discretization_interval=value_discretization_interval
      )

    rdp_accountant = _try_compose(rdp_acc, event)
    pld_accountant = _try_compose(pld_acc, event)

    rdp_epsilons = _get_epsilons_from_accountant(rdp_accountant, target_deltas)
    pld_epsilons = _get_epsilons_from_accountant(pld_accountant, target_deltas)
    best_epsilons = [min(e) for e in zip(rdp_epsilons, pld_epsilons)]
    epsilon_deltas = list(zip(best_epsilons, [float(d) for d in target_deltas]))

    delta_epsilons: list[FloatPair] | None = None
    if parsed_epsilons is not None:
      rdp_deltas = _get_deltas_from_accountant(rdp_accountant, parsed_epsilons)
      pld_deltas = _get_deltas_from_accountant(pld_accountant, parsed_epsilons)
      best_deltas = [min(d) for d in zip(rdp_deltas, pld_deltas)]
      delta_epsilons = list(zip(best_deltas, parsed_epsilons))

    gdp_estimate: float | None = None
    if pld_accountant is not None:
      try:
        gdp_estimate = float(pld_accountant.get_gdp_parameter_estimate())
      except (dp_accounting.UnsupportedEventError, NotImplementedError):
        gdp_estimate = None

    trade_off_curve = None
    if pld_accountant is not None and target_false_positive_rates is not None:
      target_fprs = [float(x) for x in target_false_positive_rates]
      assert all(0 <= f <= 1 for f in target_fprs), 'FPRs must be in [0, 1]'
      try:
        tprs = pld_accountant.get_true_positive_rates(np.asarray(target_fprs))
        tpr_list = [float(t) for t in np.atleast_1d(tprs)]
        accs = [a for a in (pld_accountant, rdp_accountant) if a is not None]
        auroc = _compute_auroc_upper_bound(accs, epsilon_deltas)
        trade_off_curve = TradeOffCurve(
            points=list(zip(tpr_list, target_fprs)),
            auroc=auroc,
        )
      except (dp_accounting.UnsupportedEventError, NotImplementedError):
        trade_off_curve = None

    rdp_profile: list[FloatPair] | None = None
    if include_rdp_profile and rdp_accountant is not None:
      if _has_approximate_delta(event):
        logging.warning('Skipping rdp_profile for event with nonzero delta.')
      else:
        rdp_profile = [
            (float(o), float(r))
            for o, r in zip(rdp_accountant.orders, rdp_accountant.rdp)
        ]

    return cls(
        dp_event=event,
        epsilon_deltas=epsilon_deltas,
        delta_epsilons=delta_epsilons,
        gdp_estimate=gdp_estimate,
        trade_off_curve=trade_off_curve,
        rdp_profile=rdp_profile,
        notes=notes,
        neighboring_relation=neighboring_relation.name,
        privacy_unit=privacy_unit,
        group_size=group_size,
    )


@dataclasses.dataclass(frozen=True)
class AuditReport:
  """Empirical privacy audit summary computed from a CanaryScoreAuditor.

  Complements ``PrivacyReport`` with an empirical measure of privacy loss,
  recording point estimates alongside two-sided bootstrap confidence bounds.

  Attributes:
    num_canaries: Tuple of ``(held_in, held_out)`` canary counts.
    confidence: Confidence level in ``(0, 1)`` for the bootstrap bounds.
    trade_off_curve: Point-estimate trade-off curve and AUROC.
    lower_bound: Lower bootstrap confidence bounds for the curve and AUROC.
    upper_bound: Upper bootstrap confidence bounds for the curve and AUROC.
    notes: Optional string capturing custom notes about the audit.
  """

  num_canaries: tuple[int, int]
  confidence: float
  trade_off_curve: TradeOffCurve
  lower_bound: TradeOffCurve
  upper_bound: TradeOffCurve
  notes: str | None = None

  @classmethod
  def from_auditor(
      cls,
      auditor: jax_privacy.auditing.CanaryScoreAuditor,
      *,
      confidence: float = 0.95,
      num_bootstrap_samples: int = 1000,
      target_false_positive_rates: Sequence[float] = DEFAULT_AUDIT_FPRS,
      seed: int | None = None,
      notes: str | None = None,
  ) -> 'AuditReport':
    """Computes an AuditReport from a CanaryScoreAuditor.

    Evaluates empirical membership inference AUROC and true positive rates at
    target false positive rates, alongside two-sided bias-corrected bootstrap
    confidence intervals.

    Example:
      >>> import jax_privacy
      >>> auditor = jax_privacy.auditing.CanaryScoreAuditor(
      ...     in_canary_scores=np.arange(100) + 9.5,
      ...     out_canary_scores=np.arange(100),
      ... )
      >>> report = AuditReport.from_auditor(auditor, seed=0)
      >>> round(report.trade_off_curve.auroc, 3)
      0.595

    Args:
      auditor: The CanaryScoreAuditor to summarize.
      confidence: Desired confidence level in ``(0, 1)`` for bootstrap bounds.
      num_bootstrap_samples: Number of bootstrap resamples per metric.
      target_false_positive_rates: Target FPRs at which to evaluate TPR.
      seed: Optional integer seed for reproducible bootstrap intervals.
      notes: Optional string capturing custom notes about the audit.

    Returns:
      An AuditReport containing empirical privacy audit metrics and intervals.
    """
    import jax_privacy  # pylint: disable=g-import-not-at-top

    if num_bootstrap_samples < 1:
      raise ValueError('num_bootstrap_samples must be positive.')

    bootstrap = jax_privacy.auditing.BootstrapParams.confidence_interval(
        num_samples=num_bootstrap_samples,
        confidence=confidence,
        seed=seed,
    )

    tprs = auditor.tpr_at_given_fpr(target_false_positive_rates)
    min_fpr = min(target_false_positive_rates, default=1.0)
    if min(auditor.num_canaries) * min_fpr < 20:
      logging.warning('Too few canaries for reliable TPR at FPR=%g.', min_fpr)

    auditor_cls = jax_privacy.auditing.CanaryScoreAuditor
    points = list(zip(tprs.tolist(), target_false_positive_rates))
    lo_points, hi_points = [], []
    for fpr in target_false_positive_rates:
      lo, hi = auditor.bootstrap(
          functools.partial(auditor_cls.tpr_at_given_fpr, fpr=fpr), bootstrap
      )
      lo_points.append((lo, fpr))
      hi_points.append((hi, fpr))

    auroc = auditor.attack_auroc()
    auroc_lo, auroc_hi = auditor.bootstrap(auditor_cls.attack_auroc, bootstrap)

    return cls(
        num_canaries=auditor.num_canaries,
        confidence=confidence,
        trade_off_curve=TradeOffCurve(points=points, auroc=auroc),
        lower_bound=TradeOffCurve(points=lo_points, auroc=auroc_lo),
        upper_bound=TradeOffCurve(points=hi_points, auroc=auroc_hi),
        notes=notes,
    )


_AccountantT = TypeVar('_AccountantT', bound=dp_accounting.PrivacyAccountant)


def _try_compose(
    make_accountant: Callable[[], _AccountantT],
    event: dp_accounting.DpEvent,
) -> _AccountantT | None:
  """Composes ``event`` into a fresh accountant, or returns ``None``."""
  try:
    return make_accountant().compose(event)
  except (dp_accounting.UnsupportedEventError, NotImplementedError):
    return None


def _get_epsilons_from_accountant(
    accountant: dp_accounting.PrivacyAccountant | None,
    target_deltas: Sequence[float],
) -> list[float]:
  """Returns epsilon values for ``target_deltas`` from a composed accountant."""
  if accountant is None:
    return [float('inf') for _ in target_deltas]
  try:
    return [float(accountant.get_epsilon(d)) for d in target_deltas]
  except (dp_accounting.UnsupportedEventError, NotImplementedError):
    return [float('inf') for _ in target_deltas]


def _get_deltas_from_accountant(
    accountant: dp_accounting.PrivacyAccountant | None,
    target_epsilons: Sequence[float],
) -> list[float]:
  """Returns delta values for ``target_epsilons`` from a composed accountant."""
  if accountant is None:
    return [1.0 for _ in target_epsilons]
  try:
    return [float(accountant.get_delta(e)) for e in target_epsilons]
  except (dp_accounting.UnsupportedEventError, NotImplementedError):
    return [1.0 for _ in target_epsilons]


def _has_approximate_delta(event: dp_accounting.DpEvent) -> bool:
  """Returns True if ``event`` contains an EpsilonDeltaDpEvent with delta>0."""
  if isinstance(event, dp_accounting.dp_event.EpsilonDeltaDpEvent):
    return event.delta > 0
  if isinstance(
      event,
      (dp_accounting.ComposedDpEvent, dp_accounting.ParallelComposedDpEvent),
  ):
    return any(_has_approximate_delta(e) for e in event.events)
  if isinstance(event, dp_accounting.SelfComposedDpEvent):
    return event.count > 0 and _has_approximate_delta(event.event)
  subevent = getattr(event, 'event', None)
  if isinstance(subevent, dp_accounting.DpEvent):
    return _has_approximate_delta(subevent)
  return False


def _integrate_lower_envelope(lines: Sequence[FloatPair]) -> float:
  """Integrates the exact lower envelope min(a * x + b) on [0, 1]."""
  # Exact piecewise-linear envelope of valid upper-bound lines avoids optimism.
  sorted_lines = sorted(lines, key=lambda pair: (-pair[0], pair[1]))
  hull_lines: list[FloatPair] = []
  hull_xs: list[float] = []

  for slope, intercept in sorted_lines:
    if hull_lines and abs(slope - hull_lines[-1][0]) <= 1e-12 * max(
        1.0, abs(hull_lines[-1][0])
    ):
      # Near-identical slope: drop to stay conservative (valid upper bound).
      continue
    while hull_lines:
      prev_slope, prev_intercept = hull_lines[-1]
      x_int = (intercept - prev_intercept) / (prev_slope - slope)
      if x_int <= hull_xs[-1]:
        hull_lines.pop()
        hull_xs.pop()
      else:
        break
    if not hull_lines:
      hull_lines.append((slope, intercept))
      hull_xs.append(0.0)
    else:
      prev_slope, prev_intercept = hull_lines[-1]
      x_int = (intercept - prev_intercept) / (prev_slope - slope)
      if x_int < 1.0:
        hull_lines.append((slope, intercept))
        hull_xs.append(x_int)

  area = 0.0
  for i, (slope, intercept) in enumerate(hull_lines):
    x0 = hull_xs[i]
    x1 = hull_xs[i + 1] if i + 1 < len(hull_xs) else 1.0
    y0 = slope * x0 + intercept
    y1 = slope * x1 + intercept
    area += 0.5 * (y0 + y1) * (x1 - x0)
  return float(min(1.0, max(0.5, area)))


def _compute_auroc_upper_bound(
    accountants: Sequence[dp_accounting.PrivacyAccountant],
    epsilon_deltas: Sequence[FloatPair],
) -> float:
  """Computes a provable theoretical AUROC upper bound from supporting lines."""
  finite_eps = [eps for eps, _ in epsilon_deltas if math.isfinite(eps)]
  max_eps = min(_MAX_ENVELOPE_EPSILON, max(10.0, max(finite_eps, default=10.0)))
  eps_grid = np.concatenate(
      ([0.0], np.geomspace(1e-3, max_eps, _AUROC_EPSILON_GRID_SIZE))
  )

  pairs: list[FloatPair] = list(epsilon_deltas)
  for eps in eps_grid:
    eps_f = float(eps)
    deltas = []
    for acc in accountants:
      try:
        deltas.append(float(acc.get_delta(eps_f)))
      except (dp_accounting.UnsupportedEventError, NotImplementedError):
        continue
    if deltas:
      pairs.append((eps_f, min(deltas)))

  lines: list[FloatPair] = [(0.0, 1.0)]
  for eps, delta in pairs:
    if not math.isfinite(eps) or eps < 0 or not 0.0 <= delta < 1.0:
      continue
    if eps <= _MAX_ENVELOPE_EPSILON:
      exp_eps = math.exp(eps)
      lines.append((exp_eps, delta))
      exp_neg_eps = math.exp(-eps)
      lines.append((exp_neg_eps, 1.0 - (1.0 - delta) * exp_neg_eps))

  return _integrate_lower_envelope(lines)
