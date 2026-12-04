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

from absl.testing import absltest
import dp_accounting
import dpsynth
from dpsynth.statistical.base import aim
from dpsynth.statistical.base import common
import mbi
import numpy as np


def _make_correlated_dataset(rng, n=1000):
  domain = mbi.Domain(("a", "b", "c"), (3, 3, 3))
  a = rng.integers(0, 3, size=n)
  b = np.where(rng.random(n) < 0.75, a, rng.integers(0, 3, size=n))
  c = (a + b + rng.integers(0, 2, size=n)) % 3
  return mbi.Dataset({"a": a, "b": b, "c": c}, domain)


def _normalized_l1(data, model, clique):
  expected = data.project(clique).datavector()
  actual = model.project(clique).datavector()
  expected /= expected.sum()
  actual /= actual.sum()
  return np.abs(expected - actual).sum() / 2.0


def _correlated_workload_mechanism_baseline_errors(
    config, baseline_config, workload, budget=5.0
):
  rng = np.random.default_rng(0)
  data = _make_correlated_dataset(rng)

  mechanism_result = config.configure(budget=budget)(rng, data)
  baseline_result = baseline_config.configure(budget=budget)(rng, data)

  mechanism_error = np.mean([
      _normalized_l1(data, mechanism_result.model, clique)
      for clique in workload
  ])
  baseline_error = np.mean([
      _normalized_l1(data, baseline_result.model, clique) for clique in workload
  ])
  return mechanism_error, baseline_error


class AIMTest(absltest.TestCase):

  def test_fits_one_way_marginals_with_aim(self):
    data = mbi.Dataset.synthetic(mbi.Domain(("a", "b", "c"), (3, 4, 5)), N=1000)
    workload = [("a",), ("b",), ("c",)]
    config = dpsynth.AIMConfig(workload=workload, max_rounds=4, pgm_iters=500)

    calibrated = config.configure(budget=10000)
    result = calibrated(np.random.default_rng(0), data)

    self.assertIsInstance(result, common.DiscreteMechanismResult)
    self.assertNotEmpty(result.measurements)
    for col in data.domain:
      expected = data.project([col]).datavector()
      actual = result.model.project([col]).datavector()
      np.testing.assert_allclose(actual, expected, atol=1)

  def test_default_configuration_values(self):
    config = dpsynth.AIMConfig()
    self.assertEqual(config.pgm_iters, 1000)
    self.assertEqual(config.budget_type, "zcdp")

  def test_fits_one_way_marginals_with_aim_native_gdp(self):
    data = mbi.Dataset.synthetic(mbi.Domain(["a", "b", "c"], [3, 4, 5]), N=1000)
    workload = [("a",), ("b",), ("c",)]
    config = aim.AIMConfig(
        workload=workload, max_rounds=4, pgm_iters=500, budget_type="gdp"
    )

    calibrated = config.configure(budget=10000)
    self.assertEqual(calibrated.budget_type, "gdp")
    self.assertEqual(calibrated.privacy_budget, 20000)
    self.assertIsInstance(calibrated.dp_event, dp_accounting.GaussianDpEvent)

    result = calibrated(np.random.default_rng(0), data)
    self.assertIsInstance(result, common.DiscreteMechanismResult)
    self.assertNotEmpty(result.measurements)
    for col in data.domain:
      expected = data.project([col]).datavector()
      actual = result.model.project([col]).datavector()
      np.testing.assert_allclose(actual, expected, atol=1)

  def test_dp_event_types(self):
    config_zcdp = aim.AIMConfig(budget_type="zcdp")
    calibrated_zcdp = config_zcdp.configure(budget=1.0)
    self.assertIsInstance(calibrated_zcdp.dp_event, dp_accounting.ZCDpEvent)

    config_gdp = aim.AIMConfig(budget_type="gdp")
    calibrated_gdp = config_gdp.configure(budget=1.0)
    self.assertIsInstance(
        calibrated_gdp.dp_event, dp_accounting.GaussianDpEvent
    )

  def test_calibrate_with_gdp_budget_type(self):
    domain = mbi.Domain(["a", "b", "c"], [3, 4, 5])
    workload = [("a",), ("b",), ("c",)]
    config = aim.AIMConfig(
        workload=workload, max_rounds=4, pgm_iters=500, budget_type="gdp"
    )
    calibrated = config.calibrate(domain, epsilon=1.0, delta=1e-5)
    self.assertEqual(calibrated.budget_type, "gdp")
    self.assertGreater(calibrated.privacy_budget, 0)
    self.assertIsInstance(calibrated.dp_event, dp_accounting.GaussianDpEvent)

  def test_workload_degree(self):
    domain = mbi.Domain(("a", "b", "c"), (3, 3, 3))
    config = dpsynth.AIMConfig(degree=2)
    self.assertCountEqual(
        config.supporting_cliques(domain),
        [("a", "b"), ("a", "c"), ("b", "c")],
    )

  def test_call_with_constraints_raises(self):
    domain = mbi.Domain(("a", "b"), (2, 2))
    constraint = mbi.Constraint(domain, np.array([[1, 0], [0, 1]]))
    calibrated = dpsynth.AIMConfig().configure(budget=1.0)
    data = mbi.Dataset.synthetic(domain, N=10)
    with self.assertRaisesRegex(ValueError, "AIM does not support constraints"):
      calibrated(np.random.default_rng(0), data, constraints=[constraint])


if __name__ == "__main__":
  absltest.main()
