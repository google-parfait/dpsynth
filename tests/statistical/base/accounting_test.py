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

import math

from absl.testing import absltest
from absl.testing import parameterized
from dp_accounting import gaussian_mechanism
from dpsynth.statistical.base import accounting
import numpy as np


class BoundedRangeAccountingTest(parameterized.TestCase):
  """Tests for zCDP and GDP accounting of bounded range mechanisms."""

  @parameterized.parameters(
      (0.0, 0.0),
      (math.log(2), math.log(2) - math.log(math.log(2)) - 1.0),
      (math.log(3), math.log(3) / 2.0 + math.log(2.0 / math.log(3)) - 1.0),
  )
  def test_zcdp_bounded_range_optimal_rho_exact(self, nu, expected_rho):
    np.testing.assert_allclose(
        accounting.zcdp_bounded_range_optimal_rho(nu), expected_rho, rtol=1e-12
    )

  @parameterized.parameters(0.0, 0.01, math.log(2), 1.0, 2.0, 10.0)
  def test_zcdp_bounded_range_nu_inverts_optimal_rho(self, nu):
    rho = accounting.zcdp_bounded_range_optimal_rho(nu)
    recovered_nu = accounting.zcdp_bounded_range_nu(rho, bound="hm26")
    np.testing.assert_allclose(recovered_nu, nu, rtol=1e-9, atol=1e-12)
    if rho > 0:
      self.assertGreater(
          recovered_nu, accounting.zcdp_bounded_range_nu(rho, bound="cr21")
      )

  @parameterized.parameters(1e-16, 1e-14, 1e-10, 1e-7)
  def test_zcdp_bounded_range_nu_tiny_rho_falls_back_to_cr21(self, rho):
    self.assertEqual(
        accounting.zcdp_bounded_range_nu(rho, bound="hm26"),
        accounting.zcdp_bounded_range_nu(rho, bound="cr21"),
    )

  def test_zcdp_bounded_range_nu_invalid_bound(self):
    with self.assertRaisesRegex(ValueError, "Unsupported zCDP bound"):
      accounting.zcdp_bounded_range_nu(1.0, bound="invalid")  # pyrefly: ignore[bad-argument-type]

  @parameterized.parameters(
      (0.0, 0.0),
      # nu = 2*ln(3) => 1/(exp(nu/2) + 1) = 0.25 => mu = -2 * Phi^{-1}(0.25).
      (2.0 * math.log(3), (2.0 * 0.6744897501960817) ** 2),
      # nu = 2*ln(19) => 1/(exp(nu/2) + 1) = 0.05 => mu = -2 * Phi^{-1}(0.05).
      (2.0 * math.log(19), (2.0 * 1.6448536269514722) ** 2),
      # nu = 2*ln(39) => 1/(exp(nu/2) + 1) = 0.025 => mu = -2 * Phi^{-1}(0.025).
      (2.0 * math.log(39), (2.0 * 1.959963984540054) ** 2),
  )
  def test_gdp_bounded_range_exact(self, nu, expected_budget):
    np.testing.assert_allclose(
        accounting.gdp_budget_bounded_range(nu), expected_budget, rtol=1e-12
    )
    np.testing.assert_allclose(
        accounting.gdp_bounded_range_nu(expected_budget), nu, rtol=1e-12
    )

  @parameterized.parameters(0.01, 1.0, 2.0, 10.0)
  def test_zcdp_bounded_range_optimal_rho_is_at_most_generic_bound(self, nu):
    rho = accounting.zcdp_bounded_range_optimal_rho(nu)
    self.assertGreater(rho, 0.0)
    self.assertLessEqual(rho, nu**2 / 8)

  @parameterized.parameters(0.01, 1.0, 2.0, 10.0)
  def test_tv_matches_gdp_and_is_tighter_than_zcdp(self, nu):
    # Tight TV bound for bounded range.
    eta = np.tanh(nu / 4)
    rho = accounting.zcdp_bounded_range_optimal_rho(nu)
    mu = np.sqrt(accounting.gdp_budget_bounded_range(nu))

    delta_zcdp = accounting.zcdp_delta(rho, eps=0.0)
    delta_gdp = gaussian_mechanism.get_delta_gaussian(
        epsilon=0.0, sigma=1.0 / mu
    )

    np.testing.assert_allclose(delta_gdp, eta, rtol=1e-6)
    self.assertGreater(delta_zcdp, eta)

  @parameterized.parameters(0.01, 1.0, 2.0, 10.0)
  def test_zcdp_is_tighter_than_gdp_for_bounded_range_at_edges(self, nu):
    # The zCDP analysis of a single bounded range mechanism is tighter than the
    # GDP analysis for low delta. Use eps = 2 * nu so that both deltas are
    # small but still representable.
    eps = 2 * nu
    rho = accounting.zcdp_bounded_range_optimal_rho(nu)
    mu = np.sqrt(accounting.gdp_budget_bounded_range(nu))

    delta_zcdp = accounting.zcdp_delta(rho, eps=eps)
    delta_gdp = gaussian_mechanism.get_delta_gaussian(
        epsilon=eps, sigma=1.0 / mu
    )

    self.assertGreater(delta_zcdp, 0.0)
    self.assertLess(delta_zcdp, delta_gdp)


if __name__ == "__main__":
  absltest.main()
