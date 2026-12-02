# Copyright 2026, The TensorFlow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Independent reference mathematics for integer mechanism calibration.

This module is *test material* for
``calibration_integer_contract_test``. It states the privacy formulas of the
mechanisms used in that test from their public contracts and provides an
exhaustive integer optimum oracle.

It deliberately does **not** import ``dp_accounting.mechanism_calibration``
or any accountant implementation. Consequently the expected integer
parameters in the tests are computed from the mechanism mathematics and an
explicit enumeration of the candidate integers -- never by reading the
root-finding result returned by the calibration implementation.

Public contracts encoded here
-----------------------------

1. Discrete Laplace mechanism (``dp_event.DiscreteLaplaceDpEvent``).

   The noise ``z`` is drawn from ``DLap(a)`` with probability mass
   function ``exp(-a|z|) * tanh(a/2)``. For an integer-valued query with
   L1 sensitivity ``s`` (the event's ``sensitivity`` field), shifting the
   query by one sensitivity unit shifts the noise distribution by ``s``, so
   the largest likelihood ratio is ``exp(a * s)``. The mechanism is
   therefore exactly ``(a * s, 0)``-differentially private, i.e.

       eps_dlap(a, s) = a * s.

   The calibrated integer parameter is the noise parameter ``a`` itself, so
   the accounted budget grows *with* the parameter.

2. Continuous Laplace mechanism (``dp_event.LaplaceDpEvent``).

   With noise multiplier ``b`` (Laplace scale divided by the L1
   sensitivity; the tests use sensitivity 1), the mechanism is the pure
   ``(1/b, 0)``-DP Laplace mechanism. Its tight ``(epsilon, delta)``
   privacy curve follows from the piecewise-linear privacy loss. For
   neighboring outputs whose true answers differ by one, the log
   likelihood ratio under the centered Laplace distribution is
   ``L(y) = (|y| - |y - 1|) / b``, which equals ``-1/b`` for ``y <= 0``,
   ``(2y - 1)/b`` for ``0 <= y <= 1`` and ``1/b`` for ``y >= 1``.
   Applying the hockey-stick formula ``delta(eps) = P(L > eps) -
   exp(eps) Q(L > eps)`` for ``-1/b < eps < 1/b`` gives

       delta_lap(eps; b) = 1 - exp((eps - 1/b) / 2),

   and inverting for the epsilon at a requested ``delta`` yields

       eps_lap(b, delta) = 1 / b + 2 * log(1 - delta).

   For ``delta = 0`` this reduces to the pure-DP value ``1/b``. The
   accounted budget shrinks *as the integer scale ``b`` grows*.

3. Additive companions built with ``dp_event_builder.DpEventBuilder``.

   Composing a fixed ``(eps_c, 0)`` mechanism (represented by
   ``dp_event.EpsilonDeltaDpEvent(epsilon=eps_c, delta=0)`` and accounted
   as a worst-case point mass at ``eps_c``) with one of the mechanisms
   above shifts its privacy-loss distribution by ``eps_c``. Thus

       eps_composed(k, delta) = eps_c + eps_mechanism(k, delta).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


class BudgetDirection(Enum):
  """How the accounted privacy budget moves as the integer parameter grows."""

  INCREASING_WITH_PARAM = 'increasing'
  DECREASING_WITH_PARAM = 'decreasing'


def discrete_laplace_epsilon(
    noise_parameter: float, sensitivity: float = 1.0
) -> float:
  """Exact epsilon of the discrete Laplace mechanism at ``delta = 0``.

  Args:
    noise_parameter: The ``a`` parameter of ``DLap(a)`` (the event's
      ``noise_parameter`` field).
    sensitivity: The L1 sensitivity (the event's ``sensitivity`` field).

  Returns:
    The exact pure-DP epsilon ``a * sensitivity``.
  """
  return float(noise_parameter) * float(sensitivity)


def laplace_epsilon_at_delta(scale: float, delta: float) -> float:
  """Tight epsilon of the unit-sensitivity Laplace mechanism at ``delta``.

  Uses the independently derived curve
  ``eps = 1/b + 2 * log(1 - delta)``.

  Args:
    scale: The Laplace scale / noise multiplier ``b`` (must be positive).
    delta: The target delta in ``[0, 1)``.

  Returns:
    The tight epsilon guaranteed by the Laplace privacy curve.

  Raises:
    ValueError: If ``scale`` is not positive or ``delta`` is out of range.
  """
  if not scale > 0:
    raise ValueError(f'Laplace scale must be positive. Got {scale}.')
  if not 0.0 <= delta < 1.0:
    raise ValueError(f'delta must be in [0, 1). Got {delta}.')
  return 1.0 / float(scale) + 2.0 * math.log1p(-float(delta))


def composed_epsilon(fixed_epsilon: float, mechanism_epsilon: float) -> float:
  """Epsilon of composing a fixed pure-DP companion with a mechanism.

  For the fixtures in the integration tests the companion is an
  ``EpsilonDeltaDpEvent(epsilon=fixed_epsilon, delta=0)``, whose privacy
  loss is a point mass at ``fixed_epsilon``; composition therefore adds
  the two epsilons exactly.
  """
  return float(fixed_epsilon) + float(mechanism_epsilon)


@dataclass(frozen=True)
class IntegerOptimum:
  """Result of an exhaustive integer optimum search.

  Attributes:
    parameter: The optimal feasible integer parameter.
    epsilon: The independently computed budget at ``parameter``.
    direction: Whether the budget increases or decreases with the param.
    candidate_range: The inclusive integer range that was enumerated.
    feasible_parameters: All integers in the range meeting the budget.
    blocking_parameter: The adjacent integer in the optimizing direction
      that violates the budget (``None`` if it lies outside the range).
    blocking_epsilon: The independently computed budget at
      ``blocking_parameter`` (``None`` if there is no blocker in range).
  """

  parameter: int
  epsilon: float
  direction: BudgetDirection
  candidate_range: tuple[int, int]
  feasible_parameters: tuple[int, ...]
  blocking_parameter: int | None
  blocking_epsilon: float | None


def best_feasible_integer(
    epsilon_at_parameter: Callable[[int], float],
    target_epsilon: float,
    direction: BudgetDirection,
    candidate_range: tuple[int, int],
    *,
    feasibility_tolerance: float = 1e-12,
) -> IntegerOptimum:
  """Finds the optimal feasible integer by exhaustive enumeration.

  This is the independent oracle used by the integration tests. It does not
  perform any root finding: every integer in ``candidate_range`` is evaluated
  with the caller-supplied closed-form privacy formula.

  For ``INCREASING_WITH_PARAM`` the optimum is the *largest* feasible
  integer (the parameter itself is the privacy knob, e.g. DLap ``a``).
  For ``DECREASING_WITH_PARAM`` the optimum is the *smallest* feasible
  integer (the parameter is a noise scale, e.g. Laplace ``b``).

  Args:
    epsilon_at_parameter: Maps an integer parameter to its independently
      computed epsilon at the target delta.
    target_epsilon: The release budget that must not be exceeded.
    direction: Monotonicity direction of the budget in the parameter.
    candidate_range: Inclusive ``(lower, upper)`` integer range to scan.
    feasibility_tolerance: Absolute slack added to the budget comparison to
      absorb floating-point round-off in the closed-form evaluation. The
      fixture margins are orders of magnitude larger than this.

  Returns:
    An ``IntegerOptimum`` describing the optimum and its blocking neighbor.

  Raises:
    ValueError: If the range is invalid or no integer in the range is
      feasible.
  """
  lower, upper = candidate_range
  if not isinstance(lower, int) or not isinstance(upper, int) or lower > upper:
    raise ValueError(
        f'candidate_range must be an inclusive integer pair with lower <= '
        f'upper. Got {candidate_range}.'
    )

  evaluated = [
      (parameter, float(epsilon_at_parameter(parameter)))
      for parameter in range(lower, upper + 1)
  ]
  feasible = tuple(
      parameter
      for parameter, epsilon in evaluated
      if epsilon <= target_epsilon + feasibility_tolerance
  )
  if not feasible:
    raise ValueError(
        f'No integer in {candidate_range} satisfies epsilon <= '
        f'{target_epsilon} according to the independent reference formula.'
    )

  if direction is BudgetDirection.INCREASING_WITH_PARAM:
    best = max(feasible)
    blocker = best + 1 if best < upper else None
  elif direction is BudgetDirection.DECREASING_WITH_PARAM:
    best = min(feasible)
    blocker = best - 1 if best > lower else None
  else:  # pragma: no cover - exhaustive enum
    raise ValueError(f'Unsupported budget direction: {direction}')

  epsilon_at_best = dict(evaluated)[best]
  if blocker is None:
    blocking_epsilon = None
  else:
    blocking_epsilon = float(epsilon_at_parameter(blocker))

  return IntegerOptimum(
      parameter=best,
      epsilon=epsilon_at_best,
      direction=direction,
      candidate_range=(lower, upper),
      feasible_parameters=feasible,
      blocking_parameter=blocker,
      blocking_epsilon=blocking_epsilon,
  )
