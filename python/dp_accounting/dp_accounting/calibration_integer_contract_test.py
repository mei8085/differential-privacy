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
"""End-to-end tests bridging DpEvent construction and mechanism calibration.

The tests in this file exercise the full calibration path with real building
blocks rather than fake accountants:

* Event construction: ``make_event_from_param`` builds genuine
  ``dp_event.DpEvent`` trees through ``dp_event_builder.DpEventBuilder`` --
  either a discrete Laplace event (integer privacy knob ``a``, budget grows
  with the parameter) or a continuous Laplace event (integer noise scale
  ``b``, budget shrinks with the parameter), optionally composed with a fixed
  ``EpsilonDeltaDpEvent`` companion.
* Mechanism calibration: ``mechanism_calibration.calibrate_dp_mechanism``
  runs in ``discrete=True`` mode with a fresh
  ``pld_privacy_accountant.PLDAccountant`` for every probing evaluation.

Expected parameters are fixed *before* running the calibration from the
independent closed-form privacy mathematics in
``calibration_integer_reference`` and from the hand-derived table below.
They are never copied from the root-finding result returned by the
calibration implementation.

For every case the tests protect three properties of the returned integer:

1. Feasibility: a brand-new accountant with independent state reports
   epsilon at or below the release budget.
2. Optimal tolerance: the adjacent integer that would improve the objective
   (larger privacy knob for the increasing direction; smaller noise scale
   for the decreasing direction) breaches the budget under both the
   independent formula and a fresh accountant, so the returned integer is
   the exact optimal feasible integer.
3. State isolation: every calibration probe receives its own fresh,
   empty-ledger accountant, and the release verification uses yet another
   independent accountant.

The publication-gate tests additionally show that a rejected calibration
(no bracketing interval, or a non-empty accountant) raises before any
parameter is published to the release sink.
"""

import math

from absl.testing import absltest
from absl.testing import parameterized

from dp_accounting import calibration_integer_reference as integer_reference
from dp_accounting import dp_event
from dp_accounting import dp_event_builder
from dp_accounting import mechanism_calibration
from dp_accounting.pld import pld_privacy_accountant

# Target delta used for the continuous Laplace fixtures. At this delta the
# tight Laplace curve eps = 1/b + 2 log(1-delta) sits about 2e-6 below the
# pure-DP value 1/b; fixture targets are chosen with margins orders of
# magnitude larger than the PLD discretization error of the default
# accountant (value_discretization_interval=1e-4).
LAPLACE_TARGET_DELTA = 1e-6


class RecordingAccountantFactory:
  """Factory returning a fresh PLDAccountant on every call.

  Records every created accountant and whether its ledger was empty at
  construction time, so tests can prove the calibration probes use
  independent accounting state.
  """

  def __init__(self):
    self.accountants = []
    self.fresh_ledger_at_creation = []

  def __call__(self) -> pld_privacy_accountant.PLDAccountant:
    accountant = pld_privacy_accountant.PLDAccountant()
    self.accountants.append(accountant)
    self.fresh_ledger_at_creation.append(
        isinstance(accountant.ledger, dp_event.NoOpDpEvent)
    )
    return accountant


class PublicationSlot:
  """A release sink that stores a parameter only after a successful gate."""

  def __init__(self):
    self.published = None
    self.publication_count = 0

  def publish(self, value: int) -> None:
    self.published = value
    self.publication_count += 1


def make_integer_event_factory(kind: str, fixed_epsilon: float = 0.0):
  """Builds a ``make_event_from_param`` callable for a real mechanism family.

  Args:
    kind: ``'discrete_laplace'`` for
      ``DiscreteLaplaceDpEvent(noise_parameter=k, sensitivity=1)`` (budget
      increases with integer ``k``), or ``'laplace'`` for
      ``LaplaceDpEvent(noise_multiplier=k)`` (budget decreases with integer
      ``k``).
    fixed_epsilon: If positive, a fixed ``EpsilonDeltaDpEvent`` with
      ``delta=0`` is composed first via the ``DpEventBuilder``. This models a
      companion mechanism whose budget is additive.

  Returns:
    A callable taking an integer parameter and returning a built ``DpEvent``.
  """

  def make_event(parameter) -> dp_event.DpEvent:
    parameter = int(parameter)
    builder = dp_event_builder.DpEventBuilder()
    if fixed_epsilon:
      builder.compose(
          dp_event.EpsilonDeltaDpEvent(
              epsilon=float(fixed_epsilon), delta=0.0
          )
      )
    if kind == 'discrete_laplace':
      builder.compose(
          dp_event.DiscreteLaplaceDpEvent(
              noise_parameter=float(parameter), sensitivity=1
          )
      )
    elif kind == 'laplace':
      builder.compose(
          dp_event.LaplaceDpEvent(noise_multiplier=float(parameter))
      )
    else:
      raise ValueError(f'Unknown mechanism kind: {kind!r}.')
    return builder.build()

  return make_event


def reference_epsilon(
    kind: str,
    parameter: int,
    target_delta: float,
    fixed_epsilon: float,
) -> float:
  """Independent closed-form budget for a fixture mechanism at ``parameter``."""
  if kind == 'discrete_laplace':
    mechanism_epsilon = integer_reference.discrete_laplace_epsilon(
        parameter, sensitivity=1.0
    )
  elif kind == 'laplace':
    mechanism_epsilon = integer_reference.laplace_epsilon_at_delta(
        scale=float(parameter), delta=target_delta
    )
  else:
    raise ValueError(f'Unknown mechanism kind: {kind!r}.')
  return integer_reference.composed_epsilon(fixed_epsilon, mechanism_epsilon)


def budget_direction(kind: str) -> integer_reference.BudgetDirection:
  if kind == 'discrete_laplace':
    return integer_reference.BudgetDirection.INCREASING_WITH_PARAM
  if kind == 'laplace':
    return integer_reference.BudgetDirection.DECREASING_WITH_PARAM
  raise ValueError(f'Unknown mechanism kind: {kind!r}.')


def _assert_event_carries_parameter(testcase, event, kind, parameter):
  """Asserts the constructed event tree contains the calibrated integer."""
  leaves = event.events if isinstance(event, dp_event.ComposedDpEvent) else [event]
  if kind == 'discrete_laplace':
    calibrated = [
        leaf
        for leaf in leaves
        if isinstance(leaf, dp_event.DiscreteLaplaceDpEvent)
    ]
    testcase.assertLen(calibrated, 1)
    testcase.assertEqual(calibrated[0].noise_parameter, float(parameter))
    testcase.assertEqual(calibrated[0].sensitivity, 1)
  elif kind == 'laplace':
    calibrated = [
        leaf for leaf in leaves if isinstance(leaf, dp_event.LaplaceDpEvent)
    ]
    testcase.assertLen(calibrated, 1)
    testcase.assertEqual(calibrated[0].noise_multiplier, float(parameter))
  else:  # pragma: no cover - guarded by dispatch above
    raise ValueError(f'Unknown mechanism kind: {kind!r}.')


def verify_integer_calibration(
    testcase,
    *,
    kind: str,
    target_epsilon: float,
    target_delta: float,
    fixed_epsilon: float,
    expected_parameter: int,
    bracket_interval: mechanism_calibration.BracketInterval,
    oracle_range: tuple[int, int],
):
  """Runs one end-to-end integer calibration and asserts the full contract.

  The expected parameter is supplied by the caller from the hand-derived
  fixture table; it is cross-checked against the independent enumeration
  oracle and against fresh-accountant feasibility/optimality checks.

  Returns:
    The ``(returned_value, recording_factory)`` pair.
  """
  make_event = make_integer_event_factory(kind, fixed_epsilon)
  factory = RecordingAccountantFactory()

  value = mechanism_calibration.calibrate_dp_mechanism(
      make_fresh_accountant=factory,
      make_event_from_param=make_event,
      target_epsilon=target_epsilon,
      target_delta=target_delta,
      bracket_interval=bracket_interval,
      discrete=True,
  )

  # The discrete contract returns a genuine integer.
  testcase.assertIsInstance(value, int)

  # The hand-derived expectation must equal the calibration result. This
  # expectation was fixed from the public formulas, not from this call.
  testcase.assertEqual(
      value,
      expected_parameter,
      msg=(
          f'Calibration returned {value!r} for kind={kind}, '
          f'target_epsilon={target_epsilon}, target_delta={target_delta}, '
          f'fixed_epsilon={fixed_epsilon}; expected '
          f'{expected_parameter} from the independent reference math.'
      ),
  )

  # Cross-check the hand expectation with exhaustive enumeration of the
  # independent closed-form budget over the candidate integer range.
  optimum = integer_reference.best_feasible_integer(
      epsilon_at_parameter=lambda k: reference_epsilon(
          kind, k, target_delta, fixed_epsilon
      ),
      target_epsilon=target_epsilon,
      direction=budget_direction(kind),
      candidate_range=oracle_range,
  )
  testcase.assertEqual(optimum.parameter, expected_parameter)
  testcase.assertEqual(optimum.parameter, value)

  # Feasibility against the actual release accounting stack, evaluated on a
  # brand-new accountant that shares no state with any calibration probe.
  verifier = pld_privacy_accountant.PLDAccountant()
  verified_epsilon = verifier.compose(make_event(value)).get_epsilon(
      target_delta
  )
  testcase.assertLessEqual(
      verified_epsilon,
      target_epsilon,
      msg=(
          f'Returned integer {value} exceeds the release budget: '
          f'accounted epsilon={verified_epsilon!r} > target='
          f'{target_epsilon!r} (delta={target_delta}).'
      ),
  )
  # The independent formula independently confirms feasibility.
  testcase.assertLessEqual(
      reference_epsilon(kind, value, target_delta, fixed_epsilon),
      target_epsilon + 1e-12,
  )

  # Optimality / optimal tolerance: the adjacent integer in the improving
  # direction must be infeasible, under both the real accountant and the
  # independent formula. The returned integer is therefore the exact
  # optimal feasible integer (distance zero in integer parameter space,
  # inside the discrete tolerance contract of 1.0).
  if budget_direction(kind) is (
      integer_reference.BudgetDirection.INCREASING_WITH_PARAM
  ):
    better_parameter = value + 1
  else:
    better_parameter = value - 1

  better_verifier = pld_privacy_accountant.PLDAccountant()
  better_epsilon = better_verifier.compose(
      make_event(better_parameter)
  ).get_epsilon(target_delta)
  testcase.assertGreater(
      better_epsilon,
      target_epsilon,
      msg=(
          f'Adjacent better integer {better_parameter} is unexpectedly '
          f'feasible: accounted epsilon={better_epsilon!r} <= target='
          f'{target_epsilon!r}; returned {value} is not the optimal '
          f'{"largest" if kind == "discrete_laplace" else "smallest"} '
          f'feasible integer.'
      ),
  )
  testcase.assertGreater(
      reference_epsilon(
          kind, better_parameter, target_delta, fixed_epsilon
      ),
      target_epsilon,
  )

  # The calibration really constructed the expected event from the integer.
  _assert_event_carries_parameter(testcase, make_event(value), kind, value)

  # Every probe evaluation used a distinct accountant with an empty ledger
  # at creation; the factory never reused accounting state across probes.
  testcase.assertGreaterEqual(len(factory.accountants), 2)
  testcase.assertLen(
      set(factory.accountants), len(factory.accountants),
      msg='Calibration reused an accountant instance across probes.',
  )
  testcase.assertTrue(
      all(factory.fresh_ledger_at_creation),
      msg='A probe accountant was created with a non-empty ledger.',
  )

  return value, factory


def publish_verified_parameter(
    slot: PublicationSlot,
    *,
    make_event,
    make_fresh_accountant,
    target_epsilon: float,
    target_delta: float,
    bracket_interval: mechanism_calibration.BracketInterval,
    discrete: bool,
) -> int:
  """Calibrates and only publishes after an independent release gate.

  Any exception from calibration propagates before ``slot.publish`` is
  called, so a rejected calibration leaves no publishable parameter.
  """
  value = mechanism_calibration.calibrate_dp_mechanism(
      make_fresh_accountant=make_fresh_accountant,
      make_event_from_param=make_event,
      target_epsilon=target_epsilon,
      target_delta=target_delta,
      bracket_interval=bracket_interval,
      discrete=discrete,
  )
  # Independent release gate on fresh accounting state.
  verifier = pld_privacy_accountant.PLDAccountant()
  epsilon = verifier.compose(make_event(value)).get_epsilon(target_delta)
  if epsilon > target_epsilon:
    raise AssertionError(
        f'Calibrated parameter {value} failed the release gate: '
        f'epsilon={epsilon!r} > target={target_epsilon!r}.'
    )
  slot.publish(value)
  return value


# Hand-derived fixture table. Columns:
#   (case name, kind, target_epsilon, target_delta, fixed_companion_epsilon,
#    expected optimal integer, bracket lower, bracket upper)
#
# For discrete Laplace eps(k) = k (delta=0), so the optimal integer is the
# largest k with k <= target. Rows whose name mentions ``round_trap`` choose
# a target whose continuous root has a nearest integer on the infeasible
# side; a root-finding result rounded naively would violate the budget, while
# the contract-correct feasible optimum is the listed expected integer.
#
# For continuous Laplace at delta=1e-6, eps(k) = 1/k + 2 log(1-delta), so
# the optimal integer is the smallest k with that value <= target. Targets
# are separated from the integer decision boundaries by margins far larger
# than the default PLD discretization error (~1e-4).
INTEGER_CONTRACT_CASES = [
    # --- Increasing direction: DiscreteLaplace noise parameter a = k ---
    ('dlap_eps_1_exact_lower_endpoint', 'discrete_laplace',
     1.0, 0.0, 0.0, 1, 1, 16),
    ('dlap_target_1_7', 'discrete_laplace',
     1.7, 0.0, 0.0, 1, 1, 16),
    ('dlap_eps_2_exact', 'discrete_laplace',
     2.0, 0.0, 0.0, 2, 1, 16),
    ('dlap_target_2_3', 'discrete_laplace',
     2.3, 0.0, 0.0, 2, 1, 16),
    ('dlap_target_2_6_naive_round_infeasible', 'discrete_laplace',
     2.6, 0.0, 0.0, 2, 1, 16),
    ('dlap_eps_3_exact', 'discrete_laplace',
     3.0, 0.0, 0.0, 3, 1, 16),
    ('dlap_target_3_9_naive_round_infeasible', 'discrete_laplace',
     3.9, 0.0, 0.0, 3, 1, 16),
    ('dlap_eps_4_exact', 'discrete_laplace',
     4.0, 0.0, 0.0, 4, 1, 16),
    ('dlap_target_4_7', 'discrete_laplace',
     4.7, 0.0, 0.0, 4, 1, 16),
    # --- Increasing direction through DpEventBuilder with a fixed companion:
    # eps_total(k) = 1.0 + k. The E=4.5 row has continuous root k=3.5,
    # whose banker's rounding gives 4 (infeasible; eps_total(4)=5).
    ('dlap_companion_eps_1_target_2_5', 'discrete_laplace',
     2.5, 0.0, 1.0, 1, 1, 12),
    ('dlap_companion_eps_1_target_3_5', 'discrete_laplace',
     3.5, 0.0, 1.0, 2, 1, 12),
    ('dlap_companion_eps_1_target_4_5_half_root_trap', 'discrete_laplace',
     4.5, 0.0, 1.0, 3, 1, 12),
    ('dlap_companion_eps_1_target_5_exact', 'discrete_laplace',
     5.0, 0.0, 1.0, 4, 1, 12),
    ('dlap_companion_eps_1_target_5_6', 'discrete_laplace',
     5.6, 0.0, 1.0, 4, 1, 12),
    # eps_total(k) = 0.5 + k.
    ('dlap_companion_eps_0_5_target_2_2', 'discrete_laplace',
     2.2, 0.0, 0.5, 1, 1, 12),
    ('dlap_companion_eps_0_5_target_2_7', 'discrete_laplace',
     2.7, 0.0, 0.5, 2, 1, 12),
    ('dlap_companion_eps_0_5_target_3_2', 'discrete_laplace',
     3.2, 0.0, 0.5, 2, 1, 12),
    ('dlap_companion_eps_0_5_target_3_5_exact', 'discrete_laplace',
     3.5, 0.0, 0.5, 3, 1, 12),
    # --- Decreasing direction: Laplace scale b = k at delta = 1e-6 ---
    ('lap_scale_target_0_45', 'laplace',
     0.45, LAPLACE_TARGET_DELTA, 0.0, 3, 1, 20),
    ('lap_scale_target_0_4_half_root_round_trap', 'laplace',
     0.40, LAPLACE_TARGET_DELTA, 0.0, 3, 1, 20),
    ('lap_scale_target_0_35', 'laplace',
     0.35, LAPLACE_TARGET_DELTA, 0.0, 3, 1, 20),
    ('lap_scale_target_0_30', 'laplace',
     0.30, LAPLACE_TARGET_DELTA, 0.0, 4, 1, 20),
    ('lap_scale_target_0_26', 'laplace',
     0.26, LAPLACE_TARGET_DELTA, 0.0, 4, 1, 20),
    ('lap_scale_target_0_22', 'laplace',
     0.22, LAPLACE_TARGET_DELTA, 0.0, 5, 1, 20),
    ('lap_scale_target_0_15', 'laplace',
     0.15, LAPLACE_TARGET_DELTA, 0.0, 7, 1, 20),
    ('lap_scale_target_0_12', 'laplace',
     0.12, LAPLACE_TARGET_DELTA, 0.0, 9, 1, 20),
    # --- Decreasing direction with a fixed additive companion:
    # eps_total(k) = 0.25 + 1/k + 2 log(1-delta).
    ('lap_companion_eps_0_25_target_0_9', 'laplace',
     0.9, LAPLACE_TARGET_DELTA, 0.25, 2, 1, 20),
    ('lap_companion_eps_0_25_target_0_8', 'laplace',
     0.8, LAPLACE_TARGET_DELTA, 0.25, 2, 1, 20),
    ('lap_companion_eps_0_25_target_0_7', 'laplace',
     0.7, LAPLACE_TARGET_DELTA, 0.25, 3, 1, 20),
]


class IntegerMechanismCalibrationContractTest(parameterized.TestCase):
  """End-to-end contract tests for integer calibration with real events."""

  @parameterized.named_parameters(
      *[
          (
              case_name,
              kind,
              target_epsilon,
              target_delta,
              fixed_epsilon,
              expected_parameter,
              bracket_lower,
              bracket_upper,
          )
          for (
              case_name,
              kind,
              target_epsilon,
              target_delta,
              fixed_epsilon,
              expected_parameter,
              bracket_lower,
              bracket_upper,
          ) in INTEGER_CONTRACT_CASES
      ]
  )
  def test_integer_calibration_feasible_and_optimal(
      self,
      kind,
      target_epsilon,
      target_delta,
      fixed_epsilon,
      expected_parameter,
      bracket_lower,
      bracket_upper,
  ):
    verify_integer_calibration(
        self,
        kind=kind,
        target_epsilon=target_epsilon,
        target_delta=target_delta,
        fixed_epsilon=fixed_epsilon,
        expected_parameter=expected_parameter,
        bracket_interval=mechanism_calibration.ExplicitBracketInterval(
            bracket_lower, bracket_upper
        ),
        oracle_range=(bracket_lower, bracket_upper),
    )

  def test_lower_endpoint_and_guess_bracket_with_real_events(self):
    # The public bracket-search contract: LowerEndpointAndGuess(1, 2) for
    # the discrete Laplace fixture at target 2.7 expands once upward to
    # find the sign change between k=2 (eps=2 < 2.7) and k=3 (eps=3 > 2.7).
    verify_integer_calibration(
        self,
        kind='discrete_laplace',
        target_epsilon=2.7,
        target_delta=0.0,
        fixed_epsilon=0.0,
        expected_parameter=2,
        bracket_interval=mechanism_calibration.LowerEndpointAndGuess(
            lower_endpoint=1.0, initial_guess=2.0
        ),
        oracle_range=(1, 16),
    )


class AccountingStateIsolationTest(absltest.TestCase):
  """Probing and verification use independent accounting state."""

  def test_probes_and_final_verification_use_distinct_accountants(self):
    make_event = make_integer_event_factory('discrete_laplace')
    factory = RecordingAccountantFactory()

    value = mechanism_calibration.calibrate_dp_mechanism(
        make_fresh_accountant=factory,
        make_event_from_param=make_event,
        target_epsilon=2.6,
        target_delta=0.0,
        bracket_interval=mechanism_calibration.ExplicitBracketInterval(1, 16),
        discrete=True,
    )

    self.assertEqual(value, 2)
    # The bracket/root search performed multiple independent probes.
    self.assertGreaterEqual(len(factory.accountants), 3)
    # Every probe got a distinct accountant instance.
    self.assertLen(
        {id(accountant) for accountant in factory.accountants},
        len(factory.accountants),
    )
    self.assertTrue(all(factory.fresh_ledger_at_creation))

    # The release verification uses a separate accountant constructed after
    # calibration; it is not one of the probing accountants.
    verifier = pld_privacy_accountant.PLDAccountant()
    self.assertNotIn(verifier, factory.accountants)
    verified_epsilon = verifier.compose(make_event(value)).get_epsilon(0.0)
    self.assertLessEqual(verified_epsilon, 2.6)

  def test_factory_returning_shared_accountant_is_rejected(self):
    # A factory that hands out the same accountant for every probe violates
    # the fresh-ledger contract: the second probe sees a non-NoOp ledger and
    # calibration refuses to continue.
    shared_accountant = pld_privacy_accountant.PLDAccountant()

    def shared_factory():
      return shared_accountant

    make_event = make_integer_event_factory('discrete_laplace')
    with self.assertRaises(
        mechanism_calibration.NonEmptyAccountantError
    ):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=shared_factory,
          make_event_from_param=make_event,
          target_epsilon=2.6,
          target_delta=0.0,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(1, 16),
          discrete=True,
      )


class RejectedCalibrationPublicationTest(absltest.TestCase):
  """A rejected calibration must not leave a publishable parameter."""

  def setUp(self):
    super().setUp()
    self.slot = PublicationSlot()

  def test_unbracketed_calibration_publishes_nothing(self):
    make_event = make_integer_event_factory('discrete_laplace')
    with self.assertRaisesRegex(ValueError, 'did not bracket a solution'):
      publish_verified_parameter(
          self.slot,
          make_event=make_event,
          make_fresh_accountant=lambda: pld_privacy_accountant.PLDAccountant(),
          target_epsilon=2.7,
          target_delta=0.0,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(10, 20),
          discrete=True,
      )
    self.assertIsNone(self.slot.published)
    self.assertEqual(self.slot.publication_count, 0)

  def test_nonempty_accountant_rejection_publishes_nothing(self):
    make_event = make_integer_event_factory('discrete_laplace')

    def dirty_factory():
      accountant = pld_privacy_accountant.PLDAccountant()
      accountant.compose(make_event(1))
      return accountant

    with self.assertRaises(mechanism_calibration.NonEmptyAccountantError):
      publish_verified_parameter(
          self.slot,
          make_event=make_event,
          make_fresh_accountant=dirty_factory,
          target_epsilon=2.7,
          target_delta=0.0,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(1, 16),
          discrete=True,
      )
    self.assertIsNone(self.slot.published)
    self.assertEqual(self.slot.publication_count, 0)

  def test_successful_calibration_publishes_verified_integer(self):
    make_event = make_integer_event_factory('discrete_laplace')
    published = publish_verified_parameter(
        self.slot,
        make_event=make_event,
        make_fresh_accountant=lambda: pld_privacy_accountant.PLDAccountant(),
        target_epsilon=2.6,
        target_delta=0.0,
        bracket_interval=mechanism_calibration.ExplicitBracketInterval(1, 16),
        discrete=True,
    )
    self.assertEqual(published, 2)
    self.assertIsInstance(published, int)
    self.assertEqual(self.slot.published, 2)
    self.assertEqual(self.slot.publication_count, 1)


class IndependentReferenceMathTest(absltest.TestCase):
  """Guards the small independent math material itself."""

  def test_discrete_laplace_formula(self):
    self.assertEqual(
        integer_reference.discrete_laplace_epsilon(1.0), 1.0
    )
    self.assertEqual(
        integer_reference.discrete_laplace_epsilon(2.0, sensitivity=1.0), 2.0
    )
    self.assertEqual(
        integer_reference.discrete_laplace_epsilon(2.0, sensitivity=3.0), 6.0
    )
    self.assertEqual(
        integer_reference.discrete_laplace_epsilon(1.5, sensitivity=2.0), 3.0
    )

  def test_laplace_curve_formula(self):
    self.assertAlmostEqual(
        integer_reference.laplace_epsilon_at_delta(1.0, 0.0), 1.0, places=15
    )
    self.assertAlmostEqual(
        integer_reference.laplace_epsilon_at_delta(2.0, 1e-6),
        0.5 + 2.0 * math.log1p(-1e-6),
        places=15,
    )
    # Positive delta trades a little epsilon away from the pure-DP value.
    self.assertLess(
        integer_reference.laplace_epsilon_at_delta(3.0, 1e-6), 1.0 / 3.0
    )
    with self.assertRaises(ValueError):
      integer_reference.laplace_epsilon_at_delta(0.0, 0.0)
    with self.assertRaises(ValueError):
      integer_reference.laplace_epsilon_at_delta(2.0, 1.0)

  def test_exhaustive_oracle_handles_both_directions(self):
    increasing = integer_reference.best_feasible_integer(
        epsilon_at_parameter=lambda k: float(k),
        target_epsilon=2.7,
        direction=integer_reference.BudgetDirection.INCREASING_WITH_PARAM,
        candidate_range=(1, 16),
    )
    self.assertEqual(increasing.parameter, 2)
    self.assertEqual(increasing.blocking_parameter, 3)
    self.assertEqual(increasing.blocking_epsilon, 3.0)
    self.assertEqual(increasing.feasible_parameters, (1, 2))

    decreasing = integer_reference.best_feasible_integer(
        epsilon_at_parameter=lambda k: 1.0 / k,
        target_epsilon=0.35,
        direction=integer_reference.BudgetDirection.DECREASING_WITH_PARAM,
        candidate_range=(1, 20),
    )
    self.assertEqual(decreasing.parameter, 3)
    self.assertEqual(decreasing.blocking_parameter, 2)
    self.assertAlmostEqual(decreasing.blocking_epsilon, 0.5, places=15)
    self.assertIn(3, decreasing.feasible_parameters)
    self.assertNotIn(2, decreasing.feasible_parameters)

  def test_oracle_raises_when_no_integer_is_feasible(self):
    with self.assertRaisesRegex(ValueError, 'No integer'):
      integer_reference.best_feasible_integer(
          epsilon_at_parameter=lambda k: 100.0 * k,
          target_epsilon=1.0,
          direction=integer_reference.BudgetDirection.INCREASING_WITH_PARAM,
          candidate_range=(1, 5),
      )


if __name__ == '__main__':
  absltest.main()
