# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contract tests for accounting sampling without replacement.

`dp_event.SampledWithoutReplacementDpEvent` documents that a fixed-size sample
is drawn uniformly without replacement from a source dataset whose size is
public information, and that the inner `DpEvent` is applied to that sample. This
is the `REPLACE_ONE` neighboring relation, so whether an accountant may use the
corresponding amplification bound is decided by the accountant's neighboring
relation alone.

These tests check, for sampling without replacement and compositions containing
it, that:
  * legal events receive the budget implied by the matching amplification
    bound, and rejected events report the actual offending sub-operation,
  * querying `supports` consumes no budget,
  * a rejected composite leaves the ledger and the privacy curves untouched and
    later legal events continue from the original spend.
"""

import math

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from dp_accounting import dp_event
from dp_accounting import privacy_accountant
from dp_accounting.pld import pld_privacy_accountant
from dp_accounting.rdp import rdp_privacy_accountant

_ADD = privacy_accountant.NeighboringRelation.ADD_OR_REMOVE_ONE
_REPLACE = privacy_accountant.NeighboringRelation.REPLACE_ONE
_SPECIAL = privacy_accountant.NeighboringRelation.REPLACE_SPECIAL
_RELATIONS = (_ADD, _REPLACE, _SPECIAL)

_ORDERS = (2.0, 8.0, 32.0)
_SOURCE_SIZE = 10000
_SAMPLE_SIZE = 100
_NOISE_MULTIPLIER = 1.0
_SAMPLING_PROBABILITY = _SAMPLE_SIZE / _SOURCE_SIZE
_TARGET_DELTAS = (1e-5, 1e-3, 1e-2)
_TARGET_EPSILONS = (0.5, 2.0, 10.0)
# A coarse discretization keeps the PLD fixtures fast; these tests compare
# relations, ledgers and curves rather than the precision of the PLD itself.
_VALUE_DISCRETIZATION_INTERVAL = 1e-2


def _gaussian(noise_multiplier=_NOISE_MULTIPLIER):
  return dp_event.GaussianDpEvent(noise_multiplier)


def _sampled_without_replacement(event=None, sample_size=_SAMPLE_SIZE):
  """Returns the sampling-without-replacement event under test."""
  if event is None:
    event = _gaussian()
  return dp_event.SampledWithoutReplacementDpEvent(
      _SOURCE_SIZE, sample_size, event
  )


def _nested_gaussian():
  return dp_event.ComposedDpEvent([
      _gaussian(1.0),
      dp_event.SelfComposedDpEvent(_gaussian(2.0), 3),
  ])


def _nested_gaussian_effective_noise_multiplier():
  return (1.0**-2 + 3 * 2.0**-2) ** -0.5


def _make_accountant(kind, relation):
  if kind == 'rdp':
    return rdp_privacy_accountant.RdpAccountant(_ORDERS, relation)
  return pld_privacy_accountant.PLDAccountant(
      neighboring_relation=relation,
      value_discretization_interval=_VALUE_DISCRETIZATION_INTERVAL,
  )


def _privacy_curve(accountant):
  return (
      tuple(accountant.get_epsilon(delta) for delta in _TARGET_DELTAS),
      tuple(accountant.get_delta(epsilon) for epsilon in _TARGET_EPSILONS),
  )


# Events spanning supported and unsupported shapes for `supports`/`compose`
# consistency checks. The name is used to build readable test identifiers.
_SUPPORT_CASES = (
    ('gaussian', dp_event.GaussianDpEvent(1.0)),
    ('non_private', dp_event.NonPrivateDpEvent()),
    ('no_op', dp_event.NoOpDpEvent()),
    ('unsupported', dp_event.UnsupportedDpEvent()),
    (
        'poisson_sampled_gaussian',
        dp_event.PoissonSampledDpEvent(0.5, dp_event.GaussianDpEvent(1.0)),
    ),
    (
        'sampled_with_replacement',
        dp_event.SampledWithReplacementDpEvent(
            _SOURCE_SIZE, _SAMPLE_SIZE, dp_event.GaussianDpEvent(1.0)
        ),
    ),
    ('sampled_without_replacement', _sampled_without_replacement()),
    (
        'sampled_without_replacement_nested',
        _sampled_without_replacement(_nested_gaussian()),
    ),
    (
        'sampled_without_replacement_bad_inner',
        _sampled_without_replacement(dp_event.LaplaceDpEvent(1.0)),
    ),
    (
        'composed_gaussian_without_replacement',
        dp_event.ComposedDpEvent([
            dp_event.GaussianDpEvent(2.0),
            _sampled_without_replacement(),
        ]),
    ),
    (
        'self_composed_without_replacement',
        dp_event.SelfComposedDpEvent(_sampled_without_replacement(), 3),
    ),
    (
        'parallel_composed_without_replacement',
        dp_event.ParallelComposedDpEvent([
            dp_event.GaussianDpEvent(0.5),
            _sampled_without_replacement(),
        ]),
    ),
    (
        'composed_gaussian_with_unsupported',
        dp_event.ComposedDpEvent([
            dp_event.GaussianDpEvent(1.0),
            dp_event.UnsupportedDpEvent(),
        ]),
    ),
)


class WithoutReplacementSupportTest(parameterized.TestCase):
  """Support decisions and the sub-operation they report."""

  def test_rdp_replace_one_supports_gaussian_subsampling(self):
    for event in (
        _sampled_without_replacement(),
        _sampled_without_replacement(_nested_gaussian()),
    ):
      accountant = _make_accountant('rdp', _REPLACE)
      self.assertTrue(accountant.supports(event))
      accountant.compose(event)
      self.assertTrue(np.all(np.isfinite(accountant.rdp)))
      self.assertTrue(np.all(accountant.rdp > 0.0))

  @parameterized.parameters(_ADD, _SPECIAL)
  def test_rdp_other_relations_reject_sampling_without_replacement(
      self, relation
  ):
    event = _sampled_without_replacement()
    accountant = _make_accountant('rdp', relation)
    self.assertFalse(accountant.supports(event))

    error = accountant._maybe_compose(event, count=1, do_compose=False)
    self.assertEqual(error.invalid_event, event)
    self.assertIn(
        'neighboring_relation must be `REPLACE_ONE`', error.error_message
    )
    self.assertIn('`SampledWithoutReplacementDpEvent`', error.error_message)

    with self.assertRaisesRegex(
        privacy_accountant.UnsupportedEventError, 'caused by subevent'
    ):
      accountant.compose(event)

  @parameterized.parameters(*_RELATIONS)
  def test_pld_rejects_sampling_without_replacement(self, relation):
    event = _sampled_without_replacement()
    accountant = _make_accountant('pld', relation)
    self.assertFalse(accountant.supports(event))

    error = accountant._maybe_compose(event, count=1, do_compose=False)
    self.assertEqual(error.invalid_event, event)
    self.assertEqual(error.error_message, 'Unsupported event.')

    with self.assertRaises(
        privacy_accountant.UnsupportedEventError
    ) as raised:
      accountant.compose(event)
    self.assertEndsWith(str(raised.exception), f'caused by subevent {event}.')

  @parameterized.parameters(
      dp_event.LaplaceDpEvent(1.0),
      dp_event.UnsupportedDpEvent(),
  )
  def test_rdp_replace_one_reports_sampling_event_for_bad_inner_event(
      self, inner_event
  ):
    event = _sampled_without_replacement(inner_event)
    accountant = _make_accountant('rdp', _REPLACE)
    self.assertFalse(accountant.supports(event))

    # The sampling event is the operation that cannot be supported, even though
    # the inner event is the reason, so the error must not blame the leaf.
    error = accountant._maybe_compose(event, count=1, do_compose=False)
    self.assertEqual(error.invalid_event, event)
    self.assertIn('must be a `GaussianDpEvent`', error.error_message)
    self.assertIn(f'Found subevent {inner_event}.', error.error_message)

  @parameterized.product(
      relation=(_ADD, _SPECIAL),
      wrap=(
          (
              'composed',
              lambda event: dp_event.ComposedDpEvent([_gaussian(2.0), event]),
          ),
          (
              'self_composed',
              lambda event: dp_event.SelfComposedDpEvent(event, 3),
          ),
          (
              'parallel',
              lambda event: dp_event.ParallelComposedDpEvent([
                  _gaussian(0.5),
                  event,
              ]),
          ),
      ),
  )
  def test_rdp_reports_sampling_event_inside_wrappers(self, relation, wrap):
    wrap_name, wrap_fn = wrap
    sampling_event = _sampled_without_replacement()
    event = wrap_fn(sampling_event)
    accountant = _make_accountant('rdp', relation)

    self.assertFalse(accountant.supports(event), msg=wrap_name)
    error = accountant._maybe_compose(event, count=1, do_compose=False)
    self.assertEqual(error.invalid_event, sampling_event, msg=wrap_name)
    with self.assertRaises(
        privacy_accountant.UnsupportedEventError
    ) as raised:
      accountant.compose(event)
    self.assertEndsWith(
        str(raised.exception),
        f'caused by subevent {sampling_event}.',
        msg=wrap_name,
    )

  @parameterized.product(
      relation=_RELATIONS,
      wrap=(
          (
              'composed',
              lambda event: dp_event.ComposedDpEvent([_gaussian(2.0), event]),
          ),
          (
              'self_composed',
              lambda event: dp_event.SelfComposedDpEvent(event, 3),
          ),
      ),
  )
  def test_pld_reports_sampling_event_inside_wrappers(self, relation, wrap):
    wrap_name, wrap_fn = wrap
    sampling_event = _sampled_without_replacement()
    event = wrap_fn(sampling_event)
    accountant = _make_accountant('pld', relation)

    self.assertFalse(accountant.supports(event), msg=wrap_name)
    error = accountant._maybe_compose(event, count=1, do_compose=False)
    self.assertEqual(error.invalid_event, sampling_event, msg=wrap_name)
    with self.assertRaises(
        privacy_accountant.UnsupportedEventError
    ) as raised:
      accountant.compose(event)
    self.assertEndsWith(
        str(raised.exception),
        f'caused by subevent {sampling_event}.',
        msg=wrap_name,
    )

  @parameterized.product(kind=('rdp', 'pld'), relation=_RELATIONS)
  def test_poisson_sampling_of_without_replacement_reports_unsupportable_event(
      self, kind, relation
  ):
    sampling_event = _sampled_without_replacement()
    event = dp_event.PoissonSampledDpEvent(0.5, sampling_event)
    accountant = _make_accountant(kind, relation)
    self.assertFalse(accountant.supports(event))

    error = accountant._maybe_compose(event, count=1, do_compose=False)
    if kind == 'pld' and relation is _ADD:
      # The PLD accountant analyzes arbitrary Poisson-sampled subevents for the
      # ADD_OR_REMOVE_ONE relation by recursion, so it surfaces the inner
      # sampling event itself.
      expected = sampling_event
    else:
      # Otherwise the Poisson sampling event itself is the unsupportable
      # operation: either its neighboring relation is wrong, or its inner event
      # is not one of the mechanisms whose amplification bound is implemented.
      expected = event
    self.assertEqual(error.invalid_event, expected)

  @parameterized.product(
      relation=_RELATIONS,
      sampling_kind=('poisson', 'without_replacement'),
  )
  def test_rdp_amplification_bound_follows_neighboring_relation(
      self, relation, sampling_kind
  ):
    if sampling_kind == 'poisson':
      event = dp_event.PoissonSampledDpEvent(0.5, _gaussian())
      # Poisson sampling is analyzed for the add/remove and replace-special
      # relations, but not for replace-one.
      expected_supported = relation is not _REPLACE
    else:
      event = _sampled_without_replacement()
      # Fixed-size sampling without replacement regards the dataset size as
      # public and is therefore analyzed only for the replace-one relation.
      expected_supported = relation is _REPLACE

    accountant = _make_accountant('rdp', relation)
    self.assertEqual(
        accountant.supports(event),
        expected_supported,
        msg=f'{sampling_kind} under {relation.name}',
    )
    if expected_supported:
      accountant.compose(event)
      self.assertTrue(np.all(np.isfinite(accountant.rdp)))
    else:
      with self.assertRaises(privacy_accountant.UnsupportedEventError):
        accountant.compose(event)

  @parameterized.parameters(*_RELATIONS)
  def test_rdp_sampling_with_replacement_is_unsupported(self, relation):
    # With-replacement sampling has no amplification bound in the RDP
    # accountant for any neighboring relation.
    event = dp_event.SampledWithReplacementDpEvent(
        _SOURCE_SIZE, _SAMPLE_SIZE, _gaussian()
    )
    accountant = _make_accountant('rdp', relation)
    self.assertFalse(accountant.supports(event))

    error = accountant._maybe_compose(event, count=1, do_compose=False)
    self.assertEqual(error.invalid_event, event)
    self.assertEqual(error.error_message, 'Unsupported event.')


class SupportMatchesCompositionTest(parameterized.TestCase):
  """`supports` is consistent with what `compose` accepts and records."""

  @parameterized.product(
      kind=('rdp', 'pld'),
      relation=_RELATIONS,
      case=_SUPPORT_CASES,
  )
  def test_supported_events_compose_and_unsupported_events_raise(
      self, kind, relation, case
  ):
    event_name, event = case
    supports = _make_accountant(kind, relation).supports(event)

    accountant = _make_accountant(kind, relation)
    if supports:
      accountant.compose(event)
      # A supported event is recorded, except for no-op events.
      if event_name != 'no_op':
        self.assertNotEqual(accountant.ledger, dp_event.NoOpDpEvent())
    else:
      with self.assertRaises(
          privacy_accountant.UnsupportedEventError,
          msg=f'{kind}/{relation.name}/{event_name}',
      ):
        accountant.compose(event)
      self.assertEqual(accountant.ledger, dp_event.NoOpDpEvent())


class WithoutReplacementBudgetTest(parameterized.TestCase):
  """Legal events receive the budget implied by the matching bound."""

  def test_rdp_applies_without_replacement_amplification_bound(self):
    accountant = _make_accountant('rdp', _REPLACE)
    accountant.compose(_sampled_without_replacement())
    expected = rdp_privacy_accountant._compute_rdp_sample_wor_gaussian(
        _SAMPLING_PROBABILITY, _NOISE_MULTIPLIER, np.array(_ORDERS)
    )
    np.testing.assert_allclose(accountant.rdp, expected)

  def test_rdp_amplification_is_stronger_than_unsampled_mechanisms(self):
    sampled = _make_accountant('rdp', _REPLACE).compose(
        _sampled_without_replacement()
    )
    unsampled_replace = _make_accountant('rdp', _REPLACE).compose(_gaussian())
    unsampled_add = _make_accountant('rdp', _ADD).compose(_gaussian())

    for delta in _TARGET_DELTAS:
      epsilon = sampled.get_epsilon(delta)
      self.assertGreater(epsilon, 0.0)
      self.assertLess(epsilon, unsampled_replace.get_epsilon(delta))
      self.assertLess(epsilon, unsampled_add.get_epsilon(delta))

  def test_rdp_zero_sample_size_is_no_op(self):
    event = _sampled_without_replacement(sample_size=0)
    accountant = _make_accountant('rdp', _REPLACE).compose(event)

    np.testing.assert_array_equal(accountant.rdp, np.zeros(len(_ORDERS)))
    for delta in _TARGET_DELTAS:
      self.assertEqual(accountant.get_epsilon(delta), 0)
    for epsilon in _TARGET_EPSILONS:
      self.assertEqual(accountant.get_delta(epsilon), 0)
    self.assertEqual(accountant.ledger, event)

  def test_rdp_spend_increases_with_sample_size(self):
    previous_rdp = None
    previous_epsilon = None
    for sample_size in (1, 10, 100, 1000, 5000):
      accountant = _make_accountant('rdp', _REPLACE).compose(
          _sampled_without_replacement(sample_size=sample_size)
      )
      if previous_rdp is not None:
        # Larger samples must never be cheaper at any RDP order.
        self.assertTrue(np.all(accountant.rdp > previous_rdp))
      previous_rdp = accountant.rdp

      # A larger sample must never reduce epsilon. At the strictest target
      # delta the bound is tight enough to be strictly increasing; coarser
      # deltas round small budgets to zero, so only monotonicity is asserted.
      current_epsilon = {
          delta: accountant.get_epsilon(delta) for delta in _TARGET_DELTAS
      }
      if previous_epsilon is not None:
        for delta in _TARGET_DELTAS:
          self.assertGreaterEqual(
              current_epsilon[delta], previous_epsilon[delta]
          )
        self.assertGreater(
            current_epsilon[_TARGET_DELTAS[0]],
            previous_epsilon[_TARGET_DELTAS[0]],
        )
      previous_epsilon = current_epsilon

  def test_rdp_nested_gaussians_use_effective_noise_multiplier(self):
    nested = _make_accountant('rdp', _REPLACE).compose(
        _sampled_without_replacement(_nested_gaussian())
    )
    effective_noise_multiplier = _nested_gaussian_effective_noise_multiplier()
    flattened = _make_accountant('rdp', _REPLACE).compose(
        _sampled_without_replacement(_gaussian(effective_noise_multiplier))
    )

    np.testing.assert_allclose(nested.rdp, flattened.rdp)
    self.assertEqual(_privacy_curve(nested), _privacy_curve(flattened))
    expected = rdp_privacy_accountant._compute_rdp_sample_wor_gaussian(
        _SAMPLING_PROBABILITY,
        effective_noise_multiplier,
        np.array(_ORDERS),
    )
    np.testing.assert_allclose(nested.rdp, expected)

  def test_rdp_count_self_composed_and_sequential_agree(self):
    event = _sampled_without_replacement()
    with_count = _make_accountant('rdp', _REPLACE).compose(event, count=2)
    with_self_composition = _make_accountant('rdp', _REPLACE).compose(
        dp_event.SelfComposedDpEvent(event, 2)
    )
    sequential = _make_accountant('rdp', _REPLACE)
    sequential.compose(event)
    sequential.compose(event)

    for accountant in (with_self_composition, sequential):
      np.testing.assert_array_equal(accountant.rdp, with_count.rdp)
      self.assertEqual(accountant.ledger, with_count.ledger)
      self.assertEqual(_privacy_curve(accountant), _privacy_curve(with_count))


class SupportDoesNotConsumeBudgetTest(parameterized.TestCase):
  """Querying supportability must not change any accounting state."""

  @parameterized.product(kind=('rdp', 'pld'), relation=_RELATIONS)
  def test_supports_leaves_ledger_and_privacy_curve_unchanged(
      self, kind, relation
  ):
    accountant = _make_accountant(kind, relation).compose(_gaussian(2.0))
    ledger = accountant.ledger
    curve = _privacy_curve(accountant)
    rdp = accountant.rdp if kind == 'rdp' else None

    probes = (
        _gaussian(),
        _sampled_without_replacement(),
        dp_event.PoissonSampledDpEvent(0.5, _sampled_without_replacement()),
        dp_event.PoissonSampledDpEvent(0.5, _gaussian()),
        dp_event.SampledWithReplacementDpEvent(
            _SOURCE_SIZE, _SAMPLE_SIZE, _gaussian()
        ),
        dp_event.UnsupportedDpEvent(),
        dp_event.NonPrivateDpEvent(),
    )
    first_pass = [accountant.supports(probe) for probe in probes]
    second_pass = [accountant.supports(probe) for probe in probes]

    self.assertEqual(first_pass, second_pass)
    self.assertEqual(accountant.ledger, ledger)
    self.assertEqual(_privacy_curve(accountant), curve)
    if kind == 'rdp':
      np.testing.assert_array_equal(accountant.rdp, rdp)
    self.assertTrue(math.isfinite(accountant.get_epsilon(_TARGET_DELTAS[0])))


class RejectedCompositeTest(parameterized.TestCase):
  """Rejections leave the ledger untouched and later events continue spend."""

  @parameterized.named_parameters(
      (
          'rdp_add',
          'rdp',
          _ADD,
          _gaussian(2.0),
          dp_event.ComposedDpEvent([
              _gaussian(1.0),
              _sampled_without_replacement(),
          ]),
          dp_event.PoissonSampledDpEvent(0.5, _gaussian(2.0)),
      ),
      (
          'rdp_replace',
          'rdp',
          _REPLACE,
          _gaussian(2.0),
          dp_event.ComposedDpEvent([
              _gaussian(1.0),
              _sampled_without_replacement(dp_event.LaplaceDpEvent(1.0)),
          ]),
          _sampled_without_replacement(),
      ),
      (
          'rdp_special',
          'rdp',
          _SPECIAL,
          _gaussian(2.0),
          dp_event.ComposedDpEvent([
              _gaussian(1.0),
              _sampled_without_replacement(),
          ]),
          dp_event.PoissonSampledDpEvent(0.5, _gaussian(2.0)),
      ),
      (
          'pld_add',
          'pld',
          _ADD,
          dp_event.EpsilonDeltaDpEvent(1.0, 1e-6),
          _sampled_without_replacement(),
          _gaussian(4.0),
      ),
      (
          'pld_replace',
          'pld',
          _REPLACE,
          _gaussian(4.0),
          dp_event.ComposedDpEvent([
              _gaussian(1.0),
              _sampled_without_replacement(),
          ]),
          _gaussian(4.0),
      ),
      (
          'pld_special',
          'pld',
          _SPECIAL,
          dp_event.EpsilonDeltaDpEvent(1.0, 1e-6),
          _sampled_without_replacement(),
          _gaussian(4.0),
      ),
  )
  def test_rejection_preserves_spending_and_resumes(
      self,
      kind,
      relation,
      prior_event,
      rejected_event,
      continuation_event,
  ):
    accountant = _make_accountant(kind, relation).compose(prior_event)
    ledger = accountant.ledger
    curve = _privacy_curve(accountant)
    rdp = accountant.rdp if kind == 'rdp' else None

    self.assertFalse(accountant.supports(rejected_event))
    error = accountant._maybe_compose(
        rejected_event, count=1, do_compose=False
    )
    self.assertIsNotNone(error)
    with self.assertRaises(
        privacy_accountant.UnsupportedEventError
    ) as raised:
      accountant.compose(rejected_event)
    self.assertEndsWith(
        str(raised.exception), f'caused by subevent {error.invalid_event}.'
    )

    # The rejected request must not be recorded nor charged.
    self.assertEqual(accountant.ledger, ledger)
    self.assertEqual(_privacy_curve(accountant), curve)
    if kind == 'rdp':
      np.testing.assert_array_equal(accountant.rdp, rdp)

    # A later legal request continues from the original spend.
    accountant.compose(continuation_event)
    expected = _make_accountant(kind, relation)
    expected.compose(prior_event)
    expected.compose(continuation_event)
    self.assertEqual(accountant.ledger, expected.ledger)
    self.assertEqual(_privacy_curve(accountant), _privacy_curve(expected))
    if kind == 'rdp':
      np.testing.assert_array_equal(accountant.rdp, expected.rdp)


if __name__ == '__main__':
  absltest.main()
