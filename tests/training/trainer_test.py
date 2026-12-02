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


import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import dp_accounting
import dpsynth
from dpsynth import training as dp_trainer
from dpsynth.training import _callbacks
from dpsynth.training import _trainer
from flax import nnx
import grain.python as grain
import jax
import jax.numpy as jnp
import jax_privacy
import numpy as np
import optax


def _dummy_params_and_loss():
  """Creates a trivial pytree and loss function for testing."""
  params = {'w': jnp.ones((4, 4))}

  def loss_fn(params, batch, prng):
    del prng
    return jnp.sum(params['w'] * batch['x']), ()

  return params, loss_fn


def _quadratic_loss(params, batch, prng):
  del prng
  return 0.5 * jnp.sum((params['w'] - batch['x']) ** 2), ()


def _fraction_clipped_data():
  """Returns 4 examples whose gradient norms at params=0 are [0.2, 0.5, 3, 3]."""
  return {
      'x': jnp.array(
          [[0.2, 0.0], [0.0, 0.5], [3.0, 0.0], [0.0, 3.0]], dtype=jnp.float32
      )
  }


class DPTrainerTest(parameterized.TestCase):

  @property
  def dpsgd_config(self):
    return jax_privacy.execution_plan.BandMFConfig.default(
        iterations=100,
        expected_participations=4,
        num_bands=1,
        l2_clip_norm=1,
    )

  def test_default_creates_valid_config(self):
    params, loss_fn = _dummy_params_and_loss()
    config = dp_trainer.DPTrainerConfig(
        init_params=params,
        loss_fn=loss_fn,
        iterations=100,
        epochs=4,
    )
    self.assertEqual(config.iterations, 100)
    self.assertEqual(config.epochs, 4)
    self.assertEqual(config.learning_rate, 1e-3)
    with self.assertRaises(ValueError):
      dataclasses.replace(config, log_every=3, checkpoint_every=10)
    with self.assertRaises(ValueError):
      dataclasses.replace(config, canary_repeats=0)

  def test_calibrate_sets_noise_multiplier(self):
    params, loss_fn = _dummy_params_and_loss()
    trainer = dp_trainer.DPTrainerConfig(
        init_params=params,
        loss_fn=loss_fn,
        iterations=100,
        epochs=4,
        microbatch_size=2,
    ).configure(budget=0.5)
    # Single band: sigma = sqrt(T / (2 * rho)) = 10.
    sigma = trainer.mechanism_config.noise_multiplier
    self.assertAlmostEqual(sigma, 10.0)
    self.assertEqual(trainer.performance_flags.microbatch_size, 2)
    self.assertIsNotNone(trainer.dp_event)
    with self.assertRaises(ValueError):
      dataclasses.replace(trainer, log_every=3, checkpoint_every=10)
    with self.assertRaises(ValueError):
      dataclasses.replace(trainer, canary_repeats=0)
    with self.assertRaisesRegex(ValueError, 'noise_multiplier is not set'):
      dataclasses.replace(trainer, mechanism_config=self.dpsgd_config)

  def test_nnx_split_merge_round_trip(self):
    """Demonstrates the NNX split/merge pattern for LoRA fine-tuning."""
    base = nnx.Linear(4, 4, rngs=nnx.Rngs(0))
    lora_model = nnx.LoRA(4, 2, 4, base_module=base, rngs=nnx.Rngs(0))

    graphdef, trainable, frozen = nnx.split(lora_model, nnx.LoRAParam, ...)

    def loss_fn(params, batch, prng):
      del prng
      model = nnx.merge(graphdef, params, frozen)
      x = batch['x']
      return jnp.mean(model(x) ** 2), ()

    trainer = dp_trainer.DPTrainerConfig(
        init_params=trainable,
        loss_fn=loss_fn,
        iterations=5,
        epochs=5,
        learning_rate=1e-4,
    ).configure(budget=1.0)

    train_state = trainer(
        rng=np.random.default_rng(42), data={'x': jnp.ones((10, 4, 4))}
    )
    self.assertIsNotNone(train_state)

  def test_non_private_config(self):
    params, loss_fn = _dummy_params_and_loss()
    non_private_config = jax_privacy.execution_plan.NonPrivateConfig(
        iterations=5,
        batch_size=2,
    )
    trainer = dp_trainer.DPTrainer(
        init_params=params,
        loss_fn=loss_fn,
        mechanism_config=non_private_config,
        optimizer=optax.adamw(1e-3),
    )

    self.assertIsInstance(trainer.dp_event, dp_accounting.NonPrivateDpEvent)
    train_state = trainer(
        rng=np.random.default_rng(42), data={'x': jnp.ones((10, 4, 4))}
    )
    self.assertIsNotNone(train_state)

  def test_map_dataset(self):
    params, loss_fn = _dummy_params_and_loss()
    non_private_config = jax_privacy.execution_plan.NonPrivateConfig(
        iterations=3,
        batch_size=2,
    )
    trainer = dp_trainer.DPTrainer(
        init_params=params,
        loss_fn=loss_fn,
        mechanism_config=non_private_config,
        optimizer=optax.adamw(1e-3),
    )

    data = grain.MapDataset.source([{'x': np.ones((4, 4))} for _ in range(6)])
    train_state = trainer(rng=np.random.default_rng(42), data=data)
    self.assertIsNotNone(train_state)

  def test_checkpoint_resumes_mid_training_and_skips_completed(self):
    # Runs a 6-step training job (saving checkpoints every 2 steps) across
    # three invocations: (1) raises at step 4 via interrupt_at_4 to simulate
    # preemption after the step-4 checkpoint, (2) resumes from step 4 to finish
    # steps 5..6, and (3) verifies a third call restores step 6 with 0 steps.
    ckpt_dir = self.create_tempdir().full_path
    params, loss_fn = _dummy_params_and_loss()
    data = {'x': jnp.arange(128, dtype=jnp.float32).reshape((8, 4, 4))}
    base_config = dp_trainer.DPTrainerConfig(
        init_params=params,
        loss_fn=loss_fn,
        iterations=6,
        epochs=3,
        num_bands=2,
        learning_rate=1e-2,
        log_every=1,
        checkpoint_every=2,
    )
    base_trainer = base_config.configure(budget=1.0)

    # Uninterrupted reference run without checkpointing.
    expected = base_trainer(rng=np.random.default_rng(42), data=data)

    # First run inside dpsynth.checkpoint: simulate preemption after step 4.
    steps_run_1 = []

    def interrupt_at_4(step, metrics):
      del metrics
      steps_run_1.append(step)
      if step == 4:
        raise RuntimeError('Simulated preemption at step 4')

    with self.assertRaises(RuntimeError):
      with dpsynth.checkpoint(ckpt_dir, 'run_1'):
        base_trainer(
            rng=np.random.default_rng(42),
            data=data,
            metrics_callback_fn=interrupt_at_4,
        )
    self.assertEqual(steps_run_1, [1, 2, 3, 4])

    # Second run: resumes from step 4 checkpoint and executes only steps 5..6,
    # restoring the initial RNG seed even when a fresh RNG is passed.
    steps_run_2 = []
    log_2 = lambda s, m: steps_run_2.append(s)
    with dpsynth.checkpoint(ckpt_dir, 'run_1', cleanup=False):
      resumed = base_trainer(
          np.random.default_rng(999), data, metrics_callback_fn=log_2
      )
    self.assertEqual(steps_run_2, [5, 6])
    np.testing.assert_allclose(
        resumed.params['w'], expected.params['w'], rtol=1e-5
    )

    # Third run: restores final step 6 checkpoint and executes 0 steps.
    steps_run_3 = []
    log_3 = lambda s, m: steps_run_3.append(s)
    with dpsynth.checkpoint(ckpt_dir, 'run_1'):
      cached = base_trainer(
          np.random.default_rng(123), data, metrics_callback_fn=log_3
      )
    self.assertEqual(steps_run_3, [])
    np.testing.assert_allclose(
        cached.params['w'], expected.params['w'], rtol=1e-5
    )

  def test_multihost_seed_broadcast(self):
    # Simulates multi-host broadcast in a single process, assuming
    # broadcast_one_to_all broadcasts from process_index == 0 as documented.
    params, loss_fn = _dummy_params_and_loss()
    data = {'x': jnp.arange(128, dtype=jnp.float32).reshape((8, 4, 4))}
    trainer = dp_trainer.DPTrainerConfig(
        init_params=params,
        loss_fn=loss_fn,
        iterations=4,
        epochs=4,
        learning_rate=1e-2,
    ).configure(budget=1.0)
    broadcast_seed = None

    def fake_broadcast(x):
      nonlocal broadcast_seed
      if jax.process_index() == 0:
        broadcast_seed = x
      return broadcast_seed

    with mock.patch.object(
        _trainer.multihost_utils,
        'broadcast_one_to_all',
        fake_broadcast,
    ):
      host0 = trainer(rng=np.random.default_rng(42), data=data)
      with mock.patch.object(jax, 'process_index', return_value=1):
        host1 = trainer(rng=np.random.default_rng(999), data=data)

    np.testing.assert_allclose(host1.params['w'], host0.params['w'], rtol=1e-5)

  def test_metrics_callback_fn_reports_step_metrics(self):
    params = {'w': jnp.ones((4, 4))}

    def loss_fn(params, batch, prng):
      del prng
      loss = jnp.sum(params['w'] * batch['x'])
      return loss, {'custom_aux': loss * 2.0}

    trainer = dp_trainer.DPTrainerConfig(
        init_params=params,
        loss_fn=loss_fn,
        iterations=4,
        epochs=2,
        learning_rate=1e-2,
        log_every=2,
    ).configure(budget=1.0)

    recorded = []
    data = {'x': jnp.ones((8, 4, 4))}
    log_rec = lambda s, m: recorded.append((s, m))
    trainer(np.random.default_rng(0), data, metrics_callback_fn=log_rec)

    per_step = []
    step_trainer = dp_trainer.DPTrainerConfig(
        init_params=params,
        loss_fn=loss_fn,
        iterations=4,
        epochs=2,
        learning_rate=1e-2,
        log_every=1,
    ).configure(budget=1.0)
    log_step = lambda s, m: per_step.append(m)
    step_trainer(np.random.default_rng(0), data, metrics_callback_fn=log_step)

    m0, m1 = per_step[0], per_step[1]
    expected_examples = 0.5 * (
        m0['examples_per_step'] + m1['examples_per_step']
    )
    expected_max = max(m0['grad_norm_max'], m1['grad_norm_max'])
    total_examples = m0['examples_per_step'] + m1['examples_per_step']
    expected_frac = (
        m0['examples_per_step'] * m0['fraction_clipped']
        + m1['examples_per_step'] * m1['fraction_clipped']
    ) / total_examples
    self.assertEqual([step for step, _ in recorded], [2, 4])
    self.assertAlmostEqual(
        recorded[0][1]['examples_per_step'], expected_examples
    )
    self.assertAlmostEqual(recorded[0][1]['grad_norm_max'], expected_max)
    self.assertAlmostEqual(recorded[0][1]['fraction_clipped'], expected_frac)
    for _, metrics in recorded:
      self.assertGreater(metrics['examples_per_step'], 0.0)
      self.assertLessEqual(metrics['examples_per_step'], 8.0)
      self.assertAlmostEqual(metrics['custom_aux'], 2.0 * metrics['loss'])
      self.assertIn('grad_norm_mean', metrics)
      self.assertIn('grad_norm_min', metrics)
      self.assertIn('grad_norm_median', metrics)
      self.assertIn('grad_norm_max', metrics)
      self.assertEqual(metrics['fraction_nonfinite_grad_norms'], 0.0)
      self.assertIn('fraction_clipped', metrics)
      self.assertGreaterEqual(metrics['step_time_sec'], 0.0)

  def test_checkpoint_single_band_zero_size_noise_state(self):
    ckpt_dir = self.create_tempdir().full_path
    params, loss_fn = _dummy_params_and_loss()
    data = {'x': jnp.ones((4, 4, 4))}
    trainer = dp_trainer.DPTrainerConfig(
        init_params=params,
        loss_fn=loss_fn,
        iterations=3,
        epochs=3,
        learning_rate=1e-2,
        checkpoint_every=2,
    ).configure(budget=1.0)
    with dpsynth.checkpoint(ckpt_dir, 'run_1'):
      first = trainer(rng=np.random.default_rng(7), data=data)
      second = trainer(rng=np.random.default_rng(7), data=data)
    np.testing.assert_allclose(first.params['w'], second.params['w'], rtol=1e-5)

  def test_canaries_auditing_array_and_map_dataset(self):
    def loss_fn(params, batch, prng):
      del prng
      return jnp.mean((params['w'] - batch['x']) ** 2), ()

    config = jax_privacy.execution_plan.BandMFConfig.default(
        num_bands=1,
        iterations=20,
        expected_participations=10,
        l2_clip_norm=1.0,
        noise_multiplier=0.0,
    )
    trainer = dp_trainer.DPTrainer(
        init_params={'w': jnp.zeros(8)},
        loss_fn=loss_fn,
        mechanism_config=config,
        optimizer=optax.sgd(0.1),
        canary_repeats=2,
    )
    canaries = {'x': jnp.eye(9, 8)}
    result = trainer(
        rng=np.random.default_rng(0),
        data={'x': jnp.zeros((8, 8))},
        canaries=canaries,
    )
    self.assertIsInstance(result, dp_trainer.TrainingResult)
    assert result.auditor is not None
    self.assertEqual(result.auditor.num_canaries, (5, 4))
    self.assertAlmostEqual(result.auditor.attack_auroc(), 1.0, places=5)

    data = grain.MapDataset.source([{'x': np.zeros(8, dtype=np.float32)}] * 8)
    result = trainer(rng=np.random.default_rng(0), data=data, canaries=canaries)
    assert result.auditor is not None
    self.assertEqual(result.auditor.num_canaries, (5, 4))
    self.assertAlmostEqual(result.auditor.attack_auroc(), 1.0, places=5)

    with self.assertRaises(ValueError):
      trainer(
          rng=np.random.default_rng(0),
          data={'x': jnp.zeros((8, 8))},
          canaries={'x': jnp.ones((1, 8))},
      )

  def test_preserves_bfloat16_param_dtypes_and_auditing(self):
    def loss_fn(params, batch, prng):
      del prng
      self.assertEqual(params['w'].dtype, jnp.bfloat16)
      return jnp.mean((params['w'].astype(jnp.float32) - batch['x']) ** 2), ()

    config = jax_privacy.execution_plan.BandMFConfig.default(
        num_bands=1,
        iterations=3,
        expected_participations=3,
        l2_clip_norm=1.0,
        noise_multiplier=0.0,
    )
    trainer = dp_trainer.DPTrainer(
        init_params={'w': jnp.zeros(4, dtype=jnp.bfloat16)},
        loss_fn=loss_fn,
        mechanism_config=config,
        optimizer=optax.adamw(0.1),
    )
    data = {'x': jnp.zeros((4, 4), dtype=jnp.float32)}
    canaries = {'x': jnp.ones((4, 4), dtype=jnp.float32)}
    result = trainer(np.random.default_rng(0), data, canaries=canaries)
    self.assertEqual(result.params['w'].dtype, jnp.bfloat16)
    self.assertIsNotNone(result.auditor)
    loss_fn(result.params, data, jax.random.key(0))

  @parameterized.named_parameters(
      # Euclidean clipping of raw norms [0.2, 0.5, 3.0, 3.0] clips 2/4.
      ('denoised_adamw', lambda: dp_trainer.denoised_adamw(1e-2), 0.5, 3.0),
      # With eps=0.25 and v_0=0, scale_then_privatize multiplies step-1 grads
      # by 4.0, so post-transform norms [0.8, 2.0, 12.0, 12.0] clip 3/4.
      (
          'scale_then_privatize_eps_quarter',
          lambda: jax_privacy.optimizers.scale_then_privatize(
              optax.adamw(1e-2), eps=0.25
          ),
          0.75,
          12.0,
      ),
      # Default eps=1e-8 scales step-1 grads by 1e8, clipping all 4.
      (
          'scale_then_privatize_default_eps',
          lambda: jax_privacy.optimizers.scale_then_privatize(
              optax.adamw(1e-2)
          ),
          1.0,
          3.0e8,
      ),
  )
  def test_fraction_clipped_uses_post_transform_norms(
      self, make_optimizer, expected_frac, expected_grad_norm_max
  ):
    # With expected_participations == iterations, sampling_prob = 1.0, so
    # step 1 deterministically evaluates all 4 examples.
    config = jax_privacy.execution_plan.BandMFConfig.default(
        num_bands=1,
        iterations=2,
        expected_participations=2,
        l2_clip_norm=1.0,
        noise_multiplier=0.0,
    )
    trainer = dp_trainer.DPTrainer(
        init_params={'w': jnp.zeros(2)},
        loss_fn=_quadratic_loss,
        mechanism_config=config,
        optimizer=make_optimizer(),
        log_every=1,
    )
    logged = []
    trainer(
        np.random.default_rng(0),
        _fraction_clipped_data(),
        metrics_callback_fn=lambda s, m: logged.append(m),
    )
    self.assertLen(logged, 2)
    self.assertAlmostEqual(logged[0]['fraction_clipped'], expected_frac)
    # grad_norm_* report the post-transform norms compared by fraction_clipped.
    np.testing.assert_allclose(
        logged[0]['grad_norm_max'], expected_grad_norm_max, rtol=1e-5
    )

  @parameterized.named_parameters(
      (
          'non_private',
          lambda: jax_privacy.execution_plan.NonPrivateConfig(
              iterations=2, batch_size=2
          ),
          0.0,
      ),
      (
          'band_mf_inf_clip_norm',
          lambda: jax_privacy.execution_plan.BandMFConfig.default(
              num_bands=1,
              iterations=2,
              expected_participations=2,
              l2_clip_norm=float('inf'),
              rescale_to_unit_norm=False,
              noise_multiplier=0.0,
          ),
          0.0,
      ),
  )
  def test_fraction_clipped_mechanism_configs(self, make_config, expected_frac):
    trainer = dp_trainer.DPTrainer(
        init_params={'w': jnp.zeros(2)},
        loss_fn=_quadratic_loss,
        mechanism_config=make_config(),
        optimizer=optax.sgd(1e-2),
        log_every=1,
    )
    logged = []
    trainer(
        np.random.default_rng(0),
        _fraction_clipped_data(),
        metrics_callback_fn=lambda s, m: logged.append(m),
    )
    self.assertLen(logged, 2)
    self.assertAlmostEqual(logged[0]['fraction_clipped'], expected_frac)

  def test_summarize_aux_fraction_clipped_and_edge_cases(self):
    aux = jax_privacy.clipping.AuxiliaryOutput(
        values=jnp.array([1.0, 3.0]), grad_norms=jnp.array([0.5, 2.5]), aux={}
    )
    metrics = _callbacks.summarize_aux(aux, l2_clip_norm=1.0)
    self.assertAlmostEqual(metrics['loss'], 2.0)
    self.assertAlmostEqual(metrics['grad_norm_mean'], 1.5)
    self.assertAlmostEqual(metrics['grad_norm_max'], 2.5)
    self.assertAlmostEqual(metrics['fraction_clipped'], 0.5)
    self.assertEqual(metrics['fraction_nonfinite_grad_norms'], 0.0)
    inf_metrics = _callbacks.summarize_aux(aux, l2_clip_norm=float('inf'))
    self.assertEqual(inf_metrics['fraction_clipped'], 0.0)
    self.assertNotIn('fraction_clipped', _callbacks.summarize_aux(aux))

    nonfinite = jax_privacy.clipping.AuxiliaryOutput(
        values=np.ones(4),
        grad_norms=np.array([0.5, np.nan, np.inf, 2.5]),
        aux={},
    )
    self.assertAlmostEqual(
        _callbacks.summarize_aux(nonfinite)['fraction_nonfinite_grad_norms'],
        0.5,
    )

    empty = jax_privacy.clipping.AuxiliaryOutput(
        values=np.array([]), grad_norms=np.array([]), aux={}
    )
    empty_metrics = _callbacks.summarize_aux(empty, l2_clip_norm=1.0)
    self.assertEqual(empty_metrics['examples_per_step'], 0.0)
    self.assertTrue(np.isnan(empty_metrics['loss']))
    self.assertNotIn('grad_norm_mean', empty_metrics)
    self.assertNotIn('fraction_clipped', empty_metrics)

    no_norms = jax_privacy.clipping.AuxiliaryOutput(
        values=np.array([1.0, 2.0]), grad_norms=None, aux={}
    )
    self.assertNotIn(
        'fraction_clipped', _callbacks.summarize_aux(no_norms, l2_clip_norm=1.0)
    )


if __name__ == '__main__':
  absltest.main()
