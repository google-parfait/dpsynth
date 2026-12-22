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

"""Tests for dpsynth.training.

These tests verify the loss function, configuration, and calibration logic
without loading any real model checkpoints.
"""

import dataclasses
import functools
import math
import os
import typing
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from dpsynth import training as dp_sft
from dpsynth.core import serialize
from dpsynth.training import _gemma as model
from dpsynth.training import _sequence_model
from dpsynth.training import _sft
from flax import nnx
import grain.python as grain
import jax
import jax.numpy as jnp
import jax_privacy
from jax_privacy import execution_plan
from jax_privacy.experimental import training as experimental_training
import numpy as np
import optax


def _default_config():
  return execution_plan.BandMFConfig.default(
      num_bands=1,
      iterations=100,
      expected_participations=1.0,
  )


def _make_tiny_model(vocab_size=8, embed_dim=4):
  """Creates a minimal Flax NNX model for testing."""

  class TinyModel(nnx.Module):

    def __init__(self, rngs: nnx.Rngs):
      self.embed = nnx.Embed(vocab_size, embed_dim, rngs=rngs)
      self.dense = nnx.Linear(embed_dim, vocab_size, rngs=rngs)

    def __call__(self, tokens, *args, **kwargs):
      del args, kwargs
      return self.dense(self.embed(tokens)), None

  return TinyModel(nnx.Rngs(0))


_VOCAB_SIZE = 8


def _uniform_sequence_model():
  """Returns a ``SequenceModel`` whose per-token loss is log(_VOCAB_SIZE)."""
  return dp_sft.SequenceModel(
      params={},
      forward_fn=lambda params, tokens: jnp.zeros((*tokens.shape, _VOCAB_SIZE)),
      tokenize_fn=lambda example: {
          'input_tokens': np.array([1, 2, 3, 4, 0], dtype=np.int32),
          'loss_mask': np.array([0, 1, 1, 0, 0], dtype=np.int32),
      },
  )


# Two of the four next-token targets are loss-bearing.
_HALF_MASKED_BATCH = {
    'input_tokens': np.array([[1, 2, 3, 4, 0]], dtype=np.int32),
    'loss_mask': np.array([[0, 1, 1, 0, 0]], dtype=np.int32),
}


def _make_tiny_lora_model(vocab_size=8, embed_dim=4, lora_rank=2):
  """Creates a minimal LoRA-wrapped Flax NNX model for testing."""

  class TinyLoraModel(nnx.Module):

    def __init__(self, rngs: nnx.Rngs):
      base = nnx.Linear(embed_dim, vocab_size, rngs=rngs)
      self.embed = nnx.Embed(vocab_size, embed_dim, rngs=rngs)
      self.lora = nnx.LoRA(
          embed_dim, lora_rank, vocab_size, base_module=base, rngs=rngs
      )

    def compute_final_logits(self, x):
      return self.lora(x)

    def __call__(
        self, tokens, *args, attention_mask=None, skip_lm_head=False, **kwargs
    ):
      del args, kwargs
      if attention_mask is not None:
        seq_len = tokens.shape[-1]
        if attention_mask.shape != (1, seq_len, seq_len):
          raise ValueError(f'Bad mask shape: {attention_mask.shape}.')
      hidden = self.embed(tokens)
      out = hidden if skip_lm_head else self.compute_final_logits(hidden)
      return out, None

  return TinyLoraModel(nnx.Rngs(0))


def _tokenize_by_length(example):
  """Tokenizes ``('p', 'n')`` into 2 prompt tokens and n response tokens."""
  mask = np.array([0, 0] + [1] * int(example[1]), dtype=np.int32)
  tokens = np.arange(mask.size, dtype=np.int32) % _VOCAB_SIZE
  return {'input_tokens': tokens, 'loss_mask': mask}


def _bucketed_fine_tuner(**kwargs):
  """Returns a ``DPFineTuner`` with default bucket lengths 4 and 8."""
  config = execution_plan.BandMFConfig.default(
      num_bands=1,
      iterations=3,
      expected_participations=2.0,
      noise_multiplier=0.5,
  )
  defaults = dict(seq_length_buckets=(4, 8), minibatch_size=(4, 2))
  return dp_sft.DPFineTuner(
      model=functools.partial(model.load_gemma_sequence_model, 'gemma4_e2b_it'),
      mechanism_config=config,
      optimizer=optax.sgd(0.1),
      max_seq_length=8,
      **(defaults | kwargs),
  )


# Token lengths before truncation: 3, 4, 4, 3, 7, 11, 5, 4.
_BUCKETED_EXAMPLES = [('p', str(n)) for n in (1, 2, 2, 1, 5, 9, 3, 2)]


class SftLossFnTest(absltest.TestCase):

  def test_loss_is_finite_and_positive(self):
    module = _make_tiny_model()
    data = {
        'input_tokens': jnp.array([[1, 2, 3, 4, 0]], dtype=jnp.int32),
        'loss_mask': jnp.array([[1, 1, 1, 1, 0]], dtype=jnp.int32),
    }
    loss, aux = model.sft_loss_fn(module, data)
    self.assertTrue(jnp.isfinite(loss))
    self.assertGreater(float(loss), 0.0)
    self.assertIn('loss', aux)

  def test_loss_decreases_with_gradient_descent(self):
    """Gradient descent on a tiny model should reduce loss."""
    module = _make_tiny_model()
    tokens = jnp.array([[1, 2, 3, 1]], dtype=jnp.int32)
    mask = jnp.ones_like(tokens)
    data = {'input_tokens': tokens, 'loss_mask': mask}

    loss_before = float(model.sft_loss_fn(module, data)[0])

    # Overfit on this single example.
    graphdef, params = nnx.split(module)
    for _ in range(200):

      def step_fn(p):
        return model.sft_loss_fn(nnx.merge(graphdef, p), data)

      (_, _), grads = jax.value_and_grad(step_fn, has_aux=True)(params)
      params = jax.tree.map(lambda p, g: p - 0.1 * g, params, grads)

    loss_after = float(model.sft_loss_fn(nnx.merge(graphdef, params), data)[0])
    self.assertLess(loss_after, loss_before)

  def test_masked_tokens_do_not_contribute(self):
    module = _make_tiny_model()
    tokens = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    mask_short = jnp.array([[1, 1, 0, 0]], dtype=jnp.int32)
    mask_full = jnp.array([[1, 1, 1, 1]], dtype=jnp.int32)

    loss_short = float(
        model.sft_loss_fn(
            module, {'input_tokens': tokens, 'loss_mask': mask_short}
        )[0]
    )
    loss_full = float(
        model.sft_loss_fn(
            module, {'input_tokens': tokens, 'loss_mask': mask_full}
        )[0]
    )
    # Different masks should give different losses.
    self.assertNotAlmostEqual(loss_short, loss_full, places=3)


class SequenceModelLossFnTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('per_example_tokens', 'per_example_tokens', 1.0),
      ('sequence_length', 'sequence_length', 0.5),
  )
  def test_loss_normalization(self, loss_normalization, scale):
    loss, _ = _uniform_sequence_model().loss_fn(
        {},
        _HALF_MASKED_BATCH,
        jax.random.key(0),
        loss_normalization=loss_normalization,
    )
    self.assertAlmostEqual(float(loss), scale * math.log(_VOCAB_SIZE), places=5)

  @parameterized.named_parameters(
      ('per_example_tokens', 'per_example_tokens', 1.0),
      ('sequence_length', 'sequence_length', 0.5),
  )
  def test_token_loss_fn_bypasses_forward_fn(self, loss_normalization, scale):
    def fail_forward(params, tokens):
      del params, tokens
      raise AssertionError('forward_fn should not be called')

    token_loss = lambda params, tokens: jnp.full(
        (tokens.shape[0], tokens.shape[1] - 1), math.log(_VOCAB_SIZE)
    )
    seq_model = dataclasses.replace(
        _uniform_sequence_model(),
        forward_fn=fail_forward,
        token_loss_fn=token_loss,
    )
    loss, _ = seq_model.loss_fn(
        {},
        _HALF_MASKED_BATCH,
        jax.random.key(0),
        loss_normalization=loss_normalization,
    )
    self.assertAlmostEqual(float(loss), scale * math.log(_VOCAB_SIZE), places=5)


class GemmaModelTest(parameterized.TestCase):

  def test_validate_model_name_presets(self):
    for name in typing.get_args(model.ModelName):
      model.validate_model_name(name)

  def test_format_prompt_and_response(self):
    self.assertEqual(
        model.format_prompt('Hello'),
        '<|turn>user\nHello<turn|>\n<|turn>model\n',
    )
    self.assertEqual(model.format_response('World'), 'World<turn|>')

  def test_make_mesh(self):
    mesh = model.make_mesh(tp=1)
    self.assertEqual(mesh.axis_names, ('replica', 'fsdp', 'tp'))
    self.assertEqual(mesh.shape['fsdp'], 1)
    self.assertEqual(mesh.shape['tp'], 1)

  def test_make_mesh_multislice(self):
    cpu_dev = jax.devices()[0]
    fake_devices = [
        mock.Mock(wraps=cpu_dev, slice_index=i // 4) for i in range(8)
    ]
    hybrid_grid = model.np.full((4, 1, 2), cpu_dev, dtype=object)
    with (
        mock.patch.object(jax, 'device_count', return_value=8),
        mock.patch.object(jax, 'devices', return_value=fake_devices),
        mock.patch.object(
            model.mesh_utils,
            'create_hybrid_device_mesh',
            return_value=hybrid_grid,
        ) as mock_hybrid,
    ):
      mesh = model.make_mesh(tp=2)
      with self.assertRaises(ValueError):
        model.make_mesh(tp=8)
    mock_hybrid.assert_called_once_with(
        mesh_shape=(2, 1, 2),
        dcn_mesh_shape=(2, 1, 1),
        devices=fake_devices,
        allow_split_physical_axes=True,
    )
    self.assertEqual(mesh.axis_names, ('replica', 'fsdp', 'tp'))
    self.assertEqual(mesh.shape, {'replica': 4, 'fsdp': 1, 'tp': 2})

  def test_unknown_name_raises(self):
    with self.assertRaises(ValueError):
      model.validate_model_name(typing.cast(model.ModelName, 'nonexistent'))
    with self.assertRaises(ValueError):
      model.load_gemma(typing.cast(model.ModelName, 'nonexistent'))

  def test_epath_and_resolve_path(self):
    self.assertEqual(os.environ.get('EPATH_USE_TF'), 'false')
    self.assertTrue(model._resolve_path('rel/lora_ckpt').is_absolute())
    self.assertEqual(
        model._resolve_path('gs://bucket/lora_ckpt'),
        model.epath.Path('gs://bucket/lora_ckpt'),
    )

  def test_load_gemma_sequence_model_and_loss_fn(self):
    tiny_model = _make_tiny_lora_model()
    fake_example = {
        'input_tokens': np.array([1, 2, 3, 4], dtype=np.int32),
        'loss_mask': np.array([0, 1, 1, 1], dtype=np.int32),
    }
    fake_sample = lambda prompts: [f'gen_{p}' for p in prompts]
    with (
        mock.patch.object(model, 'load_gemma', return_value=tiny_model),
        mock.patch.object(model, 'tokenize_example', return_value=fake_example),
        mock.patch.object(model, 'GemmaSampler', return_value=fake_sample),
    ):
      seq_model = dp_sft.load_gemma_sequence_model('gemma4_e2b_it')
      assert seq_model.sample_fn is not None
      samples = seq_model.sample_fn(seq_model.params, ['q1'], 512)

    self.assertIsInstance(seq_model, dp_sft.SequenceModel)
    self.assertIsNotNone(seq_model.token_loss_fn)
    self.assertEqual(seq_model.tokenize_fn(('p', 'r')), fake_example)
    self.assertEqual(samples, ['gen_q1'])
    batch = {
        'input_tokens': jnp.array([[1, 2, 3, 4]], dtype=jnp.int32),
        'loss_mask': jnp.array([[0, 1, 1, 1]], dtype=jnp.int32),
    }
    loss, aux = seq_model.loss_fn(seq_model.params, batch, jax.random.key(0))
    self.assertTrue(jnp.isfinite(loss))
    self.assertIn('loss', aux)

  @parameterized.parameters(0, -1)
  def test_load_gemma_sequence_model_invalid_chunk_size(self, chunk_size):
    with self.assertRaises(ValueError):
      dp_sft.load_gemma_sequence_model(
          'gemma4_e2b_it', logit_chunk_size=chunk_size
      )

  @parameterized.named_parameters(
      ('exact_chunks', 2, 13, 4),
      ('remainder_chunks', 3, 11, 4),
      ('single_chunk', 2, 9, 8),
      ('unit_chunk', 2, 4, 1),
  )
  def test_chunked_cross_entropy_matches_unchunked(
      self, batch_size, seq_len, chunk_size
  ):
    rng = np.random.default_rng(seq_len * 31 + chunk_size)
    vocab_size = 12
    tiny_model = _make_tiny_lora_model(vocab_size=vocab_size, embed_dim=6)
    with mock.patch.object(model, 'load_gemma', return_value=tiny_model):
      chunked_model = dp_sft.load_gemma_sequence_model(
          'gemma4_e2b_it', logit_chunk_size=chunk_size
      )
    unchunked_model = dataclasses.replace(chunked_model, token_loss_fn=None)

    batch = {
        'input_tokens': jnp.asarray(
            rng.integers(0, vocab_size, size=(batch_size, seq_len)),
            dtype=jnp.int32,
        ),
        'loss_mask': jnp.asarray(
            rng.integers(0, 2, size=(batch_size, seq_len)), dtype=jnp.int32
        ),
    }
    # Ensure at least one active token per example.
    batch['loss_mask'] = batch['loss_mask'].at[:, -1].set(1)

    with mock.patch.object(jax.lax, 'map', wraps=jax.lax.map) as map_spy:
      grad_chunked = jax_privacy.clipped_grad(
          lambda p, b: chunked_model.loss_fn(p, b, jax.random.key(0)),
          l2_clip_norm=1.0,
          has_aux=True,
          batch_argnums=1,
      )
      c_grads, c_aux = grad_chunked(chunked_model.params, batch)
    self.assertEqual(map_spy.called, seq_len - 1 > chunk_size)

    grad_ref = jax_privacy.clipped_grad(
        lambda p, b: unchunked_model.loss_fn(p, b, jax.random.key(0)),
        l2_clip_norm=1.0,
        has_aux=True,
        batch_argnums=1,
    )
    r_grads, r_aux = grad_ref(unchunked_model.params, batch)

    np.testing.assert_allclose(
        c_aux.aux['loss'], r_aux.aux['loss'], rtol=1e-5, atol=1e-5
    )
    for cg, rg in zip(jax.tree.leaves(c_grads), jax.tree.leaves(r_grads)):
      np.testing.assert_allclose(cg, rg, rtol=1e-5, atol=1e-5)

  def test_tokenize_example_unpadded(self):
    fake_sp = mock.Mock()
    fake_sp.bos_id.return_value = 2
    fake_sp.eos_id.return_value = 1
    fake_sp.EncodeAsIds.side_effect = lambda s: [10 + len(s), 20 + len(s)]
    with mock.patch.object(model, '_get_tokenizer', return_value=fake_sp):
      out = model.tokenize_example(('Hi', 'World'))
    p_len = 1 + 2  # BOS + 2 prompt tokens
    r_len = 2 + 1  # 2 response tokens + EOS
    self.assertEqual(out['input_tokens'].dtype, np.int32)
    self.assertEqual(out['loss_mask'].dtype, np.int32)
    self.assertEqual(out['input_tokens'].shape, (p_len + r_len,))
    np.testing.assert_array_equal(out['loss_mask'], [0] * p_len + [1] * r_len)
    self.assertEqual(int(out['input_tokens'][0]), 2)
    self.assertEqual(int(out['input_tokens'][-1]), 1)


class LoraCheckpointTest(absltest.TestCase):

  def test_save_and_load_lora_params(self):
    class _TinyLora(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.lora = nnx.LoRA(
            4, 2, 8, base_module=nnx.Linear(4, 8, rngs=rngs), rngs=rngs
        )

    m1 = _TinyLora(nnx.Rngs(0))
    m1.lora.lora_b.value = jnp.ones_like(m1.lora.lora_b.value)
    ckpt_dir = self.create_tempdir().full_path + '/lora_ckpt'
    model.save_lora_params(m1, ckpt_dir)

    m2 = _TinyLora(nnx.Rngs(1))
    model.load_lora_params(m2, ckpt_dir)
    self.assertTrue(jnp.allclose(m1.lora.lora_b.value, m2.lora.lora_b.value))


class DPFineTunerTest(parameterized.TestCase):

  def test_creates_valid_mechanism_config(self):
    config = dp_sft.DPFineTunerConfig(
        model='gemma4_e2b_it',
        iterations=100,
        epochs=1.0,
    )
    self.assertEqual(config.model, 'gemma4_e2b_it')
    self.assertEqual(config.iterations, 100)
    self.assertEqual(config.epochs, 1.0)
    with self.assertRaises(ValueError):
      dataclasses.replace(config, log_every=3, checkpoint_every=10)
    with self.assertRaises(ValueError):
      dataclasses.replace(config, canary_repeats=0)
    with self.assertRaises(ValueError):
      dp_sft.DPFineTunerConfig(
          model=typing.cast(model.ModelName, 'nonexistent'),
          iterations=100,
          epochs=1.0,
      )

  def test_direct_dp_fine_tuner_validates_calibration(self):
    model_fn = functools.partial(
        model.load_gemma_sequence_model, 'gemma4_e2b_it'
    )
    uncalibrated_plan = _default_config()
    with self.assertRaisesRegex(ValueError, 'noise_multiplier is not set'):
      dp_sft.DPFineTuner(
          model=model_fn,
          mechanism_config=uncalibrated_plan,
          optimizer=optax.adamw(1e-3),
      )
    calibrated_plan = uncalibrated_plan.calibrate(epsilon=1.0, delta=1e-5)
    mechanism = dp_sft.DPFineTuner(
        model=model_fn,
        mechanism_config=calibrated_plan,
        optimizer=optax.adamw(1e-3),
    )
    self.assertIsNotNone(mechanism.dp_event)
    with self.assertRaises(ValueError):
      dataclasses.replace(mechanism, log_every=3, checkpoint_every=10)
    with self.assertRaises(ValueError):
      dataclasses.replace(mechanism, canary_repeats=0)

  def test_calibrate_sets_noise_multiplier(self):
    mechanism = dp_sft.DPFineTunerConfig(
        model='gemma4_e2b_it',
        iterations=100,
        epochs=1.0,
    ).configure(budget=0.5)
    self.assertIsNotNone(mechanism.mechanism_config.noise_multiplier)
    self.assertGreater(mechanism.mechanism_config.noise_multiplier, 0.0)

  def test_calibrate_noise_formula(self):
    mechanism = dp_sft.DPFineTunerConfig(
        model='gemma4_e2b_it',
        iterations=100,
        epochs=1.0,
    ).configure(budget=0.5)
    # Single band: rounds = iterations, sigma = sqrt(T / (2*rho)).
    expected = math.sqrt(100 / (2.0 * 0.5))
    sigma = mechanism.mechanism_config.noise_multiplier
    self.assertAlmostEqual(sigma, expected)

  def test_configure_passes_loss_normalization(self):
    mechanism = dp_sft.DPFineTunerConfig(
        model='gemma4_e2b_it',
        iterations=100,
        epochs=1.0,
        loss_normalization='sequence_length',
    ).configure(budget=0.5)
    self.assertEqual(mechanism.loss_normalization, 'sequence_length')

  def test_call_trains_with_loss_normalization(self):
    mechanism = dataclasses.replace(
        dp_sft.DPFineTunerConfig(
            model='gemma4_e2b_it',
            iterations=2,
            epochs=1.0,
            loss_normalization='sequence_length',
        ).configure(budget=1.0),
        model=_uniform_sequence_model(),
    )
    with mock.patch.object(_sft.dp_trainer, 'DPTrainer') as mock_trainer:
      mechanism(rng=np.random.default_rng(0), data=[('p', 'r')])
    loss_fn = mock_trainer.call_args.kwargs['loss_fn']
    loss, _ = loss_fn({}, _HALF_MASKED_BATCH, jax.random.key(0))
    self.assertAlmostEqual(float(loss), 0.5 * math.log(_VOCAB_SIZE), places=5)

  def test_dp_event_after_calibration(self):
    mechanism = dp_sft.DPFineTunerConfig(
        model='gemma4_e2b_it',
        iterations=100,
        epochs=1.0,
    ).configure(budget=0.5)
    event = mechanism.dp_event
    self.assertIsNotNone(event)

  def test_map_dataset_lazy_tokenization(self):
    tiny_model = _make_tiny_lora_model()
    fake_example = {
        'input_tokens': jnp.array([1, 2, 3, 4], dtype=jnp.int32),
        'loss_mask': jnp.array([0, 1, 1, 1], dtype=jnp.int32),
    }
    mechanism = dp_sft.DPFineTunerConfig(
        model='gemma4_e2b_it',
        iterations=2,
        epochs=1.0,
    ).configure(budget=1.0)
    orig_fit = jax_privacy.training.DPTrainer.fit

    def fit_spy(self_trainer, batch_data, *args, **kwargs):
      self.assertIsInstance(batch_data, grain.MapDataset)
      mock_tok.assert_not_called()
      return orig_fit(self_trainer, batch_data, *args, **kwargs)

    ds = grain.MapDataset.source([('p1', 'r1'), ('p2', 'r2')])
    with (
        mock.patch.object(
            model, 'load_gemma', return_value=tiny_model
        ) as mock_load,
        mock.patch.object(
            model, 'tokenize_example', return_value=fake_example
        ) as mock_tok,
        mock.patch.object(
            jax_privacy.training.DPTrainer,
            'fit',
            autospec=True,
            side_effect=fit_spy,
        ),
    ):
      result = mechanism(rng=np.random.default_rng(0), data=ds)

    mock_load.assert_called_once()
    self.assertGreater(mock_tok.call_count, 0)
    self.assertIsInstance(result, dp_sft.FineTuneResult)
    self.assertIsInstance(result.model, dp_sft.SequenceModel)

  @parameterized.parameters((None,), (['q1', 'q2'],))
  def test_sequence_tokenization(self, target_prompts):
    tiny_model = _make_tiny_lora_model()
    fake_example = {
        'input_tokens': jnp.array([1, 2, 3, 4], dtype=jnp.int32),
        'loss_mask': jnp.array([0, 1, 1, 1], dtype=jnp.int32),
    }
    mechanism = dp_sft.DPFineTunerConfig(
        model='gemma4_e2b_it',
        iterations=2,
        epochs=1.0,
        log_every=1,
    ).configure(budget=1.0)
    examples = [('p1', 'r1'), ('p2', 'r2')]
    logged_steps = []
    fake_sample = lambda prompts: [f'gen_{p}' for p in prompts]
    with (
        mock.patch.object(
            model, 'load_gemma', return_value=tiny_model
        ) as mock_load,
        mock.patch.object(
            model, 'tokenize_example', return_value=fake_example
        ) as mock_tok,
        mock.patch.object(
            model, 'GemmaSampler', return_value=fake_sample
        ) as mock_sampler,
    ):
      log_fn = lambda step, m: logged_steps.append((step, m))
      result = mechanism(
          np.random.default_rng(0),
          examples,
          metrics_callback_fn=log_fn,
          target_prompts=target_prompts,
      )

    mock_load.assert_called_once()
    self.assertEqual(mock_tok.call_count, 2)
    self.assertEqual([step for step, _ in logged_steps], [1, 2])
    self.assertIn('loss', logged_steps[0][1])
    self.assertIsInstance(result, dp_sft.FineTuneResult)
    self.assertIsInstance(result.model, dp_sft.SequenceModel)
    self.assertIsNone(result.auditor)

    if target_prompts is None:
      mock_sampler.assert_not_called()
      self.assertIsNone(result.samples)
    else:
      mock_sampler.assert_called_once_with(mock.ANY, max_seq_length=512)
      self.assertEqual(result.samples, [('q1', 'gen_q1'), ('q2', 'gen_q2')])

  def test_dp_fine_tuner_with_scale_then_privatize(self):
    tiny_model = _make_tiny_lora_model()
    fake_example = {
        'input_tokens': jnp.array([1, 2, 3, 4], dtype=jnp.int32),
        'loss_mask': jnp.array([0, 1, 1, 1], dtype=jnp.int32),
    }
    config = execution_plan.BandMFConfig.default(
        num_bands=1,
        iterations=2,
        expected_participations=2.0,
        l2_clip_norm=1.0,
        noise_multiplier=0.0,
    )
    mechanism = dp_sft.DPFineTuner(
        model=functools.partial(
            model.load_gemma_sequence_model, 'gemma4_e2b_it'
        ),
        mechanism_config=config,
        optimizer=jax_privacy.optimizers.scale_then_privatize(
            optax.adamw(1e-3)
        ),
        log_every=1,
    )
    logged = []
    with (
        mock.patch.object(model, 'load_gemma', return_value=tiny_model),
        mock.patch.object(model, 'tokenize_example', return_value=fake_example),
    ):
      result = mechanism(
          np.random.default_rng(0),
          [('p1', 'r1'), ('p2', 'r2')],
          metrics_callback_fn=lambda step, m: logged.append((step, m)),
      )
    self.assertIsInstance(result, dp_sft.FineTuneResult)
    self.assertEqual([step for step, _ in logged], [1, 2])
    for _, metrics in logged:
      self.assertIn('fraction_clipped', metrics)
      self.assertGreaterEqual(metrics['fraction_clipped'], 0.0)
      self.assertLessEqual(metrics['fraction_clipped'], 1.0)

  @parameterized.parameters(False, True)
  def test_canaries_auditing(self, use_map_dataset):
    def fake_tokenize(example):
      _, resp = example
      tok = int(resp)
      return {
          'input_tokens': np.array([0, 1, tok, tok], dtype=np.int32),
          'loss_mask': np.array([0, 0, 1, 1], dtype=np.int32),
      }

    config = execution_plan.BandMFConfig.default(
        num_bands=1,
        iterations=25,
        expected_participations=12.0,
        noise_multiplier=0.0,  # No noise to ensure memorization.
    )
    mechanism = dp_sft.DPFineTuner(
        model=functools.partial(
            model.load_gemma_sequence_model, 'gemma4_e2b_it'
        ),
        mechanism_config=config,
        optimizer=optax.adamw(0.1),
        max_seq_length=4,
        canary_repeats=2,
    )
    num_examples = 8
    examples = [('p', '1')] * num_examples
    data = grain.MapDataset.source(examples) if use_map_dataset else examples
    canaries = [('c', str(2 + i)) for i in range(9)]
    tiny_model = _make_tiny_lora_model(vocab_size=16, embed_dim=8, lora_rank=4)
    with (
        mock.patch.object(model, 'load_gemma', return_value=tiny_model),
        mock.patch.object(model, 'tokenize_example', side_effect=fake_tokenize),
    ):
      result = mechanism(np.random.default_rng(0), data, canaries=canaries)

    self.assertIsNotNone(result.auditor)
    assert result.auditor is not None
    self.assertEqual(result.auditor.num_canaries, (5, 4))
    self.assertAlmostEqual(result.auditor.attack_auroc(), 1.0, places=5)

  @parameterized.named_parameters(
      (
          'per_example_tokens_int_minibatch',
          'per_example_tokens',
          4,
          False,
          False,
      ),
      (
          'sequence_length_per_bucket_map_dataset_precompile',
          'sequence_length',
          (4, 2, 1),
          True,
          True,
      ),
  )
  def test_seq_length_buckets_match_unbucketed(
      self, loss_normalization, minibatch_size, use_map_dataset, precompile
  ):
    bucketed = _bucketed_fine_tuner(
        seq_length_buckets=(4, 6, 8),
        loss_normalization=loss_normalization,
        minibatch_size=minibatch_size,
        precompile=precompile,
    )
    unbucketed = dataclasses.replace(
        bucketed, seq_length_buckets=None, minibatch_size=None, precompile=False
    )
    data = (
        grain.MapDataset.source(_BUCKETED_EXAMPLES)
        if use_map_dataset
        else _BUCKETED_EXAMPLES
    )
    canaries = [('c', str(n)) for n in (1, 2, 3, 4)]
    orig_fit = experimental_training.DPTrainer.fit
    fit_calls = []

    def fit_spy(trainer, dataset, *args, **kwargs):
      self.assertLen(mock_tok.call_args_list, len(canaries))
      fit_calls.append((
          dataset,
          trainer.bucket_examples,
          kwargs['bucket_ids'],
          kwargs['bucket_fn'],
          kwargs['precompile'],
      ))
      return orig_fit(trainer, dataset, *args, **kwargs)

    results = []
    for mechanism in (unbucketed, bucketed):
      tiny_model = _make_tiny_lora_model()
      with (
          mock.patch.object(model, 'load_gemma', return_value=tiny_model),
          mock.patch.object(
              model, 'tokenize_example', side_effect=_tokenize_by_length
          ) as mock_tok,
          mock.patch.object(
              experimental_training.DPTrainer,
              'fit',
              autospec=True,
              side_effect=fit_spy,
          ),
      ):
        result = mechanism(np.random.default_rng(0), data, canaries=canaries)
      results.append(result)

    self.assertLen(fit_calls, 1)
    dataset, bucket_examples, bucket_ids, bucket_fn, got_precompile = fit_calls[
        0
    ]
    self.assertIsNone(bucket_ids)
    self.assertIsNotNone(bucket_fn)
    self.assertEqual(got_precompile, precompile)
    self.assertSequenceEqual(
        [ex['input_tokens'].shape for ex in bucket_examples], [(4,), (6,), (8,)]
    )
    self.assertSequenceEqual(
        [bucket_fn(dataset[i]) for i in range(10)],
        [0, 0, 0, 0, 2, 2, 1, 0, 2, 2],
    )
    padded_lengths = [len(dataset[i]['input_tokens']) for i in range(10)]
    self.assertSequenceEqual(padded_lengths, [4, 4, 4, 4, 8, 8, 6, 4, 8, 8])
    assert results[0].auditor is not None and results[1].auditor is not None
    self.assertEqual(results[1].auditor.num_canaries, (2, 2))
    self.assertAlmostEqual(
        results[1].auditor.attack_auroc(),
        results[0].auditor.attack_auroc(),
        places=5,
    )
    jax.tree.map(
        lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6),
        results[0].model.params,
        results[1].model.params,
    )

  @parameterized.named_parameters(
      ('no_minibatch', {'minibatch_size': None}, 'requires minibatch_size'),
      (
          'seq_minibatch_no_buckets',
          {'seq_length_buckets': None},
          'requires seq_length_buckets',
      ),
      ('not_ending_at_max', {'seq_length_buckets': (2, 4)}, 'must increase'),
      ('not_increasing', {'seq_length_buckets': (8, 4, 8)}, 'must increase'),
      ('size_count', {'minibatch_size': (4, 2, 1)}, 'one size per bucket'),
      (
          'precompile_no_minibatch',
          {
              'seq_length_buckets': None,
              'minibatch_size': None,
              'precompile': True,
          },
          'precompile requires minibatch_size',
      ),
  )
  def test_seq_length_buckets_validation(self, kwargs, error_regex):
    with self.assertRaisesRegex(ValueError, error_regex):
      _bucketed_fine_tuner(**kwargs)
    with self.assertRaisesRegex(ValueError, error_regex):
      dp_sft.DPFineTunerConfig(
          model='gemma4_e2b_it',
          iterations=3,
          epochs=2.0,
          max_seq_length=8,
          **(dict(seq_length_buckets=(4, 8), minibatch_size=(4, 2)) | kwargs),
      )

  def test_int_minibatch_without_buckets(self):
    mechanism = dataclasses.replace(
        _bucketed_fine_tuner(seq_length_buckets=None, minibatch_size=4),
        model=_uniform_sequence_model(),
    )
    with mock.patch.object(_sft.dp_trainer, 'DPTrainer') as mock_trainer:
      mechanism(rng=np.random.default_rng(0), data=[('p', 'r')])
    self.assertEqual(mock_trainer.call_args.kwargs['minibatch_size'], 4)

  def test_yaml_round_trip(self):
    config = dp_sft.DPFineTunerConfig(
        model='gemma4_e2b_it',
        iterations=100,
        epochs=1.0,
        learning_rate=2e-3,
        lora_rank=8,
        loss_normalization='sequence_length',
        seq_length_buckets=(256, 512),
        minibatch_size=(8, 4),
        precompile=True,
    )
    restored = serialize.from_yaml(
        serialize.to_yaml(config), dp_sft.DPFineTunerConfig
    )
    self.assertEqual(restored.model, config.model)
    self.assertEqual(restored.learning_rate, 2e-3)
    self.assertEqual(restored.lora_rank, 8)
    self.assertEqual(restored.iterations, 100)
    self.assertEqual(restored.epochs, 1.0)
    self.assertEqual(restored.loss_normalization, 'sequence_length')
    self.assertSequenceEqual(restored.seq_length_buckets, (256, 512))
    self.assertSequenceEqual(restored.minibatch_size, (8, 4))
    self.assertTrue(restored.precompile)
    mechanism = restored.configure(budget=0.5)
    self.assertSequenceEqual(mechanism.seq_length_buckets, (256, 512))
    self.assertSequenceEqual(mechanism.minibatch_size, (8, 4))
    self.assertTrue(mechanism.precompile)

  def test_pad_and_truncate(self):
    rng = np.random.default_rng(42)
    for _ in range(32):
      seq_len = int(rng.integers(0, 16))
      target_len = int(rng.integers(1, 12))
      x = rng.integers(1, 100, size=(seq_len,), dtype=np.int32)
      out = _sequence_model.pad_and_truncate(x, target_len)
      self.assertEqual(out.shape, (target_len,))
      self.assertEqual(out.dtype, np.int32)
      n = min(seq_len, target_len)
      np.testing.assert_array_equal(out[:n], x[:n])
      np.testing.assert_array_equal(out[n:], 0)


if __name__ == '__main__':
  absltest.main()
