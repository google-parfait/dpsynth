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

"""Sequence model interface and next-token-prediction loss for SFT."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax_privacy import training
import numpy as np
import optax

Params = optax.ArrayTree
TokenBatch = jax.Array
Logits = jax.Array
Prompt = str
Response = str
MaxSeqLength = int
# Dict with 'input_tokens' and 'loss_mask' int32 arrays.
TokenizedExample = dict[str, np.typing.NDArray[np.int32]]

ForwardFn = Callable[[Params, TokenBatch], Logits]
TokenLossFn = Callable[[Params, TokenBatch], jax.Array]
TokenizeFn = Callable[[tuple[Prompt, Response]], TokenizedExample]
SampleFn = Callable[[Params, Sequence[Prompt], MaxSeqLength], list[Response]]

LossNormalization = Literal['per_example_tokens', 'sequence_length']


def pad_and_truncate(tree: Any, length: int) -> Any:
  """Truncates or right-pads 1D array leaves with zeros to ``length``."""
  pad = lambda x: np.pad(x[:length], (0, max(0, length - x.size)))
  return jax.tree.map(pad, tree)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SequenceModel:
  """Differentiable sequence model for ``DPFineTuner``.

  Attributes:
    params: Trainable parameter pytree.
    forward_fn: Differentiable ``(params, tokens) -> logits`` function mapping
      trainable parameters and ``int32`` token IDs ``[B, L]`` to vocabulary
      logits ``[B, L, V]``.
    tokenize_fn: ``example -> tokenized_dict`` tokenizer mapping a ``(prompt,
      response)`` pair to unpadded 1D host NumPy ``int32`` arrays.
    sample_fn: Optional ``(params, prompts, max_seq_length) -> responses``
      function for generating responses from trained parameters.
    token_loss_fn: Optional ``(params, tokens) -> per_token_losses`` function
      returning ``float32`` next-token cross-entropy ``[B, L - 1]`` without
      materializing full vocabulary logits.
  """

  params: Params
  forward_fn: ForwardFn
  tokenize_fn: TokenizeFn
  sample_fn: SampleFn | None = None
  token_loss_fn: TokenLossFn | None = None

  def loss_fn(
      self,
      params: training.Params,
      data: Any,
      prng: jax.Array,
      *,
      loss_normalization: LossNormalization = 'per_example_tokens',
      max_seq_length: int | None = None,
  ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Cross-entropy next-token-prediction loss compatible with ``DPTrainer``.

    Args:
      params: Trainable parameter pytree.
      data: Dict with ``'input_tokens'`` and ``'loss_mask'`` (int32 ``[B, L]``).
      prng: Unused random key.
      loss_normalization: How the summed loss over loss-bearing tokens (where
        ``loss_mask`` is set, i.e. response tokens) is normalized.
        ``'per_example_tokens'`` divides by the example's number of loss-bearing
        tokens, so every example has equal weight regardless of length.
        ``'sequence_length'`` divides by the padded sequence length, so without
        clipping every loss-bearing token has equal weight, as in non-private
        training; losses and gradients then shrink with the example's fraction
        of loss-bearing tokens, so a smaller clipping norm may be appropriate.
      max_seq_length: Optional fixed length for ``'sequence_length'``
        normalization (defaults to the batch's padded sequence length).

    Returns:
      ``(loss, aux)`` where ``aux`` contains ``'loss'``.
    """
    del prng  # Deterministic forward pass (no dropout during DP training).
    input_tokens = data['input_tokens']
    loss_mask = data['loss_mask']
    if self.token_loss_fn is not None:
      pt_losses = self.token_loss_fn(params, input_tokens).astype(jnp.float32)
    else:
      # Compute cross-entropy in float32 to avoid bfloat16 logsumexp issues.
      logits = self.forward_fn(params, input_tokens)[:, :-1].astype(jnp.float32)
      targets = input_tokens[:, 1:]
      pt_losses = optax.softmax_cross_entropy_with_integer_labels(
          logits, targets
      )
    mask = loss_mask[:, 1:]
    if loss_normalization == 'per_example_tokens':
      num_tokens = jnp.maximum(jnp.sum(mask), 1.0)
    else:
      length = mask.shape[1] if max_seq_length is None else max_seq_length - 1
      num_tokens = mask.shape[0] * length
    loss = jnp.sum(pt_losses * mask) / num_tokens
    return loss, {'loss': loss}
