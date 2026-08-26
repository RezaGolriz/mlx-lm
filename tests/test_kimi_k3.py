# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.kimi_k3 import (
    KimiK3DeltaAttention,
    KimiK3MLAAttention,
    KimiK3SparseMoE,
    Model,
    ModelArgs,
    ResidualBlocks,
    _attn_res_mix,
)


def tiny_kimi_k3_args() -> ModelArgs:
    return ModelArgs.from_dict(
        {
            "model_type": "kimi_k3",
            "text_config": {
                "model_type": "kimi_linear",
                "vocab_size": 128,
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 96,
                "rms_norm_eps": 1e-5,
                "hidden_act": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "linear_attn_config": {
                    "kda_layers": [1, 2, 3],
                    "full_attn_layers": [4],
                    "num_heads": 2,
                    "head_dim": 32,
                    "short_conv_kernel_size": 4,
                    "gate_lower_bound": -5.0,
                    "use_full_rank_gate": True,
                },
                "num_experts": 8,
                "moe_intermediate_size": 32,
                "q_lora_rank": 24,
                "kv_lora_rank": 16,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 8,
                "v_head_dim": 16,
                "mla_use_nope": True,
                "mla_use_output_gate": True,
                "num_experts_per_token": 2,
                "num_shared_experts": 1,
                "first_k_dense_replace": 1,
                "routed_expert_hidden_size": 32,
                "latent_moe_use_norm": True,
                "attn_res_block_size": 2,
            },
        }
    )


class TestKimiK3(unittest.TestCase):
    def setUp(self):
        mx.random.seed(17)
        self.model = Model(tiny_kimi_k3_args())

    def test_nested_architecture_and_cache_types(self):
        self.assertEqual(
            [
                isinstance(layer.self_attn, KimiK3DeltaAttention)
                for layer in self.model.layers
            ],
            [True, True, True, False],
        )
        self.assertIsInstance(self.model.layers[-1].self_attn, KimiK3MLAAttention)
        self.assertNotIsInstance(self.model.layers[0].mlp, KimiK3SparseMoE)
        self.assertTrue(
            all(
                isinstance(layer.mlp, KimiK3SparseMoE)
                for layer in self.model.layers[1:]
            )
        )
        cache = self.model.make_cache()
        self.assertTrue(all(isinstance(entry, ArraysCache) for entry in cache[:3]))
        self.assertIsInstance(cache[-1], KVCache)

    def test_prefill_matches_cached_decode(self):
        tokens = mx.array([[2, 7, 11, 19]], dtype=mx.int32)
        full = self.model(tokens)
        cache = self.model.make_cache()
        stepped = mx.concatenate(
            [self.model(tokens[:, index : index + 1], cache) for index in range(4)],
            axis=1,
        )
        mx.eval(full, stepped)
        np.testing.assert_allclose(full, stepped, rtol=2e-4, atol=2e-4)

    def test_attention_residual_metal_matches_ops(self):
        if not mx.metal.is_available():
            self.skipTest("Metal is required to validate the fused residual path")

        blocks = ResidualBlocks(eps=1e-5)
        blocks.append(mx.random.normal((2, 3, 64)).astype(mx.float16))
        blocks.append(mx.random.normal((2, 3, 64)).astype(mx.float16))
        partial = mx.random.normal((2, 3, 64)).astype(mx.float16)
        weight = mx.random.normal((64,)).astype(mx.float32)
        expected = _attn_res_mix(blocks, partial, weight, 1e-5, use_kernel=False)
        actual = _attn_res_mix(blocks, partial, weight, 1e-5, use_kernel=True)
        mx.eval(expected, actual)
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)

    def test_single_rank_shard_is_noop(self):
        tokens = mx.array([[2, 7, 11, 19]], dtype=mx.int32)
        expected = self.model(tokens)
        shapes = {
            name: value.shape for name, value in tree_flatten(self.model.parameters())
        }
        self.model.shard()
        actual = self.model(tokens)
        mx.eval(expected, actual)
        self.assertEqual(
            shapes,
            {
                name: value.shape
                for name, value in tree_flatten(self.model.parameters())
            },
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
