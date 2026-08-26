# Copyright © 2026 Apple Inc.

"""Two-rank Kimi K3 tensor-parallel inference canary.

Run this file through ``mlx.launch``. It is intentionally separate from the
single-process test suite because every rank must enter the same collectives.
"""

import json

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_lm.models.kimi_k3 import KimiK3DeltaAttention, Model, ModelArgs


def tiny_kimi_k3_args() -> ModelArgs:
    return ModelArgs.from_dict(
        {
            "model_type": "kimi_k3",
            "text_config": {
                "model_type": "kimi_linear",
                "vocab_size": 128,
                "hidden_size": 64,
                "num_hidden_layers": 8,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "intermediate_size": 96,
                "rms_norm_eps": 1e-5,
                "hidden_act": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "linear_attn_config": {
                    "kda_layers": [1, 2, 3, 5, 6, 7],
                    "full_attn_layers": [4, 8],
                    "num_heads": 4,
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


def max_error(actual: mx.array, expected: mx.array) -> float:
    return mx.max(
        mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
    ).item()


def cached_outputs(model: Model, tokens: mx.array, prefill_length: int):
    cache = model.make_cache()
    outputs = [model(tokens[:, :prefill_length], cache=cache)]
    for index in range(prefill_length, tokens.shape[1]):
        outputs.append(model(tokens[:, index : index + 1], cache=cache))
    mx.eval(*outputs)
    return outputs


def assert_sharded_structure(model: Model, world_size: int) -> None:
    local_heads = 4 // world_size
    for layer in model.layers:
        attention = layer.self_attn
        assert attention.num_heads == local_heads
        if isinstance(attention, KimiK3DeltaAttention):
            assert attention.projection_dim == local_heads * attention.head_dim
            assert attention.qkv_proj.weight.shape[0] == 3 * attention.projection_dim
            assert (
                attention.qkv_conv.conv.weight.shape[0] == 3 * attention.projection_dim
            )
            assert attention.A_log.size == local_heads
            assert attention.dt_bias.size == local_heads * attention.head_dim
        else:
            assert attention.embed_q.weight.shape[0] == local_heads
            assert attention.unembed_out.weight.shape[0] == local_heads
            assert (
                attention.o_proj.weight.shape[1] == local_heads * attention.v_head_dim
            )


def main() -> None:
    group = mx.distributed.init()
    if group.size() not in (2, 4):
        raise RuntimeError(
            f"This canary requires two or four ranks, got {group.size()}."
        )

    mx.random.seed(17)
    model = Model(tiny_kimi_k3_args())
    tokens = mx.array([[(index * 17 + 3) % 127 for index in range(83)]], dtype=mx.int32)

    parameter_checksums = mx.stack(
        [
            mx.sum(value.astype(mx.float32))
            for _, value in tree_flatten(model.parameters())
        ]
    )
    checksum_spread = mx.distributed.all_max(
        parameter_checksums, group=group
    ) - mx.distributed.all_min(parameter_checksums, group=group)
    mx.eval(checksum_spread)
    if mx.max(mx.abs(checksum_spread)).item() != 0.0:
        raise AssertionError("Ranks did not initialize identical model parameters.")

    prefill_lengths = (3, 4, 5, 32, 33, 67)
    expected = {
        length: cached_outputs(model, tokens[:, : length + 16], length)
        for length in prefill_lengths
    }

    model.shard(group)
    assert_sharded_structure(model, group.size())
    actual = {
        length: cached_outputs(model, tokens[:, : length + 16], length)
        for length in prefill_lengths
    }

    local_errors = mx.array(
        [
            max_error(actual[length][step], expected[length][step])
            for length in prefill_lengths
            for step in range(len(actual[length]))
        ],
        dtype=mx.float32,
    )
    global_errors = mx.distributed.all_max(local_errors, group=group)
    final_decode = actual[prefill_lengths[-1]][-1]
    rank_spread = mx.distributed.all_max(
        final_decode, group=group
    ) - mx.distributed.all_min(final_decode, group=group)
    mx.eval(global_errors, rank_spread)

    if not mx.all(global_errors <= 2e-3).item():
        raise AssertionError(f"Tensor-parallel mismatch: {global_errors.tolist()}")
    max_rank_spread = mx.max(mx.abs(rank_spread)).item()
    if max_rank_spread > 1e-6:
        raise AssertionError(f"Ranks disagree: max spread {max_rank_spread}")

    if group.rank() == 0:
        print(
            json.dumps(
                {
                    "status": "pass",
                    "world_size": group.size(),
                    "prefill_lengths": prefill_lengths,
                    "decode_steps_per_prefill": 16,
                    "max_logit_error": mx.max(global_errors).item(),
                    "rank_spread": max_rank_spread,
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
