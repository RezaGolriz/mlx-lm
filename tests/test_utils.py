# Copyright © 2024 Apple Inc.

import json
import os
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm import convert, utils

HF_MODEL_PATH = "mlx-community/Qwen1.5-0.5B-Chat-4bit"


class TestUtils(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.test_dir_fid = tempfile.TemporaryDirectory()
        cls.test_dir = cls.test_dir_fid.name
        if not os.path.isdir(cls.test_dir):
            os.mkdir(cls.test_dir_fid.name)

    @classmethod
    def tearDownClass(cls):
        cls.test_dir_fid.cleanup()

    def test_load(self):
        from mlx_lm.models.qwen2 import Model as Qwen2Model

        model, _ = utils.load(HF_MODEL_PATH)
        self.assertIsInstance(model, Qwen2Model)

        model_lazy, _ = utils.load(HF_MODEL_PATH, lazy=True)

        mx.eval(model_lazy.parameters())

        p1 = model.layers[0].mlp.up_proj.weight
        p2 = model_lazy.layers[0].mlp.up_proj.weight
        self.assertTrue(mx.allclose(p1, p2))

    def test_make_shards(self):
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=2048,
            num_hidden_layers=32,
            intermediate_size=4096,
            num_attention_heads=32,
            rms_norm_eps=1e-5,
            vocab_size=30_000,
        )
        model = llama.Model(args)
        weights = tree_flatten(model.parameters())
        gb = sum(p.nbytes for _, p in weights) // 2**30
        shards = utils.make_shards(dict(weights), 1)
        self.assertTrue(gb <= len(shards) <= gb + 1)

    def test_quantize(self):
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = llama.Model(args)
        model, config = utils.quantize_model(model, {}, 64, 4)
        weights = dict(tree_flatten(model.parameters()))
        self.assertTrue("model.layers.2.mlp.up_proj.scales" in weights)
        self.assertTrue("model.layers.2.mlp.up_proj.biases" in weights)
        self.assertEqual(config["quantization"]["group_size"], 64)
        self.assertEqual(config["quantization"]["bits"], 4)

    def test_convert(self):
        mlx_path = os.path.join(self.test_dir, "mlx_model")

        convert(HF_MODEL_PATH, mlx_path=mlx_path, quantize=False)
        model, _ = utils.load(mlx_path)
        self.assertTrue(isinstance(model.layers[0].mlp.up_proj, nn.QuantizedLinear))
        self.assertTrue(isinstance(model.layers[-1].mlp.up_proj, nn.QuantizedLinear))

        # Check model weights have right type
        mlx_path = os.path.join(self.test_dir, "mlx_model_bf16")
        convert(HF_MODEL_PATH, mlx_path=mlx_path, dtype="bfloat16")
        model, _ = utils.load(mlx_path)

        self.assertEqual(model.layers[0].mlp.up_proj.scales.dtype, mx.bfloat16)
        self.assertEqual(model.layers[-1].mlp.up_proj.scales.dtype, mx.bfloat16)

    def test_load_model_with_custom_get_classes(self):
        class CustomQwenModel(nn.Module):
            def __init__(self, args):
                super().__init__()
                self.config = args
                self.custom_attribute = "This is a custom model"

            def load_weights(self, weights, **kwargs):
                self.qwenWeights = weights

        class CustomQwenConfig:
            @classmethod
            def from_dict(cls, config):
                instance = cls()
                for k, v in config.items():
                    setattr(instance, k, v)
                return instance

        def custom_get_classes(config):
            return CustomQwenModel, CustomQwenConfig

        model_path = utils.hf_repo_to_path(HF_MODEL_PATH)
        model, _ = utils.load_model(model_path, get_model_classes=custom_get_classes)

        self.assertIsInstance(model, CustomQwenModel)
        self.assertTrue(hasattr(model, "custom_attribute"))
        self.assertEqual(model.custom_attribute, "This is a custom model")
        self.assertTrue(hasattr(model, "qwenWeights"))

    def test_load_compressed_tensors_quantization_formats(self):
        class ModelArgs:
            @classmethod
            def from_dict(cls, config):
                return cls()

        class Model(nn.Module):
            def __init__(self, args):
                super().__init__()
                self.linear = nn.Linear(64, 32, bias=False)

            def __call__(self, x):
                return self.linear(x)

            def sanitize(self, weights):
                packed_key = "linear.weight_packed"
                if packed_key in weights:
                    weights["linear.weight"] = weights.pop(packed_key).view(mx.uint32)
                    weights["linear.scales"] = weights.pop("linear.weight_scale")
                return weights

        def get_model_classes(config):
            return Model, ModelArgs

        cases = (
            ("mxfp4-pack-quantized", "mxfp4", 32),
            ("nvfp4-pack-quantized", "nvfp4", 16),
            ("pack-quantized", "affine", 32),
            (None, "affine", 32),
        )
        mx.random.seed(0)
        weight = mx.random.normal((32, 64))
        inputs = mx.random.normal((2, 64))

        for quantization_format, mode, group_size in cases:
            with self.subTest(quantization_format=quantization_format):
                quantized = mx.quantize(
                    weight,
                    group_size=group_size,
                    bits=4,
                    mode=mode,
                )
                names = ("weight", "scales", "biases")[: len(quantized)]
                native_weights = {
                    f"linear.{name}": value for name, value in zip(names, quantized)
                }
                if mode == "mxfp4":
                    weights = {
                        "linear.weight_packed": quantized[0].view(mx.uint8),
                        "linear.weight_scale": quantized[1],
                    }
                else:
                    weights = native_weights

                with tempfile.TemporaryDirectory(dir=self.test_dir) as model_dir:
                    model_path = Path(model_dir)
                    with open(model_path / "config.json", "w") as f:
                        quantization_config = {"quant_method": "compressed-tensors"}
                        if quantization_format is not None:
                            quantization_config["format"] = quantization_format
                        json.dump(
                            {
                                "model_type": "test",
                                "quantization_config": quantization_config,
                            },
                            f,
                        )
                    mx.save_safetensors(str(model_path / "model.safetensors"), weights)

                    model, config = utils.load_model(
                        model_path, get_model_classes=get_model_classes
                    )

                self.assertIsInstance(model.linear, nn.QuantizedLinear)
                self.assertEqual(model.linear.mode, mode)
                self.assertEqual(model.linear.group_size, group_size)
                self.assertEqual(model.linear.bits, 4)
                self.assertEqual(config["quantization"]["mode"], mode)
                for name, value in native_weights.items():
                    parameter = name.rsplit(".", 1)[-1]
                    self.assertTrue(
                        mx.array_equal(getattr(model.linear, parameter), value)
                    )

                expected_weight = mx.dequantize(
                    *quantized,
                    group_size=group_size,
                    bits=4,
                    mode=mode,
                )
                expected = inputs @ expected_weight.T
                actual = model(inputs)
                max_abs_diff = float(mx.max(mx.abs(actual - expected)))
                self.assertTrue(
                    mx.allclose(actual, expected, rtol=1e-4, atol=1e-4),
                    f"{quantization_format=} {max_abs_diff=}",
                )

    def test_load_model_gemma4_with_per_layer_projection_quantization(self):
        from mlx_lm.models import gemma4

        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": 32,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 32,
                    "num_hidden_layers": 2,
                    "intermediate_size": 64,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "num_global_key_value_heads": 1,
                    "head_dim": 16,
                    "global_head_dim": 16,
                    "sliding_window": 8,
                    "sliding_window_pattern": 1,
                    "layer_types": ["full_attention", "full_attention"],
                    "hidden_size_per_layer_input": 32,
                    "vocab_size_per_layer_input": 32,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                },
            }
        )
        model = gemma4.Model(args)
        model, config = utils.quantize_model(
            model,
            {
                "model_type": "gemma4",
                "vocab_size": args.vocab_size,
                "text_config": args.text_config,
            },
            group_size=32,
            bits=4,
        )

        config["quantization"]["language_model.model.per_layer_model_projection"] = {
            "group_size": 32,
            "bits": 4,
        }

        with tempfile.TemporaryDirectory(dir=self.test_dir) as mlx_path:
            utils.save_model(mlx_path, model)
            utils.save_config(config, os.path.join(mlx_path, "config.json"))

            loaded, loaded_config = utils.load_model(Path(mlx_path))

            self.assertIn(
                "language_model.model.per_layer_model_projection",
                loaded_config["quantization"],
            )

            logits = loaded(mx.array([[1, 2, 3]], dtype=mx.int32))
            mx.eval(logits)
            self.assertEqual(logits.shape, (1, 3, args.vocab_size))


if __name__ == "__main__":
    unittest.main()
