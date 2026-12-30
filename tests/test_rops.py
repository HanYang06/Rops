"""ROPS 现代主干和内部反馈接口的行为测试。"""

from __future__ import annotations

import unittest
from dataclasses import replace
from typing import cast

import torch

from rops import RopsConfig, RopsModel
from rops.rops import DecoderBlock, GroupedQueryAttention, SwiGLU

BASE_CONFIG = RopsConfig(
    vocab_size=24,
    block_size=8,
    n_layer=2,
    n_head=4,
    n_kv_head=2,
    n_embd=32,
    latent_dim=64,
    ffn_dim=96,
    dropout=0.1,
    feedback_steps=3,
    router_mode="fixed",
)


class ConfigTests(unittest.TestCase):
    def test_rejects_incompatible_heads_and_empty_feedback_schedule(self) -> None:
        with self.assertRaisesRegex(ValueError, "n_head"):
            replace(BASE_CONFIG, n_kv_head=3)
        with self.assertRaisesRegex(ValueError, "n_embd"):
            replace(BASE_CONFIG, n_head=6)
        with self.assertRaisesRegex(ValueError, "feedback_steps"):
            replace(BASE_CONFIG, feedback_steps=0)
        with self.assertRaisesRegex(ValueError, "router_mode"):
            replace(BASE_CONFIG, router_mode="hard")  # type: ignore[arg-type]

    def test_resolves_small_model_widths(self) -> None:
        config = replace(BASE_CONFIG, latent_dim=None, ffn_dim=None)
        self.assertEqual(config.resolved_latent_dim, 64)
        self.assertEqual(config.resolved_ffn_dim, 128)


class ArchitectureTests(unittest.TestCase):
    def test_uses_modern_attention_and_feed_forward_blocks(self) -> None:
        model = RopsModel(BASE_CONFIG)
        first = model.blocks[0]
        self.assertIsInstance(first, DecoderBlock)
        self.assertIsInstance(first.attention, GroupedQueryAttention)
        self.assertIsInstance(first.feed_forward, SwiGLU)
        self.assertIs(model.external_output.weight, model.token_embedding.weight)

    def test_fixed_route_forward_loss_and_gradient_paths(self) -> None:
        torch.manual_seed(0)
        model = RopsModel(BASE_CONFIG).train()
        idx = torch.randint(0, BASE_CONFIG.vocab_size, (2, BASE_CONFIG.block_size))
        targets = torch.randint(0, BASE_CONFIG.vocab_size, idx.shape)

        output = model(idx, targets)
        self.assertEqual(tuple(output.logits.shape), (2, 8, 24))
        self.assertIsNotNone(output.loss)
        self.assertEqual(tuple(output.exit_probabilities.shape), (2, 8, 3))
        self.assertTrue(torch.equal(output.exit_probabilities[..., -1], torch.ones(2, 8)))
        self.assertTrue(torch.equal(output.exit_probabilities[..., :-1], torch.zeros(2, 8, 2)))
        self.assertTrue(torch.equal(output.expected_internal_steps, torch.full((2, 8), 3.0)))

        output.loss.backward()
        first_block = cast(DecoderBlock, model.blocks[0])
        for parameter in (
            first_block.attention.q_proj.weight,
            first_block.feed_forward.gate_proj.weight,
            model.feedback_output.weight,
            model.feedback_input.weight,
            model.feedback_scale,
        ):
            gradient = parameter.grad
            self.assertIsNotNone(gradient)
            assert gradient is not None
            self.assertTrue(torch.isfinite(gradient).all())
        fixed_router_gradient = model.router.fc1.weight.grad
        self.assertIsNone(fixed_router_gradient)

    def test_soft_router_produces_a_probability_distribution_and_learns(self) -> None:
        torch.manual_seed(1)
        config = replace(BASE_CONFIG, dropout=0.0, router_mode="soft")
        model = RopsModel(config).train()
        idx = torch.randint(0, config.vocab_size, (2, 6))
        targets = torch.randint(0, config.vocab_size, idx.shape)

        output = model(idx, targets)
        probabilities = output.exit_probabilities
        self.assertEqual(tuple(probabilities.shape), (2, 6, 3))
        self.assertTrue(torch.all(probabilities >= 0.0))
        self.assertTrue(torch.all(probabilities <= 1.0))
        self.assertTrue(torch.allclose(probabilities.sum(dim=-1), torch.ones(2, 6), atol=1e-6))
        self.assertTrue(
            torch.all(output.expected_internal_steps >= 1.0)
            and torch.all(output.expected_internal_steps <= 3.0)
        )

        output.loss.backward()
        router_gradient = model.router.fc1.weight.grad
        self.assertIsNotNone(router_gradient)
        self.assertIsNotNone(model.router.fc2.weight.grad)
        assert router_gradient is not None
        self.assertTrue(torch.isfinite(router_gradient).all())

    def test_future_tokens_do_not_change_past_logits_through_feedback_loops(
        self,
    ) -> None:
        torch.manual_seed(2)
        config = replace(BASE_CONFIG, dropout=0.0)
        model = RopsModel(config).eval()
        idx = torch.randint(0, config.vocab_size, (2, config.block_size))
        changed = idx.clone()
        changed[:, 5:] = (changed[:, 5:] + 1) % config.vocab_size

        with torch.no_grad():
            original = model(idx).logits
            modified = model(changed).logits
        self.assertTrue(torch.allclose(original[:, :5], modified[:, :5], atol=1e-6))
        self.assertFalse(torch.allclose(original[:, 5:], modified[:, 5:]))

    def test_disabling_feedback_changes_the_prediction_path(self) -> None:
        torch.manual_seed(3)
        config = replace(BASE_CONFIG, dropout=0.0)
        model = RopsModel(config).eval()
        idx = torch.randint(0, config.vocab_size, (1, 6))
        with torch.no_grad():
            with_feedback = model(idx).logits
            original_scale = model.feedback_scale.item()
            model.feedback_scale.zero_()
            without_feedback = model(idx).logits
            model.feedback_scale.fill_(original_scale)
        self.assertFalse(torch.allclose(with_feedback, without_feedback))

    def test_rejects_sequence_longer_than_context_window(self) -> None:
        model = RopsModel(BASE_CONFIG)
        with self.assertRaisesRegex(ValueError, "block_size"):
            model(torch.zeros((1, BASE_CONFIG.block_size + 1), dtype=torch.long))


class GenerationTests(unittest.TestCase):
    def test_greedy_generation_is_deterministic_and_restores_mode(self) -> None:
        torch.manual_seed(4)
        model = RopsModel(BASE_CONFIG).train()
        prompt = torch.tensor([[1, 2, 3]])
        first = model.generate(prompt, 4, temperature=0.0)
        second = model.generate(prompt, 4, temperature=0.0)
        self.assertTrue(model.training)
        self.assertEqual(tuple(first.shape), (1, 7))
        self.assertTrue(torch.equal(first[:, :3], prompt))
        self.assertTrue(torch.equal(first, second))

    def test_seeded_sampling_is_reproducible(self) -> None:
        torch.manual_seed(5)
        model = RopsModel(BASE_CONFIG).eval()
        prompt = torch.tensor([[1, 2, 3, 4]])

        def sample(generator: torch.Generator) -> torch.Tensor:
            return model.generate(prompt, 6, temperature=1.0, top_k=5, generator=generator)

        self.assertTrue(
            torch.equal(
                sample(torch.Generator().manual_seed(99)),
                sample(torch.Generator().manual_seed(99)),
            )
        )


if __name__ == "__main__":
    unittest.main()
