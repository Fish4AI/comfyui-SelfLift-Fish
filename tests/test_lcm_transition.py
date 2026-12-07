"""Check the standard LCM adapter against ComfyUI's noise stream on CPU."""

import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import comfy.k_diffusion.sampling as sampling
import comfy.model_sampling
import comfy.samplers


package = ModuleType("selflift_lcm_tests")
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[package.__name__] = package
nodes = importlib.import_module(f"{package.__name__}.nodes")


class ToyFlow:
    def __init__(self):
        patcher = SimpleNamespace(get_model_object=lambda _: comfy.model_sampling.CONST())
        self.inner_model = SimpleNamespace(model_patcher=patcher)

    def __call__(self, x, sigma, **kwargs):
        return x * 0.5 + sigma[:, None] * 0.1


class LCMTransitionTests(unittest.TestCase):
    def test_target_audio_connection_enables_lock_independent_of_legacy_mode(self):
        node = nodes.SelfLiftH3Sampler()
        latent, locked, audio, audio_vae = object(), object(), object(), object()
        args = (None, [], [], None, latent, None, None, 99, 1.0, 6, .7, 0.0, .5, 1., "test.safetensors")
        with patch.object(nodes, "_lock_target_audio", return_value=locked) as lock, \
             patch.object(nodes, "progressive_sample", side_effect=lambda *a, **_: a[4]) as sample:
            self.assertEqual(node.sample(*args), (latent,))
            reference = [[None, {"minimax_refs": [{"audio_latent": audio}]}]]
            reference_args = (args[0], reference, *args[2:])
            self.assertEqual(node.sample(*reference_args), (latent,))
            self.assertTrue(sample.call_args.kwargs["audio_transition_sync"])
            self.assertEqual(node.sample(*args, audio_vae=audio_vae), (latent,))
            self.assertEqual(node.sample(*args, audio_mode="lock_target"), (latent,))
            lock.assert_not_called()
            self.assertEqual(node.sample(*args, audio_mode="reference", target_audio=audio, audio_vae=audio_vae),
                             (locked,))
            lock.assert_called_once_with(latent, audio, audio_vae)
            with self.assertRaisesRegex(ValueError, "connect the H3 Audio VAE"):
                node.sample(*args, target_audio=audio)

        self.assertEqual(node.check_lazy_status(audio_vae=None), [])
        self.assertEqual(node.check_lazy_status(target_audio=None, audio_vae=None), ["target_audio"])
        self.assertEqual(node.check_lazy_status(target_audio=audio, audio_vae=None), ["audio_vae"])

    def test_target_audio_lock_encodes_the_source_and_pads_only_the_tail(self):
        video = torch.zeros(1, 24, 2, 4, 6)
        target = torch.zeros(1, 32, 2, 3)
        clean = torch.ones_like(target)
        recording = torch.full((1, 1, 1600), .25)

        def encode(waveform):
            self.assertEqual(tuple(waveform.shape), (1, 2400, 2))
            torch.testing.assert_close(waveform[:, :1600], recording.movedim(1, -1).expand(-1, -1, 2))
            self.assertEqual(waveform[:, 1600:].count_nonzero().item(), 0)
            return clean

        vae = SimpleNamespace(audio_sample_rate=32000, first_stage_model=SimpleNamespace(samples_per_latent=800),
                              encode=encode)
        source = {"samples": nodes._pack([video, target], True)}
        locked, = nodes.SelfLiftH3AudioLock().lock(source, {"waveform": recording, "sample_rate": 32000}, vae)
        video_input, audio_locked = nodes._split_noise_mask(locked)
        self.assertTrue(audio_locked)
        self.assertIsNone(video_input["noise_mask"])
        torch.testing.assert_close(locked["samples"].unbind()[1], clean, rtol=0, atol=0)
        self.assertNotIn("noise_mask", source)

    def test_native_masks_expand_to_both_video_grids_without_altering_audio(self):
        audio = torch.zeros(1, 32, 2, 11)
        for height, width in ((4, 6), (6, 8)):
            video = torch.zeros(1, 24, 2, height, width)
            v, a = nodes._audio_lock_mask(nodes._pack([video, audio], True)).unbind()
            torch.testing.assert_close(comfy.sampler_helpers.prepare_mask(v, video.shape, video.device),
                                       torch.ones_like(video), rtol=0, atol=0)
            torch.testing.assert_close(comfy.sampler_helpers.prepare_mask(a, audio.shape, audio.device),
                                       torch.zeros_like(audio), rtol=0, atol=0)

    def test_split_uses_one_standard_generator(self):
        seed = 99
        initial = torch.linspace(-1, 1, 40).view(1, -1)
        sigmas = torch.tensor([1., .9, .8, .7, .5, .3, 0.])
        extra = {"seed": seed}
        native = comfy.samplers.ksampler("lcm")
        model = ToyFlow()
        continuous = nodes._continuous_lcm(native, seed).sampler_function
        low = continuous(model, initial, sigmas[:4], extra_args=extra, disable=True)
        high = continuous(model, low, sigmas[3:], extra_args=extra, disable=True)
        expected = native.sampler_function(model, initial, sigmas, extra_args=extra, disable=True)
        self.assertTrue(torch.equal(high, expected))

    def test_new_resolution_draws_the_new_shape_without_resetting(self):
        seed = 999
        draws = []

        def capture(_model, x, _sigmas, *, noise_sampler):
            noise = noise_sampler(1, .5)
            self.assertEqual(noise.shape, x.shape)
            draws.append(noise)

        adapter = nodes._continuous_lcm(comfy.samplers.KSAMPLER(capture), seed)
        runner = adapter.sampler_function
        generator = torch.Generator(device="cpu").manual_seed(seed + 1)
        for shape in ((1, 31), (1, 121)):
            runner(None, torch.empty(shape), None)
            self.assertTrue(torch.equal(draws[-1], torch.randn(shape, generator=generator)))

    def test_joint_transition_replays_the_interval_with_the_same_noise_state(self):
        seed = 99
        initial = torch.linspace(-1, 1, 40).view(1, -1)
        sigmas = torch.tensor([1., .9, .8, .7, .5, .3, 0.])
        extra = {"seed": seed}
        native = comfy.samplers.ksampler("lcm")
        model = ToyFlow()
        continuous = nodes._continuous_lcm(native, seed, repeat_transition=True).sampler_function
        states = []
        continuous(model, initial, sigmas[:4], extra_args=extra, disable=True,
                   callback=lambda step: states.append(step["x"].clone()))
        high = continuous(model, states[-1], sigmas[2:], extra_args=extra, disable=True)
        expected = native.sampler_function(model, initial, sigmas, extra_args=extra, disable=True)
        self.assertTrue(torch.equal(high, expected))

    def test_mask_preserves_the_clean_anchor_after_lcm_renoising(self):
        anchor = torch.tensor([[.2, -.5, .75, -.3]])
        mask = torch.tensor([[0., 1., 1., 0.]])
        keep = mask == 0
        blend = nodes._mask_blend_fn(anchor, mask)

        class MaskedFlow(ToyFlow):
            def __call__(self, x, sigma, **kwargs):
                return blend({"denoised": super().__call__(x, sigma, **kwargs)})

        sigmas = torch.tensor([1., .75, .35, 0.])
        initial = torch.zeros_like(anchor)
        states = []
        result = sampling.sample_lcm(
            MaskedFlow(), initial, sigmas, extra_args={"seed": 11}, disable=True,
            callback=lambda step: states.append(step["x"].clone()),
        )
        expected_noise = sampling.default_noise_sampler(initial, seed=11)
        for i in range(1, len(states)):
            mixed = comfy.model_sampling.CONST().noise_scaling(
                sigmas[i], expected_noise(sigmas[i - 1], sigmas[i]), anchor,
            )
            self.assertTrue(torch.equal(states[i][keep], mixed[keep]))
        self.assertTrue(torch.equal(result[keep], anchor[keep]))
        self.assertFalse(torch.equal(result[~keep], anchor[~keep]))

    def test_euler_and_standard_lcm_validation(self):
        flow = comfy.model_sampling.CONST()
        self.assertFalse(nodes._validate_sampling(flow, comfy.samplers.ksampler("euler"), allow_lcm=True))
        self.assertTrue(nodes._validate_sampling(flow, comfy.samplers.ksampler("lcm"), allow_lcm=True))
        with self.assertRaisesRegex(ValueError, "KSamplerSelect"):
            nodes._validate_sampling(flow, comfy.samplers.KSAMPLER(sampling.sample_lcm, {"s_noise": .5}), allow_lcm=True)
        with self.assertRaisesRegex(ValueError, "Euler"):
            nodes._validate_sampling(flow, comfy.samplers.ksampler("lcm"))
