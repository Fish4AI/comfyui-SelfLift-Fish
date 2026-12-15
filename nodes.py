"""SelfLift progressive-resolution sampler nodes.

Run the first sampling steps on a spatially downscaled latent, lift the clean
endpoint to the target resolution with the training-free Artifact-Aware
Consistency Lift (arXiv:2609.02036), re-noise it at the transition sigma, and
finish the schedule at full resolution.

Two front-ends share the same engine:
- SelfLiftH3Sampler: MiniMax H3 audio-video (nested AV latents; reference audio
  gets one joint high-resolution transition evaluation).
  This is an experimental extension beyond the paper's image-model evaluation.
- SelfLiftImageSampler: compatible rectified-flow image models.
"""

import logging
import os
import time

import torch

import comfy.audio
import comfy.k_diffusion.sampling
import comfy.model_management
import comfy.model_patcher
import comfy.model_sampling
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview

from . import selflift
from . import h3_upscaler
from . import h3_tiling
from . import h3_global_tiling
from . import h3_tst
from .diagnostics import log_memory
from .h3_token_guard import corrected_sparse_tokens
from .h3_memory import release_stage_workspace, trim_workspace_cache


class _StageTimer:
    def __init__(self, stage, device, resolution=None, pixel_scale=1):
        self.stage = stage
        self.resolution = resolution
        self.pixel_scale = pixel_scale
        self.device = torch.device(device)
        self.synchronize = os.environ.get("SELFLIFT_TIMING_SYNC", "0") == "1" and self.device.type == "cuda"
        self.started = self.previous = self._now()
        timing_mode = "CUDA-synchronized wall time" if self.synchronize else "wall time; no forced CUDA sync"
        suffix = ""
        if resolution is not None:
            pixels = tuple(int(value * self.pixel_scale) for value in resolution)
            suffix = f" latent={resolution} pixels={pixels}"
        logging.info("[SelfLift timing] %s start (%s)%s", stage, timing_mode, suffix)

    def _now(self):
        if self.synchronize:
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def mark(self, label):
        current = self._now()
        logging.info("[SelfLift timing] %s %s: %.3fs", self.stage, label, current - self.previous)
        self.previous = current

    def finish(self):
        current = self._now()
        logging.info("[SelfLift timing] %s total: %.3fs; after last mark: %.3fs",
                     self.stage, current - self.started, current - self.previous)


def _upscaler_input():
    models = ["none"] + h3_upscaler.list_upscaler_models()
    h3_models = [name for name in models[1:] if "h3" in name.lower()]
    preferred = next((name for name in h3_models if os.path.basename(name) == "h3_upscaler_lms_v0.1.safetensors"), None)
    default = preferred or (h3_models[0] if h3_models else "none")
    return (models, {"default": default,
                     "tooltip": "Learned latent upscaler used at the resolution transition. Prefers h3_upscaler_lms_v0.1 when installed under models/latent_upscale_models. Selecting None requires enabling pixel correction in Advanced settings. Existing workflow selections are preserved."})


def _streams(samples):
    if samples.is_nested:
        return list(samples.unbind()), True
    return [samples], False


def _pack(streams, nested):
    if nested:
        return comfy.nested_tensor.NestedTensor(streams)
    return streams[0]


def _validate_sampling(model_sampling, sampler, allow_lcm=False):
    if not isinstance(model_sampling, comfy.model_sampling.CONST):
        raise ValueError("SelfLift requires a rectified-flow model")
    sampling = comfy.k_diffusion.sampling
    if isinstance(sampler, comfy.samplers.KSAMPLER):
        if allow_lcm and sampler.sampler_function is getattr(sampling, "sample_lcm", None):
            if sampler.extra_options or sampler.inpaint_options:
                raise ValueError("SelfLift LCM requires the standard lcm from KSamplerSelect")
            return True
        if sampler.sampler_function is sampling.sample_euler:
            if sampler.extra_options.get("s_churn", 0.0) != 0.0:
                raise ValueError("SelfLift requires Euler with s_churn=0")
            return False
    if allow_lcm:
        raise ValueError("SelfLift H3 requires standard Euler or standard LCM")
    raise ValueError("SelfLift requires the standard Euler sampler")


def _continuous_lcm(sampler, seed, repeat_transition=False):
    """Use one step-noise generator across both packed sampler shapes."""
    generator = None
    transition_rng_state = None

    def sample(model, x, sigmas, **kwargs):
        nonlocal generator, transition_rng_state
        remaining_low_draws = 0
        if generator is None:
            generator = torch.Generator(device=x.device)
            generator.manual_seed((seed + int(x.device.type == "cpu")) % (1 << 64))
            if repeat_transition:
                remaining_low_draws = len(sigmas) - 1
        elif transition_rng_state is not None:
            generator.set_state(transition_rng_state)
            transition_rng_state = None

        def noise_sampler(_sigma, _sigma_next):
            nonlocal remaining_low_draws, transition_rng_state
            if remaining_low_draws:
                remaining_low_draws -= 1
                if remaining_low_draws == 0:
                    # Reference audio re-evaluates this interval at full
                    # resolution. Its discarded low update must not advance RNG.
                    transition_rng_state = generator.get_state()
            return torch.randn(x.shape, dtype=x.dtype, layout=x.layout, device=x.device, generator=generator)

        return sampler.sampler_function(model, x, sigmas, noise_sampler=noise_sampler, **kwargs)

    return comfy.samplers.KSAMPLER(sample)


def _validate_schedule(sigmas, transition_step):
    if sigmas.ndim != 1 or not sigmas.is_floating_point():
        raise ValueError("SelfLift: sigmas must be a one-dimensional floating-point tensor")
    if not torch.isfinite(sigmas).all() or (sigmas < 0).any():
        raise ValueError("SelfLift: sigmas must be finite and nonnegative")
    if sigmas.numel() < 2:
        return
    if not isinstance(transition_step, int) or not 1 <= transition_step <= sigmas.numel() - 2:
        raise ValueError(f"SelfLift: transition_step {transition_step} out of range for {sigmas.numel() - 1} steps")
    if (sigmas[1:] > sigmas[:-1]).any():
        raise ValueError("SelfLift: sigmas must be non-increasing")
    if (sigmas[:-1] <= 0).any():
        raise ValueError("SelfLift: only the final sigma may be zero")
    if sigmas[transition_step] >= 1:
        raise ValueError("SelfLift: the high-resolution starting sigma must be less than 1")


def _split_noise_mask(latent_image):
    mask = latent_image.get("noise_mask")
    if mask is None or not mask.is_nested:
        return latent_image, False

    streams, nested = _streams(latent_image["samples"])
    masks = mask.unbind()
    if not nested or len(streams) != 2 or streams[0].ndim != 5 or len(masks) != 2:
        raise ValueError("SelfLift: a nested mask requires one H3 video and one audio stream")
    video_mask, audio_mask = masks
    if audio_mask.ndim != streams[1].ndim or any(
            a not in (1, b) for a, b in zip(audio_mask.shape, streams[1].shape)):
        raise ValueError("SelfLift: the audio mask must broadcast to the H3 target audio latent")
    audio_locked = bool((audio_mask == 0).all())
    if not audio_locked and not bool((audio_mask == 1).all()):
        raise ValueError("SelfLift: the audio mask must lock or generate the entire target audio")
    video_input = latent_image.copy()
    video_input["noise_mask"] = None if bool((video_mask == 1).all()) else video_mask
    return video_input, audio_locked


def _audio_lock_mask(latent):
    video, audio = latent.unbind()
    # ComfyUI expands the compact per-stream masks to the actual sampler grids.
    video_mask = video.new_ones((1, 1, 1, 1, 1))
    audio_mask = audio.new_zeros((1, 1, 1, 1))
    return _pack([video_mask, audio_mask], True)


def _validate_latent_input(latent_image):
    """Validate the latent template; returns the normalized noise_mask or None.

    Accepted mask shapes: [B, H, W], [B, 1, H, W], [B, 1, T, H, W] (1 = generate,
    0 = keep the original content). Spatial dims must match the latent; a time
    length of 1 shares the mask over all frames. Normalized to [B, 1, H, W] for
    image latents and [B, 1, T|1, H, W] for video latents.
    """
    streams, _ = _streams(latent_image["samples"])
    if not streams or streams[0].ndim not in (4, 5):
        raise ValueError("SelfLift: expected a 4D image or 5D video latent size template")
    for stream in streams:
        if stream.ndim == 0 or any(size == 0 for size in stream.shape) or stream.shape[0] != streams[0].shape[0]:
            raise ValueError("SelfLift: latent streams must be nonempty and have the same batch size")
    mask = latent_image.get("noise_mask")
    if mask is None:
        return None
    video = streams[0].ndim == 5
    b, H, W = streams[0].shape[0], streams[0].shape[-2], streams[0].shape[-1]
    if mask.ndim == 3:  # [B, H, W]
        mask = mask[:, None]
    if video and mask.ndim == 4:  # [B, 1, H, W] shared over time
        mask = mask[:, :, None]
    if mask.ndim != (5 if video else 4) or mask.shape[1] != 1:
        raise ValueError("SelfLift: noise_mask must have shape [B, H, W], [B, 1, H, W], or [B, 1, T, H, W]")
    if mask.shape[0] != b:
        raise ValueError(f"SelfLift: noise_mask batch {mask.shape[0]} does not match the latent batch {b}")
    if tuple(mask.shape[-2:]) != (H, W):
        # masks are accepted at any resolution and resized to the latent grid,
        # matching ComfyUI's Set Latent Noise Mask convention
        lead = mask.shape[:-2]
        mask = torch.nn.functional.interpolate(
            mask.reshape(-1, 1, *mask.shape[-2:]).float(), size=(H, W), mode="bilinear", align_corners=False
        ).reshape(*lead, H, W)
    if video and mask.shape[2] not in (1, streams[0].shape[2]):
        raise ValueError(f"SelfLift: noise_mask time length {mask.shape[2]} does not match the latent frames {streams[0].shape[2]}")
    if not torch.isfinite(mask).all():
        raise ValueError("SelfLift: noise_mask must be finite")
    return mask.float().clamp(0.0, 1.0)


def _mask_blend_fn(anchor, mask):
    """post-CFG hook pinning x0 to the clean anchor outside the generate region.

    Both Euler and LCM use the anchored x0 to update the keep-region. LCM
    re-noises that clean prediction with its own fresh noise at each step.
    """
    def fn(args):
        d = args["denoised"]
        m = mask.to(device=d.device, dtype=d.dtype)
        return d * m + anchor.to(device=d.device, dtype=d.dtype) * (1.0 - m)
    return fn


def _euler_step(state, denoised, sigma, sigma_next):
    step = ((sigma_next - sigma) / sigma).to(device=state.device, dtype=state.dtype)
    return state + (state - denoised.to(state)) * step


def _resize_keyframes(cond, h, w):
    """Keyframe cond latents share the generation grid; resize them to the low-res one."""
    out = []
    for tensor, d in cond:
        kfs = d.get("minimax_keyframes")
        if kfs is None:
            out.append((tensor, d))
            continue
        d = d.copy()
        resized = []
        for kf in kfs:
            kf = dict(kf)
            lat = kf.get("latent")
            if lat is not None and (lat.shape[-2] != h or lat.shape[-1] != w):
                if lat.ndim == 5:
                    # spatial-only resize per frame; never interpolates across time
                    batch, channels, frames = lat.shape[:3]
                    resized_latent = torch.nn.functional.interpolate(
                        lat.float().permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, lat.shape[-2], lat.shape[-1]),
                        size=(h, w), mode="bilinear", align_corners=False
                    )
                    resized_latent = resized_latent.reshape(batch, frames, channels, h, w).permute(0, 2, 1, 3, 4)
                else:
                    resized_latent = torch.nn.functional.interpolate(
                        lat.float(), size=(h, w), mode="bilinear", align_corners=False
                    )
                # per-channel, per-frame mean match: fixes bilinear's color drift without
                # restoring variance the low-res grid cannot represent
                source_mean = lat.float().mean(dim=(-2, -1), keepdim=True)
                resized_mean = resized_latent.mean(dim=(-2, -1), keepdim=True)
                kf["latent"] = (resized_latent + (source_mean - resized_mean)).to(lat)
            resized.append(kf)
        d["minimax_keyframes"] = resized
        out.append((tensor, d))
    return out


def _debug_dump(vae, latents):
    """Decode transition intermediates to PNGs when SELFLIFT_DEBUG=1."""
    if os.environ.get("SELFLIFT_DEBUG", "0") != "1":
        return
    out_dir = os.path.join(os.path.dirname(__file__), "debug")
    os.makedirs(out_dir, exist_ok=True)
    logging.warning("SelfLift: debug decoding enabled; intermediate video decodes can substantially increase time and memory")
    from PIL import Image
    for name, lat in latents.items():
        if lat is None:
            continue
        img = vae.decode(lat)
        if img.ndim == 5:
            img = img.reshape(-1, img.shape[-3], img.shape[-2], img.shape[-1])
        frame = (img[0].float().cpu().numpy().clip(0.0, 1.0) * 255).round().astype("uint8")
        Image.fromarray(frame).save(os.path.join(out_dir, name + ".png"))


def _has_reference_audio(conditioning):
    return any(
        ref.get("audio_latent") is not None
        for _, metadata in conditioning
        for ref in metadata.get("minimax_refs", [])
    )


def progressive_sample(model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                       transition_step, lowres_scale, rho, w_min, w_max, latent_upsample, latent_lifter=None,
                       highres_tiling=False, model_hires=None,
                       highres_tiling_mode="spatial", highres_token_chunk=2048, highres_weight_cache_gb=4.,
                       audio_transition_sync=False):
    _validate_schedule(sigmas, transition_step)
    if sigmas.numel() < 2:
        return latent_image
    if not 0.25 <= lowres_scale <= 1.0:
        raise ValueError("SelfLift: lowres_scale must be between 0.25 and 1")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("SelfLift: rho must be between 0 and 1")
    if not 0.0 <= w_min <= w_max <= 1.0:
        raise ValueError("SelfLift: weights must satisfy 0 <= w_min <= w_max <= 1")
    video_input, audio_locked = _split_noise_mask(latent_image)
    noise_mask = _validate_latent_input(video_input)
    model_sampling = model.get_model_object("model_sampling")
    streams, nested = _streams(comfy.sample.fix_empty_latent_channels(
        model, latent_image["samples"], latent_image.get("downscale_ratio_spacial", None),
        latent_image.get("downscale_ratio_temporal", None)))
    video = streams[0].ndim == 5
    use_lcm = _validate_sampling(model_sampling, sampler, allow_lcm=video and nested)
    if (highres_tiling and noise_mask is not None
            and not (use_lcm and highres_tiling_mode == "global_stream")):
        raise ValueError("SelfLift: high-resolution tiling with a noise mask requires H3 LCM and global_stream")
    audio_transition_sync = bool(audio_transition_sync and video and len(streams) > 1)
    resume_index = transition_step - int(audio_transition_sync)
    if audio_transition_sync and sigmas[resume_index] >= 1:
        raise ValueError("SelfLift: audio-reference transition must resume below sigma 1; move transition_step later")
    if use_lcm:
        sampler = _continuous_lcm(sampler, seed, repeat_transition=audio_transition_sync)
        logging.info("[SelfLift LCM] standard sampler with continuous step noise across both stages")
    resume_lcm_after_step = use_lcm and not audio_transition_sync
    hires_base = model_hires if model_hires is not None else model
    if highres_tiling_mode not in ("spatial", "global", "global_ram", "global_stream"):
        raise ValueError("SelfLift: unknown high-resolution tiling mode")
    if highres_tiling and highres_tiling_mode in ("global", "global_ram", "global_stream"):
        high_model = h3_global_tiling.tiled_model(hires_base, highres_token_chunk,
                                                use_ram=highres_tiling_mode == "global_ram",
                                                use_stream=highres_tiling_mode == "global_stream",
                                                weight_cache_gb=highres_weight_cache_gb)
    elif highres_tiling:
        high_model = h3_tiling.tiled_model(hires_base, [tuple(stream.shape) for stream in streams])
    else:
        high_model = hires_base
    if video:
        b, c, t, H, W = streams[0].shape
    else:
        b, c, H, W = streams[0].shape
        t = None
    h = max(2, round(H * lowres_scale / 2) * 2)
    w = max(2, round(W * lowres_scale / 2) * 2)
    low_shape = (b, c, t, h, w) if video else (b, c, h, w)
    high_steps = sigmas.numel() - 1 - resume_index
    logging.info("[SelfLift plan] low_latent=%s target_latent=%s spatial_lift=(%.4f, %.4f) "
                 "low_nfe=%d high_nfe=%d sigma_prediction=%.8g sigma_resume=%.8g "
                 "rho=%.4f weights=(%.4f, %.4f) direct_lift=%s pixel_anchor=%s cfg=%.4f mask=%s hires_model=%s",
                 low_shape, tuple(streams[0].shape), H / h, W / w,
                 transition_step, high_steps,
                 sigmas[transition_step - 1].item(), sigmas[resume_index].item(),
                 rho, w_min, w_max,
                 "skipped" if rho == 1.0 and w_min == 1.0 else "external" if latent_lifter is not None else latent_upsample,
                 rho > 0.0 and w_max > 0.0, cfg,
                 "none" if noise_mask is None else f"{tuple(noise_mask.shape)}",
                 "custom" if model_hires is not None else "same")
    if audio_transition_sync:
        logging.info('[SelfLift audio transition] one joint high-resolution evaluation added; total NFE=%d',
                     sigmas.numel())
    if audio_locked:
        logging.info("[SelfLift audio lock] keeping the original target audio in both stages")

    device = comfy.model_management.intermediate_device()
    source_video = streams[0].to(device)
    audio_streams = [s.to(device) for s in streams[1:]]

    def masked_model(base, video_anchor, m):
        # pin the unmasked region to the clean anchor via a post-CFG x0 blend;
        # ComfyUI's denoise_mask path is unusable here: the high-res resume
        # latent deliberately carries noise, which would contaminate its anchor
        if m is None:
            return base
        patched = base.clone()
        if nested:
            flat_mask = m.reshape(b, 1, -1).repeat(1, 1, c).to(video_anchor.device)
            flat_anchor = video_anchor.reshape(b, 1, -1)
            for s in audio_streams:
                flat_mask = torch.cat([flat_mask, torch.ones_like(s.reshape(b, 1, -1))], dim=-1)
                flat_anchor = torch.cat([flat_anchor, s.reshape(b, 1, -1)], dim=-1)
            hook = _mask_blend_fn(flat_anchor, flat_mask)
        else:
            hook = _mask_blend_fn(video_anchor, m)
        patched.model_options = comfy.model_patcher.set_model_options_post_cfg_function(patched.model_options, hook)
        return patched

    if video:
        low_video = torch.nn.functional.interpolate(
            source_video.float(), size=(t, h, w), mode="trilinear", align_corners=False
        ).to(dtype=source_video.dtype)
    else:
        low_video = torch.nn.functional.interpolate(
            source_video.float(), size=(h, w), mode="bilinear", align_corners=False
        ).to(dtype=source_video.dtype)
    m_full = m_low = None
    if noise_mask is not None:
        if video and noise_mask.shape[2] == 1 and t > 1:
            m_full = noise_mask.expand(b, 1, t, H, W)
        else:
            m_full = noise_mask
        if video:
            m_low = torch.nn.functional.interpolate(
                m_full.reshape(b * t, 1, H, W).float(), size=(h, w), mode="bilinear", align_corners=False
            ).reshape(b, 1, t, h, w)
        else:
            m_low = torch.nn.functional.interpolate(
                m_full.float(), size=(h, w), mode="bilinear", align_corners=False)
        m_low = m_low.clamp(0.0, 1.0)
    low_anchor = low_video
    video_anchor = source_video
    low_latent = _pack([low_video] + audio_streams, nested)
    low_base = model
    if highres_tiling and highres_tiling_mode == "global_stream":
        if hires_base is model:
            low_base = h3_global_tiling.low_stage_model(model, low_shape, highres_weight_cache_gb)
        else:
            # A separate high-stage model can have different patches or LoRAs.
            low_base = h3_global_tiling.prepared_native_model(model, highres_weight_cache_gb)
    low_model = masked_model(low_base, low_anchor, m_low)
    high_model = masked_model(high_model, video_anchor, m_full)
    del source_video, low_video
    del streams
    noise_low = comfy.sample.prepare_noise(low_latent, seed, latent_image.get("batch_index", None))

    total_steps = sigmas.shape[-1] - 1
    total_evaluations = total_steps + int(audio_transition_sync)
    callback = latent_preview.prepare_callback(model, total_evaluations)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    if video:  # keyframe cond latents share the generation grid on MiniMax H3
        positive_low = _resize_keyframes(positive, h, w)
        negative_low = _resize_keyframes(negative, h, w)
    else:
        positive_low, negative_low = positive, negative

    transition = {}
    low_evaluations = 0

    def callback_low(step, x0, x, total):
        nonlocal low_evaluations
        step = low_evaluations
        low_evaluations += 1
        if low_evaluations > transition_step:
            raise RuntimeError("SelfLift: too many low-resolution callbacks for the sampling schedule")
        if step == transition_step - 1:
            if not resume_lcm_after_step:
                transition["state"] = x
            transition["x0"] = x0
        # Preview decoders expect the target grid.  Decode a temporary lifted
        # preview while keeping the sampler state at its true low resolution.
        preview_x0 = x0
        if video:
            preview_streams, preview_nested = _streams(x0)
            preview_video = torch.nn.functional.interpolate(
                preview_streams[0].float(), size=(t, H, W), mode="trilinear", align_corners=False
            ).to(preview_streams[0].dtype)
            preview_x0 = _pack([preview_video] + preview_streams[1:], preview_nested)
            del preview_video, preview_streams
        elif x0.ndim == 4:
            preview_x0 = torch.nn.functional.interpolate(
                x0.float(), size=(H, W), mode="bilinear", align_corners=False
            ).to(x0.dtype)
        result = callback(step, preview_x0, preview_x0, total_evaluations)
        del preview_x0
        low_timer.mark(f"step {step + 1}/{transition_step}" + (" (includes setup)" if step == 0 else ""))
        return result

    # The final low-resolution prediction supplies the clean endpoint to lift.
    # Reference audio uses a fresh joint prediction after the resolution change;
    # other inputs retain the upstream NFE count.
    resolution_scale = (getattr(model.get_model_object("latent_format"), "spacial_downscale_ratio", 1)
                        if video else getattr(model.get_model_object("latent_format"), "spacial_downscale_ratio", 1))
    low_timer = _StageTimer("low_resolution", low_model.load_device, (h, w), resolution_scale)
    log_memory("low_resolution start", low_model.load_device)
    low_result = comfy.samplers.sample(
        low_model, noise_low, positive_low, negative_low, cfg, low_model.load_device,
        sampler, sigmas[:transition_step + 1], low_model.model_options,
        latent_image=low_latent, denoise_mask=_audio_lock_mask(low_latent) if audio_locked else None,
        callback=callback_low, disable_pbar=disable_pbar, seed=seed,
    )
    low_lcm_streams = _streams(low_result)[0] if resume_lcm_after_step else None
    del low_result
    if low_evaluations != transition_step:
        raise RuntimeError(f"SelfLift: expected {transition_step} low-resolution callbacks, received {low_evaluations}; check sampler wrappers")
    low_timer.finish()
    log_memory("low_resolution end", model.load_device)
    transition_timer = _StageTimer("transition", model.load_device, (H, W), resolution_scale)
    x0_streams, _ = _streams(transition.pop("x0"))
    sigma_k = sigmas[transition_step - 1]
    sigma_next = sigmas[transition_step]
    if resume_lcm_after_step:
        # The sampler's returned audio already includes the actual boundary
        # step's noise and is in the right latent format for re-entry.
        auxiliary_next = [state.to(device, copy=True) for state in low_lcm_streams[1:]]
        lcm_same_grid_video = low_lcm_streams[0].to(device) if (h, w) == (H, W) else None
    else:
        low_streams, nested = _streams(transition.pop("state"))
        auxiliary_next = ([state.to(device) for state in low_streams[1:]] if audio_transition_sync else
                          [_euler_step(state.to(device), denoised.to(device), sigma_k, sigma_next)
                           for state, denoised in zip(low_streams[1:], x0_streams[1:])])
        del low_streams
    latent_format = model.get_model_object("latent_format")
    z0_low_vae = latent_format.process_out(x0_streams[0].float()).to(device)
    del low_latent, noise_low, low_lcm_streams, x0_streams, positive_low, negative_low
    transition_timer.mark("prepare_endpoint")
    log_memory("transition endpoint_ready", model.load_device)

    # Artifact-Aware Consistency Lift (Eqs. 4-9); skip branches the weights discard
    need_pix = rho > 0.0 and w_max > 0.0
    need_lat = not (rho >= 1.0 and w_min >= 1.0 and w_max >= 1.0)
    if highres_tiling and highres_tiling_mode == "global_stream":
        # The low-stage graph is finished. The upscaler needs its own
        # workspace before it can return the high-resolution endpoint.
        if release_stage_workspace(model.load_device):
            transition_timer.mark("workspace_reset_before_lift")
        trim_workspace_cache(model.load_device)
    z_lat_vae, z_pix_vae = selflift.paired_lifts(
        z0_low_vae, vae, (H, W), latent_upsample, latent_lifter,
        need_lat=need_lat, need_pix=need_pix)
    transition_timer.mark("paired_lifts")
    log_memory("transition lifts_ready", model.load_device)
    z_lat = latent_format.process_in(z_lat_vae) if z_lat_vae is not None else None
    z_pix = latent_format.process_in(z_pix_vae) if z_pix_vae is not None else None
    z0_high = selflift.artifact_aware_consistency_lift(z_lat, z_pix, rho, w_min, w_max, mask=m_full)
    if m_full is not None:
        # restore the keep-region with the true original instead of any lifted estimate
        m_cast = m_full.to(device=z0_high.device, dtype=z0_high.dtype)
        z0_high = z0_high * m_cast + video_anchor * (1.0 - m_cast)
    if os.environ.get("SELFLIFT_DEBUG", "0") == "1":
        _debug_dump(vae, {
            "z0_low": z0_low_vae,
            "z_lat": z_lat_vae,
            "z_pix": z_pix_vae,
            "z0_high": latent_format.process_out(z0_high),
        })
    z0_high = z0_high.to(device)
    del z0_low_vae, z_lat_vae, z_pix_vae, z_lat, z_pix
    transition_timer.mark("correction_and_debug")
    log_memory("transition correction_ready", model.load_device)

    # Re-noise the corrected video/image endpoint at the sigma of the reused model
    # evaluation, then complete that Euler interval without another denoiser call.
    resume_sigma = sigma_k if audio_transition_sync else sigma_next
    if resume_lcm_after_step:
        if lcm_same_grid_video is None:
            # The original draw matches the low-resolution pack. Draw fresh
            # full-resolution video noise without advancing the shared LCM RNG.
            noise = comfy.sample.prepare_noise(z0_high, seed ^ 0x9E3779B97F4A7C15,
                                               latent_image.get("batch_index", None)).to(z0_high)
            state = model_sampling.noise_scaling(sigma_next, noise, z0_high)
            lcm_same_grid_video = latent_format.process_out(model_sampling.inverse_noise_scaling(sigma_next, state))
            del noise, state
        resume_streams = [lcm_same_grid_video] + auxiliary_next
        resume_latent = _pack(resume_streams, nested)
        del lcm_same_grid_video
    else:
        video_noise = comfy.sample.prepare_noise(z0_high, (seed + 1) % (1 << 64),
                                                 latent_image.get("batch_index", None)).to(z0_high)
        video_state = model_sampling.noise_scaling(sigma_k, video_noise, z0_high)
        # With reference audio, the lifted video and original audio get a
        # joint high-resolution prediction at sigma_k before this interval.
        next_streams = ([video_state] if audio_transition_sync else
                        [_euler_step(video_state, z0_high, sigma_k, sigma_next)]) + auxiliary_next
        resume_streams = [model_sampling.inverse_noise_scaling(resume_sigma, s) for s in next_streams]
        resume_latent = model.model.process_latent_out(_pack(resume_streams, nested))
        del video_noise, video_state, next_streams
    if audio_locked:
        # The high-stage anchor must be the clean source in VAE format,
        # never the low-stage sampler state at its last nonzero sigma.
        resume_video, _ = resume_latent.unbind()
        resume_latent = _pack([resume_video, audio_streams[0]], True)
    resume_noise = _pack([torch.zeros_like(s) for s in resume_streams], nested)
    del z0_high, auxiliary_next, resume_streams
    transition_timer.mark("renoise")
    transition_timer.finish()
    log_memory("transition end / high_resolution start", model.load_device)

    high_evaluations = 0

    def callback_high(step, x0, x, total):
        nonlocal high_evaluations
        step = high_evaluations
        high_evaluations += 1
        if high_evaluations > high_steps:
            raise RuntimeError("SelfLift: too many high-resolution callbacks for the sampling schedule")
        result = callback(step + transition_step, x0, x, total_evaluations)
        high_timer.mark(f"step {step + 1}/{high_steps}" + (" (includes setup)" if step == 0 else ""))
        return result

    high_timer = _StageTimer("high_resolution", model.load_device, (H, W), resolution_scale)
    if highres_tiling:
        logging.info("[SelfLift plan] high-resolution tiling mode=%s token_chunk=%d", highres_tiling_mode, highres_token_chunk)
    out = comfy.samplers.sample(high_model, resume_noise, positive, negative, cfg, model.load_device,
                                sampler, sigmas[resume_index:], high_model.model_options,
                                latent_image=resume_latent,
                                denoise_mask=_audio_lock_mask(resume_latent) if audio_locked else None,
                                callback=callback_high,
                                disable_pbar=disable_pbar, seed=seed)
    del resume_latent, resume_noise
    if high_evaluations != high_steps:
        raise RuntimeError(f"SelfLift: expected {high_steps} high-resolution callbacks, received {high_evaluations}; check sampler wrappers")

    result = latent_image.copy()
    result["samples"] = out.to(device=comfy.model_management.intermediate_device(),
                                dtype=comfy.model_management.intermediate_dtype())
    if audio_locked:
        output_video, _ = result["samples"].unbind()
        result["samples"] = _pack([output_video, audio_streams[0].to(output_video.device)], True)
    high_timer.finish()
    log_memory("high_resolution end", model.load_device)
    return result


class SelfLiftH3Sampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Model used for the low-resolution stage and, by default, the target-resolution stage."}),
            "positive": ("CONDITIONING", {"tooltip": "Positive conditioning, including prompts and reference assets."}),
            "negative": ("CONDITIONING", {"tooltip": "Negative conditioning. Whether it is evaluated depends on guidance strength and model patches."}),
            "vae": ("VAE", {"tooltip": "Video VAE used by experimental pixel-anchor correction. Keep this connection for workflow compatibility."}),
            "latent_image": ("LATENT", {"tooltip": "Target-resolution audio/video latent defining output size and duration. With a noise mask, use standard LCM plus Global stream, or disable high-resolution tiling."}),
            "sampler": ("SAMPLER", {"tooltip": "Standard Euler or LCM from KSamplerSelect. Audio references add one joint high-resolution evaluation for both samplers."}),
            "sigmas": ("SIGMAS", {"tooltip": "Noise schedule from the upstream scheduler. Controls total sampling steps and the denoising trajectory."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Random seed. Use the same seed and Fixed seed behavior when comparing settings."}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Conditioning guidance strength. Tested value for this setup: 1.0. Higher values may change the look and require negative-conditioning evaluations; this is not a quality level."}),
            "transition_step": ("INT", {"default": 6, "min": 1, "max": 10000, "tooltip": "Number of low-resolution evaluations. Typical setup: 6 of 10 upstream steps, followed by 4 target-resolution steps. Audio references add one joint transition evaluation (6 + 5). Must be smaller than the upstream step count."}),
            "lowres_scale": ("FLOAT", {"default": 0.60, "min": 0.25, "max": 1.0, "step": 0.05, "tooltip": "Low-resolution width and height relative to the target. Tested value: 0.60. Lower values usually save compute but may lose small details; higher values cost more. This is not a pixel-count ratio."}),
            "rho": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Experimental pixel-anchor correction fraction. Default 0 uses only the learned latent upscaler and skips VAE decoding/re-encoding. Raising it costs more and does not guarantee better quality. Correction strength controls appear when this is above 0."}),
            "w_min": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Minimum blend strength inside corrected regions. Must not exceed the maximum. Inactive when pixel correction is 0."}),
            "w_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Maximum blend strength inside corrected regions. Must not be below the minimum. Inactive when pixel correction is 0; setting this maximum to 0 also disables correction."}),
            "upscaler_model": _upscaler_input(),
        }, "optional": {
            "model_hires": ("MODEL", {"tooltip": "Optional model or LoRA configuration for the target-resolution stage. Must use the same architecture and latent format. Leave disconnected to reuse the main model."}),
            "highres_tiling": ("BOOLEAN", {"default": True, "label_on": "On", "label_off": "Off", "tooltip": "Save intermediate VRAM during target-resolution sampling while retaining full global context. Global stream requires native SLA/sol-attn. When disabled, mode, token chunk and weight cache controls have no effect."}),
            "upscaler_unload": ("BOOLEAN", {"default": True, "label_on": "On", "label_off": "Off", "tooltip": "Unload the latent upscaler immediately after the lift to make room for target-resolution sampling. Recommended on 16 GiB GPUs."}),
            "highres_tiling_mode": (["global_stream", "global"], {"default": "global_stream", "tooltip": "Global stream: recommended with native SLA/sol-attn; GPU head groups retain full context. Global: compatibility path, including models without native sparse attention; may use more VRAM. Spatial/RAM options are accepted only for legacy workflows."}),
            "highres_token_chunk": ("INT", {"default": 4096, "min": 128, "max": 16384, "step": 128, "tooltip": "Tokens processed per projection/feed-forward batch; global stream also batches model input and final output projections. This is not a spatial tile, frame count or attention window. Smaller batches usually save intermediate VRAM but add overhead. Tested: 4096 on a 16 GiB GPU. Does not control latent-upscaler temporal windows."}),
            "highres_weight_cache_gb": ("FLOAT", {"default": 4., "min": 0., "max": 64., "step": .5, "tooltip": "Resident model-weight cache budget in GiB, only for global stream with DynamicVRAM. Not total GPU memory or system RAM. Smaller budgets leave more workspace but may increase transfers. Tested: 4 on a 16 GiB GPU. 0 keeps the automatic policy; it does not disable caching."}),
            # Preserve the previous widget slot for saved workflows. Audio locking now follows the input.
            "audio_mode": (["reference", "lock_target"], {"default": "reference"}),
            "target_audio": ("AUDIO", {"lazy": True, "tooltip": "Connect a recording or separated vocals to automatically lock the target timeline for lip sync. Leave this empty for ordinary sampling or upstream audio references."}),
            "audio_vae": ("VAE", {"lazy": True, "tooltip": "MiniMax H3 audio VAE. Used only when Target audio is connected."}),
            "upscaler_sharpness": ("INT", {"default": 1, "min": 1, "max": 6, "step": 1,
                "tooltip": "MiniMax H3 2D v1 only. 1 preserves the original appearance best. Higher tiers sharpen details and may shift colors. 6 is the sharpest."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "selflift"

    @classmethod
    def VALIDATE_INPUTS(cls, highres_tiling_mode="global_stream"):
        # Preserve explicit legacy tiling values without advertising them.
        if highres_tiling_mode not in ("global_stream", "global", "spatial", "global_ram"):
            return "SelfLift: unsupported high-resolution tiling mode"
        return True

    def check_lazy_status(self, **inputs):
        if "target_audio" not in inputs:
            return []
        if inputs["target_audio"] is None:
            return ["target_audio"]
        return ["audio_vae"] if "audio_vae" in inputs and inputs["audio_vae"] is None else []

    def sample(self, model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
               transition_step, lowres_scale, rho, w_min, w_max, upscaler_model, model_hires=None, highres_tiling=False,
               upscaler_unload=True, highres_tiling_mode="global_stream", highres_token_chunk=4096,
               highres_weight_cache_gb=4., audio_mode="reference", target_audio=None, audio_vae=None,
               upscaler_sharpness=1):
        if rho == 0.0 and upscaler_model == "none":
            raise ValueError(
                "SelfLift H3: rho=0 with upscaler_model=none disables both SelfLift-zero correction "
                "and external latent upscaling; choose rho>0 or select an external H3 upscaler."
            )
        lifter = None
        if upscaler_model != "none":
            if rho > 0.0 and w_max > 0.0:
                logging.warning("SelfLift H3: rho > 0 with an external upscaler is a hybrid experiment; select upscaler_model=none to test the paper's SelfLift-zero direct route")
            lifter = lambda z, hw: h3_upscaler.learned_latent_lift(
                z, hw, upscaler_model, force_unload=upscaler_unload, sharpness=upscaler_sharpness)
        if target_audio is not None:
            if audio_vae is None:
                raise ValueError("SelfLift H3: connect the H3 Audio VAE when locking Target audio")
            latent_image = _lock_target_audio(latent_image, target_audio, audio_vae)
        with corrected_sparse_tokens():
            return (progressive_sample(model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                                       transition_step, lowres_scale, rho, w_min, w_max, "nearest",
                                       latent_lifter=lifter, highres_tiling=highres_tiling, model_hires=model_hires,
                                       highres_tiling_mode=highres_tiling_mode, highres_token_chunk=highres_token_chunk,
                                       highres_weight_cache_gb=highres_weight_cache_gb,
                                       audio_transition_sync=_has_reference_audio(positive)),)


class SelfLiftImageSampler:
    """SelfLift-zero for compatible rectified-flow image backbones."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "vae": ("VAE", {"tooltip": "VAE used for the pixel re-encode anchor at the resolution transition."}),
            "latent_image": ("LATENT", {"tooltip": "Target-resolution latent defining the output size. Existing latent content and noise masks are accepted."}),
            "sampler": ("SAMPLER", {"tooltip": "Standard Euler only; SelfLift reuses its transition-step prediction to keep the original NFE count."}),
            "sigmas": ("SIGMAS",),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "transition_step": ("INT", {"default": 6, "min": 1, "max": 10000, "tooltip": "Number of low-resolution denoiser evaluations. Paper: 3 of 4 for FLUX.2-Klein, 6 of 8 for Z-Image-Turbo."}),
            "lowres_scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 1.0, "step": 0.05, "tooltip": "Spatial scale of the low-resolution prefix (paper: 0.5)."}),
            "rho": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Fraction of locations corrected toward the pixel-VAE anchor. Paper: 0.4 for FLUX.2-Klein, 0.3 for Z-Image-Turbo."}),
            "w_min": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            "w_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "latent_upsample": (["nearest", "bilinear"], {"default": "nearest", "tooltip": "Interpolation for the direct latent lift (paper: nearest)."}),
        }, "optional": {
            "model_hires": ("MODEL", {"tooltip": "Optional: model used for the high-resolution stage instead of `model` (e.g. a different checkpoint or LoRA stack). Must share the same architecture and latent format. The low-resolution prefix always runs on `model`."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "selflift"

    def sample(self, model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
               transition_step, lowres_scale, rho, w_min, w_max, latent_upsample, model_hires=None):
        return (progressive_sample(model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                                   transition_step, lowres_scale, rho, w_min, w_max, latent_upsample,
                                   model_hires=model_hires),)


class SelfLiftH3TST:
    """Training-free Temporal State Transport correction (arXiv:2609.08505) for MiniMax H3."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "tau": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05,
                              "tooltip": "Homeostatic correction strength; 0.2 is the paper setting. 0 disables correction while keeping the diagnostic active."}),
            "log_diagnostics": ("BOOLEAN", {"default": True, "label_on": "Diagnostics: on", "label_off": "Diagnostics: off",
                                            "tooltip": "Log per-forward Spectral Tension and correction statistics to the console. Note: TST is skipped with a warning when highres_tiling is enabled on the SelfLift sampler."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "selflift"

    def patch(self, model, tau, log_diagnostics):
        return (h3_tst.patch_model(model, tau, log_diagnostics),)


def _lock_target_audio(av_latent, audio, audio_vae):
    """Make a fixed target-audio stream from a recording at time zero."""
    streams, nested = _streams(av_latent["samples"])
    if (not nested or len(streams) != 2 or streams[0].ndim != 5
            or streams[1].ndim != 4 or streams[1].shape[1:3] != (32, 2)):
        raise ValueError("SelfLift audio lock requires a MiniMax H3 joint video/audio latent")
    video, target = streams
    waveform = audio["waveform"]
    if (waveform.ndim != 3 or waveform.shape[0] not in (1, target.shape[0])
            or waveform.shape[1] not in (1, 2) or not waveform.shape[-1]):
        raise ValueError("SelfLift audio lock expects nonempty mono or stereo audio and a matching batch")
    rate = audio_vae.audio_sample_rate
    hop = getattr(getattr(audio_vae, "first_stage_model", None), "samples_per_latent", None)
    if rate != 32000 or hop != 800:
        raise ValueError("SelfLift audio lock requires the MiniMax H3 audio VAE")
    if audio["sample_rate"] != rate:
        waveform = comfy.audio.resample(waveform, audio["sample_rate"], rate)
    samples = target.shape[-1] * hop
    if waveform.shape[-1] > samples:
        raise ValueError("SelfLift audio lock: target video is shorter than the input recording")
    waveform = waveform.expand(target.shape[0], 2, -1)
    waveform = torch.nn.functional.pad(waveform, (0, samples - waveform.shape[-1]))
    encoded = audio_vae.encode(waveform.movedim(1, -1))
    if encoded.shape != target.shape:
        raise ValueError("SelfLift audio lock: encoded audio does not match the target timeline")

    video_input, _ = _split_noise_mask(av_latent)
    video_mask = _validate_latent_input(video_input)
    if video_mask is None:
        video_mask = video.new_ones((video.shape[0], 1, 1, *video.shape[-2:]))
    result = av_latent.copy()
    result["samples"] = _pack([video, encoded.to(video.device)], True)
    result["noise_mask"] = _pack([video_mask, encoded.new_zeros((1, 1, 1, 1))], True)
    return result


class SelfLiftH3AudioLock:
    """Compatibility for workflows saved before the main sampler gained audio modes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"av_latent": ("LATENT",), "audio": ("AUDIO",), "audio_vae": ("VAE",)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "lock"
    CATEGORY = "selflift"

    def lock(self, av_latent, audio, audio_vae):
        return (_lock_target_audio(av_latent, audio, audio_vae),)


NODE_CLASS_MAPPINGS = {
    "SelfLiftH3Sampler": SelfLiftH3Sampler,
    "SelfLiftH3AudioLock": SelfLiftH3AudioLock,
    "SelfLiftImageSampler": SelfLiftImageSampler,
    "SelfLiftH3TST": SelfLiftH3TST,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SelfLiftH3Sampler": "selflift-Fish",
    "SelfLiftH3AudioLock": "SelfLift H3 Lock Target Audio",
    "SelfLiftImageSampler": "SelfLift Progressive Sampler (Image)",
    "SelfLiftH3TST": "H3 Temporal State Transport (TST)",
}
