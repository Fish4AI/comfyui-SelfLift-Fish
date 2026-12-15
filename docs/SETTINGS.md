# Settings and troubleshooting

## Main controls

| Display label | Backend key | Effect |
| --- | --- | --- |
| Seed / Seed behavior | `seed` / frontend seed control | Use Fixed and an unchanged seed for comparisons. |
| Low-resolution steps | `transition_step` | Number of early low-resolution evaluations, not total steps. Six of ten normally leaves four target-resolution steps. Audio references add one joint transition evaluation (6 + 5); image-only references retain 6 + 4. Increasing it usually reduces work but leaves less target-resolution refinement. Must be less than upstream total steps. |
| Low-resolution scale | `lowres_scale` | Width and height fraction. 0.60 means about 36% of video spatial positions after rounding; duration stays unchanged. Smaller can lose small details and is not a guaranteed proportional compute reduction. |
| Upscaler model | `upscaler_model` | Learned latent lift at the transition. Changing weights changes reconstruction and performance. None requires a usable pixel-correction route. |
| Sharpness (2D) | `upscaler_sharpness` | Select the [MiniMax H3 2D conv v1](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) checkpoint with its original filename to show this control. Tier 1 (default) favors fidelity. Higher tiers sharpen edges and can shift colors. Tier 6 is the sharpest. 3D models ignore this setting. |
| Stage 2 memory saving | `highres_tiling` | Global stream also chunks large first-stage video grids on CUDA when both stages use the same model. The first stage keeps all attention heads together. Mode/chunk/cache are inactive when off. |

The total sigma schedule, duration, output dimensions and sparse-attention mode
remain upstream controls. No duplicate total-step or resolution controls are
added here.

## Automatic audio-reference handling

Reference audio (including the encoded soundtrack of a reference video) adds one
joint high-resolution audio/video evaluation at the resolution switch. No new
workflow control is needed. Image-only references retain the upstream step count.
This extra evaluation cost about 12–14% more sampling time in the tested audio
scene. If no resolution switch is needed, the existing direct path remains.

The optional token-budget correction is separate: its bundled native core runs
only with comfy-kitchen **0.2.40**, **Windows x64**, an **sm_120 GPU**, and a driver
supporting **CUDA 13.1 or newer**. It was tested on RTX 5070 Ti. Unsupported
environments or a missing/unloadable binary keep native attention and emit a
notice; the audio-reference transition improvement still applies. The correction
also applies to image-only sampling on a supported stack, so outputs need not
match the previous release bit for bit. [Test results](AUDIO_REFERENCE_UPDATE.md).

## Advanced controls

| Display label | Default | Meaning |
| --- | --- | --- |
| cfg | 1.0 | Conditioning guidance. Moving away from 1 can enable negative-conditioning evaluations and increase work; higher is not a quality level. |
| Pixel correction coverage | 0 | `rho`: fraction of high-risk latent locations corrected toward a pixel-VAE anchor. Not blend strength. Positive coverage and positive maximum strength invoke video decode, resize and re-encode, even for small coverage. |
| Correction strength min / max | 0.5 / 1.0 | `w_min/w_max`: blend strength within selected locations. Min must not exceed max. Inactive at coverage 0; max 0 also disables the pixel branch. |
| Unload upscaler | On | Releases upscaler residency after the lift. Recommended for the tested 16 GB system. |
| Memory-saving mode | Global stream | Recommended native sparse path; Global is the broader compatibility alternative. |
| Token chunk size | 4096 | Projection/MLP batches, also input/output batches in Global stream. Smaller generally reduces intermediate demand but adds overhead. It is not an attention window, spatial crop or frame count. It does not set the upscaler's temporal window. |
| Weight cache budget (GiB) | 4 | Global stream treats this as a ceiling. On a 16 GiB GPU, stage 1 caps it at 2 GiB from 65,536 video tokens when both stages share the model. Stage 2 caps it at 1.5 GiB from 196,608 video tokens. Smaller user limits are preserved. Set 0 for automatic caching without either cap. |

Advanced settings default to collapsed, including after loading workflows.
Collapsing does not reset values. The button reports non-default cfg, active
pixel correction or required correction when no learned upscaler is selected.
Selecting None expands the section without silently changing settings.

Inactive mode/chunk/cache controls are hidden when memory saving is off; cache
is hidden outside Global stream; correction strengths are hidden at coverage 0.
Hidden values stay serialized. Converted widget inputs remain controlled by
ComfyUI so existing connections are preserved.

## Inputs and supported paths

- `model_hires` optionally uses a second model/LoRA stack at target resolution.
  It must share the architecture and latent format. Leave unconnected to reuse
  the main model.
- `vae` is needed by the pixel-anchor route. Keep the connector for compatibility
  even when coverage 0 skips that route.
- Global stream requires ComfyUI native H3 sparse patches (SLA or sol-attn).
  VSA is explicitly not adapted. Global can use the native dense path.
- Global-context chunking supports the native attention configurations above.
- Audio references add one joint audio-video evaluation at the resolution
  transition with standard Euler and LCM. Set the transition after the
  schedule has dropped below sigma 1.
- Connect reference audio to the upstream H3 conditioning node as usual.
  For lip sync, connect a recording to **Target audio (lip sync)** and connect
  the H3 **Audio VAE**. The sampler automatically locks the recording in both
  stages. With **Target audio (lip sync)** disconnected, it follows the
  upstream workflow. Send the original audio to the video combiner for export.
  The recording must fit within the target duration.
- A latent noise mask uses the Set Latent Noise Mask convention: 0 preserves
  the original video latent, and 1 allows generation. Audio continues to be
  sampled. To combine a mask with high-resolution tiling, select standard LCM
  from KSamplerSelect and choose Global stream.
- Standard BF16/FP16/FP32, native TensorWise INT8, scaled FP8 E4M3 and native
  W4A8/W6A8 grouped QKV weights in the standard checkpoint layout are supported.
  This includes the official H3 FL2VA/Ref2VA scaled FP8 checkpoints;
  their input/weight scales are retained across head and token chunks. Other
  quantization layouts/custom transforms may be rejected.
- Global stream reuses identical input normalization/modulation across head
  groups within the current block call. Native FP8 input quantization can also
  be reused with its original scale. Eligible BF16 ConvRot INT8 projections
  on the Comfy Kitchen 0.2.42 CUDA backend cache the integer input and its row scales up
  to 768 MiB. Other paths retain the 256 MiB cap. Both budgets keep 2 GiB of
  reported free device memory as headroom. Chunks that do not fit use the
  native projection. This is separate from the weight cache and requires no
  workflow settings. Activations are reused only within the current block call.
- With Global stream enabled, reference-conditioned low-resolution forwards
  also use the selected weight-cache budget and block-local prepared weights.
  Their native attention, projections and MLP kernels are retained. Low-stage
  forwards without reference blocks keep the original path.
- The image sampler and TST node from upstream are retained. Their presence does
  not mean all combinations with the H3 global paths are supported.

## Common issues

**Duplicate nodes or wrong frontend:** keep one SelfLift installation, move
backups outside `custom_nodes`, restart ComfyUI and hard-refresh the browser.
The backend ID remains `SelfLiftH3Sampler`.

**Global stream reports a patch/quantization mismatch:** use a supported native
H3/SLA/sol-attn setup, or use Global where applicable. Do not silently replace
the sparse mode or model to obtain a superficially successful run.
If an official scaled FP8 model reports that only `TensorWiseINT8Layout` is
supported, update selflift-Fish and restart ComfyUI: that message comes from
the version before scaled FP8 support was added.

**Long videos still run slowly or exhaust memory:** keep cfg at the model's
appropriate value, examine duration/resolution/reference tokens, inspect the
timing logs, and tune chunk/cache within available VRAM. Host RAM and weight
offloading remain relevant. Shared GPU memory counters include mapped/staged
memory and do not by themselves prove driver paging.

**Changing pixel coverage unexpectedly slows the transition:** any enabled
pixel-anchor route needs VAE decode/re-encode. Coverage 0 with a learned
upscaler is the tested default. None plus coverage 0 disables both useful routes
and is rejected.

**Background instability:** verify memory saving uses Global stream or Global,
not a restored legacy Spatial value. Keep seed, prompt and attention settings
fixed when comparing. Global context addresses the independent-crop issue;
model-generated artifacts can still occur.

**Profiling:** `[SelfLift timing]` reports complete step/stage wall time.
`[SelfLift global stream forward]` is a forward diagnostic, not the complete
workflow timer. Optional `SELFLIFT_TIMING_SYNC`, `SELFLIFT_MEMORY_LOG`,
`SELFLIFT_DEBUG` and `SELFLIFT_TST_EXACT` are diagnostic features; extra decoding
or synchronization can add time and memory use.
