# Nodes

[Back to the README](../README.md)

New workflows use *Load Model*, *Text Encode*, *Empty Latent*, *Sampler* and *Decode*. The nodes under `MAGI-2/legacy` keep old workflows working.

| Node | Category | Purpose |
| --- | --- | --- |
| **`MAGI-2 · Memory & Swap`** | `MAGI-2/loading` | GPU preset (`Auto (Detect GPU)`, `8-12 GB`, `16 GB`, `24 GB`, `32 GB`, `Manual`), expert batching, token chunk, prefetch, `O_DIRECT` toggle, RAM/VRAM cache |
| **`MAGI-2 · Load Model`** | `MAGI-2/loading` | Auto-discovers single `.safetensors` files, `qtip_2bit_sharded/` or `w4a8_sharded/` under `models/diffusion_models` (or legacy `models/magi2`, plus optional external NVMe override) |
| **`MAGI-2 · Load LoRA`** | `MAGI-2/loading` | Optional LoRA from `models/loras`, connected between `Load Model` and `Sampler`; chain several to combine them |
| **`MAGI-2 · Text Encode`** | `MAGI-2` | Prompt encoding via built-in W4A8 `Qwen3.5-27B` (`0.90 GiB` VRAM, also supports R2V `references`) OR optional native ComfyUI **`Load CLIP`** wire (`clip`); auto-converts `@ImageN/@VideoN/@AudioN` tags (when `references` is connected) and official Enhancer JSON → Markdown |
| **`MAGI-2 · Prompt Formatter`** | `MAGI-2` | Optional helper node (pure Python, zero VRAM): converts Prompt Guide `@tags` to MAGI-2 slot labels, renders official Enhancer JSON captions to exact MAGI-2 Markdown, or combines 3-part prose blocks into a `STRING` |
| **`MAGI-2 · Prompt Batch`** | `MAGI-2` | Stack **1..16 distinct prompts** (split by `---`, blank line, or newline) into one `MAGI2_COND` (supports chaining via `cond_append` and optional native `CLIP`) — generates all prompts in **1 SSD pass!** |
| **`MAGI-2 · Reference Media (R2V)`** | `MAGI-2` | Add reference image, video (optionally with its own audio track), or standalone audio in chain order (`ref_1`, `ref_2`, ... / `figure_1`, `video_1`, `audio_1`) |
| **`MAGI-2 · Encode References (R2V)`** | `MAGI-2` | Encode chained R2V references via `Wan2.2_VAE.pth` (images/videos) and `EAR_VAE` (audio, 44.1 kHz) for `Sampler` |
| **`MAGI-2 · Encode First Frame`** | `MAGI-2` | Image-to-Video opening frame encoder using `Wan2.2_VAE.pth` |
| **`MAGI-2 · Sampler`** | `MAGI-2` | Joint video + stereo audio sampling with Triton grouped MoE, multi-prompt & `batch_size` (1..16 total clips), `cache_mode` (`Off` / `Fast` / `Turbo`), `attention_backend` (`Default` / `Flash H8` / `SageAttention` / `Sol Sparse` / `Spark`), 17 samplers / 9 schedulers + optional native **`SAMPLER`** & **`SIGMAS`** wires |
| **`MAGI-2 · Decode Video & Audio`** | `MAGI-2` | Tiled OOM-safe `TurboVAED` + `EAR_VAE` (`clip_index` for batches) outputting `(IMAGE, AUDIO, FLOAT fps)` straight into `CreateVideo` → `SaveVideo` |
| **`MAGI-2 · Decode Batch (All Clips)`** | `MAGI-2` | Decodes **every clip** from a multi-prompt or `batch_size > 1` run (loads `TurboVAED` & `EAR_VAE` once) and outputs ComfyUI lists straight into ONE `CreateVideo` → `SaveVideo` |

## Helpers in the new workflows

| Where | What it does |
| --- | --- |
| *Hardware Advisor* | Reads your card, RAM and models. **Apply to MAGI-2 Nodes** fills in the settings |
| *Hardware Advisor*: time | Set `width`, `height`, `seconds` and `fps`, and the panel shows about how long that video takes on your PC, the memory it needs and the longest one that fits. `0` uses the recommended size and the length in *Empty Latent* |
| *Hardware Advisor*: **Measure Speed** | Measures the SSD with your model files and the card, in about 5 seconds. The estimate uses both. After you make a similar video, its real time corrects the estimate |
| *Hardware Advisor*: **Copy** | Copies your PC, your settings and the suggestion as plain text, ready to paste when you ask for help |
| *Sampler*, `lcm` | Jumps to the finished video at every step and adds new noise. Made for fast LoRAs with few steps. It keeps sound and video on their own schedules, also when you connect ComfyUI's *KSamplerSelect*. `euler` stays the recommended choice for the DMD2 LoRA |
| *Load Model*, *Load LoRA*: paths | `model_path_override` and `lora_path_override` take the full path of a file outside the ComfyUI folders. They are advanced inputs: show them from the node |
| *Sampler* panel | A moving preview after every step, and the expected time once you have made a first video. The preview uses the small decoder [lighttaew2_2](https://huggingface.co/lightx2v/Autoencoders) by LightX2V |
| *Load Saved Clip* | Opens a video that was saved in `output/magi2_saved` because decoding failed. Connect it to *Decode* |
| *Load Model*, `ram_gb` | 0 is automatic: it uses most of the RAM that is free |
| *Load LoRA*, `skip_layers` | `auto` leaves out layers 0, 1, 38 and 39 of the fast LoRAs, which cause coloured stains and dark pictures. `none` uses all layers |
| *Empty Latent*, `guide_audio` | Connect *Load Audio*: the video follows your sound. In our test, three drum hits landed within one frame of the sound |

`skip_layers`, the guide sound, the moving preview and the time estimate were inspired by [ComfyUI-MAGI2-Mamad](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad). The code here is our own.

## Optional: faster, longer or larger videos

All of these are off until you turn them on. They are new, so compare them with a normal video first.

| Option | What it does |
| --- | --- |
| *Refiner* node | Goes between *Sampler* and *Decode*. Makes a finished 12.5 fps clip about twice as large and 25 fps, in one step. The sound stays the same. See below |
| *Sampler*, `grow` | The video starts small, where the scene is decided, and grows to its full size. For large or long videos. *Grow: Own Sizes* sets the sizes and steps by hand |
| *Sampler*, `grow_upscaler` | How Grow enlarges the video. *Pixels* uses the Wan2.2 VAE and gives the cleaner picture. *Latent Upscaler* (experimental) can leave fine streaks on cloth and skin, but takes about a second and little VRAM: 0.3 s instead of 34 s for 1280x720 with 125 frames on an RTX 3090. Download [`latent_upscaler_wan22_48ch_v2.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/latent_upscaler/latent_upscaler_wan22_48ch_v2.safetensors?download=true) (16 MB) to `models/latent_upscale_models/`. Only for Grow; to enlarge a finished video use the *Refiner*. The weights are for [non-commercial research use](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/latent_upscaler) |
| *Sampler*, `attention_backend`: `Similar` | The first half of the steps reads everything. After that, every part reads the most similar parts exactly and the rest in short form |
| *Long Video* node | Goes between *Empty Latent* and *Sampler*. Every part looks at the seconds around it, not at the whole video. Things that leave the picture can come back different |
| *Load LoRA*, `first_step` and `last_step` | Uses the LoRA only in these steps |
| *Load Model*, `keep_in_ram` | For several videos in a row with a QTIP version. The model stays in RAM after a video, and that RAM is not free for other programs |

### Refiner

Open [`t2v_refiner.json`](../examples/t2v_refiner.json). It needs two downloads:

| File | Folder |
| --- | --- |
| [`magi2_refiner_int8_convrot.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/magi2_refiner/magi2_refiner_int8_convrot.safetensors?download=true) (7.0 GB) **or** [`magi2_refiner_bf16.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/magi2_refiner/magi2_refiner_bf16.safetensors?download=true) (13.5 GB) | `models/diffusion_models/magi2_refiner/` |
| [`magi2_refiner_distill_1step_lora.safetensors`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_refiner_distill_1step_lora.safetensors?download=true) (1.18 GB), made by [gc558](https://huggingface.co/gc558/MAGI-2-preview-F1-Distill-RL-LoRAs) | `models/loras/` |

Take INT8 unless you want the original precision. On the same clip and seed the two pictures are almost identical (52 dB PSNR over 17 frames). INT8 needs about half the RAM, and the same VRAM. On an RTX 5090 the step took 21.8 s with INT8 and 18.7 s with BF16, for 5 s at 1360x752. The three original shards also still work. If you already have the LoRA as `adapters.pt`, keep it: it has the same values, and the node lists it too.

A 5 s clip of 896x512 becomes 1920x1088. On an RTX 5090 that took 33 s with BF16, plus 32 s to load the weights, with 10.6 GiB of VRAM. With INT8 it took 39 s, plus 12 s to load, with 10.1 GiB.

Start from 896x512 if you can: faces change more when the clip is smaller. The clip must be made at 12.5 fps.
