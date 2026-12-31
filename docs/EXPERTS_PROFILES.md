# Experts profiles: change the style without a LoRA

[Back to the README](../README.md)

An experts profile is a small file that pushes MAGI-2 toward a style, such as anime. The model stays as it is: nothing is trained, converted or removed. You need no style word in the prompt.

@@GRID1@@

*Same prompt and same seed in each pair. No prompt mentions a style.*

> **Experimental.** It works with **EntroPack** models. We tested it on EntroPack 3.4b with an RTX 5090. Tell us how it goes with other versions.

## Use a profile

1. Get the anime profile. In the folder of this node, run:

   ```
   python download_models.py --profiles
   ```

   Or download it from [Hugging Face](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/magi2-profiles) and put it in `ComfyUI/models/magi2-profiles`.
2. Open [`t2v_experts_profile.json`](../examples/t2v_experts_profile.json).
3. Choose your EntroPack model in *Load Model*.
4. Press **R**, choose the profile in **MAGI-2 · Use Experts Profile**, and queue.

In your own workflow, put **Use Experts Profile** between *Load Model* and *Sampler*.

| `strength` | What it does |
| --- | --- |
| `0` | Off. The video is made as if the node were not there |
| `0.5` | A lighter push |
| `1` | Normal. Start here |
| `1.5` to `2` | Stronger, with more contrast |
| below `0` | Away from the style |

## Make your own profile

1. Open [`create_experts_profile.json`](../examples/create_experts_profile.json) and choose your EntroPack model.
2. Fill in the fields:

   | Field | What to write | Example |
   | --- | --- | --- |
   | `file_name` | The name of the new file | `watercolor` |
   | `style` | The look you want | `soft watercolor painting, visible paper, loose brush strokes` |
   | `compare_with` | The look to move away from. Leave it as it is for most styles | `realistic live-action film…` |
   | `scenes` | What happens, **without words about style** | see below |

3. Queue. When it ends, the file is in `ComfyUI/models/magi2-profiles`.
4. **Look at the clips it made.** The second half shows your style. If they do not look like the style you want, describe it better and make the file again.
5. Press **R** and choose the file in *Use Experts Profile*.

You do this once per style. After that you only need the file, and you can share it.

### Your own scenes

Separate the scenes with a line that has only `---`:

```
A young woman walks through a market street and looks at the camera.
---
A knight runs across a stone bridge and swings a sword.
---
A small dog plays with a ball in a garden.
---
A city street at night in the rain, cars pass.
```

You can also save them in a `.txt` file and put its full path in `scenes_file`, for example `C:\scenes\my_scenes.txt`. The file is then used instead of the field. A file without `---` also works: every line is one scene.

Tips for a good profile:

- **Mix the scenes**: people, action, animals and places. With faces only, the style can be weak in a landscape.
- **Keep style words out of the scenes.** Put them in `style`.
- **More scenes take longer.** 2 is the minimum and there is no maximum. Every 4 scenes are one more run.

## Time and size

@@NUMBERS@@

## How it works

MAGI-2 has 147,456 *experts*, small networks that each know something. Every expert has 2,048 *neurons*. That makes 302 million neurons, and not all of them do the same work in every style.

**Making a profile**

1. The node makes each scene twice, once in your style and once in the other look.
2. While it works, it measures how much each neuron adds to the picture.
3. It compares both sides. A neuron that works more in your style gets a high level, one that works more in the other look gets a low level. Because the scene is the same, most of the difference is the style.
4. It saves one of five levels for every neuron. That is the whole file.

**Using a profile**

The neurons with a high level get more strength and those with a low level get less. The total work of each group of experts stays the same, so the picture does not get too strong or too weak. Only the picture is changed, not the sound or the text.

Think of a choir: you do not send anybody home, you ask some singers to sing louder and others softer.

Giving some neurons more strength to steer a model is a known idea from language models. This is our version for the experts of MAGI-2.

## Profile or LoRA?

| | Experts profile | LoRA |
| --- | --- | --- |
| Needs a dataset | No, only words | Yes |
| Needs training | No | Yes |
| Can teach something new | **No**, it uses only what MAGI-2 already knows | Yes |

## Limits

- **The scene changes too.** The framing, clothes and details are not the same as without the profile.
- **The style is general.** It does not copy one artist or one film. Our anime profile sometimes looks more like a western cartoon.
- **EntroPack only for now.** Other models stop with a clear message.
- A model with experts or neurons removed (pruned) cannot use a profile.
- Sampling with a profile takes a little longer, see [Time and size](#time-and-size).

## More tests

@@MORE@@

## Something is wrong?

| Problem | Try |
| --- | --- |
| The profile is not in the list | Check that it is in `ComfyUI/models/magi2-profiles`, then press **R** |
| *Experts profiles work with EntroPack models for now* | Choose an EntroPack model in *Load Model* |
| The style is too weak | Raise `strength` to 1.5, or make the profile with more and different scenes |
| The picture looks strange | Lower `strength` to 0.5 |
| Red nodes | Update the nodes and restart ComfyUI |
