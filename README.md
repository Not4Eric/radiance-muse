# Radiance, tuned for Muse Glimmer 1.5 on a 16 GB AMD card

A fork of [Radiance](https://git.radiance.stilldeadco.de/radiance/radiance-ro) 2.13.0 by Deadcode and contributors. It fits Muse Glimmer 1.5 30B, its draft model and a 262,144-token context into the 16 GB of an RX 9070 XT.

The upstream README is kept as [README.upstream.md](README.upstream.md). Use it for everything this page does not cover.

## Speed

Measured on an RX 9070 XT (power limit 334 W) under CachyOS, one request at a time:

| | tok/s |
|---|---:|
| Writing code, three prompts, mean | 189 to 213 |
| Writing chat replies, three prompts, mean | 109 to 112 |
| Reading a 30,000-token prompt | about 3,400 |
| Reading a 177,000-token prompt | about 2,500 |

The two writing rows show the range over two model files, one run each. The last row was measured on the build before this one.

## What changed

Four commits on `main`, on top of the `v2.13.0` tag. `git log -p v2.13.0..main` shows them.

- Faster prompt reading and writing for Muse: 8-bit attention during prefill, and new matrix kernels for this model's formats.
- Two fixes from an audit: a clamp on a rescale value, and accumulators that were not zeroed.
- 653 MiB of VRAM saved. Vision blocks and the draft model's context are processed in chunks, layer buffers are freed sooner, and two draft tables live in pinned host RAM.
- A Muse-only build of the `libr4d` kernel library: 18.6 MB instead of 228 MB.

With a quiet desktop, about 403,000 tokens of KV cache fit. One request can use 262,144 of them.

## Build

You need Linux, git, CMake 3.21 or newer, Ninja and ROCm.

```sh
JOBS=4 ./package-muse.sh ~/opt/radiance-muse
```

Set `GPU_TARGET` for a card other than `gfx1201`. Only the RX 9070 XT has been tried, and the tuning is specific to it.

A Muse-only build serves only this model family. For other models, follow the upstream instructions.

`RAD_HIP_VOPD_REPEATABLE` is meant for the patched compiler in upstream's Docker image (`docs/DOCKER.md`). With a stock compiler, two builds may differ in their bytes.

The engine in daily use was built with these CMake options, but by hand. This script has not been run from start to end on a clean clone.

## Use it

[local-ai-setup](https://github.com/Not4Eric/local-ai-setup) has a working config (`desktop/configs/radiance-muse.yaml`) and the scripts that start and stop the engine. Set `RADIANCE_DIR` there to the folder above.

`muse-t4.recipe` is the quantization recipe of [this model file](https://github.com/Not4Eric/muse-glimmer-1.5-uncensored-radiance).

## License

Apache-2.0, as upstream. Keep [LICENSE](LICENSE) and [NOTICE](NOTICE) with any copy.
