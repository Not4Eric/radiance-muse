# Radiance, tuned for Muse Glimmer 1.5 on a 16 GB AMD card

A fork of [Radiance](https://git.radiance.stilldeadco.de/radiance/radiance-ro) 2.13.0 by Deadcode and contributors. `main` is the Wave 5 build (the `muse-w5` branch): it fits Muse Glimmer 1.5 30B, its draft model and a 327,680-token context into the 16 GB of an RX 9070 XT. The earlier `r3` build is kept on the `muse-r3` branch.

The upstream README is kept as [README.upstream.md](README.upstream.md). Use it for everything this page does not cover.

## Speed

Measured on an RX 9070 XT (power limit 334 W) under CachyOS, one request at a time, on the `t4` model file:

| | tok/s |
|---|---:|
| Writing code, three prompts, mean | 176 to 217 (mean 199.2) |
| Writing chat replies, three prompts, mean | 116 to 134 (mean 125.3) |

The `i6r` KV pool holds 436,064 tokens at 902 MiB of desktop VRAM held. One request can use 327,680 of them.

## What changed

Three commits on `main`, on top of the `v2.13.0` tag. `git log -p v2.13.0..main` shows them.

- Wave 1–5 patches from [bernardolsp/rx-9070-xt-local-ai](https://github.com/bernardolsp/rx-9070-xt-local-ai), in order: glimmer turbo and rotated-KV kernels, Wave 3 decode/prefill fusions and `MALL=1` arena, Wave 4, Wave 5 draft-head shortlist and `i8kv` prefill, plus the `rad-convert` speedups patch.
- The `r3` vision chunking port (`RADIANCE_MUSE_VIS_CHUNK=1024`, keeping Wave 3's `max_enc_patches` sizing) and the Muse-only `libr4d` build (`-DRAD_R4D_MUSE_ONLY=ON`, 83.4 MB instead of 228 MB on this tree).
- The `t4` `CoarseHead` / `logit_rerank_iqr` patch: the drafter's 2-bit head scores the vocabulary first and the `t4` head is read only for the best candidates, with the DFlash2 context pass chunked at `RADIANCE_DFLASH_CTX_CHUNK=1024`.

## Build

You need Linux, git, CMake 3.21 or newer, Ninja and ROCm.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 \
  -DRAD_WITH_FFMPEG=ON -DRAD_R4D_MUSE_ONLY=ON
ninja -C build -j4 radiance rad-convert rad-info r4d_selftest museglimmer libr4d libgeneric spechub libquant
```

Only the RX 9070 XT has been tried, and the tuning is specific to it. A Muse-only build serves only this model family; for other models, follow the upstream instructions.

`RAD_HIP_VOPD_REPEATABLE` is meant for the patched compiler in upstream's Docker image (`docs/DOCKER.md`). With a stock compiler, two builds may differ in their bytes.

## Use it

[local-ai-setup](https://github.com/Not4Eric/local-ai-setup) has a working config (`desktop/configs/radiance-muse.yaml`) and the scripts that start and stop the engine. Set `RADIANCE_DIR` there to `~/opt/radiance-muse-w5`.

`muse-t4.recipe` is the quantization recipe of the model file measured above.

## License

Apache-2.0, as upstream. Keep [LICENSE](LICENSE) and [NOTICE](NOTICE) with any copy.