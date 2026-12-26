# Radiance, tuned for Muse Glimmer 1.5 on one RX 9070 XT

A fork of [Radiance](https://git.radiance.stilldeadco.de/radiance/radiance-ro) 2.13.0 by Deadcode and contributors. The upstream README is kept as [README.upstream.md](README.upstream.md). Use it for everything this page does not cover.

The goal of the fork is to fit Muse Glimmer 1.5 30B, its draft model and as much context as possible into 16 GB of VRAM.

## What changed

The work is on branch `muse-r3`, in three commits on top of the `v2.13.0` tag. See them with `git log -p v2.13.0..muse-r3`.

The first applies the earlier local tuning, the third adds this page and the packaging script, and the second:

- fixes two audit findings (a clamp on a rescale value, and accumulators that were not zeroed)
- processes vision blocks and the draft model's context in chunks, and frees layer buffers sooner, saving 456 MiB of VRAM
- keeps two draft model tables in pinned host RAM, saving 197 MiB
- adds a Muse-only build of the `libr4d` kernel library, 18.6 MB instead of 228 MB

On an otherwise quiet desktop this leaves room for about 403,000 tokens of KV cache. The server advertises a context of 262,144 per request.

## Build

You need Linux, git, CMake 3.21 or newer, Ninja and ROCm (built here with the copy in `/opt/rocm`).

```sh
./package-muse.sh ~/opt/radiance-muse
```

This configures for `gfx1201` (RX 9070 XT) with `RAD_R4D_MUSE_ONLY=ON`, builds, and copies the binary and four libraries into that folder. Point `ENGINE_DIR` in the [setup](../setup/README.md) at it.

`RAD_HIP_VOPD_REPEATABLE=ON` is also set. Upstream intends it for the patched compiler in its Docker image (`docs/DOCKER.md`), so with a stock compiler two builds may not be byte-identical.

The script itself has not been run from a clean checkout. The same CMake options produced the engine in daily use.

A Muse-only build serves only this model family. For other models or cards, follow the upstream instructions.

## Recipe

`muse-t4.recipe` is the quantisation recipe of the [model file](../model/README.md).

## License

Apache-2.0, as upstream. Keep [LICENSE](LICENSE) and [NOTICE](NOTICE) with any copy.
