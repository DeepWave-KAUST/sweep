# pocketfft (header-only C++)

`pocketfft_hdronly.h` is the 2-D C2C transform of the host (CPU) core's
visco-acoustic spectral step (`cuda/equations/visco_acoustic2d/fft.cu`, under
`SWEEP_HOST_CORE`); the CUDA core uses cuFFT and never includes it.

- Upstream: https://github.com/mreineck/pocketfft, branch `cpp`
- Commit: `4d865cba24359b05b37da4e75aee24498c3b78e7` (2026-10-18)
- sha256 `pocketfft_hdronly.h`: `518a95c552aeaee352aa30122137cd9e135d23c91e2863d9272aaa758744c86d`
- Licence: BSD-3-Clause (`LICENSE.md`, and the notice at the top of the header)

Unmodified copy. Compiled with `POCKETFFT_NO_MULTITHREADING`: the core
spreads the transform's lines over its own OpenMP threads.
