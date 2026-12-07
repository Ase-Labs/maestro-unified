# Building OpenBLAS for Maestro on Windows

This is optional but recommended: with OpenBLAS linked in, the daemon's
matmul kernel runs 10–100× faster than the multi-threaded fallback,
depending on matrix size and your CPU's AVX-2 / AVX-512 support.

## Why a fresh build instead of a pre-built wheel?

OpenBLAS ships per-CPU-tuned binaries (`TARGET=HASWELL`,
`TARGET=SKYLAKEX`, …). Picking the right one matters: the Skylake-X
target enables AVX-512, which roughly doubles MatMul throughput on a
Xeon Gold 6134 compared to the Haswell target. The 5-minute build below
gets you the right binary the first time.

## On the workstation (2× Xeon Gold 6134, Skylake-X)

```powershell
# Prerequisites: git, MinGW-w64 (the same one you compile the daemon with)
git clone https://github.com/OpenMathLib/OpenBLAS.git C:\src\OpenBLAS
cd C:\src\OpenBLAS

# Skylake-X gives us AVX-512 lanes
mingw32-make TARGET=SKYLAKEX NO_LAPACK=1 NO_LAPACKE=1 NO_CBLAS=0 ^
             USE_THREAD=1 NUM_THREADS=64 -j

# Install into a directory the CMake helper recognises
mingw32-make TARGET=SKYLAKEX install PREFIX=C:\openblas
```

## On the server (2× Xeon E5-2630 v2, Ivy Bridge)

Ivy Bridge does not have AVX-2 (introduced in Haswell). Use the Haswell
target to keep compatibility, or `TARGET=NEHALEM` if you want to be
extra-safe:

```powershell
git clone https://github.com/OpenMathLib/OpenBLAS.git C:\src\OpenBLAS
cd C:\src\OpenBLAS
mingw32-make TARGET=HASWELL NO_LAPACK=1 NO_LAPACKE=1 NO_CBLAS=0 ^
             USE_THREAD=1 NUM_THREADS=64 -j
mingw32-make TARGET=HASWELL install PREFIX=C:\openblas
```

(If `TARGET=HASWELL` complains about missing instructions at runtime,
fall back to `TARGET=SANDYBRIDGE`.)

## Verifying

After `install`, you should have:

```
C:\openblas\include\cblas.h
C:\openblas\lib\libopenblas.a       # static library
C:\openblas\lib\libopenblas.dll.a   # import library for shared
C:\openblas\bin\libopenblas.dll     # only if you didn't pass NO_SHARED=1
```

The Maestro build looks at standard locations:
`$OpenBLAS_ROOT`, `C:\openblas`, `C:\Tools\OpenBLAS`,
`C:\msys64\mingw64`. If you installed to `C:\openblas` everything is
already wired up.

## Building the daemon against it

CMake will auto-detect and report:

```
-- OpenBLAS: found at C:\openblas\lib\libopenblas.a
```

`build.bat` does the same and prints:

```
[build] OpenBLAS: C:\openblas\lib\libopenblas.a
```

At runtime the daemon log shows:

```
[..  INFO ] CPU kernels: OpenBLAS path active (HAS_CBLAS)
[..  INFO ] BLAS threads set to 8
```

## Static vs. shared

The build above produces both. The default Maestro recipe prefers the
static `.a` so the executable stays portable and OpenBLAS doesn't get
pinned to the *Maestro* directory. If you want the shared variant, just
delete `libopenblas.a` from `C:\openblas\lib` and re-run the daemon
build; CMake will fall back to the import library and you'll need
`libopenblas.dll` next to the daemon executable.

## Sanity check from inside the daemon

After starting the daemon, run a single matmul through `benchmark.py`:

```
python benchmark.py --iter 20
```

A 512×512 matmul should clock in around **2–5 ms** with OpenBLAS on a
Xeon Gold 6134, vs. **50–200 ms** with the fallback path. If you see
the fallback timing while OpenBLAS is supposedly linked, the daemon
didn't actually pick up `cblas.h` at compile time; rebuild from a clean
`build/` directory and check the CMake / batch output.
