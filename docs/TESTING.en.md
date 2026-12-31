<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Testing

[中文](TESTING.md)

## Without a device

```bash
tools/pr-check                  # before a pull request: checks each commit after dev and runs the tests it touches
tools/test                      # everything
tools/test kernel backend       # these
tools/test driver/Hazards.h     # what a change of this file concerns
```

`tools/test` checks the form and the licence line of every file, then runs the tests of [`tests/host-tests.toml`](../tests/host-tests.toml):

| Test | What it covers |
| --- | --- |
| `kernel` | The kernel core as a program sees it: memory, surfaces, timelines, order, fairness, hangs. The GPU is the model in `tests/kernel/fake` |
| `page-tables` | The edges of the page tables' address range |
| `backend` | The backend, built for this machine with the real Mesa, against a kernel that keeps what is submitted: the command streams and the use of memory |
| `compiler` | Shaders in AIR through the compiler; Mesa's software Vulkan driver runs the result and the test compares what it computes |
| `driver-contract` | The built driver against the protocols of the system's Metal.framework: no required method is missing, no argument type differs |
| `hazards`, `retirement`, `residency`, `pipeline-variants` | One header of `driver/` each |
| `compare` | How `metal-bench --compare` tells that a line got better or worse |
| `conformance` | The references of the conformance program, and that its shaders compile |
| `build-trees` | `tools/build` starts over with another toolchain or LLVM |

On Ubuntu they take these packages:

```bash
sudo apt install build-essential clang llvm-21-dev libdrm-dev meson ninja-build bison flex glslang-tools pkgconf \
  python3-mako python3-packaging python3-yaml zlib1g-dev
```

A test whose needs are not there is skipped and says what it lacks. `compiler` needs LLVM 21 with its static libraries; `LLVM` names the prefix when that is not `/usr/lib/llvm-21`. `driver-contract` needs a driver made by `tools/build`, and in `MACOS_SHARED_CACHE` the directory of `dyld_shared_cache_arm64e` of macOS 27. The first run builds Mesa twice, for `backend` and for `compiler`; the latter is kept in `build/lab`.

## On a device

Three programs use the device's driver through the public Metal API. `tools/build --programs` makes them in `build/programs`:

- `metal-conformance`, from `tests/conformance`, works out by itself what each case has to give and runs each in a process of its own. It prints `PASS` or `FAIL` with the reason, and exits with 1 when any failed. `--list` names the cases. The group `fault`, which hangs the GPU on purpose, runs only when it is named;
- `metal-bench`, from `bench`, times submissions, encoding, render passes, meshes, memory and pipelines;
- `metal-rays`, from `bench/Rays.mm`, times acceleration structures and a ray traced picture, and can write the picture to a file.

The two that measure print the median and the 5th and 95th percentiles.

A feature that is new, or that the driver newly reports, needs its conformance case and the result from hardware.

## How the performance figures are measured

The README's figures come from a OnePlus Pad 2 Pro with default settings. Two drivers are compared on the same version of the system with the same script.

- **Submitting a job and waiting for it**: `metal-bench submits`, back to back: 3,000 dispatches of 64 threads, from the command buffer to the return of `waitUntilCompleted`, median;
- **Scrolling a web page**: Safari, with the frames that reached the panel, which `erhai-bench frames` of onepluspad-2pro-macos reads from the display driver;
- **MotionMark**: version 1.3.1 in Safari;
- **MLX**: Qwen3 0.6B in 4 bits, tokens generated per second; the product of two 2048 × 2048 matrices in single precision.

### Comparing two drivers

```bash
for i in 1 2 3 4 5 6 7; do metal-bench --plain; echo; done > before.txt   # with the driver before the change installed
for i in 1 2 3 4 5 6 7; do metal-bench --plain; echo; done > after.txt    # with the one after it
metal-bench --compare before.txt after.txt
```

Each driver, built with the same options, is measured as the system's own, after a restart and at rest on the same device: macOS compiles shaders in a service that loads no driver from outside the system volume, so one that is only loaded into the program cannot be measured. The installed system need not be changed for that: build [onepluspad-2pro-macos](https://github.com/yzddmr6/onepluspad-2pro-macos) with `tools/build --turnipmetal <directory>` once for each, and boot each as "Temporary boot of a build" in its build guide says. A section named after `--plain` runs alone. A line got worse only when every run of one driver is worse than every run of the other and the medians are more than 8% apart. The output lists the lines that differ, with both medians and ranges, and ends with a summary; the exit status is 1 when any line got worse. The line `clock` times a fixed piece of arithmetic: when it alone got worse, the clock moved.

A pull request that changes the driver, and every release, has to pass this comparison, which maintainers run; see [Contributing](../CONTRIBUTING.en.md#testing).
