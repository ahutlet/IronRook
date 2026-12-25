# Getting started

IronRook is a single file with its network built in. There is nothing to
install: download the file for your computer and point your chess program at
it. The [download page](https://ironrook.dev/download) on the website picks the
right file for you; this page explains the choice.

## Which file

The [latest release](https://github.com/ahutlet/IronRook/releases/latest) has
these files, with the version number in each name:

| File | For |
|---|---|
| `ironrook-…-windows-x86-64-avx2.exe` | Windows on a 64-bit Intel or AMD processor with AVX2, which is almost every one made since 2015 |
| `ironrook-…-linux-x86-64-avx2` | Linux on the same processors |
| `ironrook-…-linux-x86-64-avx512` | Linux on processors with AVX-512 and VNNI: AMD Zen 4 and newer, Intel Ice Lake, Tiger Lake, and Xeon from Ice Lake on. The fastest build where it runs |
| `ironrook-…-linux-arm64` | Linux and [Android](#android) on 64-bit ARM processors with the dot-product instructions: phones from about 2018 on, Raspberry Pi 5, AWS Graviton 2 and newer, Ampere |
| `ironrook-…-macos-arm64` | Macs with Apple silicon (M1 and later) |
| `ironrook-…-macos-x86-64-avx2` | Intel Macs with AVX2 (2013 and later) |
| `TR2-1024.nnue` | The network on its own, for the `EvalFile` option. You don't need it: every build has it inside |

On Linux, if you are not sure about AVX-512, take the AVX2 build: it runs
everywhere the AVX-512 build does, only a little slower. Intel's 12th to 14th
generation desktop processors lack AVX-512 despite being recent. On AMD Zen 1
and Zen 2 processors the AVX2 builds run, but noticeably slower, because those
chips execute one of the instructions they use for move generation (`pext`)
very slowly.

There is no ready-made build for 32-bit systems, older ARM processors
(Raspberry Pi 4 and before, phones with Cortex-A53, A72 or A73 cores) or x86 processors without AVX2; the engine builds
from source on all of them (see
[Building from source](../development/building.md)).

`SHA256SUMS`, with every release from 1.2.4 on, lists the files' checksums:
`sha256sum -c --ignore-missing SHA256SUMS` checks the ones you downloaded.

## First run

**Windows:** the `.exe` runs as it is. The builds aren't signed, so Windows
SmartScreen may warn that the publisher is unknown; *More info → Run anyway*
lets it start.

**Linux:** make the file executable once:

```sh
chmod +x ironrook-v1.3.0-linux-x86-64-avx2
```

The Linux builds are linked statically and run on any distribution.

**macOS:** the build isn't notarised, so macOS may refuse to open it. Run
these once in Terminal, in the folder with the file:

```sh
xattr -d com.apple.quarantine ironrook-v1.3.0-macos-arm64
chmod +x ironrook-v1.3.0-macos-arm64
```

## Android

The Linux ARM build runs on Android too: it is one self-contained file. In
[Termux](https://termux.dev) (the version from F-Droid or its GitHub page; the
Play Store one limits which programs can run):

```sh
cd ~
curl -L -o ironrook https://github.com/ahutlet/IronRook/releases/download/v1.3.0/ironrook-v1.3.0-linux-arm64
chmod +x ironrook
./ironrook bench
```

It has to stay in Termux's home folder: Android runs no programs from
Downloads. Tested on a Pixel 8, where it searches about 700,000 positions a
second on one thread. If it stops with "Illegal instruction", the processor is
too old for this build.

## Checking it works

Run it with `bench`:

```text
$ ./ironrook-v1.3.0-linux-x86-64-avx2 bench
394532 nodes 856646 nps
```

The first number is the engine's fingerprint: for a given version and
network it is the same on every computer, because the search is
deterministic on one thread. Version 1.3.0 with its built-in network prints
`394532 nodes`; anything else means a different engine or net (the
[release history](../reference/releases.md) has the number of every version). The second
number is the speed in nodes per second, which depends on your machine.

Run it without arguments and it waits for UCI commands. A short session
(type the lines on the left):

```text
uci                          → id name IronRook 1.3.0, the options, uciok
isready                      → readyok
position startpos moves e2e4
go movetime 2000             → info lines while it thinks, then bestmove
quit
```

You will rarely type this yourself: a chess program does it for you, as the
[next page](gui.md) shows.
