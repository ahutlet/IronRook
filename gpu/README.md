# GPU self-play data generation

A second implementation of the engine's core for GPUs, used only to generate
training data: the board, legal move generation, the network (TF16-shaped:
threat, pawn-pair and fifty-move inputs) and an alpha-beta search, written
once in a C++ subset that compiles three ways:

- `core/` — the shared code (Metal Shading Language, CUDA and plain C++);
- `cpu/` — the same code on the CPU, checked against the Rust engine;
- `metal/` — the host for Apple GPUs (kernels compiled at run time).

It writes the same `.games` files as `ironrook datagen`, so `unpack` and
training are unchanged. The engine itself (`src/`) does not depend on any of it.

Gates, in order: move generation matches perft exactly; network scores are
bit-exact against the Rust engine; search quality is compared with the CPU
search at the same node count; then speed.

```sh
g++ -O2 -std=c++17 -ffp-contract=off -o gputest gpu/cpu/test.cpp && ./gputest perft
# on a Mac:
clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation -o gpudg gpu/metal/host.mm
./gpudg perft gpu
```
