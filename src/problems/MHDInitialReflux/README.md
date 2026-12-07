# Reproduce stale magnetic reflux registers during AMR initialization

This fork-only test uses a periodic 16³ base mesh, uniform gas, a uniform vertical
magnetic field, and two levels of refinement. There is no gravity, cooling, or
particle setup.

When AMReX first creates level 2, the test changes the maximum box size for
level 1 only. The next pass through AMReX's initial gridding rechops level 1.
Level 2 retains its existing boxes. The test asserts that this exact transition
occurred and checks whether the register for the level 1/2 interface was
replaced. This check reports the stale register before allowing invalid GPU
memory to contaminate the magnetic field.

From the repository root, configure an ordinary 3D build. For CUDA, add
`-DAMReX_GPU_BACKEND=CUDA` and the architecture options used on your system.

```sh
git submodule update --init --recursive
cmake -S . -B build/repro -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMReX_SPACEDIM=3 -DQUOKKA_PYTHON=OFF
cmake --build build/repro --target MHDInitialReflux
ctest --test-dir build/repro -R '^MHDInitialReflux$' -V
```

On the affected revision the test intentionally fails with
`BUG REPRODUCED: level-2 magnetic reflux register still uses the original level-1 layout.`
With the fix applied, it advances one coarse timestep with reflux enabled and
passes if all three face-centered magnetic components retain their initial
values on all three levels.
