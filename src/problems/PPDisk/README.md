# Self-gravitating protoplanetary disk

This three-dimensional benchmark uses a fixed star with `G = M_star = 1`, Plummer softening 0.1, a gas disk with `H/R = 0.1`, and a gamma-law ideal EOS with `gamma = 5/3`. The tapered disk spans approximately `0.3 < R < 3`. The density profile uses the analytic vertical shape from the benchmark, with its radial prefactor and vertical profile evaluated at a minimum radius of 0.1 inside the stellar core. The disk evolves with Quokka's open-boundary Poisson solve and gas outflow boundaries. Mesh refinement tags the disk out to three scale heights on each side of the midplane.

## Build and measure the rotation curve

Build the `PPDisk` target in a three-dimensional Quokka build. From the repository root, replace the executable path below with the path in that build if needed.

```sh
repo="$PWD"
exe="$repo/build/3d/src/problems/PPDisk/PPDisk"
mkdir -p "$repo/build/ppdisk-run"
cd "$repo/build/ppdisk-run"

"$exe" "$repo/inputs/PPDisk.toml" disk.measure=1 \
  constant_dt=1e-5 max_timesteps=1 plotfile_interval=1 plotfile_prefix=measure
python "$repo/src/problems/PPDisk/make_rotation_table.py" measure0000001
```

The table generator needs NumPy, SciPy and yt. Pass the plotfile from the end of the single measuring step starting at time zero. The generator volume-weights the radial acceleration over AMR leaf cells, folds the two sides of the midplane, fills empty bins from the nearest measured bin, and writes a regular table of azimuthal velocities. Use `--nr` and `--nz` to coarsen the table for a low-resolution measurement. Use the same mesh and boundaries in both runs, and regenerate the table after changing either. Compare tables at two small measurement timesteps to check sensitivity to finite-step effects.

## Check the initial equilibrium and run the cooling benchmark

```sh
"$exe" "$repo/inputs/PPDisk.toml" plotfile_prefix=balance
"$exe" "$repo/inputs/PPDisk.toml" disk.beta=10 disk.noise=0.01 \
  stop_time=60 plotfile_prefix=beta10
```

The balance run integrates for one orbit at radius 1. Compare the initial and final azimuthally averaged surface density, mean radial velocity and angular momentum. The single-step rotation table balances the mean radial force. The supplied vertical density is analytic, so any residual vertical self-gravity imbalance should be assessed independently using the vertical velocities.

`disk.beta = 0` disables disk cooling. A positive value sets the relaxation time to beta times the inverse Keplerian frequency evaluated with the softened cylindrical radius. The source cools gas above ten times the background density and clamps the resulting temperature to ten percent of the local initial temperature. `disk.noise` controls the amplitude of the reproducible density perturbation, and `disk.seed` controls its realization. `disk.sponge` resets cells beyond spherical radius 3.8 to the initial background density and radial temperature, with zero velocity, after each coarse step.

For resolution and transport comparisons, record the mesh spacing at radius 1 and monitor surface density, Toomre Q and angular momentum transport. The benchmark inputs give 6.4 cells per scale height at radius 1 on the finest level. Refinement boxes can extend beyond the geometric tag boundaries.
