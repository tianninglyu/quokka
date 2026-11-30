# GalacticDynamo

`GalacticDynamo` is a separate 3D MHD problem derived from `DiskGalaxy`, following
[Ugalino et al., arXiv:2610.02308, sections III.2.1–2](https://arxiv.org/html/2610.02308#S3.SS2).
The original DiskGalaxy problem is unchanged.

- AGORA collisionless particles and circular velocities are reused. The gas disk
  has mass 8.59322e9 solar masses and exponential scales 3.43218 and 0.343218 kpc.
- The gas is an unperturbed exponential disk plus a static uniform ambient medium
  of density 1e-31 g/cm^3. The same constant density floor applies during evolution.
  The hot, rotating/infalling gas halo from DiskGalaxy is omitted.
- The uniform field is Bx = By = 0, Bz = 1e-12 G everywhere, including the ambient
  gas. Quokka stores B/sqrt(4 pi), so its magnetic energy is B_cgs^2/(8 pi).
  Extrapolation boundaries preserve the uniform seed field.
- The thermal initial condition is 1e4 K throughout, converted to internal energy
  with the tabulated cooling EOS rather than a fixed molecular weight.
- Pressure support uses P = max(P_thermal, k_B * 1e5 * n^2), with n = rho / mu_m
  and mu_m = 0.6 atomic mass units, the problem's EOS mean particle mass.
  Both total and auxiliary internal energy are floored whenever the hydro limits
  run, including after split source updates. At high density this support raises
  the effective initial temperature above 1e4 K; the thermal input remains 1e4 K.
- Only collisionless CIC particles are enabled. There is no star formation or
  stellar feedback. Cooling uses Quokka's solar-metallicity resampled Cloudy table;
  this is not a claim to reproduce any one of the paper's four cooling models.
  The numerical temperature safety floor is 10 K, not 1e4 K.

The supplied input runs to 7 Gyr in a 1200 kpc box. Its finest cell width is
73.24 pc (128 base cells, seven refinement levels), close to the paper's 80 pc.
Cells are now tagged when either of these independent criteria is satisfied:

- `rho * cell_volume > disk_galaxy.refine_gas_mass_Msun * M_solar`
  (default 8.593e4 solar masses).
- The containing cell has more than `disk_galaxy.refine_particle_count`
  collisionless particles (default 8), combining dark matter and stars.

The particle threshold is explicit in the paper. The paper does not state the
exact gas-mass trigger multiplier, so the default uses its quoted Lagrangian gas
particle mass directly. This is a configurable convention, not a recovered code
parameter from the comparison runs. Maximum resolution is limited separately by
`amr.max_level`. There is no longer a fixed cylindrical refinement region.
`regrid_interval = 2` rebuilds the hierarchy every two coarse steps; this cadence
is also a configurable choice, not specified by the paper. Cells are eligible
for derefinement once neither criterion holds, subject to AMReX's nesting and
buffer requirements. Resolution convergence remains necessary for quantitative
comparison.

During initialization, the AGORA ASCII positions are cached on the I/O rank
because AMReX builds grids before creating physical particle containers. After
initialization, only live, valid CIC particles are counted. Positions from **all
existing levels** are projected to each tagging level, including particles still
on the old hierarchy during a regrid. Capped cell occupancies are gathered across
MPI ranks and summed before testing the threshold. This avoids both lost fine
particles and spurious derefinement when ownership differs between levels. The
histogram is sparse, but replicated across ranks; this favors correctness and
simplicity for the existing 212500-particle LOW dataset. Very large particle
counts would benefit from a distributed histogram implementation.

The existing LOW AGORA particle file is used without resampling.

Build and run from the repository root:

```sh
quokka build -d 3d GalacticDynamo
quokka run -d 3d GalacticDynamo --input inputs/GalacticDynamo.toml
```

The input's data paths are relative to `tests/`, the working directory used by
`quokka run`. If running the executable elsewhere, override the three data-file
paths. The CTest smoke test supplies absolute paths:

```sh
cmake --build build_ccmake --target GalacticDynamo GalacticDynamoRefinement -j 8
ctest --test-dir build_ccmake -R '^GalacticDynamo' --output-on-failure
```

The smoke run uses a reduced mesh and three timesteps, regridding every step.
With `disk_galaxy.verify=1` it checks initial EOS energy and magnetic components,
density/pressure bounds, dimensionless magnetic divergence, composite gas-mass
conservation across regrids, and agreement of initial-file and live-particle
refinement counts at every existing level.

`GalacticDynamoRefinement` tests strict threshold boundaries, the independent OR
criteria, coarse-level position projection, and removal of tags when neither
criterion holds. `GalacticDynamoRefinementMPI` repeats those checks on two ranks,
including a cell whose particles are split across ranks and an empty-rank case.
These tests do not establish long-term dynamo convergence or GPU correctness;
GPU execution has not been tested here.
