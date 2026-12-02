#!/usr/bin/env python3
"""Measure the azimuthally averaged radial acceleration of a stationary disk."""

import argparse
from pathlib import Path

import numpy as np
import yt
from scipy.ndimage import distance_transform_edt


def make_rotation_table(plotfile, output, nr, nz):
    ds = yt.load(str(plotfile))
    # Both position and time must be in simulation units, even if yt has physical units.
    dt = float(ds.current_time.to_value("code_time"))
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("Expected a nonzero-time, one-step measurement starting at t=0")

    def field(name):
        matches = [item for item in ds.field_list if item[1] == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} field, found {matches}")
        return matches[0]

    rho_field = field("gasDensity")
    px_field = field("x-GasMomentum")
    py_field = field("y-GasMomentum")
    volume_field = ("index", "cell_volume")
    radial_edges = np.linspace(0.0, 4.0, nr + 1)
    height_edges = np.linspace(0.0, 2.0, nz + 1)
    weighted_acceleration = np.zeros((nr, nz))
    weight = np.zeros((nr, nz))
    for cells in ds.all_data().chunks([rho_field, px_field, py_field, volume_field], "io"):
        x, y, z = [cells[("index", axis)].to_value("code_length") for axis in "xyz"]
        volume = cells[volume_field].to_value("code_length**3")
        density = cells[rho_field].to_value()
        px = cells[px_field].to_value()
        py = cells[py_field].to_value()
        radius = np.hypot(x, y)
        disk = (radius > 0.0) & (density > 1.0e-6)
        r = radius[disk]
        h = np.abs(z[disk])
        radial_acceleration = (x[disk] * px[disk] + y[disk] * py[disk]) / (
            r * density[disk] * dt
        )
        if not np.all(np.isfinite(radial_acceleration)):
            raise ValueError("Nonfinite radial acceleration in the measurement")
        bins = (radial_edges, height_edges)
        weighted_acceleration += np.histogram2d(
            r, h, bins=bins, weights=volume[disk] * radial_acceleration
        )[0]
        weight += np.histogram2d(r, h, bins=bins, weights=volume[disk])[0]

    measured = weight > 0.0
    if not np.any(measured):
        raise ValueError("No disk cells were found in the rotation table domain")
    mean = np.divide(weighted_acceleration, weight, out=np.zeros_like(weight), where=measured)
    dr = radial_edges[1] - radial_edges[0]
    dz = height_edges[1] - height_edges[0]
    nearest = distance_transform_edt(
        ~measured, sampling=(dr, dz), return_distances=False, return_indices=True
    )
    mean[~measured] = mean[tuple(nearest[:, ~measured])]
    radial_centers = 0.5 * (radial_edges[1:] + radial_edges[:-1])
    height_centers = 0.5 * (height_edges[1:] + height_edges[:-1])
    vphi = np.sqrt(np.maximum(-radial_centers[:, None] * mean, 0.0))
    header = f"{nr} {nz} {radial_centers[0]} {radial_centers[-1]} {height_centers[0]} {height_centers[-1]}"
    np.savetxt(output, vphi, header=header, comments="")
    print(f"Wrote {output} from {measured.sum()} measured bins out of {measured.size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plotfile", type=Path)
    parser.add_argument("--output", type=Path, default=Path("vphi_table.txt"))
    parser.add_argument("--nr", type=int, default=256)
    parser.add_argument("--nz", type=int, default=64)
    args = parser.parse_args()
    if args.nr < 2 or args.nz < 2:
        parser.error("nr and nz must both be at least 2")
    make_rotation_table(args.plotfile, args.output, args.nr, args.nz)
