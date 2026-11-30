#ifndef GALACTIC_DYNAMO_REFINEMENT_HPP_
#define GALACTIC_DYNAMO_REFINEMENT_HPP_

#include <array>
#include <cmath>
#include <map>

#include "AMReX_Box.H"
#include "AMReX_Geometry.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_MultiFab.H"
#include "AMReX_TagBox.H"

namespace galactic_dynamo
{
using Position = std::array<amrex::Real, 3>;
using Cell = std::array<int, 3>;
using Counts = std::map<Cell, int>;

// Count containing cells, not CIC weights or particle masses. Cap counts only
// after retaining enough information to decide the strict > threshold test.
inline auto CountCells(amrex::Vector<Position> const &positions, amrex::Geometry const &geometry, int threshold) -> Counts
{
	Counts counts;
	const auto lo = geometry.ProbLoArray();
	const auto inv_dx = geometry.InvCellSizeArray();
	const auto domain = geometry.Domain();
	for (const auto &position : positions) {
		Cell cell{};
		for (int d = 0; d < 3; ++d) {
			cell[d] = static_cast<int>(std::floor((position[d] - lo[d]) * inv_dx[d])) + domain.smallEnd(d);
		}
		if (domain.contains(amrex::IntVect(cell[0], cell[1], cell[2]))) {
			auto &count = counts[cell];
			count = std::min(count + 1, threshold + 1);
		}
	}
	return counts;
}

// AllGatherBoxes also works for ranks without particles. Exchange capped cell
// occupancies instead of full particle records; sum before applying the threshold
// so particles owned by different ranks still count toward the same coarse cell.
inline auto OverfullCells(Counts const &local_counts, int threshold) -> amrex::Vector<amrex::IntVect>
{
	amrex::Vector<amrex::Box> cells;
	for (const auto &[cell, count] : local_counts) {
		const amrex::IntVect iv(cell[0], cell[1], cell[2]);
		for (int n = 0; n < count; ++n) {
			cells.emplace_back(iv, iv);
		}
	}
	amrex::AllGatherBoxes(cells);
	Counts global_counts;
	for (const auto &cell : cells) {
		const auto iv = cell.smallEnd();
		auto &count = global_counts[{iv[0], iv[1], iv[2]}];
		count = std::min(count + 1, threshold + 1);
	}
	amrex::Vector<amrex::IntVect> result;
	for (const auto &[cell, count] : global_counts) {
		if (count > threshold) {
			result.emplace_back(cell[0], cell[1], cell[2]);
		}
	}
	return result;
}

inline void TagCells(amrex::MultiFab const &state, int density_index, amrex::Real cell_volume, amrex::Real gas_mass_threshold,
		     amrex::Vector<amrex::IntVect> const &particle_cells, amrex::TagBoxArray &tags)
{
	const auto density = state.const_arrays();
	const auto tag = tags.arrays();
	amrex::ParallelFor(state, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) {
		if (density[box](i, j, k, density_index) * cell_volume > gas_mass_threshold) {
			tag[box](i, j, k) = amrex::TagBox::SET;
		}
	});
	amrex::Gpu::DeviceVector<amrex::IntVect> cells(particle_cells.size());
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, particle_cells.begin(), particle_cells.end(), cells.begin());
	const auto *cell_data = cells.data();
	const auto ncells = static_cast<amrex::Long>(cells.size());
	for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
		const auto box = mfi.validbox();
		const auto output = tags.array(mfi);
		amrex::ParallelFor(ncells, [=] AMREX_GPU_DEVICE(amrex::Long n) {
			const auto cell = cell_data[n];
			if (box.contains(cell)) {
				output(cell) = amrex::TagBox::SET;
			}
		});
	}
	amrex::Gpu::streamSynchronize();
}
} // namespace galactic_dynamo
#endif
