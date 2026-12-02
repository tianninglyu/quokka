// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT
#ifndef BETA_COOLING_HPP_
#define BETA_COOLING_HPP_

#include <cmath>

#include "AMReX_Geometry.H"
#include "AMReX_MultiFab.H"

#include "hydro/hydro_system.hpp"

namespace quokka
{

struct BetaCoolingParams {
	amrex::Real beta = 0.0;
	amrex::Real omega = 0.0;
	amrex::Real sqrt_gm = 0.0;
	amrex::Real irradiation_energy = 0.0;
	amrex::Real minimum_energy = 0.0;
	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> center{};
};

template <typename problem_t> void applyBetaCooling(amrex::MultiFab &state, amrex::Geometry const &geom, amrex::Real dt, BetaCoolingParams params)
{
	using Hydro = HydroSystem<problem_t>;
	auto const dx = geom.CellSizeArray();
	auto const prob_lo = geom.ProbLoArray();
	auto const cells = state.arrays();

	amrex::ParallelFor(state, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept {
		amrex::Real omega = params.omega;
		if (params.sqrt_gm > 0.0) {
			const amrex::GpuArray<int, AMREX_SPACEDIM> index{AMREX_D_DECL(i, j, k)};
			amrex::Real radius_squared = 0.0;
			for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
				const amrex::Real offset = prob_lo[dir] + (index[dir] + 0.5) * dx[dir] - params.center[dir];
				radius_squared += offset * offset;
			}
			if (radius_squared == 0.0) {
				return;
			}
			const amrex::Real radius = std::sqrt(radius_squared);
			omega = params.sqrt_gm / radius / std::sqrt(radius);
		}

		auto const &cell = cells[box];
		const amrex::Real rho = cell(i, j, k, Hydro::density_index);
		auto &internal = cell(i, j, k, Hydro::internalEnergy_index);
		auto &total = cell(i, j, k, Hydro::energy_index);
		const amrex::Real exponent = -(dt * omega / params.beta);
		const amrex::Real relaxed = internal * std::exp(exponent) - rho * params.irradiation_energy * std::expm1(exponent);
		const amrex::Real updated = amrex::max(relaxed, rho * params.minimum_energy);

		// Use the dual-energy variable so large kinetic or magnetic energies cannot erase the thermal update.
		total = (total - internal) + updated;
		internal = updated;
	});
	amrex::Gpu::streamSynchronize();
}

} // namespace quokka

#endif // BETA_COOLING_HPP_
