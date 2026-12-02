// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include <cmath>

#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"

#include "QuokkaSimulation.hpp"

struct BetaCoolingProblem {
};

template <> struct Physics_Traits<BetaCoolingProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double boltzmann_constant = 1.0;
	static constexpr double gravitational_constant = 1.0;
};

template <> struct quokka::EOS_Traits<BetaCoolingProblem> {
	static constexpr double gamma = 5.0 / 3.0;
	static constexpr double mean_molecular_weight = 1.0;
};

using Hydro = HydroSystem<BetaCoolingProblem>;
using EOS = quokka::EOS<BetaCoolingProblem>;

constexpr amrex::Real initial_temperature = 2.0;
constexpr amrex::Real velocity = 0.25;

template <> void QuokkaSimulation<BetaCoolingProblem>::setInitialConditionsOnGrid(quokka::grid const &grid)
{
	auto const state = grid.array_;
	const amrex::Real internal = EOS::ComputeEintFromTgas(1.0, initial_temperature);
	amrex::ParallelFor(grid.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
		state(i, j, k, Hydro::density_index) = 1.0;
		state(i, j, k, Hydro::x1Momentum_index) = velocity;
		state(i, j, k, Hydro::x2Momentum_index) = 0.0;
		state(i, j, k, Hydro::x3Momentum_index) = 0.0;
		state(i, j, k, Hydro::energy_index) = internal + 0.5 * velocity * velocity;
		state(i, j, k, Hydro::internalEnergy_index) = internal;
	});
}

auto problem_main() -> int
{
	QuokkaSimulation<BetaCoolingProblem> sim;
	sim.setInitialConditions();

	amrex::ParmParse const cooling("beta_cooling");
	bool enabled = false;
	amrex::Real beta = 0.0;
	amrex::Real omega = 0.0;
	amrex::Real irradiation_temperature = 0.0;
	cooling.get("enabled", enabled);
	cooling.get("beta", beta);
	amrex::Real central_mass = 0.0;
	const bool keplerian = cooling.query("central_mass", central_mass) != 0;
	cooling.query("omega", omega);
	cooling.query("irradiation_temperature", irradiation_temperature);

	amrex::ParmParse const pp;
	amrex::Real stop_time = 0.0;
	amrex::Real temperature_floor = 0.0;
	pp.get("stop_time", stop_time);
	pp.query("temperature_floor", temperature_floor);
	amrex::Real min_omega = omega;
	amrex::Real max_omega = omega;
	if (keplerian) {
		// Isolate the source so the radial pressure gradient cannot drive a hydro update.
		const bool success = sim.addStrangSplitSourcesWithBuiltin<QuokkaSimulation<BetaCoolingProblem>::SourceOrder::forward>(
		    sim.state_new_cc_[0], sim.state_new_fc_[0], nullptr, 0, 0.0, stop_time);
		if (!success) {
			return 1;
		}
		const auto dx = sim.Geom(0).CellSizeArray();
		const auto hi = sim.Geom(0).ProbHiArray();
		amrex::Real near_r2 = 0.0;
		amrex::Real far_r2 = 0.0;
		for (int d = 0; d < AMREX_SPACEDIM; ++d) {
			near_r2 += std::pow(0.5 * dx[d], 2);
			far_r2 += std::pow(hi[d] - 0.5 * dx[d], 2);
		}
		min_omega = std::sqrt(central_mass / std::pow(far_r2, 1.5));
		max_omega = std::sqrt(central_mass / std::pow(near_r2, 1.5));
	} else {
		sim.evolve();
	}

	auto const expected_energy = [&](amrex::Real frequency) {
		const amrex::Real temperature =
		    enabled ? irradiation_temperature + (initial_temperature - irradiation_temperature) * std::exp(-stop_time * frequency / beta)
			    : initial_temperature;
		return EOS::ComputeEintFromTgas(1.0, amrex::max(temperature, temperature_floor));
	};
	const amrex::Real minimum = amrex::min(expected_energy(min_omega), expected_energy(max_omega));
	const amrex::Real maximum = amrex::max(expected_energy(min_omega), expected_energy(max_omega));

	auto const &state = sim.getNewMF_cc()[0];
	auto const matches_range = [&](int component, amrex::Real expected_min, amrex::Real expected_max) {
		const amrex::Real measured_min = state.min(component);
		const amrex::Real measured_max = state.max(component);
		const amrex::Real tolerance = 1.0e-11 * amrex::max(1.0, std::abs(expected_max));
		if (std::abs(measured_min - expected_min) <= tolerance && std::abs(measured_max - expected_max) <= tolerance) {
			return true;
		}
		amrex::Print() << "Component " << component << " spans [" << measured_min << ", " << measured_max << "], expected [" << expected_min << ", "
			       << expected_max << "]\n";
		return false;
	};

	const amrex::Real kinetic = 0.5 * velocity * velocity;
	const bool energy_ok = matches_range(Hydro::energy_index, minimum + kinetic, maximum + kinetic);
	const bool internal_ok = matches_range(Hydro::internalEnergy_index, minimum, maximum);
	const bool density_ok = matches_range(Hydro::density_index, 1.0, 1.0);
	const bool momentum_ok = matches_range(Hydro::x1Momentum_index, velocity, velocity);
	return (energy_ok && internal_ok && density_ok && momentum_ok) ? 0 : 1;
}
