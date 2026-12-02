// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>

#include "AMReX_GpuContainers.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"

#include "QuokkaSimulation.hpp"

struct PPDisk {};

template <> struct Physics_Traits<PPDisk> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_self_gravity_enabled = true;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double gravitational_constant = 1.0;
	static constexpr double boltzmann_constant = 1.0;
};

template <> struct quokka::EOS_Traits<PPDisk> {
	static constexpr double gamma = 5.0 / 3.0;
	static constexpr double mean_molecular_weight = 1.0;
};

namespace
{
using amrex::Real;
using Point = amrex::GpuArray<Real, 3>;
using PPDiskHydro = HydroSystem<PPDisk>;
constexpr Real aspect_ratio = 0.1;
constexpr Real softening = 0.1;
constexpr Real density_floor = 1.0e-7;
constexpr Real inner_radius = 0.3;
constexpr Real outer_radius = 3.0;
constexpr Real sponge_radius = 3.8;
constexpr Real gamma_minus_one = quokka::EOS_Traits<PPDisk>::gamma - 1.0;
constexpr Real pi = 3.14159265358979323846;

struct RotationTable {
	const Real *values = nullptr;
	int nr = 0;
	int nz = 0;
	Real r0 = 0.0;
	Real z0 = 0.0;
	Real dr = 1.0;
	Real dz = 1.0;

	AMREX_GPU_HOST_DEVICE auto velocity(Real radius, Real height) const -> Real
	{
		const Real r = amrex::Clamp((radius - r0) / dr, Real{0}, static_cast<Real>(nr - 1));
		const Real z = amrex::Clamp((height - z0) / dz, Real{0}, static_cast<Real>(nz - 1));
		const int i = amrex::min(static_cast<int>(r), nr - 2);
		const int j = amrex::min(static_cast<int>(z), nz - 2);
		const Real wr = r - i;
		const Real wz = z - j;
		const auto offset = static_cast<std::size_t>(i) * nz + j;
		return (1.0 - wr) * ((1.0 - wz) * values[offset] + wz * values[offset + 1]) +
		       wr * ((1.0 - wz) * values[offset + nz] + wz * values[offset + nz + 1]);
	}
};

AMREX_GPU_HOST_DEVICE auto coordinates(int i, int j, int k, Point const &lo, Point const &dx) -> Point
{
	return {lo[0] + (i + 0.5) * dx[0], lo[1] + (j + 0.5) * dx[1], lo[2] + (k + 0.5) * dx[2]};
}

AMREX_GPU_HOST_DEVICE auto initialTemperature(Real radius_squared) -> Real
{
	return aspect_ratio * aspect_ratio / std::sqrt(radius_squared + softening * softening);
}

AMREX_GPU_HOST_DEVICE auto initialDensity(Real radius, Real height) -> Real
{
	// Cap the inner taper's R^-3 prefactor inside the softened stellar core.
	const Real profile_radius = amrex::max(radius, softening);
	const Real window = 0.25 * (1.0 + std::tanh((radius - inner_radius) / 0.04)) * (1.0 - std::tanh((radius - outer_radius) / 0.25));
	const Real sigma0 = aspect_ratio / (pi * 1.4);
	const Real midplane = sigma0 * window / (std::sqrt(2.0 * pi) * aspect_ratio * profile_radius * profile_radius * profile_radius);
	const Real vertical = (profile_radius / std::sqrt(profile_radius * profile_radius + height * height) - 1.0) / (aspect_ratio * aspect_ratio);
	return amrex::max(density_floor, midplane * std::exp(vertical));
}

AMREX_GPU_HOST_DEVICE auto perturbation(int i, int j, int k, std::uint32_t seed) -> Real
{
	std::uint32_t hash =
	    seed ^ (static_cast<std::uint32_t>(i) * 73856093U) ^ (static_cast<std::uint32_t>(j) * 19349663U) ^ (static_cast<std::uint32_t>(k) * 83492791U);
	hash ^= hash >> 16U;
	hash *= 0x7feb352dU;
	hash ^= hash >> 15U;
	hash *= 0x846ca68bU;
	hash ^= hash >> 16U;
	return 2.0 * static_cast<Real>(hash) / 4294967295.0 - 1.0;
}

AMREX_GPU_HOST_DEVICE void setState(amrex::Array4<Real> const &state, int i, int j, int k, Real rho, Real temperature, Real vx, Real vy)
{
	const Real internal = rho * temperature / gamma_minus_one;
	state(i, j, k, PPDiskHydro::density_index) = rho;
	state(i, j, k, PPDiskHydro::x1Momentum_index) = rho * vx;
	state(i, j, k, PPDiskHydro::x2Momentum_index) = rho * vy;
	state(i, j, k, PPDiskHydro::x3Momentum_index) = 0.0;
	state(i, j, k, PPDiskHydro::internalEnergy_index) = internal;
	state(i, j, k, PPDiskHydro::energy_index) = internal + 0.5 * rho * (vx * vx + vy * vy);
}
} // namespace

template <> struct SimulationData<PPDisk> {
	amrex::Gpu::DeviceVector<Real> velocities;
	RotationTable rotation;
	Real beta = 0.0;
	Real noise = 0.0;
	std::uint32_t seed = 42;
	bool sponge = false;
};

template <> void QuokkaSimulation<PPDisk>::setInitialConditionsOnGrid(quokka::grid const &grid)
{
	auto const lo = grid.prob_lo_;
	auto const dx = grid.dx_;
	auto const state = grid.array_;
	auto const rotation = userData_.rotation;
	const Real noise = userData_.noise;
	const auto seed = userData_.seed;
	amrex::ParallelFor(grid.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
		const auto pos = coordinates(i, j, k, lo, dx);
		const Real radius_squared = pos[0] * pos[0] + pos[1] * pos[1];
		const Real radius = std::sqrt(radius_squared);
		Real rho = initialDensity(radius, pos[2]);
		Real vx = 0.0;
		Real vy = 0.0;
		if (rotation.values != nullptr && radius > 0.0 && radius <= 3.5 && rho > 10.0 * density_floor) {
			const Real angular_speed = rotation.velocity(radius, std::abs(pos[2])) / radius;
			vx = -pos[1] * angular_speed;
			vy = pos[0] * angular_speed;
		}
		if (noise > 0.0 && radius > inner_radius && radius < outer_radius && rho > 10.0 * density_floor) {
			rho *= 1.0 + noise * perturbation(i, j, k, seed);
		}
		setState(state, i, j, k, rho, initialTemperature(radius_squared), vx, vy);
	});
}

template <> void QuokkaSimulation<PPDisk>::refineGrid(int lev, amrex::TagBoxArray &tags, Real /*time*/, int /*ngrow*/)
{
	auto const lo = geom[lev].ProbLoArray();
	auto const dx = geom[lev].CellSizeArray();
	for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
		auto const tag = tags.array(mfi);
		amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			const auto pos = coordinates(i, j, k, lo, dx);
			const Real radius = std::sqrt(pos[0] * pos[0] + pos[1] * pos[1]);
			if (radius >= inner_radius && radius <= outer_radius && std::abs(pos[2]) <= 3.0 * aspect_ratio * radius) {
				tag(i, j, k) = amrex::TagBox::SET;
			}
		});
	}
}

template <> void QuokkaSimulation<PPDisk>::addStrangSplitSources(amrex::MultiFab &mf, int lev, Real /*time*/, Real dt)
{
	auto const lo = geom[lev].ProbLoArray();
	auto const dx = geom[lev].CellSizeArray();
	auto const cells = mf.arrays();
	const Real beta = userData_.beta;
	amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept {
		const auto pos = coordinates(i, j, k, lo, dx);
		const Real radius_squared = pos[0] * pos[0] + pos[1] * pos[1];
		const Real effective_r2 = radius_squared + softening * softening;
		const Real stellar_r2 = effective_r2 + pos[2] * pos[2];
		auto const &state = cells[box];
		const Real rho = state(i, j, k, PPDiskHydro::density_index);
		const Real kick = -dt / (stellar_r2 * std::sqrt(stellar_r2));
		auto &px = state(i, j, k, PPDiskHydro::x1Momentum_index);
		auto &py = state(i, j, k, PPDiskHydro::x2Momentum_index);
		auto &pz = state(i, j, k, PPDiskHydro::x3Momentum_index);
		const Real dpx = rho * kick * pos[0];
		const Real dpy = rho * kick * pos[1];
		const Real dpz = rho * kick * pos[2];
		auto &total = state(i, j, k, PPDiskHydro::energy_index);
		total += (dpx * (px + 0.5 * dpx) + dpy * (py + 0.5 * dpy) + dpz * (pz + 0.5 * dpz)) / rho;
		px += dpx;
		py += dpy;
		pz += dpz;

		if (beta > 0.0 && rho > 10.0 * density_floor) {
			auto &internal = state(i, j, k, PPDiskHydro::internalEnergy_index);
			const Real temperature_floor = 0.1 * initialTemperature(radius_squared);
			const Real floor = rho * temperature_floor / gamma_minus_one;
			const Real exponent = -dt / (beta * effective_r2 * std::sqrt(effective_r2));
			const Real cooled = amrex::max(internal * std::exp(exponent), floor);
			total = (total - internal) + cooled;
			internal = cooled;
		}
	});
	amrex::Gpu::streamSynchronize();
}

template <> void QuokkaSimulation<PPDisk>::computeAfterTimestep()
{
	const bool sponge = userData_.sponge;
	const bool cooling = userData_.beta > 0.0;
	if (!sponge && !cooling) {
		return;
	}
	for (int lev = 0; lev <= finest_level; ++lev) {
		auto &mf = state_new_cc_[lev];
		auto const cells = mf.arrays();
		auto const lo = geom[lev].ProbLoArray();
		auto const dx = geom[lev].CellSizeArray();
		amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept {
			const auto pos = coordinates(i, j, k, lo, dx);
			const Real radius_squared = pos[0] * pos[0] + pos[1] * pos[1];
			auto const &state = cells[box];
			if (sponge && radius_squared + pos[2] * pos[2] > sponge_radius * sponge_radius) {
				setState(state, i, j, k, density_floor, initialTemperature(radius_squared), 0.0, 0.0);
			} else if (cooling) {
				// Refluxing can lower the temperature after the last Strang source update.
				const Real rho = state(i, j, k, PPDiskHydro::density_index);
				auto &internal = state(i, j, k, PPDiskHydro::internalEnergy_index);
				const Real floor = rho * 0.1 * initialTemperature(radius_squared) / gamma_minus_one;
				if (rho > 10.0 * density_floor && internal < floor) {
					state(i, j, k, PPDiskHydro::energy_index) += floor - internal;
					internal = floor;
				}
			}
		});
	}
	amrex::Gpu::streamSynchronize();
	AverageDown();
}

auto problem_main() -> int
{
	amrex::ParmParse const pp("disk");
	bool measure = false;
	pp.query("measure", measure);

	QuokkaSimulation<PPDisk> sim;
	if (!measure) {
		auto &data = sim.userData_;
		pp.query("beta", data.beta);
		pp.query("noise", data.noise);
		int seed = static_cast<int>(data.seed);
		pp.query("seed", seed);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(seed >= 0, "disk.seed must be nonnegative");
		data.seed = static_cast<std::uint32_t>(seed);
		pp.query("sponge", data.sponge);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(data.beta) && data.beta >= 0.0, "disk.beta must be finite and nonnegative");
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(data.noise >= 0.0 && data.noise < 1.0, "disk.noise must be in [0, 1)");

		std::string filename;
		pp.get("rotation_table", filename);
		amrex::Vector<char> bytes;
		amrex::ParallelDescriptor::ReadAndBcastFile(filename, bytes);
		std::istringstream input(std::string(bytes.data()));
		auto &table = data.rotation;
		Real rmax = 0.0;
		Real zmax = 0.0;
		input >> table.nr >> table.nz >> table.r0 >> rmax >> table.z0 >> zmax;
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input && table.nr >= 2 && table.nz >= 2 && std::isfinite(table.r0) && std::isfinite(table.z0) &&
						     std::isfinite(rmax) && std::isfinite(zmax) && rmax > table.r0 && zmax > table.z0,
						 "Invalid PPDisk rotation table header");
		table.dr = (rmax - table.r0) / (table.nr - 1);
		table.dz = (zmax - table.z0) / (table.nz - 1);
		amrex::Vector<Real> values(static_cast<std::size_t>(table.nr) * table.nz);
		for (auto &velocity : values) {
			input >> velocity;
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input && std::isfinite(velocity) && velocity >= 0.0, "Invalid PPDisk rotation table value");
		}
		data.velocities.resize(values.size());
		amrex::Gpu::copy(amrex::Gpu::hostToDevice, values.begin(), values.end(), data.velocities.begin());
		table.values = data.velocities.data();
	}

	sim.setInitialConditions();
	sim.evolve();
	auto const &state = sim.getNewMF_cc()[0];
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!state.contains_nan() && !state.contains_inf(), "PPDisk encountered a nonfinite state");
	if (measure) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(state.norm0(PPDiskHydro::x1Momentum_index) > 0.0,
						 "PPDisk measurement must advance the initially stationary gas");
	}
	return 0;
}
