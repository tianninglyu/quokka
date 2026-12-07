//==============================================================================
// TwoMomentRad - a radiation transport library for patch-based AMR codes
// Copyright 2024 Benjamin Wibking.
// Released under the MIT license. See LICENSE file included in the GitHub repo.
//==============================================================================
/// \file testGalacticDynamo.cpp
/// \brief Defines a simulation using disk galaxy initial conditions.
///

#include "refinement.hpp"
#include <cmath>
#include <fstream>
#include <optional>

#include "AMReX_Array.H"
#include "AMReX_BLassert.H"
#include "AMReX_FabArrayBase.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_GpuDevice.H"
#include "AMReX_MultiFab.H"
#include "AMReX_MultiFabUtil.H"
#include "AMReX_ParallelContext.H"
#include "AMReX_ParallelReduce.H"
#include "AMReX_Parser.H"
#include "AMReX_Print.H"
#include "AMReX_REAL.H"
#include "AMReX_Reduce.H"
#include "AMReX_iMultiFab.H"

#include "QuokkaSimulation.hpp"
#include "SimulationData.hpp"
#include "hydro/EOS.hpp"
#include "hydro/hydro_system.hpp"
#include "math/interpolate.hpp"
#include "math/quadrature.hpp"
#include "math/spherical_geometry.hpp"
#include "particles/particle_types.hpp"
#include "physics_info.hpp"
#include "util/BC.hpp"
#include "util/DataTable.hpp"
#include "util/fundamental_constants.hpp"

namespace
{
constexpr double keV_in_ergs = 1000.0 * C::ev2erg; // ergs == 1 keV
} // namespace

struct GalacticDynamo {
};

static_assert(AMREX_SPACEDIM == 3, "GalacticDynamo problem requires AMREX_SPACEDIM == 3.");

template <> struct quokka::EOS_Traits<GalacticDynamo> {
	static constexpr double gamma = 5. / 3.;
	static constexpr double mean_molecular_weight = 0.6 * C::m_u;
	using EOSBackend = quokka::EOSTabulated<GalacticDynamo>;
};

template <> struct HydroSystem_Traits<GalacticDynamo> {
	static constexpr bool reconstruct_eint = true;
	// Equation (29), arXiv:2610.02308; n = rho / (mu m_p).
	AMREX_GPU_HOST_DEVICE static auto PressureFloor(amrex::Real rho) -> amrex::Real
	{
		const amrex::Real n = rho / quokka::EOS_Traits<GalacticDynamo>::mean_molecular_weight;
		return C::k_B * 1.0e5 * n * n;
	}
};

template <> struct Physics_Traits<GalacticDynamo> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_self_gravity_enabled = true;
	static constexpr bool is_mhd_enabled = true;
	static constexpr int numPassiveScalars = numMassScalars + 1; // number of passive scalars
};

template <> struct Particle_Traits<GalacticDynamo> : DefaultParticleTraits {
	static constexpr ParticleSwitch particle_switch = ParticleSwitch::CIC;
};

template <> struct SimulationData<GalacticDynamo> {
	amrex::Gpu::DeviceVector<amrex::Real> radius;
	amrex::Gpu::DeviceVector<amrex::Real> vcirc;
	amrex::Real r_inner{};
	amrex::Real r_outer{};
	amrex::Real vcirc_inner{};
	amrex::Real vcirc_outer{};
	bool initialCheck = true;
	bool loadedInitialPositions = false;
	amrex::Vector<galactic_dynamo::Position> initialPositions;
	int dynamicRefinementCalls = 0;
};

template <> void QuokkaSimulation<GalacticDynamo>::preCalculateInitialConditions()
{
	amrex::ParmParse const pp("disk_galaxy");
	std::string filename;
	pp.get("vcirc_file", filename);
	const auto table = quokka::DataTable<1, 4, quokka::OutOfBounds::clamp>::CSVReader(filename, quokka::TransformType::linear);
	const auto data = table.const_tables_host();
	const int n = data.sizes[0];
	AMREX_ALWAYS_ASSERT(n > 1 && data.spacing_types[0] == quokka::TransformType::linear);
	amrex::Vector<amrex::Real> radius(n);
	amrex::Vector<amrex::Real> velocity(n);
	for (int i = 0; i < n; ++i) {
		radius[i] = (data.coord_min[0] + i * data.dcoord[0]) * 1.0e3 * C::parsec;
		velocity[i] = data.dataViewArrays[0](i) * 1.0e5;
	}
	userData_.r_inner = radius.front();
	userData_.r_outer = radius.back();
	userData_.vcirc_inner = velocity.front();
	userData_.vcirc_outer = velocity.back();
	userData_.radius.resize(n);
	userData_.vcirc.resize(n);
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, radius.begin(), radius.end(), userData_.radius.begin());
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, velocity.begin(), velocity.end(), userData_.vcirc.begin());
}

template <> void QuokkaSimulation<GalacticDynamo>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	amrex::ParmParse const pp("disk_galaxy");
	double mass = NAN;
	double rscale = NAN;
	double zscale = NAN;
	double temperature = 1.0e4;
	pp.get("disk_gas_mass_Msun", mass);
	pp.get("disk_Rscale_kpc", rscale);
	pp.get("disk_zscale_kpc", zscale);
	pp.query("disk_temperature", temperature);
	AMREX_ALWAYS_ASSERT(mass > 0.0 && rscale > 0.0 && zscale > 0.0 && temperature > 0.0);
	const double rd = rscale * 1.0e3 * C::parsec;
	const double zd = zscale * 1.0e3 * C::parsec;
	const double rho0 = mass * C::M_solar / (4.0 * M_PI * rd * rd * zd);
	const double ambient_density = densityFloor_;
	const auto dx = grid_elem.dx_;
	const auto prob_lo = grid_elem.prob_lo_;
	const auto state = grid_elem.array_;
	const double *radius = userData_.radius.dataPtr();
	const double *vcirc = userData_.vcirc.dataPtr();
	const int ntable = static_cast<int>(userData_.radius.size());
	const double rmin = userData_.r_inner;
	const double rmax = userData_.r_outer;
	const double vmin = userData_.vcirc_inner;
	const double vmax = userData_.vcirc_outer;
	const double b0 = 1.0e-12 / std::sqrt(4.0 * M_PI);
	amrex::ParallelFor(grid_elem.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		const double x0 = prob_lo[0] + i * dx[0];
		const double y0 = prob_lo[1] + j * dx[1];
		const double z0 = prob_lo[2] + k * dx[2];
		auto disk_density = [=] AMREX_GPU_DEVICE(double x, double y, double z) {
			return rho0 * std::exp(-std::sqrt(x * x + y * y) / rd) * std::exp(-std::abs(z) / zd);
		};
		auto momentum = [=] AMREX_GPU_DEVICE(double x, double y, double z, bool x_component) {
			const double r = std::sqrt(x * x + y * y);
			const double v = (r <= rmin) ? vmin : ((r >= rmax) ? vmax : interpolate_value(r, radius, vcirc, ntable));
			return (r > 0.0) ? disk_density(x, y, z) * v * (x_component ? -y : x) / r : 0.0;
		};
		auto mx = [=] AMREX_GPU_DEVICE(double x, double y, double z) { return momentum(x, y, z, true); };
		auto my = [=] AMREX_GPU_DEVICE(double x, double y, double z) { return momentum(x, y, z, false); };
		const double vol = dx[0] * dx[1] * dx[2];
		const double rho = ambient_density + quad_3d(disk_density, x0, x0 + dx[0], y0, y0 + dx[1], z0, z0 + dx[2]) / vol;
		const double momx = quad_3d(mx, x0, x0 + dx[0], y0, y0 + dx[1], z0, z0 + dx[2]) / vol;
		const double momy = quad_3d(my, x0, x0 + dx[0], y0, y0 + dx[1], z0, z0 + dx[2]) / vol;
		// Use the cooling EOS to obtain the requested temperature, including its density-dependent molecular weight.
		const double thermal = quokka::EOS<GalacticDynamo>::ComputeEintFromTgas(rho, temperature);
		const double poly = quokka::EOS<GalacticDynamo>::ComputeEintFromPres(rho, HydroSystem_Traits<GalacticDynamo>::PressureFloor(rho));
		const double eint = amrex::max(thermal, poly);
		state(i, j, k, HydroSystem<GalacticDynamo>::density_index) = rho;
		state(i, j, k, HydroSystem<GalacticDynamo>::x1Momentum_index) = momx;
		state(i, j, k, HydroSystem<GalacticDynamo>::x2Momentum_index) = momy;
		state(i, j, k, HydroSystem<GalacticDynamo>::x3Momentum_index) = 0.0;
		state(i, j, k, HydroSystem<GalacticDynamo>::internalEnergy_index) = eint;
		state(i, j, k, HydroSystem<GalacticDynamo>::energy_index) = eint + 0.5 * (momx * momx + momy * momy) / rho + 0.5 * b0 * b0;
		state(i, j, k, HydroSystem<GalacticDynamo>::scalar0_index) = 0.0;
	});
}

template <> void QuokkaSimulation<GalacticDynamo>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	const double b = (grid_elem.dir_ == quokka::direction::z) ? 1.0e-12 / std::sqrt(4.0 * M_PI) : 0.0;
	const auto state = grid_elem.array_;
	amrex::ParallelFor(grid_elem.indexRange_,
			   [=] AMREX_GPU_DEVICE(int i, int j, int k) { state(i, j, k, Physics_Indices<GalacticDynamo>::mhdFirstIndex) = b; });
}

namespace
{
auto LocalParticlePositions(quokka::CICParticleContainer &particles) -> amrex::Vector<galactic_dynamo::Position>
{
	amrex::Vector<galactic_dynamo::Position> positions;
	// Use physical positions from every existing level, independent of the target
	// tag layout. During regridding, particles can still use the old grid layout.
	for (const auto &level : particles.GetParticles()) {
		for (const auto &entry : level) {
			const auto &tile = entry.second;
			const auto &aos = tile.GetArrayOfStructs();
			amrex::Vector<quokka::CICParticleContainer::ParticleType> host(tile.numParticles());
			amrex::Gpu::copy(amrex::Gpu::deviceToHost, aos().data(), aos().data() + tile.numParticles(), host.begin());
			for (const auto &particle : host) {
				if (particle.id() > 0) {
					positions.push_back({particle.pos(0), particle.pos(1), particle.pos(2)});
				}
			}
		}
	}
	return positions;
}
} // namespace

template <> void QuokkaSimulation<GalacticDynamo>::createInitialCICParticles()
{
	// read particles from ASCII file
	amrex::ParmParse const pp("disk_galaxy");
	std::string filename;
	pp.query("particle_file", filename);

	amrex::Print() << "\nReading particles from ASCII file " << filename << "...\n";
	CICParticles->SetVerbose(1);
	const int nreal_extra = 4; // mass vx vy vz
	CICParticles->InitFromAsciiFile(filename, nreal_extra, nullptr);
	bool verify = false;
	pp.query("verify", verify);
	if (verify && userData_.loadedInitialPositions) {
		int threshold = 8;
		pp.query("refine_particle_count", threshold);
		const auto positions = LocalParticlePositions(*CICParticles);
		for (int lev = 0; lev <= finestLevel(); ++lev) {
			const auto expected =
			    galactic_dynamo::OverfullCells(galactic_dynamo::CountCells(userData_.initialPositions, geom[lev], threshold), threshold);
			const auto actual = galactic_dynamo::OverfullCells(galactic_dynamo::CountCells(positions, geom[lev], threshold), threshold);
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(actual == expected, "Particle refinement lost particles across levels or MPI ranks.");
		}
		amrex::Print() << "GalacticDynamo initial/live particle counts agree on every level.\n";
	}
	userData_.initialPositions.clear();
	amrex::Print() << "\n";
}

template <> void QuokkaSimulation<GalacticDynamo>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real /*time*/, int /*ngrow*/)
{
	amrex::ParmParse const pp("disk_galaxy");
	amrex::Real gas_mass_msun = 8.593e4;
	int particle_threshold = 8;
	pp.query("refine_gas_mass_Msun", gas_mass_msun);
	pp.query("refine_particle_count", particle_threshold);
	AMREX_ALWAYS_ASSERT(std::isfinite(gas_mass_msun) && gas_mass_msun > 0.0);
	AMREX_ALWAYS_ASSERT(particle_threshold >= 0 && particle_threshold < 1000000);

	amrex::Vector<galactic_dynamo::Position> positions;
	if (CICParticles != nullptr) {
		positions = LocalParticlePositions(*CICParticles);
	} else {
		// InitFromScratch tags grids before InitPhyParticles creates the container.
		// Read the same ASCII positions on the I/O rank to apply both criteria from
		// the very first hierarchy; never count this snapshot once live particles exist.
		if (!userData_.loadedInitialPositions) {
			if (amrex::ParallelDescriptor::IOProcessor()) {
				std::string filename;
				pp.get("particle_file", filename);
				std::ifstream input(filename);
				amrex::Long np = 0;
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<bool>(input >> np) && np >= 0, "Cannot read AGORA particle count.");
				userData_.initialPositions.resize(np);
				for (auto &position : userData_.initialPositions) {
					amrex::Real mass = NAN;
					amrex::Real vx = NAN;
					amrex::Real vy = NAN;
					amrex::Real vz = NAN;
					AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
					    static_cast<bool>(input >> position[0] >> position[1] >> position[2] >> mass >> vx >> vy >> vz),
					    "Cannot read AGORA particle record.");
				}
			}
			userData_.loadedInitialPositions = true;
		}
		positions = userData_.initialPositions;
	}
	const auto counts = galactic_dynamo::CountCells(positions, geom[lev], particle_threshold);
	const auto particle_cells = galactic_dynamo::OverfullCells(counts, particle_threshold);
	const auto dx = geom[lev].CellSizeArray();
	galactic_dynamo::TagCells(state_new_cc_[lev], HydroSystem<GalacticDynamo>::density_index, dx[0] * dx[1] * dx[2], gas_mass_msun * C::M_solar,
				  particle_cells, tags);
	if (!userData_.initialCheck) {
		++userData_.dynamicRefinementCalls;
	}
	bool verify = false;
	pp.query("verify", verify);
	if (verify) {
		amrex::Print() << "GalacticDynamo refinement level=" << lev << " particle_cells=" << particle_cells.size()
			       << " live_particles=" << (CICParticles != nullptr) << " dynamic_calls=" << userData_.dynamicRefinementCalls << "\n";
	}
}

template <>
void QuokkaSimulation<GalacticDynamo>::ComputeDerivedVar(int lev, std::string const &dname, amrex::MultiFab &mf, const int ncomp_cc_in,
							 amrex::MultiFab const &state_cc, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const &state_fc) const
{
	// compute derived variables and save in 'mf'
	if (dname == "gpot") {
		const int ncomp = ncomp_cc_in;
		auto const &phi_arr = phi[lev].const_arrays();
		auto output = mf.arrays();
		amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept { output[bx](i, j, k, ncomp) = phi_arr[bx](i, j, k); });
		amrex::Gpu::streamSynchronize();
	}

	if (dname == "temperature") {
		const int ncomp = ncomp_cc_in;
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			const amrex::Box &indexRange = iter.validbox();
			auto const &output = mf.array(iter);
			auto const &state = state_cc.const_array(iter);
			std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const cons_fc{
			    AMREX_D_DECL(state_fc[0].const_array(iter), state_fc[1].const_array(iter), state_fc[2].const_array(iter))};
			amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				Real const rho = state(i, j, k, HydroSystem<GalacticDynamo>::density_index);
				Real const Eint = HydroSystem<GalacticDynamo>::ComputeInternalEnergy(state, i, j, k, &cons_fc);
				Real const Tgas = quokka::EOS<GalacticDynamo>::ComputeTgasFromEint(rho, Eint);
				output(i, j, k, ncomp) = Tgas;
			});
		}
	}

	if (dname == "pressure") {
		const int ncomp = ncomp_cc_in;
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			const amrex::Box &indexRange = iter.validbox();
			auto const &output = mf.array(iter);
			auto const &state = state_cc.const_array(iter);
			std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const cons_fc{
			    AMREX_D_DECL(state_fc[0].const_array(iter), state_fc[1].const_array(iter), state_fc[2].const_array(iter))};
			amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				Real const Pgas = HydroSystem<GalacticDynamo>::ComputePressure(state, i, j, k, &cons_fc);
				output(i, j, k, ncomp) = Pgas / C::k_B;
			});
		}
	}

	if (dname == "entropy") {
		const int ncomp = ncomp_cc_in;
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			const amrex::Box &indexRange = iter.validbox();
			auto const &output = mf.array(iter);
			auto const &state = state_cc.const_array(iter);
			std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const cons_fc{
			    AMREX_D_DECL(state_fc[0].const_array(iter), state_fc[1].const_array(iter), state_fc[2].const_array(iter))};
			amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				Real const rho = state(i, j, k, HydroSystem<GalacticDynamo>::density_index);
				Real const Eint = HydroSystem<GalacticDynamo>::ComputeInternalEnergy(state, i, j, k, &cons_fc);
				Real const K_cgs = quokka::EOS<GalacticDynamo>::ComputeEntropyFromRhoEint(rho, Eint);
				output(i, j, k, ncomp) = K_cgs / keV_in_ergs;
			});
		}
	}

	if (dname == "radius_sph") {
		const int ncomp = ncomp_cc_in;
		const auto prob_lo = geom[lev].ProbLoArray();
		const auto dx = geom[lev].CellSizeArray();
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			const amrex::Box &indexRange = iter.validbox();
			auto const &output = mf.array(iter);
			amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				const amrex::Real x = prob_lo[0] + (static_cast<amrex::Real>(i) + 0.5) * dx[0];
				const amrex::Real y = prob_lo[1] + (static_cast<amrex::Real>(j) + 0.5) * dx[1];
				const amrex::Real z = prob_lo[2] + (static_cast<amrex::Real>(k) + 0.5) * dx[2];
				const amrex::Real r_cm = std::sqrt(x * x + y * y + z * z);
				output(i, j, k, ncomp) = r_cm / 3.08567758e21;
			});
		}
	}

	if (dname == "bfield_strength") {
		static_assert(Physics_Traits<GalacticDynamo>::is_mhd_enabled, "bfield_strength requires MHD to be enabled.");
		const int ncomp = ncomp_cc_in;
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			const amrex::Box &indexRange = iter.validbox();
			auto const &output = mf.array(iter);
			auto const &bx_fc = state_fc[0].const_array(iter);
			auto const &by_fc = state_fc[1].const_array(iter);
			auto const &bz_fc = state_fc[2].const_array(iter);
			amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				const amrex::Real bx_cc = 0.5 * (bx_fc(i, j, k, 0) + bx_fc(i + 1, j, k, 0));
				const amrex::Real by_cc = 0.5 * (by_fc(i, j, k, 0) + by_fc(i, j + 1, k, 0));
				const amrex::Real bz_cc = 0.5 * (bz_fc(i, j, k, 0) + bz_fc(i, j, k + 1, 0));
				const amrex::Real b_code = std::sqrt(bx_cc * bx_cc + by_cc * by_cc + bz_cc * bz_cc);
				output(i, j, k, ncomp) = b_code * std::sqrt(4.0 * M_PI) * 1.0e6;
			});
		}
	}

	if (dname == "radial_velocity") {
		const int ncomp = ncomp_cc_in;
		const auto prob_lo = geom[lev].ProbLoArray();
		const auto dx = geom[lev].CellSizeArray();
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			const amrex::Box &indexRange = iter.validbox();
			auto const &output = mf.array(iter);
			auto const &state = state_cc.const_array(iter);
			amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				const amrex::Real rho = state(i, j, k, HydroSystem<GalacticDynamo>::density_index);
				const amrex::Real vx = state(i, j, k, HydroSystem<GalacticDynamo>::x1Momentum_index) / rho;
				const amrex::Real vy = state(i, j, k, HydroSystem<GalacticDynamo>::x2Momentum_index) / rho;
				const amrex::Real vz = state(i, j, k, HydroSystem<GalacticDynamo>::x3Momentum_index) / rho;
				const amrex::Real x = prob_lo[0] + (static_cast<amrex::Real>(i) + 0.5) * dx[0];
				const amrex::Real y = prob_lo[1] + (static_cast<amrex::Real>(j) + 0.5) * dx[1];
				const amrex::Real z = prob_lo[2] + (static_cast<amrex::Real>(k) + 0.5) * dx[2];
				const amrex::Real r_cm = std::sqrt(x * x + y * y + z * z);
				// Radial velocity follows the input halo table sign convention (implicit minus in the table).
				output(i, j, k, ncomp) = (r_cm > 0.0) ? ((x * vx + y * vy + z * vz) / r_cm) / 1.0e5 : 0.0;
			});
		}
	}

	if (dname == "circular_velocity") {
		const int ncomp = ncomp_cc_in;
		const auto prob_lo = geom[lev].ProbLoArray();
		const auto dx = geom[lev].CellSizeArray();
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			const amrex::Box &indexRange = iter.validbox();
			auto const &output = mf.array(iter);
			auto const &state = state_cc.const_array(iter);
			amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				const amrex::Real rho = state(i, j, k, HydroSystem<GalacticDynamo>::density_index);
				const amrex::Real vx = state(i, j, k, HydroSystem<GalacticDynamo>::x1Momentum_index) / rho;
				const amrex::Real vy = state(i, j, k, HydroSystem<GalacticDynamo>::x2Momentum_index) / rho;
				const amrex::Real x = prob_lo[0] + (static_cast<amrex::Real>(i) + 0.5) * dx[0];
				const amrex::Real y = prob_lo[1] + (static_cast<amrex::Real>(j) + 0.5) * dx[1];
				const amrex::Real r_cyl = std::sqrt(x * x + y * y);
				output(i, j, k, ncomp) = (r_cyl > 0.0) ? ((x * vy - y * vx) / r_cyl) / 1.0e5 : 0.0;
			});
		}
	}
}

// Regridding must conserve the composite gas mass, excluding covered coarse cells.
template <> void AMRSimulation<GalacticDynamo>::regrid(int lbase, amrex::Real time, bool initial)
{
	bool verify = false;
	amrex::ParmParse("disk_galaxy").query("verify", verify);
	auto density = [] AMREX_GPU_DEVICE(int i, int j, int k, amrex::Array4<const amrex::Real> const &state,
					   std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const &) {
		return state(i, j, k, HydroSystem<GalacticDynamo>::density_index);
	};
	const double before = verify ? computeVolumeIntegral(density) : 0.0;
	amrex::AmrCore::regrid(lbase, time, initial);
	if (verify) {
		const double after = computeVolumeIntegral(density);
		AMREX_ALWAYS_ASSERT(std::abs(after / before - 1.0) < 1.0e-10);
		amrex::Print() << "GalacticDynamo regrid mass conserved: relative change=" << after / before - 1.0 << "\n";
	}
}

// Enable invariant checks in the CTest smoke run, without adding production reductions.
template <> void QuokkaSimulation<GalacticDynamo>::computeAfterTimestep()
{
	bool verify = false;
	amrex::ParmParse const pp("disk_galaxy");
	pp.query("verify", verify);
	if (!verify) {
		userData_.initialCheck = false;
		return;
	}
	const bool initial = userData_.initialCheck;
	const double density_floor = densityFloor_;
	for (int lev = 0; lev <= finestLevel(); ++lev) {
		amrex::MultiFab divergence(state_new_cc_[lev].boxArray(), state_new_cc_[lev].DistributionMap(), 1, 0);
		std::array<amrex::MultiFab const *, 3> fields{&state_new_fc_[lev][0], &state_new_fc_[lev][1], &state_new_fc_[lev][2]};
		amrex::computeDivergence(divergence, fields, geom[lev]);
		double bmax = 0.0;
		for (const auto *field : fields) {
			bmax = std::max(bmax, field->norm0(0, 0));
		}
		const auto dx = geom[lev].CellSizeArray();
		const double div_norm = divergence.norm0(0, 0) * std::min({dx[0], dx[1], dx[2]}) / bmax;
		AMREX_ALWAYS_ASSERT(std::isfinite(div_norm) && div_norm < 1.0e-8);
		const auto states = state_new_cc_[lev].const_arrays();
		const bool check_temperature = initial && (lev == finestLevel());
		amrex::ParallelFor(state_new_cc_[lev], [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) {
			const auto state = states[box];
			const double rho = state(i, j, k, HydroSystem<GalacticDynamo>::density_index);
			const double eint = state(i, j, k, HydroSystem<GalacticDynamo>::internalEnergy_index);
			const double floor = HydroSystem_Traits<GalacticDynamo>::PressureFloor(rho);
			const double pressure = quokka::EOS<GalacticDynamo>::ComputePressure(rho, eint);
			AMREX_ALWAYS_ASSERT(std::isfinite(eint) && rho >= density_floor * (1.0 - 1.0e-12));
			AMREX_ALWAYS_ASSERT(pressure >= floor * (1.0 - 1.0e-10));
			if (check_temperature) {
				const double expected = amrex::max(quokka::EOS<GalacticDynamo>::ComputeEintFromTgas(rho, 1.0e4),
								   quokka::EOS<GalacticDynamo>::ComputeEintFromPres(rho, floor));
				AMREX_ALWAYS_ASSERT(std::abs(eint / expected - 1.0) < 1.0e-8);
			}
		});
		if (initial) {
			for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
				const auto fields = state_new_fc_[lev][dir].const_arrays();
				const double expected = (dir == 2) ? 1.0e-12 / std::sqrt(4.0 * M_PI) : 0.0;
				amrex::ParallelFor(state_new_fc_[lev][dir], [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) {
					AMREX_ALWAYS_ASSERT(std::abs(fields[box](i, j, k, 0) - expected) < 1.0e-25);
				});
			}
		}
	}
	amrex::Gpu::streamSynchronize();
	userData_.initialCheck = false;
	amrex::Print() << "GalacticDynamo invariants passed (initial=" << initial << ").\n";
}

auto problem_main() -> int
{
	auto BCs_cc = quokka::BC<GalacticDynamo>(quokka::BCType::foextrap);

	const int nvars_fc = Physics_Indices<GalacticDynamo>::nvarTotal_fc;
	amrex::Vector<amrex::BCRec> BCs_fc(nvars_fc);
	for (int icomp = 0; icomp < nvars_fc; ++icomp) {
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			int const bc_type = amrex::BCType::foextrap;
			BCs_fc[icomp].setLo(idim, bc_type);
			BCs_fc[icomp].setHi(idim, bc_type);
		}
	}

	// Problem initialization
	QuokkaSimulation<GalacticDynamo> sim(BCs_cc, BCs_fc);

	// initialize
	sim.setInitialConditions();
	sim.computeAfterTimestep();

	// evolve
	sim.evolve();

	const int status = 0;
	return status;
}
