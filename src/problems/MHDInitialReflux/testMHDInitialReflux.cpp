// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include <cmath>

#include "AMReX_Print.H"
#include "QuokkaSimulation.hpp"

struct MHDInitialReflux {
};

template <> struct Physics_Traits<MHDInitialReflux> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_mhd_enabled = true;
};

template <> struct quokka::EOS_Traits<MHDInitialReflux> {
	static constexpr double gamma = 5.0 / 3.0;
	static constexpr double mean_molecular_weight = C::m_u;
};

template <> void QuokkaSimulation<MHDInitialReflux>::setInitialConditionsOnGrid(quokka::grid const &grid)
{
	using Hydro = HydroSystem<MHDInitialReflux>;
	const auto state = grid.array_;
	amrex::ParallelFor(grid.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		constexpr double eint = 1.0 / (quokka::EOS_Traits<MHDInitialReflux>::gamma - 1.0);
		state(i, j, k, Hydro::density_index) = 1.0;
		state(i, j, k, Hydro::x1Momentum_index) = 0.0;
		state(i, j, k, Hydro::x2Momentum_index) = 0.0;
		state(i, j, k, Hydro::x3Momentum_index) = 0.0;
		state(i, j, k, Hydro::energy_index) = eint + 0.5;
		state(i, j, k, Hydro::internalEnergy_index) = eint;
	});
}

template <> void QuokkaSimulation<MHDInitialReflux>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid)
{
	const auto field = grid.array_;
	const double b = grid.dir_ == quokka::direction::z ? 1.0 : 0.0;
	amrex::ParallelFor(grid.indexRange_,
			   [=] AMREX_GPU_DEVICE(int i, int j, int k) { field(i, j, k, Physics_Indices<MHDInitialReflux>::mhdFirstIndex) = b; });
}

template <> void QuokkaSimulation<MHDInitialReflux>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real /*time*/, int /*ngrow*/)
{
	const auto tag = tags.arrays();
	amrex::ParallelFor(tags, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) {
		if (lev == 0 || (i >= 12 && i < 20 && j >= 12 && j < 20 && k >= 12 && k < 20)) {
			tag[box](i, j, k) = amrex::TagBox::SET;
		}
	});
}

namespace
{
class Reproducer : public QuokkaSimulation<MHDInitialReflux>
{
      public:
	auto CheckInitialRegister() const -> bool
	{
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(finestLevel() == 2 && fineBuilds_ == 1 && originalParent_ != boxArray(1),
						 "Reproducer setup failed: expected AMReX to rechop level 1 and retain level 2.");
		amrex::Print() << "Initial AMR: level 1 rechopped from " << originalParent_.size() << " to " << boxArray(1).size()
			       << " boxes; level 2 was built just once.\n";
		if (AMRSimulation<MHDInitialReflux>::emf_reg_[2].get() == originalRegister_ || AMRSimulation<MHDInitialReflux>::emf_reg_[2] == nullptr) {
			amrex::Print() << "BUG REPRODUCED: level-2 magnetic reflux register still uses the original level-1 layout.\n";
			return false;
		}
		return true;
	}

      protected:
	void MakeNewLevelFromScratch(int lev, amrex::Real time, const amrex::BoxArray &boxes, const amrex::DistributionMapping &mapping) override
	{
		AMRSimulation<MHDInitialReflux>::MakeNewLevelFromScratch(lev, time, boxes, mapping);
		if (lev == 2) {
			++fineBuilds_;
			if (fineBuilds_ == 1) {
				originalParent_ = boxArray(1);
				originalRegister_ = AMRSimulation<MHDInitialReflux>::emf_reg_[2].get();
				// Keep the finest-level tags and max grid size unchanged. The
				// next initial gridding pass rechops only level 1.
				SetMaxGridSize(amrex::Vector<int>{16, 16, 32});
			}
		}
	}

      private:
	amrex::BoxArray originalParent_;
	amrex::EdgeFluxRegister const *originalRegister_ = nullptr;
	int fineBuilds_ = 0;
};
} // namespace

auto problem_main() -> int
{
	Reproducer sim;
	sim.setInitialConditions();
	if (!sim.CheckInitialRegister()) {
		return 1;
	}
	sim.evolve();
	const auto &levels = sim.getNewMF_fc();
	for (int lev = 0; lev <= sim.finestLevel(); ++lev) {
		for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
			const auto &b = levels[lev][dir];
			const double expected = dir == 2 ? 1.0 : 0.0;
			AMREX_ALWAYS_ASSERT(!b.contains_nan(0, 1, 0));
			AMREX_ALWAYS_ASSERT(std::abs(b.min(0) - expected) < 1.0e-12 && std::abs(b.max(0) - expected) < 1.0e-12);
		}
	}
	amrex::Print() << "PASS: register uses the final layout and one step preserves the uniform magnetic field.\n";
	return 0;
}
