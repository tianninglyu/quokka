#include "AMReX.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_Print.H"
#include "refinement.hpp"

namespace
{
void TestRefinement()
{
	const amrex::Box domain(amrex::IntVect(0), amrex::IntVect(7));
	const amrex::RealBox physical({0.0, 0.0, 0.0}, {8.0, 8.0, 8.0});
	const amrex::Geometry geometry(domain, physical, 0, {0, 0, 0});
	amrex::Vector<galactic_dynamo::Position> positions;
	const int rank = amrex::ParallelDescriptor::MyProc();
	const int ranks = amrex::ParallelDescriptor::NProcs();
	// Exactly eight must not tag; nine must tag, even when split across ranks.
	for (int n = 0; n < 17; ++n) {
		if (n % ranks == rank) {
			positions.push_back((n < 8) ? galactic_dynamo::Position{1.5, 1.5, 1.5} : galactic_dynamo::Position{6.5, 6.5, 6.5});
		}
	}
	// An empty rank and an out-of-domain position must not break the collective.
	if (rank == 0) {
		positions.push_back({-0.5, 1.5, 1.5});
	}
	const auto overfull = galactic_dynamo::OverfullCells(galactic_dynamo::CountCells(positions, geometry, 8), 8);
	AMREX_ALWAYS_ASSERT(overfull.size() == 1 && overfull[0] == amrex::IntVect(6));
	amrex::Vector<galactic_dynamo::Position> root_positions;
	if (rank == 0) {
		root_positions.assign(9, {6.5, 6.5, 6.5});
	}
	const auto with_empty_rank = galactic_dynamo::OverfullCells(galactic_dynamo::CountCells(root_positions, geometry, 8), 8);
	AMREX_ALWAYS_ASSERT(with_empty_rank == overfull);
	// The same physical particles projected to a coarser tagging level.
	const amrex::Geometry coarse(amrex::coarsen(domain, 2), physical, 0, {0, 0, 0});
	const auto coarse_overfull = galactic_dynamo::OverfullCells(galactic_dynamo::CountCells(positions, coarse, 8), 8);
	AMREX_ALWAYS_ASSERT(coarse_overfull.size() == 1 && coarse_overfull[0] == amrex::IntVect(3));

	amrex::BoxArray boxes(domain);
	boxes.maxSize(4);
	const amrex::DistributionMapping mapping(boxes);
	amrex::MultiFab density(boxes, mapping, 1, 0);
	const auto arrays = density.arrays();
	amrex::ParallelFor(density, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) { arrays[box](i, j, k) = (i == 2 && j == 2 && k == 2) ? 11.0 : 10.0; });
	amrex::TagBoxArray tags(boxes, mapping);
	tags.setVal(amrex::TagBox::CLEAR);
	// Check strict gas threshold and independent OR: the gas-only cell and the
	// particle-only cell tag, while an exactly-threshold cell stays untagged.
	galactic_dynamo::TagCells(density, 0, 1.0, 10.0, overfull, tags);
	for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
		const auto output = tags.const_array(mfi);
		amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
			const bool expected = (i == 2 && j == 2 && k == 2) || (i == 6 && j == 6 && k == 6);
			AMREX_ALWAYS_ASSERT((output(i, j, k) == amrex::TagBox::SET) == expected);
		});
	}
	// With neither condition met, previously tagged cells can be derefined.
	tags.setVal(amrex::TagBox::CLEAR);
	galactic_dynamo::TagCells(density, 0, 1.0, 20.0, {}, tags);
	for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
		const auto output = tags.const_array(mfi);
		amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) { AMREX_ALWAYS_ASSERT(output(i, j, k) == amrex::TagBox::CLEAR); });
	}
	amrex::Gpu::streamSynchronize();
	amrex::Print() << "GalacticDynamo refinement thresholds, projection, and OR criteria passed.\n";
}
} // namespace

auto main(int argc, char **argv) -> int
{
	amrex::Initialize(argc, argv);
	TestRefinement();
	amrex::Finalize();
	return 0;
}
