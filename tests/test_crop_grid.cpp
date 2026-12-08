// Tests of the `--crop auto` histogram grid: the memory guard coarsens the bin
// size along the 1-2-5 sequence, so a dense slide keeps enough bins across the
// window to land near the target molecule count.

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <random>
#include <string>

#include "baysor/data_loading/crop.h"
#include "baysor/data_loading/data.h"
#include "test_cov_helpers.h"

namespace {

using baysor_test::TempDir;

/// 200,000 molecules uniformly in a 5,581^3 cube: the initial ~16-bins-across
/// grid has 56 bins per axis and exceeds the 131,072-bin guard, so the grid
/// must coarsen (100 -> 200 on the 1-2-5 sequence, 100 -> 1000 on x10 steps).
std::string write_dense_cube(const TempDir& tmp) {
    std::ofstream f(tmp.path / "molecules.csv");
    f << "x,y,z,gene,qv\n";
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const char* kGenes[] = {"GeneA", "GeneB", "GeneC", "GeneD"};
    for (std::int64_t i = 0; i < 200000; ++i) {
        f << u01(rng) * 5581.0 << "," << u01(rng) * 5581.0 << "," << u01(rng) * 5581.0
          << "," << kGenes[i % 4] << ",30\n";
    }
    return tmp.file("molecules.csv");
}

TEST(CropGrid, CoarseGridKeepsTheWindowNearTheTarget) {
    TempDir tmp("crop_grid");
    const std::string path = write_dense_cube(tmp);

    baysor::MoleculeInputOptions opts;
    baysor::AutoCropRequest request;
    request.target_molecules = 50000;

    const baysor::AutoCropResult crop = baysor::select_auto_crop(path, opts, request);
    ASSERT_TRUE(crop.cropped);
    EXPECT_EQ(crop.n_total, 200000);
    // With x10 coarsening the achievable window sizes jump from 0.62x to
    // 1.48x the target; the 1-2-5 steps land within +-25%.
    EXPECT_GE(crop.n_molecules, request.target_molecules * 3 / 4);
    EXPECT_LE(crop.n_molecules, request.target_molecules + request.target_molecules / 4);
}

}  // namespace
