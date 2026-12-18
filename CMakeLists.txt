cmake_minimum_required(VERSION 3.20)
project(baysor VERSION 0.9.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Keep default installs user-owned. Presets and explicit command-line values can
# still override this with CMAKE_INSTALL_PREFIX or cmake --install --prefix.
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/install" CACHE PATH "Default Baysor install prefix." FORCE)
endif()

option(BAYSOR_EXPORT_COMPILE_COMMANDS "Export compile_commands.json for developer tooling" OFF)
if(BAYSOR_EXPORT_COMPILE_COMMANDS)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()
include(GNUInstallDirs)

# MSVC: math.h hides M_PI behind _USE_MATH_DEFINES, and windows.h (reached
# through spdlog and other dependencies) defines min/max macros that break
# std::min/std::max/std::clamp. No-ops for other compilers.
if(MSVC)
    add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
endif()

if(APPLE)
    foreach(_homebrew_prefix /opt/homebrew /usr/local)
        if(EXISTS "${_homebrew_prefix}")
            list(APPEND CMAKE_PREFIX_PATH "${_homebrew_prefix}")
        endif()
    endforeach()
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(BaysorDependencies)

# Prefer optimized single-config builds unless the user explicitly chose
# something else. This does not affect multi-config generators.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Options
option(BAYSOR_WITH_CUDA "Enable CUDA/GPU support" OFF)
option(BAYSOR_WITH_TESTS "Build tests" OFF)
option(BAYSOR_WITH_REPORTING "Build reporting/visualization support" ON)
option(BAYSOR_WITH_COVERAGE "Instrument Baysor targets for gcov coverage" OFF)
# Dependencies managed by vcpkg or find_package
# Core (always required)
baysor_find_package(Eigen3
    VERSION 3.3
    TARGET Eigen3::Eigen
    INSTALL_HINT "Ubuntu: sudo apt-get install libeigen3-dev\nmacOS: brew install eigen\nvcpkg: vcpkg install eigen3"
)
baysor_find_package(spdlog
    TARGET spdlog::spdlog
    INSTALL_HINT "Ubuntu: sudo apt-get install libspdlog-dev\nmacOS: brew install spdlog\nvcpkg: vcpkg install spdlog"
)

# UMAP and dependencies (all header-only, fetched via FetchContent).
# We only need the headers, so avoid adding upstream CMake projects here.
# Some upstream CMakeLists require newer CMake versions than Baysor itself.
include(FetchContent)
if(POLICY CMP0169)
    cmake_policy(SET CMP0169 OLD)
endif()
FetchContent_Declare(aarand
    GIT_REPOSITORY https://github.com/LTLA/aarand
    GIT_TAG v1.0.2
)
# knncolle v2.3.0 transitively depends on kmeans v3.x and subpar v0.2.1
FetchContent_Declare(kmeans
    GIT_REPOSITORY https://github.com/LTLA/CppKmeans
    GIT_TAG v3.1.1
)
FetchContent_Declare(subpar
    GIT_REPOSITORY https://github.com/LTLA/subpar
    GIT_TAG v0.3.1
)
FetchContent_Declare(knncolle
    GIT_REPOSITORY https://github.com/knncolle/knncolle
    GIT_TAG v2.3.0
)
FetchContent_Declare(irlba
    GIT_REPOSITORY https://github.com/LTLA/CppIrlba
    GIT_TAG v2.0.2
)
FetchContent_Declare(umappp
    GIT_REPOSITORY https://github.com/LTLA/umappp
    GIT_TAG v2.0.1
)

function(baysor_fetch_header_only_dependency dependency target alias)
    FetchContent_GetProperties(${dependency})
    if(NOT ${dependency}_POPULATED)
        FetchContent_Populate(${dependency})
    endif()

    if(NOT TARGET ${target})
        add_library(${target} INTERFACE)
        target_include_directories(${target} INTERFACE "${${dependency}_SOURCE_DIR}/include")
        target_compile_features(${target} INTERFACE cxx_std_17)
    endif()
    if(alias AND NOT TARGET ${alias})
        add_library(${alias} ALIAS ${target})
    endif()
endfunction()

baysor_fetch_header_only_dependency(aarand aarand ltla::aarand)
baysor_fetch_header_only_dependency(subpar subpar ltla::subpar)
baysor_fetch_header_only_dependency(kmeans kmeans ltla::kmeans)
baysor_fetch_header_only_dependency(knncolle knncolle knncolle::knncolle)
baysor_fetch_header_only_dependency(irlba irlba ltla::irlba)
baysor_fetch_header_only_dependency(umappp umappp libscran::umappp)

target_link_libraries(kmeans INTERFACE ltla::aarand ltla::subpar)
target_link_libraries(knncolle INTERFACE ltla::kmeans ltla::subpar)
target_link_libraries(irlba INTERFACE Eigen3::Eigen ltla::aarand ltla::subpar)
target_link_libraries(umappp INTERFACE ltla::aarand ltla::irlba knncolle::knncolle)

# Patch irlba v2.0.2 bug: Eigen::VectorXd has no begin()/end().
# Replace std::max_element(BS.begin(), BS.end()) with BS.maxCoeff().
FetchContent_GetProperties(irlba)
set(_irlba_compute "${irlba_SOURCE_DIR}/include/irlba/compute.hpp")
if(EXISTS "${_irlba_compute}")
    file(READ "${_irlba_compute}" _irlba_content)
    string(REPLACE
        "*std::max_element(BS.begin(), BS.end())"
        "BS.maxCoeff()"
        _irlba_content "${_irlba_content}")
    file(WRITE "${_irlba_compute}" "${_irlba_content}")
endif()

# Spatial
baysor_find_package(CGAL
    TARGET CGAL::CGAL
    INSTALL_HINT "Ubuntu: sudo apt-get install libcgal-dev\nmacOS: brew install cgal\nvcpkg: vcpkg install cgal"
)
# nanoflann is header-only, vendored in third_party/ or found via find_package
# find_package(nanoflann REQUIRED)

# I/O
baysor_find_package(Parquet
    INSTALL_HINT "Ubuntu: install libparquet-dev from the Apache Arrow apt repository\nmacOS: brew install apache-arrow\nvcpkg: vcpkg install 'arrow[parquet]'"
)
if(NOT TARGET Arrow::arrow_shared AND NOT TARGET Arrow::arrow_static)
    baysor_find_package(Arrow
        INSTALL_HINT "Ubuntu: install libarrow-dev from the Apache Arrow apt repository\nmacOS: brew install apache-arrow\nvcpkg: vcpkg install 'arrow[compute,csv,parquet]'"
    )
endif()
baysor_find_package(HDF5
    COMPONENTS C
    INSTALL_HINT "Ubuntu: sudo apt-get install libhdf5-dev\nmacOS: brew install hdf5\nvcpkg: vcpkg install 'hdf5[zlib]'"
)
baysor_find_package(nlohmann_json
    TARGET nlohmann_json::nlohmann_json
    INSTALL_HINT "Ubuntu: sudo apt-get install nlohmann-json3-dev\nmacOS: brew install nlohmann-json\nvcpkg: vcpkg install nlohmann-json"
)
baysor_find_package(Blosc2
    INSTALL_HINT "Ubuntu: sudo apt-get install libblosc2-dev\nmacOS: brew install c-blosc2\nvcpkg: vcpkg install blosc2\nconda-forge: c-blosc2"
)
# Newer c-blosc2 packages export Blosc2::blosc2; older distro packages only
# export the shared/static targets.
baysor_select_target(BAYSOR_BLOSC2_TARGET Blosc2::blosc2 Blosc2::blosc2_shared Blosc2::blosc2_static)
message(STATUS "Using Blosc2 target: ${BAYSOR_BLOSC2_TARGET}")
# zlib: PNG encoding of the report images.
baysor_find_package(ZLIB
    TARGET ZLIB::ZLIB
    INSTALL_HINT "Ubuntu: sudo apt-get install zlib1g-dev\nmacOS: part of the SDK (or brew install zlib)\nvcpkg: vcpkg install zlib"
)
baysor_find_package(TIFF
    TARGET TIFF::TIFF
    INSTALL_HINT "Ubuntu: sudo apt-get install libtiff-dev\nmacOS: brew install libtiff\nvcpkg: vcpkg install tiff"
)
baysor_find_package(OpenJPEG
    TARGET openjp2
    INSTALL_HINT "Ubuntu: sudo apt-get install libopenjp2-7-dev\nmacOS: brew install openjpeg\nvcpkg: vcpkg install openjpeg\nconda-forge: openjpeg"
)
baysor_select_target(BAYSOR_ARROW_TARGET Arrow::arrow_shared Arrow::arrow_static)
baysor_select_target(BAYSOR_PARQUET_TARGET Parquet::parquet_shared Parquet::parquet_static)
message(STATUS "Using Arrow target: ${BAYSOR_ARROW_TARGET}")
message(STATUS "Using Parquet target: ${BAYSOR_PARQUET_TARGET}")
if(TARGET hdf5::hdf5)
    set(BAYSOR_HDF5_LIBRARIES hdf5::hdf5)
elseif(TARGET HDF5::HDF5)
    set(BAYSOR_HDF5_LIBRARIES HDF5::HDF5)
else()
    set(BAYSOR_HDF5_LIBRARIES ${HDF5_C_LIBRARIES})
    set(BAYSOR_HDF5_INCLUDE_DIRS ${HDF5_INCLUDE_DIRS})
endif()

# CLI
# CLI11 and toml++ are header-only
# find_package(CLI11 REQUIRED)
# find_package(tomlplusplus REQUIRED)

if(BAYSOR_WITH_CUDA)
    enable_language(CUDA)
    baysor_find_package(CUDAToolkit
        TARGET CUDA::cudart
        INSTALL_HINT "Install the NVIDIA CUDA Toolkit and reconfigure with -DBAYSOR_WITH_CUDA=ON only on CUDA-capable systems."
    )
    # find_package(faiss REQUIRED)
    add_compile_definitions(BAYSOR_CUDA_ENABLED)
endif()

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# Eigen >= 3.4.90 runs dense products on a thread pool that Baysor provides
# (src/utils/thread_pool.cpp). The macro must be the same in every
# translation unit that includes Eigen, hence global.
set(_eigen_gemm_threadpool "")
get_target_property(_eigen_includes Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
foreach(_dir IN LISTS _eigen_includes)
    set(_parallelizer "${_dir}/Eigen/src/Core/products/Parallelizer.h")
    if(EXISTS "${_parallelizer}")
        file(STRINGS "${_parallelizer}" _eigen_gemm_threadpool REGEX "EIGEN_GEMM_THREADPOOL")
        break()
    endif()
endforeach()
if(_eigen_gemm_threadpool)
    add_compile_definitions(EIGEN_GEMM_THREADPOOL)
    message(STATUS "Eigen GEMM: multi-threaded (EIGEN_GEMM_THREADPOOL)")
else()
    message(STATUS "Eigen GEMM: single-threaded (this Eigen has no EIGEN_GEMM_THREADPOOL)")
endif()

# --- Library target ---
add_library(baysor_lib
    # Utils
    src/utils/file_io.cpp
    src/utils/run_params.cpp
    src/utils/general.cpp
    src/utils/jpeg2000.cpp
    src/utils/options.cpp
    src/utils/resource_estimate.cpp
    src/utils/run_control.cpp
    src/utils/scratch_file.cpp
    src/utils/thread_pool.cpp
    src/utils/progress.cpp

    # Data loading
    src/data_loading/atera.cpp
    src/chunked/chunk_fits.cpp
    src/chunked/chunk_ncv.cpp
    src/pipeline/chunk_run.cpp
    src/cli/run_driver.cpp
    src/chunked/chunk_polygon_merge.cpp
    src/chunked/chunk_runner.cpp
    src/chunked/chunk_stitch.cpp
    src/chunked/chunk_outputs.cpp
    src/chunked/chunks.cpp
    src/data_loading/sections.cpp
    src/data_loading/crop.cpp
    src/data_loading/dataset_checks.cpp
    src/data_loading/data.cpp
    src/data_loading/platform.cpp
    src/data_loading/prior_segmentation.cpp

    # Processing - distributions
    src/processing/distributions/mv_normal.cpp
    src/processing/distributions/categorical_smoothed.cpp

    # Processing - models
    src/processing/models/adj_list.cpp
    src/processing/models/component.cpp
    src/processing/models/bmm_data.cpp
    src/processing/models/cell_stats.cpp
    src/processing/models/molecule_index.cpp

    # Processing - data_processing
    src/processing/data_processing/triangulation.cpp
    src/processing/data_processing/initialization.cpp
    src/processing/data_processing/global_params.cpp
    src/processing/data_processing/molecule_order.cpp
    src/processing/data_processing/neighborhood_composition.cpp
    src/processing/data_processing/noise_blocks.cpp
    src/processing/data_processing/noise_estimation.cpp
    src/processing/data_processing/boundary_estimation.cpp
    # Processing - bmm_algorithm
    src/processing/bmm_algorithm/bmm_algorithm.cpp
    src/processing/bmm_algorithm/segmentation_stage.cpp
    src/processing/bmm_algorithm/expected_counts.cpp
    src/processing/bmm_algorithm/gene_pair_matrix.cpp
    src/processing/bmm_algorithm/molecule_clustering.cpp
    src/processing/bmm_algorithm/molecule_clustering_ica.cpp
    src/processing/bmm_algorithm/molecule_clustering_louvain.cpp
    src/processing/bmm_algorithm/tracing.cpp

    # Processing - utils
    src/processing/utils/utils.cpp
    src/processing/utils/convex_hull.cpp

    # Reporting
    src/processing/color_utils.cpp
    src/processing/ncv_fast.cpp
    src/processing/bmm_algorithm/gene_structure.cpp
    src/reporting/output.cpp
    src/reporting/output_stage.cpp
    src/reporting/qc_flags.cpp
    src/reporting/report_image.cpp
    src/reporting/report_raster.cpp
    src/reporting/kernel_maps.cpp
    src/reporting/stain_image.cpp
    src/reporting/svg_charts.cpp
    src/reporting/report_html.cpp
    src/chunked/chunk_report.cpp
    src/reporting/reports.cpp
    src/reporting/dataset_report.cpp
    src/reporting/gene_manifold.cpp
    src/reporting/segmentation_report.cpp
)

add_library(baysor_umap_wrappers STATIC
    src/processing/data_processing/umap_wrappers.cpp
)

target_include_directories(baysor_umap_wrappers PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(baysor_umap_wrappers PUBLIC
    Eigen3::Eigen
    umappp
    knncolle::knncolle
)

target_include_directories(baysor_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${BAYSOR_HDF5_INCLUDE_DIRS}
)

target_link_libraries(baysor_lib PUBLIC
    Eigen3::Eigen
    Threads::Threads
    spdlog::spdlog
    CGAL::CGAL
    ${BAYSOR_ARROW_TARGET}
    ${BAYSOR_PARQUET_TARGET}
    ${BAYSOR_HDF5_LIBRARIES}
    nlohmann_json::nlohmann_json
    TIFF::TIFF
    openjp2
    ZLIB::ZLIB
    ${BAYSOR_BLOSC2_TARGET}
    baysor_umap_wrappers
)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(baysor_lib PRIVATE -Wno-stringop-overflow)
endif()

if(BAYSOR_WITH_CUDA)
    target_link_libraries(baysor_lib PUBLIC
        CUDA::cudart
        CUDA::cusparse
    )
endif()

# --- Executable ---
add_executable(baysor
    src/cli/main.cpp
)

target_link_libraries(baysor PRIVATE baysor_lib)
target_compile_definitions(baysor PRIVATE BAYSOR_VERSION="${PROJECT_VERSION}")
# Provenance: the git commit is recorded in run_info.json and the log, so it
# must be the commit of the build and not of the last configure: the target
# runs on every build and rewrites the header only when the commit changed.
# "unknown" in a source tarball without a git checkout.
add_custom_target(baysor_git_commit
    COMMAND ${CMAKE_COMMAND}
            -DREPO_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -DOUT_FILE=${CMAKE_CURRENT_BINARY_DIR}/git_commit.h
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_commit.cmake
    BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/git_commit.h
    COMMENT "Recording the git commit")
add_dependencies(baysor baysor_git_commit)
target_include_directories(baysor PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
# The library writes run_info.json and the version too (the split and
# chunked drivers say who they are), so it sees the same version and commit.
add_dependencies(baysor_lib baysor_git_commit)
target_include_directories(baysor_lib PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(baysor_lib PRIVATE BAYSOR_VERSION="${PROJECT_VERSION}")
install(TARGETS baysor RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Release binaries (packaging/) ship the VC++ runtime DLLs next to baysor.exe;
# Linux and macOS release builds link their runtimes statically.
option(BAYSOR_INSTALL_RUNTIME "Install the compiler runtime libraries next to the executable" OFF)
if(BAYSOR_INSTALL_RUNTIME AND MSVC)
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION ${CMAKE_INSTALL_BINDIR})
    include(InstallRequiredSystemLibraries)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(baysor PRIVATE -Wno-stringop-overflow)
endif()

# --- Tests ---
if(BAYSOR_WITH_TESTS)
    enable_testing()
    baysor_find_package(GTest
        TARGET GTest::gtest_main
        INSTALL_HINT "Ubuntu: sudo apt-get install libgtest-dev\nmacOS: brew install googletest\nvcpkg: enable the 'tests' manifest feature or install gtest"
    )

    file(GLOB BAYSOR_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp")
    add_executable(baysor_tests ${BAYSOR_TEST_SOURCES})
    target_link_libraries(baysor_tests PRIVATE baysor_lib GTest::gtest_main)
    # CLI tests run the `baysor` executable as a subprocess.
    add_dependencies(baysor_tests baysor)
    target_compile_definitions(baysor_tests PRIVATE
        BAYSOR_CLI_PATH="$<TARGET_FILE:baysor>"
        BAYSOR_VERSION="${PROJECT_VERSION}"
        BAYSOR_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
    )
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(baysor_tests PRIVATE -Wno-stringop-overflow)
    endif()
    # The suite writes its temporary files under TMPDIR (falling back to the
    # system temp directory); keep them inside the build tree for ctest.
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/test-tmp")
    # The tests that run the `baysor` binary as a subprocess are a separate
    # ctest entry, so `ctest -L cli` selects them.  The filter follows the
    # suite names (mostly `*Cli`) plus the tests that run the binary under a
    # different name.
    set(BAYSOR_CLI_TESTS "CliResume.*:CliDryRun.*:CliCrop.*:CliEstimateCrop.*:ItersAutoCli.*:Cov5Cli*:NcvColorCli.*:Bug1_Cli.*:ChunkCli.*:ChunkReportCli.*:ComponentsCli.*:DetCli.*:MoleculeOrderCli.*:NcvFastCli.*:PlatformCli.*:Bug2IcaFallback.Cli*:Bug117PriorConsistency.*:Atera.PresetResolvesManifestLogsAndCliCanRunIt")
    add_test(NAME baysor_tests COMMAND baysor_tests --gtest_filter=-${BAYSOR_CLI_TESTS})
    set_tests_properties(baysor_tests PROPERTIES TIMEOUT 900
        ENVIRONMENT "TMPDIR=${CMAKE_BINARY_DIR}/test-tmp")
    add_test(NAME baysor_cli_tests COMMAND baysor_tests --gtest_filter=${BAYSOR_CLI_TESTS})
    set_tests_properties(baysor_cli_tests PROPERTIES TIMEOUT 900 LABELS cli
        ENVIRONMENT "TMPDIR=${CMAKE_BINARY_DIR}/test-tmp")
    # E-30 / TRUN-OD-4: the resume matrix and the BMM loop tests run a second
    # time with 64-bit molecule indices (the wide instantiations, the test
    # part of D-3). `run_cli` passes the environment on to the `baysor` child.
    add_test(NAME baysor_resume_wide
        COMMAND baysor_tests --gtest_filter=CliResume.*:BmmHistorySummary.*:BmmAutoStop.*)
    set_tests_properties(baysor_resume_wide PROPERTIES TIMEOUT 900
        ENVIRONMENT "TMPDIR=${CMAKE_BINARY_DIR}/test-tmp;BAYSOR_FORCE_WIDE_INDICES=1")
endif()

# --- Coverage ---
# 'cmake --build <dir> --target coverage' reruns the tests from fresh counters
# and writes text/JSON/HTML reports to <dir>/coverage/.
if(BAYSOR_WITH_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "BAYSOR_WITH_COVERAGE requires GCC or Clang, not ${CMAKE_CXX_COMPILER_ID}")
    endif()
    # Only Baysor's own targets; third-party code stays uninstrumented.
    foreach(_target baysor_lib baysor_umap_wrappers baysor baysor_tests)
        if(TARGET ${_target})
            target_compile_options(${_target} PRIVATE --coverage -fprofile-update=atomic -O0 -g)
            target_link_options(${_target} PRIVATE --coverage)
        endif()
    endforeach()

    find_program(BAYSOR_GCOVR gcovr)
    if(BAYSOR_GCOVR)
        # The gcov of the compiler, e.g. x86_64-conda-linux-gnu-g++ -> x86_64-conda-linux-gnu-gcov.
        string(REGEX REPLACE "g\\+\\+$" "gcov" _gcov "${CMAKE_CXX_COMPILER}")
        if(_gcov STREQUAL CMAKE_CXX_COMPILER OR NOT EXISTS "${_gcov}")
            set(_gcov gcov)
        endif()
        set(_out "${CMAKE_BINARY_DIR}/coverage")
        # gcovr runs from the source dir, where its relative filters apply.
        # --exclude-noncode-lines drops lines such as a lone '}' that GCC at -O0
        # tags with exception-cleanup blocks; the GCOVR_EXCL markers in the
        # sources also assume GCC at -O0.
        add_custom_target(coverage
            COMMAND find "${CMAKE_BINARY_DIR}" -name "*.gcda" -delete
            COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${CMAKE_BINARY_DIR}" --output-on-failure
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${_out}"
            COMMAND "${BAYSOR_GCOVR}" --root "${CMAKE_SOURCE_DIR}" --gcov-executable "${_gcov}"
                    --filter src/ --filter include/baysor/
                    --exclude-noncode-lines --exclude-throw-branches --exclude-unreachable-branches
                    --txt "${_out}/summary.txt" --json-summary "${_out}/coverage.json" --json-summary-pretty
                    --html-details "${_out}/index.html" "${CMAKE_BINARY_DIR}"
            COMMAND "${CMAKE_COMMAND}" -E cat "${_out}/summary.txt"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            COMMENT "Running tests and generating gcov coverage reports"
            VERBATIM
        )
        if(TARGET baysor_tests)
            add_dependencies(coverage baysor_tests)
        endif()
    else()
        message(STATUS "gcovr not found: the 'coverage' target will not be available")
    endif()
endif()
