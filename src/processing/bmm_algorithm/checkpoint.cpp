#include "baysor/processing/bmm_algorithm/checkpoint.h"

#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/utils/docs_links.h"
#include "baysor/utils/general.h"
#include "baysor/utils/run_control.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <limits>
#include <map>
#include <sstream>
#include <utility>

namespace baysor {

namespace fs = std::filesystem;

namespace {

constexpr std::uint64_t kSectionEnd = 0x444e45534b435942ULL;  // "BYCKSEND"
/// Layout version of the payload. 1: the format of Baysor <= 0.9.x (int32
/// expected-count arrays, marked 0/1); 2: the same sections, plus the
/// expected-count block's marker 2 for a 64-bit index array; 3: the same
/// sections, with the per-molecule state in the spatial order the run
/// processed the molecules in. A newer format is refused with a clear message
/// instead of being misread, which matters because the version string alone
/// does not change between builds. Formats 1 and 2 keep their per-molecule
/// state in the input row order, which this build never processes, so they are
/// refused too. Kept at 3: a format-3 checkpoint of the build with the removed
/// input order is still resumable when it recorded the spatial order.
constexpr int kCheckpointFormat = 3;
constexpr const char* kFileName = "checkpoint.bin";

void write_end_marker(CompressedWriter& w) { w.pod(kSectionEnd); }

void read_end_marker(CompressedReader& r) {
    if (r.pod<std::uint64_t>() != kSectionEnd) {
        throw CheckpointFormatError("checkpoint is corrupted (section marker)");
    }
}

void check_size(std::size_t actual, std::size_t expected, const char* what) {
    if (actual != expected) {
        throw CheckpointFormatError(std::string("checkpoint does not match the data (") + what + ")");
    }
}

struct KeyValue {
    std::int32_t key;
    std::int32_t value;
};

template<class M>
void write_matrix(CompressedWriter& w, const M& m) {
    w.write(m.data(), sizeof(double) * static_cast<std::size_t>(m.size()));
}

template<class M>
void read_matrix(CompressedReader& r, M& m) {
    r.read(m.data(), sizeof(double) * static_cast<std::size_t>(m.size()));
}

std::vector<KeyValue> sorted_entries(const std::unordered_map<int, int>& map) {
    std::vector<KeyValue> out;
    out.reserve(map.size());
    for (const auto& [k, v] : map) out.push_back({k, v});
    std::sort(out.begin(), out.end(), [](const KeyValue& a, const KeyValue& b) { return a.key < b.key; });
    return out;
}

void write_trace(CompressedWriter& w, const std::vector<std::unordered_map<int, int>>& trace) {
    w.pod(static_cast<std::uint64_t>(trace.size()));
    for (const auto& entry : trace) w.vec(sorted_entries(entry));
}

// trace_n_components inserts the thresholds in ascending order into a fresh
// map; inserting in the same order gives the same map (and iteration order).
std::vector<std::unordered_map<int, int>> read_trace(CompressedReader& r) {
    const auto n = r.pod<std::uint64_t>();
    if (n > (1U << 30)) throw CheckpointFormatError("checkpoint is corrupted (trace)");
    std::vector<std::unordered_map<int, int>> trace(static_cast<std::size_t>(n));
    std::vector<KeyValue> sorted;
    for (auto& entry : trace) {
        r.vec(sorted, 1U << 20);
        for (const auto& kv : sorted) entry[kv.key] = kv.value;
    }
    return trace;
}

std::string iso_time_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    return buf;
}

std::string hex64(std::uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

std::string stage_description(CheckpointStage stage, int iteration, int n_iters) {
    switch (stage) {
        case CheckpointStage::Clustering: return "after molecule clustering";
        case CheckpointStage::Bmm:
            return "after segmentation iteration " + std::to_string(iteration) + "/" + std::to_string(n_iters);
        case CheckpointStage::BmmFinal: return "after segmentation (all iterations done)";
        default: return "of unknown stage";
    }
}

CheckpointStage parse_stage(const std::string& s) {
    if (s == "clustering") return CheckpointStage::Clustering;
    if (s == "bmm") return CheckpointStage::Bmm;
    if (s == "bmm_final") return CheckpointStage::BmmFinal;
    return CheckpointStage::None;
}

// "section.key" -> value of a parameter dump. The CLI comment, `threads` and
// the prior path are not compared: the thread count may change (the results
// do not) and the prior labels are part of the data fingerprint.
std::map<std::string, std::string> parse_params(const std::string& text) {
    std::map<std::string, std::string> out;
    std::istringstream in(text);
    std::string line, section;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (line[0] == '[') {
            section = line.substr(1, line.find(']') - 1);
            continue;
        }
        const auto eq = line.find(" = ");
        if (eq == std::string::npos) continue;
        const std::string key = (section.empty() ? "" : section + ".") + line.substr(0, eq);
        if (key == "threads" || key == "prior.path") continue;
        out[key] = line.substr(eq + 3);
    }
    return out;
}

// Keys that only the outputs read, never the segmentation. A change in one of
// them resumes instead of refusing (docs/checkpoints.md#resume lists them):
//  - `[plotting]`: `max_plot_size`, `min_pixels_per_cell` and `max_z_slices`
//    shape the polygon outputs, `ncv_method` the NCV colours, `polygon_style`
//    the polygons and `gene_composition_neigborhood` the NCV colours and the
//    molecule clustering. The clustering is stored in every checkpoint, and
//    the NCV colours, polygons and HTML reports are written after the restored
//    segmentation, so none of them can change the cell assignment.
//  - `[qc]`: the `qc_flags` column is computed from the restored segmentation.
bool output_only_param(const std::string& key) {
    return key.rfind("plotting.", 0) == 0 || key.rfind("qc.", 0) == 0;
}

} // namespace

std::string to_string(CheckpointStage stage) {
    switch (stage) {
        case CheckpointStage::Clustering: return "clustering";
        case CheckpointStage::Bmm: return "bmm";
        case CheckpointStage::BmmFinal: return "bmm_final";
        default: return "none";
    }
}

// ============================================================================
// Sections
// ============================================================================

template<int N, class IdxT>
SegmentationResult make_segmentation_result(BmmData<N, IdxT>& data,
                                            const std::vector<int>* cell_lifespan) {
    SegmentationResult r;
    r.n_cells = data.n_components();
    r.assignment = data.assignment;
    r.assignment_confidence = data.assignment_confidence;
    r.cluster_per_cell = data.cluster_per_cell;
    if (cell_lifespan != nullptr) {
        // Precomputed by bmm() from the history before it was released.
        r.cell_lifespan = *cell_lifespan;
    } else if (!data.assignment_history.empty()) {
        const auto lifespans = estimate_component_lifespan(data.assignment_history);
        if (!lifespans.empty()) {
            r.cell_lifespan.resize(r.n_cells);
            for (int ci = 0; ci < r.n_cells; ++ci) {
                const auto it = lifespans.find(data.components[ci].guid);
                r.cell_lifespan[ci] = (it != lifespans.end()) ? it->second : -1;
            }
        }
    }
    r.n_components_trace = data.n_components_trace;
    return r;
}

void write_segmentation_result(CompressedWriter& w, const SegmentationResult& r) {
    w.pod(static_cast<std::int32_t>(r.n_cells));
    w.vec(r.assignment);
    w.vec(r.assignment_confidence);
    w.vec(r.cluster_per_cell);
    w.vec(r.cell_lifespan);
    write_trace(w, r.n_components_trace);
    w.pod(static_cast<std::int32_t>(r.stability.history_window));
    w.pod(static_cast<std::int32_t>(r.stability.change_iters));
    w.pod(r.stability.change_frac);
    w.pod(static_cast<std::int32_t>(r.stability.drift_iters));
    w.pod(static_cast<std::int32_t>(r.stability.n_cells_end));
    w.pod(r.stability.cell_drift);
    w.pod(static_cast<std::int32_t>(r.stability.plateau_iter));
    w.pod(static_cast<std::int32_t>(r.stability.n_iters_run));
    w.pod(static_cast<std::int32_t>(r.stability.iters_cap));
    // Expected counts: 0 = absent, 1 = int32 sparse indices (the format of
    // Baysor <= 0.9.x), 2 = int64 sparse indices (count matrices beyond
    // 2^31 - 1 non-zeros, or a forced-wide run). A reader of this version
    // accepts 0, 1 and 2. Marker 2 is protected by the header's
    // `checkpoint_format` field: a build that does not know format 2 refuses
    // the file instead of reading the int64 arrays as the old int32 layout
    // (the version string alone does not distinguish such builds).
    if (!r.expected_counts.has_value()) {
        w.pod(std::uint8_t{0});
    } else {
        std::visit([&](const auto& m) {
            using M = std::decay_t<decltype(m)>;
            const auto nnz = static_cast<std::size_t>(m.nonZeros());
            constexpr bool wide = std::is_same_v<M, CountMatrix>;
            w.pod(static_cast<std::uint8_t>(wide ? 2 : 1));
            w.pod(static_cast<std::int64_t>(m.rows()));
            w.pod(static_cast<std::int64_t>(m.cols()));
            if (wide) {
                w.vec(std::vector<std::int64_t>(m.outerIndexPtr(), m.outerIndexPtr() + m.rows() + 1));
                w.vec(std::vector<std::int64_t>(m.innerIndexPtr(), m.innerIndexPtr() + nnz));
            } else {
                w.vec(std::vector<int>(m.outerIndexPtr(), m.outerIndexPtr() + m.rows() + 1));
                w.vec(std::vector<int>(m.innerIndexPtr(), m.innerIndexPtr() + nnz));
            }
            w.vec(std::vector<float>(m.valuePtr(), m.valuePtr() + nnz));
        }, *r.expected_counts);
    }
    write_end_marker(w);
}

SegmentationResult read_segmentation_result(CompressedReader& r, std::int64_t n_molecules) {
    SegmentationResult s;
    s.n_cells = r.pod<std::int32_t>();
    // Per-molecule vectors: the molecule count is the size guard. The format
    // stores the size as uint64, so >2^31 molecules reads back unchanged.
    const std::uint64_t max_mols =
        n_molecules > 0 ? static_cast<std::uint64_t>(n_molecules) : 0;
    r.vec(s.assignment, max_mols);
    check_size(s.assignment.size(), static_cast<std::size_t>(n_molecules), "number of molecules");
    r.vec(s.assignment_confidence, max_mols);
    if (!s.assignment_confidence.empty()) {
        check_size(s.assignment_confidence.size(), static_cast<std::size_t>(n_molecules), "assignment confidence");
    }
    r.vec(s.cluster_per_cell);
    r.vec(s.cell_lifespan);
    s.n_components_trace = read_trace(r);
    s.stability.history_window = r.pod<std::int32_t>();
    s.stability.change_iters = r.pod<std::int32_t>();
    s.stability.change_frac = r.pod<double>();
    s.stability.drift_iters = r.pod<std::int32_t>();
    s.stability.n_cells_end = r.pod<std::int32_t>();
    s.stability.cell_drift = r.pod<double>();
    s.stability.plateau_iter = r.pod<std::int32_t>();
    s.stability.n_iters_run = r.pod<std::int32_t>();
    s.stability.iters_cap = r.pod<std::int32_t>();
    const std::uint8_t expected_format = r.pod<std::uint8_t>();
    if (expected_format != 0) {
        if (expected_format != 1 && expected_format != 2) {
            throw CheckpointFormatError("checkpoint is corrupted (expected counts)");
        }
        const auto rows = r.pod<std::int64_t>();
        const auto cols = r.pod<std::int64_t>();
        if (rows < 0 || cols < 0 || cols > std::numeric_limits<int>::max() ||
            rows != s.n_cells) {
            throw CheckpointFormatError("checkpoint is corrupted (expected counts)");
        }
        // Vector lengths are validated against `rows` and against each other
        // below, and each is capped before it is allocated: the outer array has
        // exactly rows + 1 entries, and a sparse rows x cols matrix has at most
        // rows * cols non-zeros, which bounds both inner and values. A corrupt
        // length therefore cannot request an unbounded allocation.
        const std::uint64_t outer_cap = static_cast<std::uint64_t>(rows) + 1;
        const std::uint64_t max_entries = static_cast<std::uint64_t>(rows) *
                                          static_cast<std::uint64_t>(cols);
        if (expected_format == 1) {
            // 32-bit layout of earlier versions: read and build the narrow
            // matrix directly, without an int64 copy of the index arrays.
            std::vector<std::int32_t> outer, inner;
            std::vector<float> values;
            r.vec(outer, outer_cap);
            r.vec(inner, max_entries);
            r.vec(values, max_entries);
            if (outer.size() != static_cast<std::size_t>(rows) + 1 ||
                inner.size() != values.size() || outer.front() != 0 ||
                outer.back() != static_cast<std::int32_t>(inner.size()) ||
                !std::is_sorted(outer.begin(), outer.end()) ||
                std::any_of(inner.begin(), inner.end(), [&](std::int32_t g) {
                    return g < 0 || g >= cols;
                })) {
                throw CheckpointFormatError("checkpoint is corrupted (expected counts)");
            }
            CountMatrix32 m(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
            std::vector<std::int32_t> nnz(static_cast<std::size_t>(rows));
            for (std::int64_t c = 0; c < rows; ++c) {
                nnz[static_cast<std::size_t>(c)] =
                    outer[static_cast<std::size_t>(c) + 1] - outer[static_cast<std::size_t>(c)];
            }
            m.reserve(nnz);
            for (std::int64_t c = 0; c < rows; ++c) {
                for (std::int32_t k = outer[static_cast<std::size_t>(c)];
                     k < outer[static_cast<std::size_t>(c) + 1]; ++k) {
                    m.insert(c, inner[static_cast<std::size_t>(k)]) =
                        values[static_cast<std::size_t>(k)];
                }
            }
            m.makeCompressed();
            s.expected_counts = AnyCountMatrix(std::move(m));
        } else {
            std::vector<std::int64_t> outer, inner;
            std::vector<float> values;
            r.vec(outer, outer_cap);
            r.vec(inner, max_entries);
            r.vec(values, max_entries);
            if (outer.size() != static_cast<std::size_t>(rows) + 1 ||
                inner.size() != values.size() || outer.front() != 0 ||
                outer.back() != static_cast<std::int64_t>(inner.size()) ||
                !std::is_sorted(outer.begin(), outer.end()) ||
                std::any_of(inner.begin(), inner.end(), [&](std::int64_t g) {
                    return g < 0 || g >= cols;
                })) {
                throw CheckpointFormatError("checkpoint is corrupted (expected counts)");
            }
            CountMatrix m(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
            std::vector<std::int64_t> nnz(static_cast<std::size_t>(rows));
            for (std::int64_t c = 0; c < rows; ++c) nnz[static_cast<std::size_t>(c)] = outer[static_cast<std::size_t>(c) + 1] - outer[static_cast<std::size_t>(c)];
            m.reserve(nnz);
            for (std::int64_t c = 0; c < rows; ++c) {
                for (std::int64_t k = outer[static_cast<std::size_t>(c)];
                     k < outer[static_cast<std::size_t>(c) + 1]; ++k) {
                    m.insert(c, inner[static_cast<std::size_t>(k)]) = values[static_cast<std::size_t>(k)];
                }
            }
            m.makeCompressed();
            s.expected_counts = AnyCountMatrix(std::move(m));
        }
    }
    read_end_marker(r);
    for (int a : s.assignment) {
        if (a < 0) throw CheckpointFormatError("checkpoint is corrupted (assignment)");
    }
    return s;
}

void write_clustering_section(CompressedWriter& w, const std::optional<ClusteringResult>& clustering) {
    w.pod(global_xoshiro_rng().state());
    const std::uint8_t has = clustering.has_value() ? 1 : 0;
    w.pod(has);
    if (has) {
        w.vec(clustering->assignment);
        w.vec(clustering->diffs);
        w.vec(clustering->change_fracs);
        w.pod(static_cast<std::uint64_t>(clustering->exprs.rows()));
        w.pod(static_cast<std::uint64_t>(clustering->exprs.cols()));
        if (clustering->exprs.size() > 0) write_matrix(w, clustering->exprs);
        w.vec(clustering->above_tol_fracs);
        w.pod(clustering->stop_tolerance);
        w.pod(static_cast<std::int32_t>(clustering->stop_window));
        w.pod(static_cast<std::uint8_t>(clustering->converged ? 1 : 0));
        w.pod(static_cast<std::int32_t>(clustering->stop_iteration));
        w.pod(static_cast<std::uint8_t>(clustering->stopped_at_max_iters ? 1 : 0));
    }
    write_end_marker(w);
}

std::optional<ClusteringResult> read_clustering_section(CompressedReader& r, std::int64_t n_molecules) {
    global_xoshiro_rng().set_state(r.pod<std::array<std::uint64_t, 4>>());
    std::optional<ClusteringResult> out;
    if (r.pod<std::uint8_t>()) {
        ClusteringResult c;
        r.vec(c.assignment, n_molecules > 0 ? static_cast<std::uint64_t>(n_molecules) : 0);
        if (!c.assignment.empty()) {
            check_size(c.assignment.size(), static_cast<std::size_t>(n_molecules), "molecule clusters");
        }
        r.vec(c.diffs);
        r.vec(c.change_fracs);
        std::uint64_t expr_rows = 0, expr_cols = 0;
        r.pod(expr_rows);
        r.pod(expr_cols);
        if (expr_rows > (1U << 20) || expr_cols > (1U << 20)) {
            throw CheckpointFormatError("checkpoint is corrupted (clustering profiles)");
        }
        c.exprs.resize(static_cast<Eigen::Index>(expr_rows), static_cast<Eigen::Index>(expr_cols));
        if (c.exprs.size() > 0) read_matrix(r, c.exprs);
        r.vec(c.above_tol_fracs);
        r.pod(c.stop_tolerance);
        std::int32_t stop_window = 0;
        r.pod(stop_window);
        c.stop_window = static_cast<int>(stop_window);
        std::uint8_t converged = 0;
        r.pod(converged);
        c.converged = converged != 0;
        std::int32_t stop_iteration = 0;
        r.pod(stop_iteration);
        c.stop_iteration = static_cast<int>(stop_iteration);
        std::uint8_t stopped_at_max_iters = 0;
        r.pod(stopped_at_max_iters);
        c.stopped_at_max_iters = stopped_at_max_iters != 0;
        out = std::move(c);
    }
    read_end_marker(r);
    return out;
}

template<int N, class IdxT>
void write_bmm_state(CompressedWriter& w, const BmmData<N, IdxT>& d) {
    if (!d.assignment_history.empty()) {
        throw std::logic_error("BMM checkpoints inside the assignment-history window are not supported");
    }
    w.pod(static_cast<std::int32_t>(N));
    w.pod(global_xoshiro_rng().state());
    w.vec(d.assignment);
    w.pod(d.max_component_guid);
    w.pod(d.noise_position_density);
    w.pod(d.noise_density);
    w.vec(d.cluster_per_cell);
    w.vec(d.n_molecules_per_segment);
    w.vec(d.main_segment_per_cell);
    w.pod(static_cast<std::uint64_t>(d.components.size()));
    for (const auto& c : d.components) {
        write_matrix(w, c.position_params.mu);
        write_matrix(w, c.position_params.sigma);
        write_matrix(w, c.position_params.sigma_inv);
        w.pod(c.position_params.pdf_divider);
        const auto& cp = c.composition_params;
        w.vec(cp.gene_ids);
        w.vec(cp.counts);
        w.pod(cp.base_count);
        w.pod(cp.smooth);
        w.pod(cp.sum_counts);
        w.pod(cp.n_genes);
        w.pod(cp.total_genes);
        w.pod(c.n_samples);
        w.pod(c.prior_probability);
        w.pod(c.confidence);
        w.pod(c.guid);
        const std::uint8_t has_sp = c.shape_prior.has_value() ? 1 : 0;
        w.pod(has_sp);
        if (has_sp) {
            write_matrix(w, c.shape_prior->std_values);
            write_matrix(w, c.shape_prior->std_value_stds);
            w.pod(c.shape_prior->n_samples);
        }
        // update_main_segment iterates this map, so ties are broken by its
        // iteration order, which depends on the bucket count; clear() keeps
        // the bucket count. Its contents are refilled every iteration.
        const auto& seg = c.n_molecules_per_segment;
        w.pod(static_cast<std::uint64_t>(seg.bucket_count()));
        std::vector<KeyValue> entries;
        entries.reserve(seg.size());
        for (const auto& [k, v] : seg) entries.push_back({k, v});
        w.vec(entries);
    }
    write_trace(w, d.n_components_trace);
    w.vec(d.change_frac_trace);
    write_end_marker(w);
}

template<int N, class IdxT>
void read_bmm_state(CompressedReader& r, BmmData<N, IdxT>& d) {
    if (r.pod<std::int32_t>() != N) throw CheckpointFormatError("checkpoint has a different dimension");
    const auto rng = r.pod<std::array<std::uint64_t, 4>>();
    const std::uint64_t max_mols = static_cast<std::uint64_t>(d.n_molecules());
    r.vec(d.assignment, max_mols);
    check_size(d.assignment.size(), static_cast<std::size_t>(d.n_molecules()), "number of molecules");
    r.pod(d.max_component_guid);
    r.pod(d.noise_position_density);
    r.pod(d.noise_density);
    r.vec(d.cluster_per_cell);
    r.vec(d.n_molecules_per_segment);
    r.vec(d.main_segment_per_cell);
    const auto nc = r.pod<std::uint64_t>();
    if (nc > static_cast<std::uint64_t>(d.n_molecules()) + 1) {
        throw CheckpointFormatError("checkpoint is corrupted (number of components)");
    }
    std::vector<Component<N>> components;
    components.reserve(static_cast<std::size_t>(nc));
    std::vector<KeyValue> entries;
    for (std::uint64_t i = 0; i < nc; ++i) {
        Component<N> c(MvNormal<N>(), CategoricalSmoothed(0));
        read_matrix(r, c.position_params.mu);
        read_matrix(r, c.position_params.sigma);
        read_matrix(r, c.position_params.sigma_inv);
        r.pod(c.position_params.pdf_divider);
        auto& cp = c.composition_params;
        r.vec(cp.gene_ids);
        r.vec(cp.counts);
        r.pod(cp.base_count);
        r.pod(cp.smooth);
        r.pod(cp.sum_counts);
        r.pod(cp.n_genes);
        r.pod(cp.total_genes);
        r.pod(c.n_samples);
        r.pod(c.prior_probability);
        r.pod(c.confidence);
        r.pod(c.guid);
        if (r.pod<std::uint8_t>()) {
            ShapePrior<N> sp;
            read_matrix(r, sp.std_values);
            read_matrix(r, sp.std_value_stds);
            r.pod(sp.n_samples);
            c.shape_prior = sp;
        } else {
            c.shape_prior.reset();
        }
        const auto bucket_count = r.pod<std::uint64_t>();
        r.vec(entries);
        c.n_molecules_per_segment = {};
        if (bucket_count > c.n_molecules_per_segment.bucket_count()) {
            c.n_molecules_per_segment.rehash(static_cast<std::size_t>(bucket_count));
        }
        for (const auto& kv : entries) c.n_molecules_per_segment[kv.key] = kv.value;
        components.push_back(std::move(c));
    }
    d.components = std::move(components);
    d.n_components_trace = read_trace(r);
    r.vec(d.change_frac_trace);
    read_end_marker(r);
    for (int a : d.assignment) {
        if (a < 0 || a > d.n_components()) throw CheckpointFormatError("checkpoint is corrupted (assignment)");
    }
    d.assignment_history = AssignmentVoteTable();
    d.assignment_confidence.clear();
    global_xoshiro_rng().set_state(rng);
}

std::uint64_t molecule_data_fingerprint(const MoleculeData& data) {
    Hasher64 h;
    h.update_vector(data.x);
    h.update_vector(data.y);
    h.update_vector(data.z);
    h.update_vector(data.gene);
    const std::uint64_t n_names = data.gene_names.size();
    h.update(&n_names, sizeof(n_names));
    for (const auto& g : data.gene_names) h.update_string(g);
    h.update_vector(data.prior_segmentation);
    h.update_vector(data.nuclei_probs);
    h.update_vector(data.cluster);
    h.update_vector(data.source_transcript_id);
    return h.digest();
}

// ============================================================================
// RunCheckpoints
// ============================================================================

RunCheckpoints::RunCheckpoints(CheckpointOptions options, std::string resume_command,
                               std::string input_path, std::string version)
    : opts_(std::move(options)), resume_command_(std::move(resume_command)),
      input_path_(std::move(input_path)), version_(std::move(version)),
      run_start_(std::chrono::steady_clock::now()), last_save_(run_start_) {
    // An exit on a signal waits for a checkpoint being flushed to disk.
    run_control::set_before_exit([this]() { wait_for_pending_commit(); });
}

RunCheckpoints::~RunCheckpoints() {
    sync();
    run_control::set_before_exit(nullptr);
}

void RunCheckpoints::sync() {
    if (commit_thread_.joinable()) commit_thread_.join();
}

void RunCheckpoints::wait_for_pending_commit() const {
    std::unique_lock<std::mutex> lock(mutex_);
    commit_done_.wait(lock, [this]() { return !commit_pending_; });
}

bool RunCheckpoints::has_checkpoint() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return have_checkpoint_;
}

std::string RunCheckpoints::file_path() const {
    return (fs::path(opts_.dir) / kFileName).string();
}

CompressedReader& RunCheckpoints::reader() {
    if (!reader_) throw std::logic_error("RunCheckpoints::reader: not resuming");
    return *reader_;
}

void RunCheckpoints::finish_reading() {
    if (!reader_) return;
    reader_->expect_end();
    reader_.reset();
}

std::string RunCheckpoints::resumable_params() const {
    if (!opts_.resume) return {};
    const std::string path = file_path();
    std::error_code ec;
    if (!fs::exists(path, ec)) return {};
    try {
        const auto m = nlohmann::json::parse(CompressedReader::read_manifest(path));
        return m.value("params", std::string());
    } catch (const std::exception&) {
        return {};
    }
}

void RunCheckpoints::start(const MoleculeData& data, const std::string& params_text, int n_threads) {
    params_text_ = params_text;
    n_molecules_ = data.n_molecules();
    n_genes_ = data.n_genes();
    dim_ = data.n_dims();
    n_threads_ = n_threads;
    if (!opts_.enabled && !opts_.resume) return;

    data_hash_ = molecule_data_fingerprint(data);
    const std::string path = file_path();
    std::error_code ec;
    if (opts_.enabled) fs::remove(path + ".tmp", ec);
    const bool exists = fs::exists(path, ec);

    if (!opts_.resume) {
        if (!exists) return;
        std::string desc;
        try {
            const auto m = nlohmann::json::parse(CompressedReader::read_manifest(path));
            desc = " " + stage_description(parse_stage(m.value("stage", "")), m.value("iteration", 0),
                                           m.value("n_iters", 0)) +
                   " (written " + m.value("created", std::string("?")) + ")";
        } catch (const std::exception&) {
            desc = "";
        }
        spdlog::warn("Found a checkpoint{} in '{}' from an earlier run. It is not used and will be "
                     "replaced by this run; rerun with --resume to continue from it instead.",
                     desc, opts_.dir);
        return;
    }

    if (!exists) {
        spdlog::warn("--resume: no checkpoint found in '{}'; starting from the beginning.", opts_.dir);
        return;
    }

    auto refuse = [&](const std::string& why) {
        return CheckpointMismatch(
            "Cannot resume from the checkpoint '" + path + "': " + why +
            " Rerun with the parameters and input of the interrupted run, or run without --resume "
            "to start from the beginning (this replaces the checkpoint).");
    };

    try {
        reader_ = std::make_unique<CompressedReader>(path);
    } catch (const CheckpointFormatError& e) {
        throw refuse(std::string(e.what()) + ".");
    }
    nlohmann::json m;
    try {
        m = nlohmann::json::parse(reader_->manifest_json());
    } catch (const std::exception&) {
        throw refuse("its header is corrupted.");
    }

    const int ckpt_format = m.value("checkpoint_format", 1);
    if (ckpt_format > kCheckpointFormat) {
        throw refuse("it was written with checkpoint format " + std::to_string(ckpt_format) +
                     ", newer than this build supports (" + std::to_string(kCheckpointFormat) + ").");
    }
    const std::string ckpt_version = m.value("baysor_version", std::string("?"));
    if (ckpt_version != version_) {
        throw refuse("it was written by Baysor " + ckpt_version + ", this is Baysor " + version_ +
                     "; a run can only be resumed by the same version.");
    }

    // Parameters that affect the results
    //
    // The per-molecule arrays of the payload are in the order the interrupted
    // run processed them: the spatial (Morton) order since format 3. The input
    // row order of the older formats and of the removed input mode cannot be
    // converted, so such a checkpoint is refused. Checked before the parameter
    // diff, because the removed mode also appeared in the parameter dump.
    if (ckpt_format < 3 || m.value("molecule_order", std::string("spatial")) != "spatial") {
        throw CheckpointMismatch(
            "Cannot resume from the checkpoint '" + path + "': it was written by a build that "
            "processed the molecules in the input row order" +
            (ckpt_format < 3 ? " (checkpoint format " + std::to_string(ckpt_format) + ")"
                             : std::string(" (the input molecule order that this build removed)")) +
            ", while this build always processes them in the spatial (Morton) order. The saved "
            "per-molecule state is in the interrupted run's order and cannot be converted; run "
            "without --resume to start from the beginning (this replaces the checkpoint). See " +
            docs_url("checkpoints", "resume"));
    }
    const auto saved = parse_params(m.value("params", std::string()));
    const auto now = parse_params(params_text_);
    std::vector<std::string> diffs, output_diffs;
    auto record = [](std::vector<std::string>& into, const std::string& key, const std::string& old,
                     const std::string& value) {
        into.push_back(key + " = " + old + " in the checkpoint, " + value + " now");
    };
    for (const auto& [key, value] : now) {
        const auto it = saved.find(key);
        const std::string old = (it == saved.end()) ? "(not set)" : it->second;
        if (old != value) record(output_only_param(key) ? output_diffs : diffs, key, old, value);
    }
    for (const auto& [key, value] : saved) {
        if (!now.count(key)) {
            record(output_only_param(key) ? output_diffs : diffs, key, value, "not set");
        }
    }
    if (!diffs.empty()) {
        std::string msg = "the parameters differ: ";
        for (std::size_t i = 0; i < diffs.size(); ++i) msg += (i ? "; " : "") + diffs[i];
        throw refuse(msg + ".");
    }
    if (!output_diffs.empty()) {
        std::string changed;
        for (std::size_t i = 0; i < output_diffs.size(); ++i) changed += (i ? "; " : "") + output_diffs[i];
        spdlog::info("Output options changed ({}): they cannot affect the segmentation, so the restored "
                     "state is kept and only the outputs (NCV colours, polygons, reports) are written again.",
                     changed);
    }

    // Input data
    const std::int64_t ck_n = m.value("n_molecules", std::int64_t{-1});
    const int ck_g = m.value("n_genes", -1);
    const int ck_d = m.value("dim", -1);
    if (ck_n != n_molecules_ || ck_g != n_genes_ || ck_d != dim_) {
        throw refuse("the input data differ: the checkpoint has " + std::to_string(ck_n) + " molecules, " +
                     std::to_string(ck_g) + " genes, " + std::to_string(ck_d) + "D; the input now has " +
                     std::to_string(n_molecules_) + " molecules, " + std::to_string(n_genes_) + " genes, " +
                     std::to_string(dim_) + "D.");
    }
    if (m.value("data_hash", std::string()) != hex64(data_hash_)) {
        throw refuse("the input data differ (same size, but the molecule positions, genes or prior labels "
                     "changed).");
    }

    resume_stage_ = parse_stage(m.value("stage", ""));
    resume_iteration_ = m.value("iteration", 0);
    if (resume_stage_ == CheckpointStage::None) throw refuse("unknown checkpoint stage.");
    const int ck_threads = m.value("threads", 0);
    if (resume_stage_ == CheckpointStage::Bmm && (ck_threads == 1) != (n_threads_ == 1)) {
        spdlog::warn("The checkpoint was written with {} thread(s), this run uses {}. Single-threaded and "
                     "multi-threaded runs draw different random numbers, so the result will differ from "
                     "an uninterrupted run with either thread count.", ck_threads, n_threads_);
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        checkpoint_desc_ = stage_description(resume_stage_, resume_iteration_, m.value("n_iters", 0));
        have_checkpoint_ = true;
    }
    last_save_ = std::chrono::steady_clock::now();
    spdlog::info("Resuming from the checkpoint {} (written {}): '{}'", checkpoint_desc_,
                 m.value("created", std::string("?")), path);
    update_exit_hint();
}

bool RunCheckpoints::save(CheckpointStage stage, int iteration, int n_iters,
                          const std::function<void(CompressedWriter&)>& write_payload) {
    if (!opts_.enabled) return false;
    sync();  // one checkpoint at a time
    const auto t0 = std::chrono::steady_clock::now();
    const std::string desc = stage_description(stage, iteration, n_iters);
    const std::string tmp = file_path() + ".tmp";

    nlohmann::json m;
    m["baysor_version"] = version_;
    m["checkpoint_format"] = kCheckpointFormat;
    m["created"] = iso_time_now();
    m["stage"] = to_string(stage);
    m["iteration"] = iteration;
    m["n_iters"] = n_iters;
    m["n_molecules"] = n_molecules_;
    m["n_genes"] = n_genes_;
    m["dim"] = dim_;
    m["threads"] = n_threads_;
    m["data_hash"] = hex64(data_hash_);
    m["input"] = input_path_;
    m["command"] = resume_command_;
    m["run_seconds"] = std::chrono::duration<double>(t0 - run_start_).count();
    m["params"] = params_text_;

    std::uint64_t size = 0, raw = 0;
    std::error_code ec;
    try {
        fs::create_directories(opts_.dir, ec);
        if (ec) throw std::runtime_error("cannot create directory '" + opts_.dir + "' (" + ec.message() + ")");
        // The resumed file is about to be replaced: it must not be read any more.
        reader_.reset();
        fs::remove(tmp, ec);
        CompressedWriter w(tmp, m.dump(1));
        write_payload(w);
        w.finish(/*sync=*/false);
        size = w.bytes_written();
        raw = w.bytes_uncompressed();
    } catch (const std::bad_alloc&) {
        fs::remove(tmp, ec);
        spdlog::warn("Could not write the checkpoint {}: out of memory. The run continues without it.", desc);
        return false;
    } catch (const std::exception& e) {
        fs::remove(tmp, ec);
        spdlog::warn("Could not write the checkpoint {}: {} The run continues without it.", desc, e.what());
        return false;
    }

    last_save_ = std::chrono::steady_clock::now();
    const double write_seconds = std::chrono::duration<double>(last_save_ - t0).count();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        commit_pending_ = true;
    }
    commit_thread_ = std::thread([this, tmp, desc, write_seconds, size, raw]() {
        commit(tmp, desc, write_seconds, size, raw);
    });
    return true;
}

// Background part of save(): flush the new file to disk, then replace the
// previous checkpoint with it, so that the checkpoint on disk is complete at
// any time.
void RunCheckpoints::commit(const std::string& tmp, const std::string& desc, double write_seconds,
                            std::uint64_t size, std::uint64_t raw) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string path = file_path();
    std::string error;
    try {
        sync_file(tmp);
        std::error_code ec;
        fs::rename(tmp, path, ec);
        if (ec) throw std::runtime_error("cannot rename '" + tmp + "' (" + ec.message() + ")");
        sync_parent_directory(path);
    } catch (const std::exception& e) {
        error = e.what();
    }
    const double flush_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (error.empty()) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            have_checkpoint_ = true;
            checkpoint_desc_ = desc;
        }
        spdlog::info("Checkpoint saved {}: '{}' ({:.1f} MB, {:.1f} MB uncompressed; written in {:.2f} s, "
                     "flushed to disk in the background in {:.2f} s)",
                     desc, path, size / 1e6, raw / 1e6, write_seconds, flush_seconds);
        if (!announced_) {
            spdlog::info("If the run stops, continue it with: {}", resume_command_);
            announced_ = true;
        }
        update_exit_hint();
    } else {
        std::error_code ec;
        fs::remove(tmp, ec);
        spdlog::warn("Could not write the checkpoint {}: {}. The run continues without it.", desc, error);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        commit_pending_ = false;
    }
    commit_done_.notify_all();
}

double RunCheckpoints::seconds_since_last_save() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - last_save_).count();
}

std::string RunCheckpoints::resume_hint() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!have_checkpoint_) return "";
    return "A checkpoint " + checkpoint_desc_ + " is saved in '" + opts_.dir +
           "'. To continue the run from it, run: " + resume_command_;
}

void RunCheckpoints::update_exit_hint() const {
    run_control::set_exit_hint(resume_hint());
}

void RunCheckpoints::finish(bool keep) {
    reader_.reset();
    sync();
    if (!opts_.enabled) return;
    if (opts_.keep || keep) {
        if (has_checkpoint()) spdlog::info("Checkpoint kept in '{}'.", opts_.dir);
        return;
    }
    std::error_code ec;
    const std::string path = file_path();
    fs::remove(path, ec);
    fs::remove(path + ".tmp", ec);
    fs::remove(opts_.dir, ec);  // only if empty
    {
        std::lock_guard<std::mutex> lock(mutex_);
        have_checkpoint_ = false;
    }
    update_exit_hint();
}

#define BAYSOR_INSTANTIATE_CHECKPOINT(IDXT)                                          \
    template SegmentationResult make_segmentation_result<2, IDXT>(BmmData<2, IDXT>&,    \
                                                                 const std::vector<int>*); \
    template SegmentationResult make_segmentation_result<3, IDXT>(BmmData<3, IDXT>&,    \
                                                                 const std::vector<int>*); \
    template void write_bmm_state<2, IDXT>(CompressedWriter&, const BmmData<2, IDXT>&); \
    template void write_bmm_state<3, IDXT>(CompressedWriter&, const BmmData<3, IDXT>&); \
    template void read_bmm_state<2, IDXT>(CompressedReader&, BmmData<2, IDXT>&);       \
    template void read_bmm_state<3, IDXT>(CompressedReader&, BmmData<3, IDXT>&);

BAYSOR_INSTANTIATE_CHECKPOINT(NarrowMoleculeIndex)
BAYSOR_INSTANTIATE_CHECKPOINT(WideMoleculeIndex)

#undef BAYSOR_INSTANTIATE_CHECKPOINT

} // namespace baysor
