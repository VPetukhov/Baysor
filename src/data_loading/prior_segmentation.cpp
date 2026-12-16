#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/general.h"
#include "baysor/utils/strings.h"
#include "baysor/processing/utils/stats.h"
#include "baysor/utils/thread_pool.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <set>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <unordered_map>
#include <tiffio.h>
#include <queue>
#include <unordered_set>

namespace baysor {

namespace {

struct BoundaryPolygon {
    int label = 0;
    std::vector<double> xs;
    std::vector<double> ys;
    double min_x = 0.0;
    double max_x = 0.0;
    double min_y = 0.0;
    double max_y = 0.0;
    double bbox_area = 0.0;
};

struct MoleculeBounds2D {
    bool valid = false;
    double min_x = 0.0;
    double max_x = 0.0;
    double min_y = 0.0;
    double max_y = 0.0;
};

/// The molecules' bounding box (invalid for an empty input).
MoleculeBounds2D compute_molecule_bounds(
    const std::vector<double>& mol_x,
    const std::vector<double>& mol_y)
{
    MoleculeBounds2D bounds;
    if (mol_x.empty() || mol_y.empty()) return bounds;
    const auto x = std::minmax_element(mol_x.begin(), mol_x.end());
    const auto y = std::minmax_element(mol_y.begin(), mol_y.end());
    bounds.valid = true;
    bounds.min_x = *x.first;
    bounds.max_x = *x.second;
    bounds.min_y = *y.first;
    bounds.max_y = *y.second;
    return bounds;
}

/// Drops the polygons whose box does not overlap the molecules' box.
void filter_boundary_polygons_to_molecule_bounds(
    std::vector<BoundaryPolygon>& polygons,
    const MoleculeBounds2D& bounds)
{
    if (!bounds.valid || polygons.empty()) return;
    const std::size_t before = polygons.size();
    polygons.erase(
        std::remove_if(
            polygons.begin(), polygons.end(),
            [&](const BoundaryPolygon& poly) {
                return poly.max_x < bounds.min_x || poly.min_x > bounds.max_x ||
                       poly.max_y < bounds.min_y || poly.min_y > bounds.max_y;
            }),
        polygons.end());
    spdlog::info("{} of {} boundary polygons overlap the molecules' bounds "
                 "[x=({:.2f}, {:.2f}), y=({:.2f}, {:.2f})]",
                 polygons.size(), before, bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y);
}

bool point_in_polygon(const BoundaryPolygon& poly, double x, double y) {
    bool inside = false;
    int n = static_cast<int>(poly.xs.size());
    if (n < 3) return false;
    for (int i = 0, j = n - 1; i < n; j = i++) {
        double xi = poly.xs[i], yi = poly.ys[i];
        double xj = poly.xs[j], yj = poly.ys[j];
        bool intersects = ((yi > y) != (yj > y)) &&
            (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-30) + xi);
        if (intersects) inside = !inside;
    }
    return inside;
}

/// Segment numbers 1..n of integer `label_id` values, in ascending order of
/// the ids (the identity for dense ids 1..n); a null, empty or non-positive id
/// is 0 (no segment). Ids are parsed exactly (MERSCOPE ids have 19 digits) and
/// nothing is sized by their value.
std::vector<int> number_label_ids(const std::vector<std::string>& text) {
    std::vector<std::int64_t> ids(text.size(), 0);
    for (std::size_t i = 0; i < text.size(); ++i) {
        const std::string& t = text[i];
        if (t.empty()) continue;
        std::int64_t id = 0;
        const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), id);
        if (ec != std::errc() || end != t.data() + t.size()) {
            char* stop = nullptr;
            const double d = std::strtod(t.c_str(), &stop);
            if (stop != t.c_str() + t.size() || !std::isfinite(d) || d != std::round(d) ||
                std::abs(d) > 9.0e18) {
                throw std::runtime_error("Boundary table: label_id value '" + t + "' is not an integer id");
            }
            id = static_cast<std::int64_t>(d);
        }
        ids[i] = id;
    }
    std::vector<std::int64_t> distinct;
    for (std::int64_t id : ids) if (id > 0) distinct.push_back(id);
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::vector<int> labels(ids.size(), 0);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] <= 0) continue;
        labels[i] = static_cast<int>(std::lower_bound(distinct.begin(), distinct.end(), ids[i]) - distinct.begin()) + 1;
    }
    return labels;
}

std::vector<BoundaryPolygon> load_boundary_polygons(const std::string& path) {
    /// `label_id` when the table has it, else the `cell_id` text.
    const auto columns = peek_table_columns(path);
    const bool has_label_id = std::any_of(columns.begin(), columns.end(),
                                          [](const TableColumn& c) { return c.name == "label_id"; });
    // One pass over the table, decoding only these three columns.
    const auto arrays = read_table_columns(path, {"vertex_x", "vertex_y", has_label_id ? "label_id" : "cell_id"});
    const std::vector<double> vx = column_numbers(arrays[0], "vertex_x");
    const std::vector<double> vy = column_numbers(arrays[1], "vertex_y");
    const std::vector<int> labels = has_label_id
        ? number_label_ids(column_text(arrays[2]))
        : encode_prior_labels(column_text(arrays[2]), "");

    if (vx.size() != vy.size() || vx.size() != labels.size()) {
        throw std::runtime_error("Boundary file columns have inconsistent lengths: " + path); // GCOVR_EXCL_LINE: unreachable
    }

    std::unordered_map<int, int> poly_index;
    std::vector<BoundaryPolygon> polygons;
    polygons.reserve(labels.size() / 8);
    for (size_t i = 0; i < labels.size(); ++i) {
        int label = labels[i];
        if (label <= 0) continue;
        auto it = poly_index.find(label);
        if (it == poly_index.end()) {
            BoundaryPolygon poly;
            poly.label = label;
            poly.min_x = poly.max_x = vx[i];
            poly.min_y = poly.max_y = vy[i];
            polygons.push_back(std::move(poly));
            it = poly_index.emplace(label, static_cast<int>(polygons.size()) - 1).first;
        }
        auto& poly = polygons[it->second];
        poly.xs.push_back(vx[i]);
        poly.ys.push_back(vy[i]);
        poly.min_x = std::min(poly.min_x, vx[i]);
        poly.max_x = std::max(poly.max_x, vx[i]);
        poly.min_y = std::min(poly.min_y, vy[i]);
        poly.max_y = std::max(poly.max_y, vy[i]);
    }

    for (auto& poly : polygons) {
        poly.bbox_area = std::max(poly.max_x - poly.min_x, 0.0) *
                         std::max(poly.max_y - poly.min_y, 0.0);
    }
    return polygons;
}

double choose_boundary_grid_size(const std::vector<BoundaryPolygon>& polygons) {
    if (polygons.empty()) return 50.0;
    std::vector<double> dims;
    dims.reserve(polygons.size());
    for (const auto& poly : polygons) {
        dims.push_back(std::max(poly.max_x - poly.min_x, poly.max_y - poly.min_y));
    }
    return std::max(10.0, upper_median(std::move(dims)) * 2.0);
}

long long boundary_grid_key(int gx, int gy) {
    return (static_cast<long long>(gx) << 32) ^ static_cast<unsigned int>(gy);
}

/// The spatial index and point query of one boundary prior's polygons (the
/// one implementation used by both the monolith's batch assignment and the
/// streaming tables/store passes).
struct BoundaryQuery {
    std::vector<BoundaryPolygon> polygons;
    double grid = 50.0;
    std::unordered_map<long long, std::vector<int>> grid_index;

    explicit BoundaryQuery(std::vector<BoundaryPolygon> polys)
        : polygons(std::move(polys)) {
        grid = choose_boundary_grid_size(polygons);
        grid_index.reserve(polygons.size() * 2);
        for (int pi = 0; pi < static_cast<int>(polygons.size()); ++pi) {
            const auto& poly = polygons[static_cast<std::size_t>(pi)];
            const int gx0 = static_cast<int>(std::floor(poly.min_x / grid));
            const int gx1 = static_cast<int>(std::floor(poly.max_x / grid));
            const int gy0 = static_cast<int>(std::floor(poly.min_y / grid));
            const int gy1 = static_cast<int>(std::floor(poly.max_y / grid));
            for (int gx = gx0; gx <= gx1; ++gx) {
                for (int gy = gy0; gy <= gy1; ++gy) {
                    grid_index[boundary_grid_key(gx, gy)].push_back(pi);
                }
            }
        }
    }

    int label_at(double x, double y) const {
        const int gx = static_cast<int>(std::floor(x / grid));
        const int gy = static_cast<int>(std::floor(y / grid));
        const auto it = grid_index.find(boundary_grid_key(gx, gy));
        if (it == grid_index.end()) return 0;
        int best_label = 0;
        double best_area = std::numeric_limits<double>::infinity();
        for (int pi : it->second) {
            const auto& poly = polygons[static_cast<std::size_t>(pi)];
            if (x < poly.min_x || x > poly.max_x || y < poly.min_y || y > poly.max_y) continue;
            if (!point_in_polygon(poly, x, y)) continue;
            if (poly.bbox_area < best_area) {
                best_area = poly.bbox_area;
                best_label = poly.label;
            }
        }
        return best_label;
    }
};

std::vector<int> assign_molecules_to_boundaries(
    const std::vector<double>& mol_x,
    const std::vector<double>& mol_y,
    const std::vector<BoundaryPolygon>& polygons,
    int min_molecules_per_segment
) {
    const BoundaryQuery query(polygons);
    std::vector<int> labels(mol_x.size(), 0);
    const std::int64_t n_molecules = static_cast<std::int64_t>(mol_x.size());
    // One molecule per iteration, no shared writes: the result does not depend
    // on the thread count.
    parallel_for_static(0, n_molecules, [&](std::int64_t i) {
        const auto iu = static_cast<std::size_t>(i);
        labels[iu] = query.label_at(mol_x[iu], mol_y[iu]);
    });
    filter_segmentation_labels(labels, min_molecules_per_segment);
    return labels;
}

} // anonymous namespace

struct BoundaryPriorLabeler::Impl {
    BoundaryQuery query;
    std::size_t all_polygons = 0;
    explicit Impl(const std::string& path, const PriorBounds* bounds)
        : query([&]() {
              auto polygons = load_boundary_polygons(path);
              if (bounds != nullptr && bounds->valid) {
                  filter_boundary_polygons_to_molecule_bounds(
                      polygons, MoleculeBounds2D{true, bounds->min_x, bounds->max_x,
                                                 bounds->min_y, bounds->max_y});
              }
              return polygons;
          }()) {
        all_polygons = query.polygons.size();
    }
};

BoundaryPriorLabeler::BoundaryPriorLabeler(const std::string& path, const PriorBounds* bounds)
    : impl_(std::make_unique<Impl>(path, bounds)) {}
BoundaryPriorLabeler::~BoundaryPriorLabeler() = default;
BoundaryPriorLabeler::BoundaryPriorLabeler(BoundaryPriorLabeler&&) noexcept = default;
BoundaryPriorLabeler& BoundaryPriorLabeler::operator=(BoundaryPriorLabeler&&) noexcept = default;
int BoundaryPriorLabeler::label(double x, double y) const { return impl_->query.label_at(x, y); }
std::size_t BoundaryPriorLabeler::polygon_count() const { return impl_->all_polygons; }
std::size_t BoundaryPriorLabeler::kept_polygon_count() const { return impl_->query.polygons.size(); }

// A column of NaN/UNASSIGNED values would otherwise encode as one huge prior
// segment instead of no assignment.
bool is_unassigned_prior_value(const std::string& value, const std::string& unassigned_label) {
    if (value == unassigned_label || value.empty()) return true;
    std::string lower = to_lower(value);
    return lower == "unassigned" || lower == "nan" || lower == "na" ||
           lower == "null" || lower == "none";
}

// ============================================================================
// Parse the prior input spec
// ============================================================================

PriorInputOptions parse_prior_input_spec(const std::string& prior_seg_arg) {
    PriorInputOptions opts;
    if (prior_seg_arg.empty()) return opts;
    if (prior_seg_arg[0] == ':') {
        opts.type = PriorInputType::Column;
        opts.column_name = prior_seg_arg.substr(1);
        return opts;
    }
    opts.path = prior_seg_arg;
    // Boundary tables come in the molecule tables' formats (.csv.gz, .tsv, .zst, ...).
    opts.type = is_table_path(prior_seg_arg) ? PriorInputType::Boundary : PriorInputType::Image;
    return opts;
}

void apply_prior_input_spec(PriorInputOptions& opts, const std::string& prior_seg_arg) {
    auto parsed = parse_prior_input_spec(prior_seg_arg);
    opts.type = parsed.type;
    opts.path = parsed.path;
    opts.column_name = parsed.column_name;
}

// ============================================================================
// Filter segmentation labels
// ============================================================================

void filter_segmentation_labels(std::vector<int>& labels, int min_molecules_per_segment) {
    if (min_molecules_per_segment <= 0) return;
    if (labels.empty()) return;

    int max_label = *std::max_element(labels.begin(), labels.end());
    if (max_label <= 0) return;

    // Count molecules per segment (1-based labels, index 0 -> label 1). The
    // counters are molecule counts, so they are 64-bit.
    std::vector<std::int64_t> counts(static_cast<std::size_t>(max_label), 0);
    for (int lab : labels) {
        if (lab > 0 && lab <= max_label) {
            counts[static_cast<std::size_t>(lab - 1)]++;
        }
    }

    // Zero out labels for small segments
    for (int& lab : labels) {
        if (lab > 0 && counts[static_cast<std::size_t>(lab - 1)] < min_molecules_per_segment) {
            lab = 0;
        }
    }
}

// ============================================================================
// Parse prior segmentation from a column
// ============================================================================

std::vector<int> encode_prior_labels(
    const std::vector<std::string>& raw_values,
    const std::string& unassigned_label,
    int min_molecules_per_segment
) {
    const std::int64_t n = static_cast<std::int64_t>(raw_values.size());

    // Encode labels: collect unique non-unassigned values, sort, assign 1-based IDs
    std::set<std::string> unique_labels;
    for (const auto& v : raw_values) {
        if (!is_unassigned_prior_value(v, unassigned_label)) {
            unique_labels.insert(v);
        }
    }

    std::vector<std::string> sorted_labels(unique_labels.begin(), unique_labels.end());
    std::unordered_map<std::string, int> label_map;
    label_map.reserve(sorted_labels.size());
    for (int i = 0; i < static_cast<int>(sorted_labels.size()); ++i) {
        label_map[sorted_labels[i]] = i + 1;  // 1-based
    }

    // Map raw values to integer labels (0 = unassigned), by their count.
    std::vector<int> result(static_cast<std::size_t>(n), 0);
    std::int64_t n_unassigned = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const std::size_t iu = static_cast<std::size_t>(i);
        if (is_unassigned_prior_value(raw_values[iu], unassigned_label)) {
            n_unassigned++;
            continue;
        }
        auto it = label_map.find(raw_values[iu]);
        if (it != label_map.end()) {
            result[iu] = it->second;
        }
    }

    if (n_unassigned == 0) {
        spdlog::warn("No unassigned molecules found in the prior segmentation. "
                      "Did you specify the unassigned label correctly ('{}')?",
                      unassigned_label);
    }

    spdlog::info("Parsed {} prior segments ({} unassigned molecules)", // GCOVR_EXCL_LINE: gcov artifact
                 sorted_labels.size(), n_unassigned);

    // Filter small segments
    filter_segmentation_labels(result, min_molecules_per_segment);

    return result;
}

// ============================================================================
// Estimate scale from assignment (center-to-center distances)
// ============================================================================

std::pair<double, double> estimate_scale_from_assignment(
    const MoleculeData& data,
    const std::vector<int>& assignment,
    int min_molecules_per_cell
) {
    int max_label = *std::max_element(assignment.begin(), assignment.end());
    if (max_label <= 0) {
        throw std::runtime_error("No assigned molecules found for scale estimation");
    }

    // One pass over the molecule coordinates: per-label coordinate sums and
    // counts, accumulated in ascending molecule index (one matrix, not a heap
    // vector per label).
    const int n_dims = data.n_dims();
    Eigen::MatrixXd sums = Eigen::MatrixXd::Zero(n_dims, max_label);
    std::vector<std::int64_t> counts(static_cast<std::size_t>(max_label), 0);
    for (std::size_t i = 0; i < assignment.size(); ++i) {
        const int label = assignment[i];
        if (label <= 0 || label > max_label) continue;
        const auto col = static_cast<Eigen::Index>(label - 1);
        sums(0, col) += data.x[i];
        sums(1, col) += data.y[i];
        if (n_dims == 3) sums(2, col) += data.z[i];
        ++counts[static_cast<std::size_t>(label - 1)];
    }

    // Centers of the groups that pass the size threshold
    std::vector<int> kept;
    for (int k = 0; k < max_label; ++k) {
        if (counts[static_cast<std::size_t>(k)] >= min_molecules_per_cell) kept.push_back(k);
    }
    if (kept.size() < 3) {
        throw std::runtime_error(
            "Not enough prior cells pass the min_molecules_per_cell threshold (" +
            std::to_string(kept.size()) + " < 3). Please specify scale manually.");
    }
    Eigen::MatrixXd centers(n_dims, static_cast<Eigen::Index>(kept.size()));
    for (std::size_t i = 0; i < kept.size(); ++i) {
        const auto count = static_cast<double>(counts[static_cast<std::size_t>(kept[i])]);
        centers.col(static_cast<Eigen::Index>(i)) =
            sums.col(static_cast<Eigen::Index>(kept[i])) / count;
    }
    return scale_from_centres(centers);
}

std::pair<double, double> scale_from_centres(const Eigen::MatrixXd& centres) {
    const int n_centers = static_cast<int>(centres.cols());
    // For each center, find distance to nearest neighbor, then take radius = dist / 2.
    // With k >= 3 the kNN rows always hold a non-self neighbour.
    const auto knn = knn_parallel(centres, centres, std::min(8, n_centers));
    std::vector<double> radii(static_cast<std::size_t>(n_centers));
    for (int i = 0; i < n_centers; ++i) {
        const int nn = (knn.idx_row(i)[0] == i) ? 1 : 0;  // first non-self neighbour
        radii[static_cast<std::size_t>(i)] = knn.dist_row(i)[nn] / 2.0;
    }
    return median_and_mad(std::move(radii));
}

// ============================================================================
// Estimate scale from connected-component pixel areas (image-based prior)
// ============================================================================

std::pair<double, double> estimate_scale_from_image_areas(
    const std::vector<size_t>& component_pixel_areas
) {
    // Compute nucleus radius from area: r = sqrt(area / π)
    std::vector<double> radii;
    radii.reserve(component_pixel_areas.size());
    for (size_t a : component_pixel_areas) {
        if (a > 0) radii.push_back(std::sqrt(static_cast<double>(a) / kPi));
    }

    int n = static_cast<int>(radii.size());
    if (n < 3) {
        throw std::runtime_error(
            "Not enough prior cells for scale estimation from image areas (" +
            std::to_string(n) + " < 3). Please specify scale manually.");
    }
    return median_and_mad(std::move(radii));
}

static void filter_component_pixel_areas_by_molecules(
    std::vector<size_t>& component_pixel_areas,
    const std::vector<int>& segment_per_molecule,
    int min_molecules_per_segment
) {
    if (min_molecules_per_segment <= 0 || component_pixel_areas.empty()) return;

    std::vector<std::int64_t> molecule_counts(component_pixel_areas.size(), 0);
    for (int label : segment_per_molecule) {
        if (label > 0 && label <= static_cast<int>(molecule_counts.size())) {
            molecule_counts[static_cast<std::size_t>(label - 1)]++;
        }
    }

    for (std::size_t i = 0; i < component_pixel_areas.size(); ++i) {
        if (molecule_counts[i] < min_molecules_per_segment) {
            component_pixel_areas[i] = 0;
        }
    }
}

// ============================================================================
// Image-based segmentation loading (TIFF label mask)
// ============================================================================

struct TiffWindow {
    bool valid = false;
    uint32_t full_width = 0;
    uint32_t full_height = 0;
    uint32_t row0 = 0;
    uint32_t row1 = 0;
    uint32_t col0 = 0;
    uint32_t col1 = 0;

    uint32_t width() const {
        return (valid && row1 >= row0 && col1 >= col0) ? (col1 - col0 + 1) : 0;
    }
    uint32_t height() const {
        return (valid && row1 >= row0 && col1 >= col0) ? (row1 - row0 + 1) : 0;
    }
    bool is_empty() const {
        return width() == 0 || height() == 0;
    }
    bool is_full_image() const {
        return row0 == 0 && col0 == 0 &&
               row1 + 1 == full_height && col1 + 1 == full_width;
    }
};

static std::tuple<TIFF*, uint32_t, uint32_t, uint16_t> open_tiff_with_metadata(
    const std::string& path)
{
    TIFFSetWarningHandler(nullptr);
    TIFF* tif = TIFFOpen(path.c_str(), "r");
    if (!tif) throw std::runtime_error("Cannot open TIFF mask file: " + path);

    uint32_t w = 0, h = 0;
    uint16_t bps = 8, spp = 1;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH,  &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE,  &bps);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    if (spp != 1) {
        TIFFClose(tif);
        throw std::runtime_error("Only single-channel TIFF masks are supported");
    }
    if (TIFFIsTiled(tif)) {
        TIFFClose(tif);
        throw std::runtime_error("Tiled TIFF masks are not supported (" + path + "); save the mask in "
                                 "strips, e.g. with tifffile.imwrite(...) without tile=");
    }
    return {tif, w, h, bps};
}

static TiffWindow compute_tiff_window_from_molecules(
    const std::vector<double>& mol_x,
    const std::vector<double>& mol_y,
    uint32_t full_width,
    uint32_t full_height)
{
    TiffWindow window;
    window.full_width = full_width;
    window.full_height = full_height;
    if (full_width == 0 || full_height == 0 || mol_x.empty()) {
        return window;
    }

    bool saw_in_bounds = false;
    uint32_t min_row = full_height;
    uint32_t max_row = 0;
    uint32_t min_col = full_width;
    uint32_t max_col = 0;

    for (size_t i = 0; i < mol_x.size(); ++i) {
        int col = static_cast<int>(std::round(mol_x[i])) - 1;
        int row = static_cast<int>(std::round(mol_y[i])) - 1;
        if (row < 0 || col < 0 ||
            row >= static_cast<int>(full_height) ||
            col >= static_cast<int>(full_width)) {
            continue;
        }
        saw_in_bounds = true;
        min_row = std::min(min_row, static_cast<uint32_t>(row));
        max_row = std::max(max_row, static_cast<uint32_t>(row));
        min_col = std::min(min_col, static_cast<uint32_t>(col));
        max_col = std::max(max_col, static_cast<uint32_t>(col));
    }

    if (!saw_in_bounds) {
        return window;
    }

    window.valid = true;
    window.row0 = min_row;
    window.row1 = max_row;
    window.col0 = min_col;
    window.col1 = max_col;
    return window;
}

// Read the window while it still looks binary: the normalised 0/1 mask grows
// row by row, and a second distinct non-zero value stops the read with an
// empty mask. A multi-label window is therefore never materialised (no
// width x height transient) and is read again by the label branch below.
static std::vector<uint8_t> read_tiff_mask_uint8_window(
    const std::string& path,
    const TiffWindow& window,
    uint16_t& out_bps,
    bool& has_multiple_nonzero_values)
{
    auto [tif, full_w, full_h, bps] = open_tiff_with_metadata(path);
    out_bps = bps;
    has_multiple_nonzero_values = false;

    if (window.is_full_image()) {
        spdlog::info("Loading TIFF mask: {}x{}, {} bits/sample", full_w, full_h, bps);
    } else {
        spdlog::info( // GCOVR_EXCL_LINE: gcov artifact
            "Loading TIFF mask window: {}x{} from full {}x{} (rows {}:{}, cols {}:{}), {} bits/sample",
            window.width(), window.height(), full_w, full_h,
            window.row0, window.row1, window.col0, window.col1, bps);
    }
    if (bps != 8 && bps != 16 && bps != 32) {
        TIFFClose(tif);
        throw std::runtime_error("Unsupported TIFF bits/sample: " + std::to_string(bps));
    }

    const uint32_t w = window.width();
    tmsize_t scanline_size = TIFFScanlineSize(tif);
    std::vector<uint8_t> row_buf(scanline_size);
    uint32_t first_nonzero_value = 0;
    bool saw_nonzero_value = false;
    std::vector<uint8_t> mask;
    // Reserved, not touched: only the rows read count, and a binary window
    // is not reallocated while it grows.
    mask.reserve(checked_mul(static_cast<std::size_t>(w),
                                 static_cast<std::size_t>(window.height()), "image pixels"));

    for (uint32_t row = window.row0; row <= window.row1; ++row) {
        if (TIFFReadScanline(tif, row_buf.data(), row, 0) < 0) {
            TIFFClose(tif);
            throw std::runtime_error("Error reading TIFF scanline " + std::to_string(row));
        }
        mask.resize(checked_mul(static_cast<std::size_t>(row - window.row0) + 1, w,
                               "image pixels"));
        uint8_t* dst = mask.data() + static_cast<size_t>(row - window.row0) * w;
        const auto* src16 = reinterpret_cast<const uint16_t*>(row_buf.data());
        const auto* src32 = reinterpret_cast<const uint32_t*>(row_buf.data());
        for (uint32_t c = window.col0; c <= window.col1; ++c) {
            const uint32_t val = bps == 8 ? row_buf[c] : bps == 16 ? src16[c] : src32[c];
            if (val > 0) {
                if (!saw_nonzero_value) {
                    first_nonzero_value = val;
                    saw_nonzero_value = true;
                } else if (val != first_nonzero_value) {
                    has_multiple_nonzero_values = true;
                    break;
                }
            }
            dst[c - window.col0] = val ? 1 : 0;   // normalise to 0/1
        }
        if (has_multiple_nonzero_values) {
            TIFFClose(tif);
            return {};
        }
    }
    TIFFClose(tif);
    return mask;
}

struct ImagePriorLabeler::Impl {
    std::string path;
    std::uint32_t full_width = 0;
    std::uint32_t full_height = 0;
    std::uint16_t bps = 8;
    PriorImageWindow window;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    bool prepared = false;
    bool empty_ = true;
    bool multi = false;
    // Binary mask: one connected-component id per window pixel and the
    // component's area; component labels are assigned in first-seen order.
    std::vector<int> cc;
    std::vector<std::size_t> cc_area;
    std::vector<int> cc_label;
    std::vector<std::size_t> label_area;
    int next_label = 0;
    // Multi-label mask: the pixel's own label per window pixel and its area.
    std::vector<int> values;
    std::unordered_map<int, std::size_t> raw_area;

    explicit Impl(const std::string& image_path) : path(image_path) {
        auto [tif, w, h, bits] = open_tiff_with_metadata(path);
        TIFFClose(tif);
        full_width = w;
        full_height = h;
        bps = bits;
    }

    void prepare(const PriorImageWindow& w) {
        window = w;
        prepared = true;
        empty_ = true;
        multi = false;
        if (w.empty()) return;
        width = w.width();
        height = w.height();
        TiffWindow tw;
        tw.valid = true;
        tw.full_width = w.full_width;
        tw.full_height = w.full_height;
        tw.row0 = w.row0;
        tw.row1 = w.row1;
        tw.col0 = w.col0;
        tw.col1 = w.col1;
        std::uint16_t read_bps = bps;
        bool has_multiple = false;
        auto mask = read_tiff_mask_uint8_window(path, tw, read_bps, has_multiple);
        bps = read_bps;
        if (has_multiple) {
            multi = true;
            load_multi_label_window(tw);
        } else {
            build_binary_components(mask);
        }
        empty_ = false;
    }

    void build_binary_components(const std::vector<std::uint8_t>& mask) {
        spdlog::info("Binary TIFF mask detected; running connected-component labelling...");
        const std::size_t total = static_cast<std::size_t>(width) * height;
        cc.assign(total, 0);
        cc_area.assign(1, 0);
        std::queue<std::size_t> q;
        int next_cc = 0;
        for (std::size_t start = 0; start < total; ++start) {
            if (mask[start] == 0 || cc[start] != 0) continue;
            const int id = ++next_cc;
            cc_area.push_back(0);
            cc[start] = id;
            q.push(start);
            while (!q.empty()) {
                const std::size_t px = q.front();
                q.pop();
                ++cc_area[static_cast<std::size_t>(id)];
                const int pr = static_cast<int>(px / width);
                const int pc = static_cast<int>(px % width);
                const int dr[4] = {-1, 1, 0, 0};
                const int dc[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    const int nr = pr + dr[d], nc = pc + dc[d];
                    if (nr < 0 || nr >= static_cast<int>(height) ||
                        nc < 0 || nc >= static_cast<int>(width)) continue;
                    const std::size_t nidx = static_cast<std::size_t>(nr) * width + nc;
                    if (mask[nidx] > 0 && cc[nidx] == 0) {
                        cc[nidx] = id;
                        q.push(nidx);
                    }
                }
            }
        }
        cc_label.assign(static_cast<std::size_t>(next_cc) + 1, 0);
        label_area.assign(1, 0);
        next_label = 0;
        spdlog::info("Connected-component labelling: {} nuclei found", next_cc);
    }

    void load_multi_label_window(const TiffWindow& tw) {
        spdlog::info("Multi-label TIFF mask detected; preserving label values...");
        auto [tif, tiff_width, tiff_height, tiff_bps] = open_tiff_with_metadata(path);
        if (tiff_width != full_width || tiff_height != full_height) {
            TIFFClose(tif); // GCOVR_EXCL_LINE: unreachable
            throw std::runtime_error("TIFF dimensions changed between metadata and data reads"); // GCOVR_EXCL_LINE: unreachable
        }
        bps = tiff_bps;
        const tmsize_t scanline_size = TIFFScanlineSize(tif);
        std::vector<std::uint8_t> row_buf(scanline_size);
        values.assign(static_cast<std::size_t>(width) * height, 0);
        for (std::uint32_t row = tw.row0; row <= tw.row1; ++row) {
            if (TIFFReadScanline(tif, row_buf.data(), row, 0) < 0) {
                TIFFClose(tif); // GCOVR_EXCL_LINE: unreachable
                throw std::runtime_error("Error reading TIFF scanline " + std::to_string(row)); // GCOVR_EXCL_LINE: unreachable
            }
            const std::size_t local_row = static_cast<std::size_t>(row - tw.row0);
            const auto pixel = [&](std::uint32_t c) -> std::uint32_t {
                return bps == 8 ? row_buf[c]
                     : bps == 16 ? reinterpret_cast<const std::uint16_t*>(row_buf.data())[c]
                                 : reinterpret_cast<const std::uint32_t*>(row_buf.data())[c];
            };
            for (std::uint32_t c = tw.col0; c <= tw.col1; ++c) {
                const std::uint32_t val = pixel(c);
                if (bps == 32 && val > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
                    TIFFClose(tif);
                    throw std::runtime_error(
                        "Prior image label " + std::to_string(val) +
                        " exceeds the 32-bit prior-label limit (2147483647)");
                }
                const std::size_t local_col = static_cast<std::size_t>(c - tw.col0);
                const int label = static_cast<int>(val);
                values[local_row * width + local_col] = label;
                if (label > 0) ++raw_area[label];
            }
        }
        TIFFClose(tif);
    }

    int label_at(double x, double y) {
        if (!prepared || empty_) return 0;
        const int col = static_cast<int>(std::round(x)) - 1 - static_cast<int>(window.col0);
        const int row = static_cast<int>(std::round(y)) - 1 - static_cast<int>(window.row0);
        if (row < 0 || col < 0 || row >= static_cast<int>(height) ||
            col >= static_cast<int>(width)) return 0;
        const std::size_t px = static_cast<std::size_t>(row) * width + col;
        if (multi) return values[px];
        const int c = cc[px];
        if (c <= 0) return 0;
        if (cc_label[static_cast<std::size_t>(c)] == 0) {
            const int lab = ++next_label;
            cc_label[static_cast<std::size_t>(c)] = lab;
            label_area.push_back(cc_area[static_cast<std::size_t>(c)]);
        }
        return cc_label[static_cast<std::size_t>(c)];
    }
};

PriorImageWindow image_prior_window(const std::string& path) {
    auto [tif, w, h, bps] = open_tiff_with_metadata(path);
    (void)bps;
    TIFFClose(tif);
    PriorImageWindow window;
    window.full_width = w;
    window.full_height = h;
    return window;
}

void note_image_window_point(PriorImageWindow& window, double x, double y) {
    if (window.full_width == 0 || window.full_height == 0) return;
    const int col = static_cast<int>(std::round(x)) - 1;
    const int row = static_cast<int>(std::round(y)) - 1;
    if (row < 0 || col < 0 || row >= static_cast<int>(window.full_height) ||
        col >= static_cast<int>(window.full_width)) {
        return;
    }
    if (!window.valid) {
        window.valid = true;
        window.row0 = window.row1 = static_cast<std::uint32_t>(row);
        window.col0 = window.col1 = static_cast<std::uint32_t>(col);
        return;
    }
    window.row0 = std::min(window.row0, static_cast<std::uint32_t>(row));
    window.row1 = std::max(window.row1, static_cast<std::uint32_t>(row));
    window.col0 = std::min(window.col0, static_cast<std::uint32_t>(col));
    window.col1 = std::max(window.col1, static_cast<std::uint32_t>(col));
}

ImagePriorLabeler::ImagePriorLabeler(const std::string& path)
    : impl_(std::make_unique<Impl>(path)) {}
ImagePriorLabeler::~ImagePriorLabeler() = default;
ImagePriorLabeler::ImagePriorLabeler(ImagePriorLabeler&&) noexcept = default;
ImagePriorLabeler& ImagePriorLabeler::operator=(ImagePriorLabeler&&) noexcept = default;
std::uint32_t ImagePriorLabeler::full_width() const { return impl_->full_width; }
std::uint32_t ImagePriorLabeler::full_height() const { return impl_->full_height; }
void ImagePriorLabeler::prepare(const PriorImageWindow& window) { impl_->prepare(window); }
int ImagePriorLabeler::label(double x, double y) { return impl_->label_at(x, y); }
std::size_t ImagePriorLabeler::area(int label) const {
    if (!impl_->prepared || impl_->empty_) return 0;
    if (impl_->multi) {
        const auto it = impl_->raw_area.find(label);
        return it == impl_->raw_area.end() ? 0 : it->second;
    }
    if (label <= 0 || static_cast<std::size_t>(label) >= impl_->label_area.size()) return 0;
    return impl_->label_area[static_cast<std::size_t>(label)];
}
std::vector<std::pair<int, std::size_t>> ImagePriorLabeler::label_areas() const {
    std::vector<std::pair<int, std::size_t>> out;
    if (!impl_->prepared || impl_->empty_) return out;
    if (impl_->multi) {
        out.reserve(impl_->raw_area.size());
        for (const auto& [label, area] : impl_->raw_area) out.emplace_back(label, area);
    } else {
        out.reserve(static_cast<std::size_t>(impl_->next_label));
        for (int label = 1; label <= impl_->next_label; ++label) {
            out.emplace_back(label, impl_->label_area[static_cast<std::size_t>(label)]);
        }
    }
    return out;
}
bool ImagePriorLabeler::multi_label() const { return impl_->multi; }
bool ImagePriorLabeler::empty() const { return !impl_->prepared || impl_->empty_; }

ImageSegResult load_prior_from_image(
    const std::string& image_path,
    const std::vector<double>& mol_x,
    const std::vector<double>& mol_y,
    int min_molecules_per_segment
) {
    ImagePriorLabeler labeler(image_path);
    const std::uint32_t full_width = labeler.full_width();
    const std::uint32_t full_height = labeler.full_height();

    // Molecule bounding box next to the mask size, so a unit or origin
    // mismatch (um molecules on a pixel mask) is visible before the run.
    if (!mol_x.empty()) {
        const auto [min_x, max_x] = std::minmax_element(mol_x.begin(), mol_x.end());
        const auto [min_y, max_y] = std::minmax_element(mol_y.begin(), mol_y.end());
        spdlog::info("Prior image '{}': mask {}x{} px; molecules span "
                     "x=[{:.4g}, {:.4g}], y=[{:.4g}, {:.4g}]",
                     image_path, full_width, full_height, *min_x, *max_x, *min_y, *max_y);
    }

    const TiffWindow window = compute_tiff_window_from_molecules(
        mol_x, mol_y, full_width, full_height);
    PriorImageWindow div_window;
    div_window.full_width = full_width;
    div_window.full_height = full_height;
    if (!window.is_empty()) {
        div_window.valid = true;
        div_window.row0 = window.row0;
        div_window.row1 = window.row1;
        div_window.col0 = window.col0;
        div_window.col1 = window.col1;
    }
    labeler.prepare(div_window);

    const std::int64_t n_mols = static_cast<std::int64_t>(mol_x.size());
    std::vector<int> segment_per_molecule(static_cast<std::size_t>(n_mols), 0);
    if (labeler.empty()) return {segment_per_molecule, {}};
    std::int64_t n_assigned = 0;
    for (std::int64_t i = 0; i < n_mols; ++i) {
        const int lab = labeler.label(mol_x[static_cast<std::size_t>(i)],
                                      mol_y[static_cast<std::size_t>(i)]);
        segment_per_molecule[static_cast<std::size_t>(i)] = lab;
        if (lab > 0) ++n_assigned;
    }
    if (labeler.multi_label()) {
        spdlog::info("{}/{} molecules overlap a prior segment", n_assigned, n_mols);
        std::unordered_map<int, std::int64_t> molecule_counts;
        for (int label : segment_per_molecule) if (label > 0) ++molecule_counts[label];
        for (int& label : segment_per_molecule) {
            if (label <= 0) continue;
            const auto it = molecule_counts.find(label);
            if (it == molecule_counts.end() || it->second < min_molecules_per_segment) label = 0;
        }
        std::vector<std::size_t> pixel_areas;
        const auto all_areas = labeler.label_areas();
        pixel_areas.reserve(all_areas.size());
        for (const auto& [label, area] : all_areas) {
            const auto it = molecule_counts.find(label);
            if (it != molecule_counts.end() && it->second >= min_molecules_per_segment) {
                pixel_areas.push_back(area);
            }
        }
        return {segment_per_molecule, pixel_areas};
    }
    std::unordered_map<int, std::int64_t> molecule_counts;
    for (int label : segment_per_molecule) if (label > 0) ++molecule_counts[label];
    std::vector<std::size_t> pixel_areas;
    const auto all_areas = labeler.label_areas();
    int max_label = 0;
    for (const auto& [label, area] : all_areas) max_label = std::max(max_label, label);
    pixel_areas.assign(static_cast<std::size_t>(max_label), 0);
    for (const auto& [label, area] : all_areas) {
        const auto it = molecule_counts.find(label);
        const bool kept = min_molecules_per_segment <= 0 ||
                          (it != molecule_counts.end() &&
                           it->second >= min_molecules_per_segment);
        if (kept && label >= 1) pixel_areas[static_cast<std::size_t>(label - 1)] = area;
    }
    filter_segmentation_labels(segment_per_molecule, min_molecules_per_segment);
    return {segment_per_molecule, pixel_areas};
}

// ============================================================================
// Top-level: load prior segmentation
// ============================================================================

std::pair<double, double> load_prior_segmentation(
    MoleculeData& data,
    const PriorInputOptions& prior_opts,
    int min_molecules_per_cell
) {
    const auto seg_type = prior_opts.type;
    if (seg_type == PriorInputType::None) return {-1.0, -1.0};

    /// Pixel areas of an image prior's cells: its scale is estimated from them
    /// instead of from the labels' centroids.
    std::vector<size_t> pixel_areas;
    /// A prior the user may run without a usable scale: a failed estimate is a
    /// warning there (a column prior's labels come with the molecules, so it
    /// cannot be missing one).
    bool scale_is_optional = false;

    if (seg_type == PriorInputType::Column) {
        if (data.prior_segmentation.empty()) {
            throw std::runtime_error(
                "Prior segmentation column '" + prior_opts.column_name +
                "' was requested, but no prior labels were loaded from the molecule file");
        }
    } else if (seg_type == PriorInputType::Boundary) {
        auto polygons = load_boundary_polygons(prior_opts.path);
        filter_boundary_polygons_to_molecule_bounds(
            polygons, compute_molecule_bounds(data.x, data.y));
        data.prior_segmentation = assign_molecules_to_boundaries(
            data.x, data.y, polygons, prior_opts.min_molecules_per_segment);
        scale_is_optional = true;
    } else {
        auto result = load_prior_from_image(
            prior_opts.path, data.x, data.y, prior_opts.min_molecules_per_segment);
        data.prior_segmentation = std::move(result.segment_per_molecule);
        pixel_areas = std::move(result.component_pixel_areas);
        scale_is_optional = true;
    }

    if (!prior_opts.estimate_scale_from_prior) return {-1.0, -1.0};
    try {
        // An image prior: the sqrt(area/pi) radii of its cells, or the
        // assignment when no cell area survived.
        const auto [scale, scale_std] = pixel_areas.empty()
            ? estimate_scale_from_assignment(data, data.prior_segmentation, min_molecules_per_cell)
            : estimate_scale_from_image_areas(pixel_areas);
        spdlog::info("Estimated scale from prior segmentation: {:.2f} (std: {:.2f})",
                     scale, scale_std);
        return {scale, scale_std};
    } catch (const std::exception& e) {
        if (!scale_is_optional) throw;
        spdlog::warn("Could not estimate scale from prior: {}", e.what());
    }
    return {-1.0, -1.0};
}

} // namespace baysor
