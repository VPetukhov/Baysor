#include "baysor/reporting/output.h"
#include "baysor/data_loading/data.h"
#include "baysor/reporting/report_image.h"
#include "baysor/utils/file_io.h"
#include "baysor/utils/thread_pool.h"

#include "output_internal.h"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <hdf5.h>
#include <nlohmann/json.hpp>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace baysor {

using namespace output_detail;

namespace {

std::vector<std::array<double, 2>> polygon_vertices(const Eigen::MatrixXd& poly) {
    std::vector<std::array<double, 2>> vertices;
    if (poly.rows() != 2) return vertices;  // polygons are 2 x n
    vertices.reserve(static_cast<size_t>(poly.cols()));
    for (int j = 0; j < poly.cols(); ++j) {
        vertices.push_back({poly(0, j), poly(1, j)});
    }
    if (vertices.size() >= 3) {
        const auto& first = vertices.front();
        const auto& last = vertices.back();
        if (std::abs(first[0] - last[0]) > 1e-9 || std::abs(first[1] - last[1]) > 1e-9) {
            vertices.push_back(first);
        }
    }
    return vertices;
}

template<class T>
void append_le(std::string& out, T value) {
    const char* ptr = reinterpret_cast<const char*>(&value);
    out.append(ptr, ptr + sizeof(T));
}

std::string polygon_to_wkb(const std::vector<std::array<double, 2>>& vertices) {
    std::string out;
    out.reserve(1 + 4 + 4 + 4 + vertices.size() * 16);
    append_le<std::uint8_t>(out, 1);          // little endian
    append_le<std::uint32_t>(out, 3);         // Polygon
    append_le<std::uint32_t>(out, 1);         // one ring
    append_le<std::uint32_t>(out, static_cast<std::uint32_t>(vertices.size()));
    for (const auto& xy : vertices) {
        append_le<double>(out, xy[0]);
        append_le<double>(out, xy[1]);
    }
    return out;
}

// Integer cell id for the `GeometryCollectionLegacy` format: the polygon's
// cell id, which must be positive.
int legacy_polygon_cell_id(std::int64_t id) {
    if (id <= 0) {
        throw std::runtime_error("GeometryCollectionLegacy requires positive cell ids, got: " +
                                 cell_name(id));
    }
    return static_cast<int>(id);
}

void write_parquet_table(const std::shared_ptr<arrow::Schema>& schema,
                         const std::vector<std::shared_ptr<arrow::Array>>& arrays,
                         const std::string& final_path) {
    const auto table = arrow::Table::Make(schema, arrays);
    write_file_atomically(final_path, [&](const std::string& path) {
        ParquetFile file(path, schema);
        arrow_check(file.writer->WriteTable(*table, std::max<int64_t>(1, std::min(table->num_rows(), kParquetRowGroupRows))),
                    "Write parquet table");
        file.close();
    });
}

std::shared_ptr<arrow::KeyValueMetadata> make_geoparquet_metadata(const std::string& geometry_name) {
    nlohmann::json geo = {
        {"version", "1.1.0"},
        {"primary_column", geometry_name},
        {"columns", {
            {geometry_name, {
                {"encoding", "WKB"},
                {"geometry_types", nlohmann::json::array({"Polygon"})},
                {"crs", nullptr}
            }}
        }}
    };
    return arrow::key_value_metadata({"geo"}, {geo.dump()});
}

// The GeoParquet polygon files: one Arrow binary array for the whole file
// holds at most 2^31 - 2 bytes of WKB, and one `smooth` polygon of 40 vertices
// is 669 bytes, so a whole-slide 3D file (320,000 cells x 10 layers) would not
// fit. Both writers therefore stream record batches of this many polygons.
constexpr std::int64_t kGeoParquetPolygonBatch = 65536;

struct GeoPolygonRef {
    std::int64_t cell;
    const std::string* layer;      // null in the 2D file
    const Eigen::MatrixXd* polygon;
};

bool is_polygon(const Eigen::MatrixXd& p) { return p.rows() == 2 && p.cols() >= 3; }

// One writer for both files: `layer`, when set, adds the 3D column.
void write_geoparquet_polygons(const std::string& path, const std::string& geometry_name,
                               const std::vector<GeoPolygonRef>& polygons) {
    const bool with_layer = !polygons.empty() && polygons.front().layer != nullptr;
    bool any = false;
    for (const GeoPolygonRef& r : polygons) any = any || is_polygon(*r.polygon);
    if (!any) return;

    auto metadata = make_geoparquet_metadata(geometry_name);
    std::vector<std::shared_ptr<arrow::Field>> fields{arrow::field("cell", arrow::utf8())};
    if (with_layer) fields.push_back(arrow::field("layer", arrow::utf8()));
    fields.push_back(arrow::field("n_vertices", arrow::int32()));
    fields.push_back(arrow::field(geometry_name, arrow::binary()));
    const auto schema = arrow::schema(fields, metadata);

    write_file_atomically(path, [&](const std::string& tmp) {
        ParquetFile file(tmp, schema);
        const std::int64_t n = static_cast<std::int64_t>(polygons.size());
        for (std::int64_t k0 = 0; k0 < n; k0 += kGeoParquetPolygonBatch) {
            const std::int64_t k1 = std::min(n, k0 + kGeoParquetPolygonBatch);
            std::vector<std::string> cells, layers;
            std::vector<int> n_vertices;
            std::vector<std::string> wkbs;
            for (std::int64_t k = k0; k < k1; ++k) {
                const GeoPolygonRef& r = polygons[static_cast<std::size_t>(k)];
                auto vertices = polygon_vertices(*r.polygon);
                if (vertices.size() < 4) continue;
                cells.push_back(cell_name(r.cell));
                if (with_layer) layers.push_back(*r.layer);
                n_vertices.push_back(static_cast<int>(vertices.size() - 1));
                wkbs.push_back(polygon_to_wkb(vertices));
            }
            if (cells.empty()) continue;
            std::vector<std::shared_ptr<arrow::Array>> arrays{build_array<arrow::StringBuilder>(cells)};
            if (with_layer) arrays.push_back(build_array<arrow::StringBuilder>(layers));
            arrays.push_back(build_array<arrow::Int32Builder>(n_vertices));
            arrays.push_back(build_array<arrow::BinaryBuilder>(wkbs));
            const auto table = arrow::Table::Make(schema, arrays);
            arrow_check(file.writer->WriteTable(*table, static_cast<std::int64_t>(cells.size())),
                        "Write parquet record batch");
        }
        file.close();
    });
}

} // namespace

OutputStyle parse_output_style(const std::string& style) {
    if (style == "legacy") return OutputStyle::Legacy;
    if (style == "parquet") return OutputStyle::Parquet;
    throw std::invalid_argument("Unknown output style: " + style);
}

std::string to_string(OutputStyle style) {
    switch (style) {
        case OutputStyle::Legacy: return "legacy";
        case OutputStyle::Parquet: return "parquet";
    }
    return "legacy"; // GCOVR_EXCL_LINE: unreachable
}

PolygonFormat parse_polygon_format(const std::string& format) {
    std::string fmt = format;
    std::transform(fmt.begin(), fmt.end(), fmt.begin(), ::tolower);
    if (fmt == "featurecollection") return PolygonFormat::FeatureCollection;
    if (fmt == "geometrycollection") return PolygonFormat::GeometryCollection;
    if (fmt == "geometrycollectionlegacy") return PolygonFormat::GeometryCollectionLegacy;
    if (fmt == "none") return PolygonFormat::None;
    throw std::invalid_argument(
        "Unknown polygon format: " + format +
        ". Expected one of FeatureCollection, GeometryCollection, GeometryCollectionLegacy, none");
}

const char* to_string(PolygonFormat format) {
    switch (format) {
        case PolygonFormat::FeatureCollection: return "FeatureCollection";
        case PolygonFormat::GeometryCollection: return "GeometryCollection";
        case PolygonFormat::GeometryCollectionLegacy: return "GeometryCollectionLegacy";
        case PolygonFormat::None: return "none";
    }
    return "FeatureCollection";  // GCOVR_EXCL_LINE: unreachable
}

/// One polygon as the GeoJSON member of `format`; nlohmann's keys are sorted,
/// as the hand-written merge of a split run writes them.
nlohmann::json polygon_to_geojson_member(std::int64_t cell_id, const Eigen::MatrixXd& poly,
                                         PolygonFormat format) {
    const auto vertices = polygon_vertices(poly);
    const bool is_feature = format == PolygonFormat::FeatureCollection;
    if (is_feature && vertices.size() < 3) return nlohmann::json();

    nlohmann::json ring = nlohmann::json::array();
    for (const auto& xy : vertices) ring.push_back({xy[0], xy[1]});

    const std::string name = cell_name(cell_id);
    if (is_feature) {
        return nlohmann::json{
            {"type", "Feature"},
            {"id", name},
            {"geometry", {{"type", "Polygon"}, {"coordinates", nlohmann::json::array({ring})}}},
            {"properties", {{"cell", name}}}
        };
    }
    const nlohmann::json cell = format == PolygonFormat::GeometryCollectionLegacy
                                    ? nlohmann::json(legacy_polygon_cell_id(cell_id))
                                    : nlohmann::json(name);
    return nlohmann::json{
        {"type", "Polygon"},
        {"coordinates", nlohmann::json::array({ring})},
        {"cell", cell}
    };
}

/// Append the members of `polygons` to `out`, separated by commas.
void write_geojson_members(std::ostream& out, const PolygonCollection& polygons,
                           PolygonFormat format, bool* first) {
    for (const auto& entry : polygons) {
        const nlohmann::json member =
            polygon_to_geojson_member(entry.cell, entry.polygon, format);
        if (member.is_null()) continue;
        out << (*first ? "" : ",") << member.dump();
        *first = false;
    }
}


// ============================================================================
// Count matrices (rows in cell order)
// ============================================================================
//
// Loom (https://linnarssonlab.org/loompy/format/index.html):
//   /matrix and /layers/<name>  float32 n_genes x n_cells (chunked, shuffle + deflate 3)
//   /row_attrs/Name, /col_attrs/Name  variable-length UTF-8 strings
//   /col_attrs/CellID  float64, 1-based; /col_attrs/<key>  float64 or strings
//   /attrs/LOOM_SPEC_VERSION  "3.0.0"

namespace {

namespace fs = std::filesystem;

void check_names(const char* writer, std::int64_t n_cells, int n_genes,
                 const std::vector<std::string>& gene_names,
                 const std::vector<std::string>& cell_names) {
    if (static_cast<int>(gene_names.size()) != n_genes)
        throw std::runtime_error(std::string(writer) + ": gene_names length mismatch");
    if (static_cast<std::int64_t>(cell_names.size()) != n_cells)
        throw std::runtime_error(std::string(writer) + ": cell_names length mismatch");
}

/// Reads a row source one block of cells at a time and checks the rows.
class RowReader {
public:
    RowReader(CountMatrixRowSource& rows, std::int64_t n_cells, int n_genes)
        : rows_(rows), n_genes_(n_genes), have_(n_cells > 0 && rows.next()) {}

    /// The next row if it belongs to a cell up to `last_cell` (1-based), else null.
    const CountMatrixRow* next_until(std::int64_t last_cell) {
        if (consumed_) {
            have_ = rows_.next();
            consumed_ = false;
        }
        if (!have_) return nullptr;
        const CountMatrixRow& row = rows_.row();
        if (row.cell <= last_cell_) {
            throw std::runtime_error("streaming count matrix: rows are not in cell order");
        }
        for (std::size_t i = 0; i < row.genes.size(); ++i) {
            if (row.genes[i] < 0 || row.genes[i] >= n_genes_) {
                throw std::runtime_error("streaming count matrix: a gene id is out of range");
            }
            if (i > 0 && row.genes[i] <= row.genes[i - 1]) {
                throw std::runtime_error("streaming count matrix: the genes of a row are not ascending");
            }
        }
        if (row.cell > last_cell) return nullptr;
        last_cell_ = row.cell;
        consumed_ = true;
        return &row;
    }

    /// Fill `block` (gene-major, n_genes x `stride`) with the rows of cells
    /// block_start + 1 .. block_start + n_block; columns n_block .. stride-1 stay 0.
    void fill_block(std::int64_t block_start, std::int64_t n_block, float* block,
                    std::int64_t stride) {
        std::fill(block, block + static_cast<std::size_t>(n_genes_) * static_cast<std::size_t>(stride),
                  0.0f);
        while (const CountMatrixRow* row = next_until(block_start + n_block)) {
            if (row->cell <= block_start) out_of_range();
            const std::size_t local = static_cast<std::size_t>(row->cell - 1 - block_start);
            for (std::size_t i = 0; i < row->genes.size(); ++i) {
                block[static_cast<std::size_t>(row->genes[i]) * static_cast<std::size_t>(stride) +
                      local] = row->values[i];
            }
        }
    }

    /// Every row was read.
    void finish() {
        if (next_until(std::numeric_limits<std::int32_t>::max())) out_of_range();
    }

private:
    [[noreturn]] static void out_of_range() {
        throw std::runtime_error("streaming count matrix: a cell is out of range");
    }

    CountMatrixRowSource& rows_;
    int n_genes_ = 0;
    bool have_ = false;
    bool consumed_ = false;
    std::int32_t last_cell_ = 0;
};

void write_loom_matrix(hid_t loc, const std::string& name, CountMatrixRowSource& rows,
                       std::int64_t n_cells, int n_genes) {
    constexpr std::int64_t kCellBlock = 128;
    constexpr std::int64_t kGeneBlock = 256;
    const hsize_t dims[2] = {static_cast<hsize_t>(n_genes), static_cast<hsize_t>(n_cells)};
    const hsize_t chunk[2] = {static_cast<hsize_t>(std::min<std::int64_t>(n_genes, kGeneBlock)),
                              static_cast<hsize_t>(std::min<std::int64_t>(n_cells, kCellBlock))};
    H5Handle space(H5Screate_simple(2, dims, nullptr));
    h5check(space, "space of " + name);
    H5Handle plist(H5Pcreate(H5P_DATASET_CREATE));
    H5Pset_chunk(plist, 2, chunk);
    H5Pset_shuffle(plist);
    H5Pset_deflate(plist, 3);
    H5Handle ds(H5Dcreate2(loc, name.c_str(), H5T_NATIVE_FLOAT, space, H5P_DEFAULT, plist, H5P_DEFAULT));
    h5check(ds, "create " + name);

    const std::int64_t chunk_cells = static_cast<std::int64_t>(chunk[1]);
    const std::int64_t chunk_genes = static_cast<std::int64_t>(chunk[0]);
    const std::int64_t gene_chunks = (static_cast<std::int64_t>(n_genes) + chunk_genes - 1) / chunk_genes;
    std::vector<float> block(static_cast<std::size_t>(n_genes) * static_cast<std::size_t>(chunk_cells));
    std::vector<std::vector<unsigned char>> compressed(static_cast<std::size_t>(gene_chunks));
    const int n_workers = thread_pool_size();
    std::vector<std::vector<unsigned char>> shuffle_scratch(static_cast<std::size_t>(n_workers));
    std::vector<std::vector<float>> pad_scratch(static_cast<std::size_t>(n_workers));
    RowReader reader(rows, n_cells, n_genes);
    for (std::int64_t block_start = 0; block_start < n_cells; block_start += kCellBlock) {
        const std::int64_t n_block = std::min(kCellBlock, n_cells - block_start);
        reader.fill_block(block_start, n_block, block.data(), chunk_cells);
        parallel_for(0, gene_chunks, 1, [&](std::int64_t gc, int worker) {
            const std::int64_t g0 = gc * chunk_genes;
            const std::int64_t valid_genes = std::min(chunk_genes, static_cast<std::int64_t>(n_genes) - g0);
            const std::size_t n_elements =
                static_cast<std::size_t>(chunk_genes) * static_cast<std::size_t>(chunk_cells);
            const float* src = block.data() + g0 * chunk_cells;
            if (valid_genes < chunk_genes) {
                auto& pad = pad_scratch[static_cast<std::size_t>(worker)];
                pad.assign(n_elements, 0.0f);
                std::copy(src, src + valid_genes * chunk_cells, pad.begin());
                src = pad.data();
            }
            auto& shuffled = shuffle_scratch[static_cast<std::size_t>(worker)];
            shuffled.resize(n_elements * sizeof(float));
            const auto* bytes = reinterpret_cast<const unsigned char*>(src);
            for (std::size_t b = 0; b < sizeof(float); ++b) {
                for (std::size_t e = 0; e < n_elements; ++e) {
                    shuffled[b * n_elements + e] = bytes[e * sizeof(float) + b];
                }
            }
            auto& out = compressed[static_cast<std::size_t>(gc)];
            out.resize(compressBound(static_cast<uLong>(shuffled.size())));
            uLongf out_len = static_cast<uLongf>(out.size());
            const int zrc = compress2(out.data(), &out_len, shuffled.data(),
                                      static_cast<uLong>(shuffled.size()), 3);
            if (zrc != Z_OK) throw std::runtime_error("loom: deflate failed for " + name);
            out.resize(static_cast<std::size_t>(out_len));
        });
        for (std::int64_t gc = 0; gc < gene_chunks; ++gc) {
            const hsize_t offset[2] = {static_cast<hsize_t>(gc * chunk_genes),
                                       static_cast<hsize_t>(block_start)};
            const auto& out = compressed[static_cast<std::size_t>(gc)];
            h5check(H5Dwrite_chunk(ds, H5P_DEFAULT, 0, offset, out.size(), out.data()),
                    "write chunk of " + name);
        }
    }
    reader.finish();
}

void write_loom_file(CountMatrixRowSource& matrix, const LoomLayerRows& layers,
                     std::int64_t n_cells, int n_genes, const std::vector<std::string>& gene_names,
                     const std::vector<std::string>& cell_names, const std::string& path,
                     const LoomColAttrs& col_attrs) {
    check_names("save_matrix_to_loom", n_cells, n_genes, gene_names, cell_names);
    for (const auto& [key, val] : col_attrs) {
        const std::size_t attr_len = std::visit([](const auto& v) { return v.size(); }, val);
        if (attr_len != static_cast<std::size_t>(n_cells)) {
            throw std::runtime_error("save_matrix_to_loom: col_attrs '" + key + "' length mismatch");
        }
    }
    H5Handle file = create_h5_file(path);
    write_loom_matrix(file, "matrix", matrix, n_cells, n_genes);
    write_strings(create_group(file, "attrs"), "LOOM_SPEC_VERSION", {"3.0.0"});
    write_strings(create_group(file, "row_attrs"), "Name", gene_names);
    {
        const H5Handle grp = create_group(file, "col_attrs");
        write_strings(grp, "Name", cell_names);
        std::vector<double> cell_ids(static_cast<std::size_t>(n_cells));
        for (std::int64_t i = 0; i < n_cells; ++i) cell_ids[static_cast<std::size_t>(i)] = i + 1.0;
        write_numbers(grp, "CellID", cell_ids, H5T_NATIVE_DOUBLE);
        for (const auto& [key, val] : col_attrs) {
            if (const auto* strs = std::get_if<std::vector<std::string>>(&val)) {
                write_strings(grp, key, *strs);
            } else {
                write_numbers(grp, key, std::get<std::vector<double>>(val), H5T_NATIVE_DOUBLE);
            }
        }
    }
    if (!layers.empty()) {
        const H5Handle grp = create_group(file, "layers");
        for (const auto& [name, rows] : layers) write_loom_matrix(grp, name, *rows, n_cells, n_genes);
    }
    close_h5_file(file);
}

void write_10x_h5_file(CountMatrixRowSource& rows, std::int64_t nnz, std::int64_t n_cells,
                       int n_genes, const std::vector<std::string>& gene_names,
                       const std::vector<std::string>& cell_names, const std::string& path,
                       bool integer_values) {
    check_names("save_matrix_to_10x_h5", n_cells, n_genes, gene_names, cell_names);
    H5Handle file = create_h5_file(path);
    {
        const H5Handle matrix = create_group(file, "matrix");
        {
            const H5Handle features = create_group(matrix, "features");
            write_strings(matrix, "barcodes", cell_names);
            write_strings(features, "id", gene_names);
            write_strings(features, "name", gene_names);
            write_strings(features, "feature_type",
                          std::vector<std::string>(gene_names.size(), "Gene Expression"));
            write_strings(features, "genome", std::vector<std::string>(gene_names.size(), ""));
        }
        // The 10x layout is genes x cells, cells outer: one data/indices entry
        // per non-zero in cell order and an indptr over cells, written through
        // fixed-size blocks, so no array grows with the matrix.
        const hid_t data_type = integer_values ? H5T_NATIVE_INT32 : H5T_NATIVE_FLOAT;
        const H5Handle data_ds = create_dataset(matrix, "data", data_type, static_cast<hsize_t>(nnz));
        const H5Handle index_ds =
            create_dataset(matrix, "indices", H5T_NATIVE_INT32, static_cast<hsize_t>(nnz));
        const H5Handle indptr_ds = create_dataset(matrix, "indptr", H5T_NATIVE_INT64,
                                                  static_cast<hsize_t>(n_cells) + 1);
        write_numbers(matrix, "shape",
                      std::vector<std::int64_t>{static_cast<std::int64_t>(n_genes), n_cells},
                      H5T_NATIVE_INT64);

        constexpr std::size_t kFlush = 1 << 16;
        std::vector<std::int32_t> data_int, indices;
        std::vector<float> data_float;
        std::vector<std::int64_t> indptr{0};  // the pointer of cell 1: n_cells + 1 entries
        hsize_t data_written = 0, indptr_written = 0;
        std::int64_t nnz_written = 0;
        auto flush_entries = [&]() {
            if (indices.empty()) return;
            const hsize_t n = indices.size();
            write_block(data_ds, data_type, 1, &data_written, &n,
                        integer_values ? static_cast<const void*>(data_int.data()) : data_float.data(),
                        "data");
            write_block(index_ds, H5T_NATIVE_INT32, 1, &data_written, &n, indices.data(), "indices");
            data_written += n;
            indices.clear();
            data_int.clear();
            data_float.clear();
        };
        auto flush_indptr = [&]() {
            if (indptr.empty()) return;
            const hsize_t n = indptr.size();
            write_block(indptr_ds, H5T_NATIVE_INT64, 1, &indptr_written, &n, indptr.data(), "indptr");
            indptr_written += n;
            indptr.clear();
        };
        RowReader reader(rows, n_cells, n_genes);
        for (std::int64_t cell = 1; cell <= n_cells; ++cell) {
            if (const CountMatrixRow* row = reader.next_until(cell)) {
                for (std::size_t i = 0; i < row->genes.size(); ++i) {
                    indices.push_back(row->genes[i]);
                    if (integer_values) {
                        data_int.push_back(static_cast<std::int32_t>(std::lround(row->values[i])));
                    } else {
                        data_float.push_back(row->values[i]);
                    }
                }
                nnz_written += static_cast<std::int64_t>(row->genes.size());
            }
            indptr.push_back(nnz_written);
            if (indices.size() >= kFlush) flush_entries();
            if (indptr.size() >= kFlush) flush_indptr();
        }
        reader.finish();
        flush_entries();
        flush_indptr();
        if (nnz_written != nnz) {
            throw std::runtime_error("streaming count matrix: the non-zero count differs from nnz");
        }
    }
    close_h5_file(file);
}

void write_matrix_tsv(CountMatrixRowSource& rows, std::int64_t n_cells, int n_genes,
                      const std::vector<std::string>& gene_names,
                      const std::vector<std::string>& cell_names, const std::string& path) {
    check_names("save_matrix_to_tsv", n_cells, n_genes, gene_names, cell_names);
    // TSV is gene-major, the rows are cell-major. Transpose one cell block at
    // a time into a temporary dense block file, then stream the gene rows from
    // it: the dense matrix is on disk, never in memory.
    const std::int64_t target_block_bytes = std::int64_t{64} << 20;
    const std::int64_t block_cells = std::min<std::int64_t>(
        16384, std::max<std::int64_t>(1, target_block_bytes / (static_cast<std::int64_t>(n_genes) * 4)));
    const std::string blocks_path = path + ".blocks";
    std::error_code ec;
    fs::remove(blocks_path, ec);
    try {
        {
            std::ofstream blocks(blocks_path, std::ios::binary | std::ios::trunc);
            if (!blocks) throw std::runtime_error("save_matrix_to_tsv: cannot open " + blocks_path);
            std::vector<float> block(static_cast<std::size_t>(n_genes) * static_cast<std::size_t>(block_cells));
            RowReader reader(rows, n_cells, n_genes);
            for (std::int64_t block_start = 0; block_start < n_cells; block_start += block_cells) {
                const std::int64_t n_block = std::min(block_cells, n_cells - block_start);
                reader.fill_block(block_start, n_block, block.data(), n_block);
                blocks.write(reinterpret_cast<const char*>(block.data()),
                             static_cast<std::streamsize>(sizeof(float) * static_cast<std::size_t>(n_genes) *
                                                          static_cast<std::size_t>(n_block)));
                if (!blocks) throw std::runtime_error("save_matrix_to_tsv: write failed");
            }
            reader.finish();
            blocks.flush();
            if (!blocks) throw std::runtime_error("save_matrix_to_tsv: write failed");
        }
        std::ifstream blocks(blocks_path, std::ios::binary);
        if (!blocks) throw std::runtime_error("save_matrix_to_tsv: cannot open " + blocks_path);
        std::ofstream f(path);
        if (!f) throw std::runtime_error("save_matrix_to_tsv: cannot open " + path);
        f << "gene";
        for (const auto& cn : cell_names) f << '\t' << cn;
        f << '\n';
        std::vector<float> row(static_cast<std::size_t>(block_cells));
        for (int gi = 0; gi < n_genes; ++gi) {
            f << gene_names[static_cast<std::size_t>(gi)];
            for (std::int64_t block_start = 0; block_start < n_cells; block_start += block_cells) {
                const std::int64_t n_block = std::min(block_cells, n_cells - block_start);
                const std::int64_t offset =
                    (block_start * n_genes + static_cast<std::int64_t>(gi) * n_block) *
                    static_cast<std::int64_t>(sizeof(float));
                blocks.seekg(static_cast<std::streamoff>(offset));
                blocks.read(reinterpret_cast<char*>(row.data()),
                            static_cast<std::streamsize>(sizeof(float) * static_cast<std::size_t>(n_block)));
                if (!blocks) throw std::runtime_error("save_matrix_to_tsv: read failed");
                for (std::int64_t i = 0; i < n_block; ++i) {
                    f << '\t' << static_cast<double>(row[static_cast<std::size_t>(i)]);
                }
            }
            f << '\n';
        }
        close_checked(f, path);
    } catch (...) {
        fs::remove(blocks_path, ec);
        throw;
    }
    fs::remove(blocks_path, ec);
}

}  // namespace

void save_matrix_rows_to_loom(CountMatrixRowSource& matrix, const LoomLayerRows& layers,
                              std::int64_t n_cells, int n_genes,
                              const std::vector<std::string>& gene_names,
                              const std::vector<std::string>& cell_names,
                              const std::string& path, const LoomColAttrs& col_attrs) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_loom_file(matrix, layers, n_cells, n_genes, gene_names, cell_names, tmp, col_attrs);
    });
}

void save_matrix_rows_to_10x_h5(CountMatrixRowSource& matrix, std::int64_t nnz,
                                std::int64_t n_cells, int n_genes,
                                const std::vector<std::string>& gene_names,
                                const std::vector<std::string>& cell_names,
                                const std::string& path, bool integer_values) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_10x_h5_file(matrix, nnz, n_cells, n_genes, gene_names, cell_names, tmp, integer_values);
    });
}

void save_matrix_rows_to_tsv(CountMatrixRowSource& matrix, std::int64_t n_cells, int n_genes,
                             const std::vector<std::string>& gene_names,
                             const std::vector<std::string>& cell_names,
                             const std::string& path) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_matrix_tsv(matrix, n_cells, n_genes, gene_names, cell_names, tmp);
    });
}

template<class StorageIndex>
void save_matrix_to_loom(const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
                         const std::vector<std::string>& gene_names,
                         const std::vector<std::string>& cell_names, const std::string& path,
                         const LoomColAttrs& col_attrs, const LoomLayersT<StorageIndex>& layers) {
    SparseMatrixRows<StorageIndex> rows(matrix);
    std::vector<SparseMatrixRows<StorageIndex>> layer_rows;
    layer_rows.reserve(layers.size());
    LoomLayerRows sources;
    for (const auto& [name, layer] : layers) {
        if (layer->rows() != matrix.rows() || layer->cols() != matrix.cols())
            throw std::runtime_error("save_matrix_to_loom: layer '" + name + "' shape mismatch");
        sources.emplace_back(name, &layer_rows.emplace_back(*layer));
    }
    save_matrix_rows_to_loom(rows, sources, matrix.rows(), static_cast<int>(matrix.cols()),
                             gene_names, cell_names, path, col_attrs);
}

void save_matrix_to_loom(const Eigen::SparseMatrix<float>& matrix,
                         const std::vector<std::string>& gene_names,
                         const std::vector<std::string>& cell_names, const std::string& path,
                         const LoomColAttrs& col_attrs) {
    const Eigen::SparseMatrix<float, Eigen::RowMajor> row_major(matrix);
    save_matrix_to_loom(row_major, gene_names, cell_names, path, col_attrs);
}

template<class StorageIndex>
void save_matrix_to_10x_h5(const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
                           const std::vector<std::string>& gene_names,
                           const std::vector<std::string>& cell_names, const std::string& path,
                           bool integer_values) {
    SparseMatrixRows<StorageIndex> rows(matrix);
    save_matrix_rows_to_10x_h5(rows, matrix.nonZeros(), matrix.rows(),
                               static_cast<int>(matrix.cols()), gene_names, cell_names, path,
                               integer_values);
}

template<class StorageIndex>
void save_matrix_to_tsv(const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
                        const std::vector<std::string>& gene_names,
                        const std::vector<std::string>& cell_names, const std::string& path) {
    SparseMatrixRows<StorageIndex> rows(matrix);
    save_matrix_rows_to_tsv(rows, matrix.rows(), static_cast<int>(matrix.cols()), gene_names,
                            cell_names, path);
}

#define BAYSOR_INSTANTIATE_MATRIX_WRITERS(SI)                                                     \
    template void save_matrix_to_loom<SI>(const Eigen::SparseMatrix<float, Eigen::RowMajor, SI>&, \
                                          const std::vector<std::string>&,                        \
                                          const std::vector<std::string>&, const std::string&,    \
                                          const LoomColAttrs&, const LoomLayersT<SI>&);           \
    template void save_matrix_to_10x_h5<SI>(const Eigen::SparseMatrix<float, Eigen::RowMajor, SI>&, \
                                            const std::vector<std::string>&,                      \
                                            const std::vector<std::string>&, const std::string&,  \
                                            bool);                                                \
    template void save_matrix_to_tsv<SI>(const Eigen::SparseMatrix<float, Eigen::RowMajor, SI>&,  \
                                         const std::vector<std::string>&,                         \
                                         const std::vector<std::string>&, const std::string&);
BAYSOR_INSTANTIATE_MATRIX_WRITERS(int)
BAYSOR_INSTANTIATE_MATRIX_WRITERS(std::int64_t)
#undef BAYSOR_INSTANTIATE_MATRIX_WRITERS

// ============================================================================
// get_output_paths
// ============================================================================

OutputPaths get_output_paths(const std::string& base_path,
                              OutputStyle style,
                              const std::string& count_matrix_format) {
    // Strip trailing slash if present
    std::string base = base_path;
    while (!base.empty() && (base.back() == '/' || base.back() == '\\')) base.pop_back();

    OutputPaths p;
    if (style == OutputStyle::Parquet) {
        p.segmented_df       = base + "/molecules.parquet";
        p.cell_stats         = base + "/cells.parquet";
        p.report            = base + "/report.html";
        p.polygons_2d        = base + "/cell_boundaries.parquet";
        p.polygons_3d        = base + "/cell_boundaries_3d.parquet";
        p.params_dump        = base + "/run_params.toml";
        p.log_file           = base + "/run.log";
        p.run_info           = base + "/run_info.json";
        p.counts             = base + "/feature_matrix.h5";
        p.counts_expected    = base + "/feature_matrix_expected.h5";
        return p;
    }
    p.segmented_df       = base + "/segmentation.csv";
    p.cell_stats         = base + "/segmentation_cell_stats.csv";
    p.report            = base + "/report.html";
    p.polygons_2d        = base + "/segmentation_polygons_2d.json";
    p.polygons_3d        = base + "/segmentation_polygons_3d.json";
    p.params_dump        = base + "/segmentation_params.dump.toml";
    p.log_file           = base + "/segmentation_log.log";
    p.run_info           = base + "/run_info.json";

    if (count_matrix_format == "tsv") {
        p.counts = base + "/segmentation_counts.tsv";
        p.counts_expected = base + "/segmentation_counts_expected.tsv";
    } else {
        p.counts = base + "/segmentation_counts.loom";
    }
    return p;
}

// ============================================================================
// The molecule table
// ============================================================================

std::string cell_name(std::int64_t id) {
    return id > 0 ? "cell_" + std::to_string(id) : "0";
}

std::int64_t cell_id_from_name(const std::string& name) {
    const std::size_t at = name.find_last_of('_');
    const std::string digits = at == std::string::npos ? name : name.substr(at + 1);
    if (digits.empty() || digits.find_first_not_of("0123456789") != std::string::npos) return 0;
    try {
        return std::stoll(digits);
    } catch (const std::exception&) {
        return 0;
    }
}

namespace {

/// Appends `v` as the stream's default `<<` prints it (`%.6g`).
void append_number(std::string& out, double v) {
    char buf[32];
    out.append(buf, std::to_chars(buf, buf + sizeof buf, v, std::chars_format::general, 6).ptr);
}

template<class Int>
void append_integer(std::string& out, Int v) {
    char buf[24];
    out.append(buf, std::to_chars(buf, buf + sizeof buf, v).ptr);
}

/// The cell name of `cell` in `buf`.
std::string_view cell_name_view(std::int64_t cell, char (&buf)[32]) {
    if (cell <= 0) return "0";
    std::memcpy(buf, "cell_", 5);
    return {buf, static_cast<std::size_t>(std::to_chars(buf + 5, buf + sizeof buf, cell).ptr - buf)};
}

constexpr std::size_t kMoleculeBatchRows = 65536;
constexpr std::size_t kCsvBufferBytes = std::size_t{1} << 20;

}  // namespace

/// The Arrow builders of one record batch.
struct MoleculeTableWriter::ParquetColumns {
    std::unique_ptr<ParquetFile> file;
    std::shared_ptr<arrow::Schema> schema;
    arrow::UInt64Builder transcript_id;
    arrow::StringBuilder cell, gene, ncv_color;
    arrow::DoubleBuilder x, y, z, confidence, assignment_confidence;
    arrow::Int32Builder cluster, prior, section;
    arrow::BooleanBuilder is_noise;
    std::int64_t rows = 0;
};

MoleculeTableWriter::MoleculeTableWriter(const std::string& path, OutputStyle style,
                                         const std::vector<std::string>& gene_names,
                                         const MoleculeTableColumns& columns)
    : path_(path), tmp_(path + ".tmp"), gene_names_(gene_names), columns_(columns) {
    std::error_code ec;
    std::filesystem::remove(tmp_, ec);
    const MoleculeTableColumns& c = columns_;
    if (style == OutputStyle::Parquet) {
        std::vector<std::shared_ptr<arrow::Field>> fields;
        if (c.transcript_id) fields.push_back(arrow::field("transcript_id", arrow::uint64()));
        fields.push_back(arrow::field("cell", arrow::utf8()));
        fields.push_back(arrow::field("gene", arrow::utf8()));
        fields.push_back(arrow::field("x", arrow::float64()));
        fields.push_back(arrow::field("y", arrow::float64()));
        if (c.z) fields.push_back(arrow::field("z", arrow::float64()));
        if (c.confidence) fields.push_back(arrow::field("confidence", arrow::float64()));
        if (c.cluster) fields.push_back(arrow::field("cluster", arrow::int32()));
        if (c.ncv_color) fields.push_back(arrow::field("ncv_color", arrow::utf8()));
        if (c.assignment_confidence) fields.push_back(arrow::field("assignment_confidence", arrow::float64()));
        if (c.prior) fields.push_back(arrow::field("prior_segmentation", arrow::int32()));
        if (c.section) fields.push_back(arrow::field("section", arrow::int32()));
        fields.push_back(arrow::field("is_noise", arrow::boolean()));
        parquet_ = std::make_unique<ParquetColumns>();
        parquet_->schema = arrow::schema(fields);
        parquet_->file = std::make_unique<ParquetFile>(tmp_, parquet_->schema);
        return;
    }
    csv_.open(tmp_, std::ios::binary);
    if (!csv_) throw std::runtime_error("Could not write '" + path_ + "': cannot open '" + tmp_ + "'");
    text_.reserve(kCsvBufferBytes + 4096);
    if (c.transcript_id) text_ += "transcript_id,";
    text_ += "cell,gene,x,y";
    if (c.z) text_ += ",z";
    if (c.confidence) text_ += ",confidence";
    if (c.cluster) text_ += ",cluster";
    if (c.ncv_color) text_ += ",ncv_color";
    if (c.assignment_confidence) text_ += ",assignment_confidence";
    if (c.prior) text_ += ",prior_segmentation";
    if (c.section) text_ += ",section";
    text_ += ",is_noise\n";
}

MoleculeTableWriter::~MoleculeTableWriter() {
    if (finished_) return;
    parquet_.reset();
    csv_.close();
    std::error_code ec;
    std::filesystem::remove(tmp_, ec);
}

void MoleculeTableWriter::add(const MoleculeTableRow& row) {
    const MoleculeTableColumns& c = columns_;
    char cell_buf[32], gene_buf[16];
    const std::string_view cell = cell_name_view(row.cell, cell_buf);
    const std::string_view gene = row.gene > 0 && row.gene <= static_cast<int>(gene_names_.size())
        ? std::string_view(gene_names_[static_cast<std::size_t>(row.gene - 1)])
        : std::string_view(gene_buf, static_cast<std::size_t>(
              std::to_chars(gene_buf, gene_buf + sizeof gene_buf, row.gene).ptr - gene_buf));
    if (!parquet_) {
        std::string& t = text_;
        if (c.transcript_id) {
            append_integer(t, row.transcript_id);
            t += ',';
        }
        t.append(cell);
        t += ',';
        t.append(gene);
        t += ',';
        append_number(t, row.x);
        t += ',';
        append_number(t, row.y);
        if (c.z) { t += ','; append_number(t, row.z); }
        if (c.confidence) { t += ','; append_number(t, row.confidence); }
        if (c.cluster) { t += ','; append_integer(t, row.cluster); }
        if (c.ncv_color) { t += ','; t += hex_color(row.ncv_color); }
        if (c.assignment_confidence) { t += ','; append_number(t, row.assignment_confidence); }
        if (c.prior) { t += ','; append_integer(t, row.prior); }
        if (c.section) { t += ','; append_integer(t, row.section); }
        t += row.cell == 0 ? ",true\n" : ",false\n";
        if (t.size() >= kCsvBufferBytes) flush();
        return;
    }
    ParquetColumns& p = *parquet_;
    if (c.transcript_id) arrow_check(p.transcript_id.Append(row.transcript_id), "Append transcript_id");
    arrow_check(p.cell.Append(cell), "Append cell");
    arrow_check(p.gene.Append(gene), "Append gene");
    arrow_check(p.x.Append(row.x), "Append x");
    arrow_check(p.y.Append(row.y), "Append y");
    if (c.z) arrow_check(p.z.Append(row.z), "Append z");
    if (c.confidence) arrow_check(p.confidence.Append(row.confidence), "Append confidence");
    if (c.cluster) arrow_check(p.cluster.Append(row.cluster), "Append cluster");
    if (c.ncv_color) arrow_check(p.ncv_color.Append(hex_color(row.ncv_color)), "Append ncv_color");
    if (c.assignment_confidence) {
        arrow_check(p.assignment_confidence.Append(row.assignment_confidence),
                    "Append assignment_confidence");
    }
    if (c.prior) arrow_check(p.prior.Append(row.prior), "Append prior_segmentation");
    if (c.section) arrow_check(p.section.Append(row.section), "Append section");
    arrow_check(p.is_noise.Append(row.cell == 0), "Append is_noise");
    if (static_cast<std::size_t>(++p.rows) >= kMoleculeBatchRows) flush();
}

void MoleculeTableWriter::flush() {
    if (!parquet_) {
        csv_.write(text_.data(), static_cast<std::streamsize>(text_.size()));
        text_.clear();
        if (!csv_) throw std::runtime_error("cannot write '" + tmp_ + "'");
        return;
    }
    ParquetColumns& p = *parquet_;
    if (p.rows == 0) return;
    const MoleculeTableColumns& c = columns_;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    auto add = [&](arrow::ArrayBuilder& builder) {
        arrays.push_back(arrow_unwrap(builder.Finish(), "Finish molecule column"));
    };
    if (c.transcript_id) add(p.transcript_id);
    add(p.cell);
    add(p.gene);
    add(p.x);
    add(p.y);
    if (c.z) add(p.z);
    if (c.confidence) add(p.confidence);
    if (c.cluster) add(p.cluster);
    if (c.ncv_color) add(p.ncv_color);
    if (c.assignment_confidence) add(p.assignment_confidence);
    if (c.prior) add(p.prior);
    if (c.section) add(p.section);
    add(p.is_noise);
    const auto batch = arrow::RecordBatch::Make(p.schema, p.rows, arrays);
    arrow_check(p.file->writer->WriteRecordBatch(*batch), "Write parquet table");
    p.rows = 0;
}

void MoleculeTableWriter::finish() {
    try {
        flush();
        if (parquet_) parquet_->file->close();
        else close_checked(csv_, tmp_);
        replace_file(tmp_, path_, /*sync=*/false);
    } catch (const std::exception& e) {
        // One message for every write failure of the table (the log names the
        // file the run could not write), and no half-written `.tmp` left.
        std::error_code ec;
        std::filesystem::remove(tmp_, ec);
        throw std::runtime_error("Could not write '" + path_ + "': " + e.what());
    }
    finished_ = true;
}

void save_molecule_table(const MoleculeData& data, const std::vector<int>& assignment,
                         const std::vector<std::string>& gene_names, OutputStyle style,
                         const std::string& path, const std::vector<std::uint32_t>* ncv_color,
                         const std::vector<double>* assignment_confidence,
                         const std::vector<int>* cluster) {
    const std::size_t n = static_cast<std::size_t>(data.n_molecules());
    MoleculeTableColumns c;
    c.transcript_id = data.source_transcript_id.size() == n;
    c.z = data.is_3d();
    c.confidence = !data.confidence.empty();
    c.cluster = cluster && !cluster->empty();
    c.ncv_color = ncv_color && !ncv_color->empty();
    c.assignment_confidence = assignment_confidence && !assignment_confidence->empty();
    // The prior label every molecule was loaded with, as the segmentation used
    // it (0 = no prior label).
    c.prior = !data.prior_segmentation.empty() && data.prior_segmentation.size() == n;
    MoleculeTableWriter writer(path, style, gene_names, c);
    MoleculeTableRow row;
    for (std::size_t i = 0; i < n; ++i) {
        if (c.transcript_id) row.transcript_id = data.source_transcript_id[i];
        row.cell = assignment[i];
        row.gene = data.gene[i];
        row.x = data.x[i];
        row.y = data.y[i];
        if (c.z) row.z = data.z[i];
        if (c.confidence) row.confidence = data.confidence[i];
        if (c.cluster) row.cluster = (*cluster)[i];
        if (c.ncv_color) row.ncv_color = (*ncv_color)[i];
        if (c.assignment_confidence) row.assignment_confidence = (*assignment_confidence)[i];
        if (c.prior) row.prior = data.prior_segmentation[i];
        writer.add(row);
    }
    writer.finish();
}

// ============================================================================
// The cell-stats table: one writer, from the run's matrix or a piece's cells
// ============================================================================

CellStatsMatrixRows::CellStatsMatrixRows(const Eigen::MatrixXd& stats,
                                         const std::vector<std::string>& names,
                                         const std::vector<std::string>* qc_flags)
    : stats_(stats), names_(names), qc_flags_(qc_flags) {}

bool CellStatsMatrixRows::next(std::vector<CellStatsTableRow>* rows, std::size_t max_rows) {
    rows->clear();
    while (row_ < stats_.rows() && rows->size() < max_rows) {
        CellStatsTableRow row;
        const std::size_t r = static_cast<std::size_t>(row_);
        row.name = r < names_.size() ? names_[r] : cell_name(row_ + 1);
        row.values.resize(static_cast<std::size_t>(stats_.cols()));
        for (Eigen::Index c = 0; c < stats_.cols(); ++c) row.values[static_cast<std::size_t>(c)] = stats_(row_, c);
        if (qc_flags_ != nullptr && r < qc_flags_->size()) row.qc_flags = (*qc_flags_)[r];
        rows->push_back(std::move(row));
        ++row_;
    }
    return !rows->empty();
}

void save_cell_stats_rows(CellStatsRowSource& rows, const std::vector<std::string>& col_names,
                          OutputStyle style, const std::string& path, bool with_section) {
    constexpr std::size_t kBatchRows = 65536;
    write_file_atomically(path, [&](const std::string& tmp) {
        if (style != OutputStyle::Parquet) {
            std::ofstream f(tmp);
            if (!f) throw std::runtime_error("save_cell_stats: cannot open " + tmp);
            f << "cell";
            for (const auto& c : col_names) f << ',' << c;
            f << ",qc_flags";
            if (with_section) f << ",section";
            f << '\n';
            std::vector<CellStatsTableRow> block;
            while (rows.next(&block, kBatchRows)) {
                for (const auto& row : block) {
                    f << row.name;
                    for (double v : row.values) f << ',' << v;
                    f << ',' << row.qc_flags;
                    if (with_section) f << ',' << row.section;
                    f << '\n';
                }
            }
            close_checked(f, tmp);
            return;
        }
        std::vector<std::shared_ptr<arrow::Field>> fields;
        fields.push_back(arrow::field("cell", arrow::utf8()));
        for (const auto& name : col_names) fields.push_back(arrow::field(name, arrow::float64()));
        fields.push_back(arrow::field("qc_flags", arrow::utf8()));
        if (with_section) fields.push_back(arrow::field("section", arrow::int32()));
        const auto schema = std::make_shared<arrow::Schema>(fields);
        ParquetFile file(tmp, schema);
        std::vector<CellStatsTableRow> block;
        while (rows.next(&block, kBatchRows)) {
            std::vector<std::string> names;
            std::vector<std::string> flags;
            std::vector<std::int32_t> sections;
            std::vector<std::vector<double>> columns(col_names.size());
            names.reserve(block.size());
            flags.reserve(block.size());
            if (with_section) sections.reserve(block.size());
            for (std::size_t c = 0; c < col_names.size(); ++c) {
                columns[c].reserve(block.size());
            }
            for (const auto& row : block) {
                if (row.values.size() != col_names.size()) {
                    throw std::runtime_error("cell stats: a row has " +
                                             std::to_string(row.values.size()) + " values for " +
                                             std::to_string(col_names.size()) + " columns");
                }
                names.push_back(row.name);
                flags.push_back(row.qc_flags);
                if (with_section) sections.push_back(row.section);
                for (std::size_t c = 0; c < col_names.size(); ++c) {
                    columns[c].push_back(row.values[c]);
                }
            }
            std::vector<std::shared_ptr<arrow::Array>> arrays;
            arrays.push_back(build_array<arrow::StringBuilder>(names));
            for (auto& column : columns) arrays.push_back(build_array<arrow::DoubleBuilder>(column));
            arrays.push_back(build_array<arrow::StringBuilder>(flags));
            if (with_section) arrays.push_back(build_array<arrow::Int32Builder>(sections));
            const auto batch = arrow::RecordBatch::Make(
                schema, static_cast<std::int64_t>(block.size()), arrays);
            arrow_check(file.writer->WriteRecordBatch(*batch), "Write parquet table");
        }
        file.close();
    });
}

// ============================================================================
// save_polygons_geojson
// ============================================================================

std::string geojson_head(PolygonFormat format) {
    return format == PolygonFormat::FeatureCollection ? "{\"features\":[" : "{\"geometries\":[";
}

std::string geojson_tail(PolygonFormat format) {
    return format == PolygonFormat::FeatureCollection ? "],\"type\":\"FeatureCollection\"}"
                                                     : "],\"type\":\"GeometryCollection\"}";
}

void save_polygons_geojson(const PolygonCollection& polygons,
                            const std::string& path, PolygonFormat fmt) {
    if (fmt == PolygonFormat::None || polygons.empty()) return;

    // The file is written polygon by polygon: the tree of a whole-slide
    // collection (about 100 B per vertex) never exists.
    write_file_atomically(path, [&](const std::string& tmp) {
        std::ofstream out(tmp, std::ios::binary);
        if (!out) throw std::runtime_error("save_polygons_geojson: cannot write '" + tmp + "'");
        out << geojson_head(fmt);
        bool first = true;
        write_geojson_members(out, polygons, fmt, &first);
        out << geojson_tail(fmt);
        close_checked(out, tmp);
    });
}

void save_polygons_geoparquet(const PolygonCollection& polygons,
                              const std::string& path,
                              const std::string& geometry_name) {
    std::vector<GeoPolygonRef> rows;
    rows.reserve(polygons.size());
    for (const auto& entry : polygons) rows.push_back({entry.cell, nullptr, &entry.polygon});
    write_geoparquet_polygons(path, geometry_name, rows);
}

void save_polygon_stack_geojson(const PolygonStack& polygons,
                                const OutputPaths& out_paths, PolygonFormat fmt) {
    if (fmt == PolygonFormat::None || polygons.empty()) return;

    // The 2D collection goes to its own file; each z layer is one collection
    // of the 3D object, written in key order like nlohmann writes them.
    std::map<std::string, const PolygonCollection*> layers;
    for (const auto& [layer_name, poly] : polygons) {
        if (layer_name == "2d") save_polygons_geojson(poly, out_paths.polygons_2d, fmt);
        else layers[layer_name] = &poly;
    }
    if (layers.empty()) return;

    write_file_atomically(out_paths.polygons_3d, [&](const std::string& tmp) {
        std::ofstream out(tmp, std::ios::binary);
        if (!out) throw std::runtime_error("save_polygon_stack_geojson: cannot write '" + tmp + "'");
        out << '{';
        bool first_layer = true;
        for (const auto& [layer, collection] : layers) {
            out << (first_layer ? "" : ",") << nlohmann::json(layer).dump() << ':' << geojson_head(fmt);
            bool first = true;
            write_geojson_members(out, *collection, fmt, &first);
            out << geojson_tail(fmt);
            first_layer = false;
        }
        out << '}';
        close_checked(out, tmp);
    });
}

void save_polygon_stack_geoparquet(const PolygonStack& polygons,
                                   const OutputPaths& out_paths,
                                   const std::string& geometry_name) {
    if (polygons.empty()) return;

    const PolygonCollection* combined_2d = nullptr;
    std::vector<GeoPolygonRef> rows;
    for (const auto& layer : polygons) {
        if (layer.first == "2d") {
            combined_2d = &layer.second;
            continue;
        }
        for (const auto& entry : layer.second) {
            rows.push_back({entry.cell, &layer.first, &entry.polygon});
        }
    }

    if (combined_2d && !combined_2d->empty()) {
        save_polygons_geoparquet(*combined_2d, out_paths.polygons_2d, geometry_name);
    }
    write_geoparquet_polygons(out_paths.polygons_3d, geometry_name, rows);
}

} // namespace baysor
