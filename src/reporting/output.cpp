#include "baysor/reporting/output.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/checkpoint_io.h"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <hdf5.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace baysor {

namespace {

template<class T>
T arrow_unwrap(arrow::Result<T>&& result, const char* ctx) {
    if (!result.ok()) {
        throw std::runtime_error(std::string(ctx) + ": " + result.status().ToString());
    }
    return std::move(*result);
}

void arrow_check(const arrow::Status& status, const char* ctx) {
    if (!status.ok()) {
        throw std::runtime_error(std::string(ctx) + ": " + status.ToString());
    }
}

std::vector<std::array<double, 2>> polygon_vertices(const Eigen::MatrixXd& poly) {
    std::vector<std::array<double, 2>> vertices;
    if (poly.rows() == 2) {
        vertices.reserve(static_cast<size_t>(poly.cols()));
        for (int j = 0; j < poly.cols(); ++j) {
            vertices.push_back({poly(0, j), poly(1, j)});
        }
    } else if (poly.cols() == 2) {
        vertices.reserve(static_cast<size_t>(poly.rows()));
        for (int i = 0; i < poly.rows(); ++i) {
            vertices.push_back({poly(i, 0), poly(i, 1)});
        }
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

// Integer cell id for the `GeometryCollectionLegacy` format: Baysor v0.7.1
// named cells `C<run_id>-<n>` and kept the part after the first dash; the C++
// line names them `cell_<n>`.
int legacy_polygon_cell_id(const std::string& cell_name) {
    std::string digits = cell_name;
    if (digits.rfind("cell_", 0) == 0) digits.erase(0, 5);
    if (const auto dash = digits.find('-'); dash != std::string::npos) digits.erase(0, dash + 1);
    try {
        std::size_t consumed = 0;
        const int id = std::stoi(digits, &consumed);
        if (consumed == digits.size()) return id;
    } catch (const std::exception&) {}
    throw std::runtime_error("GeometryCollectionLegacy requires integer cell ids, got: " + cell_name);
}

std::shared_ptr<arrow::Table> make_table(
    const std::vector<std::shared_ptr<arrow::Field>>& fields,
    const std::vector<std::shared_ptr<arrow::Array>>& arrays,
    std::shared_ptr<arrow::KeyValueMetadata> metadata = nullptr
) {
    auto schema = std::make_shared<arrow::Schema>(fields, metadata);
    return arrow::Table::Make(schema, arrays);
}

void write_parquet_table(const std::shared_ptr<arrow::Table>& table, const std::string& final_path) {
    write_file_atomically(final_path, [&](const std::string& path) {
    auto sink = arrow_unwrap(arrow::io::FileOutputStream::Open(path), "Open parquet output");
    auto writer = arrow_unwrap(
        parquet::arrow::FileWriter::Open(*table->schema(), arrow::default_memory_pool(), sink),
        "Open parquet writer");
    if (table->schema()->metadata()) {
        arrow_check(writer->AddKeyValueMetadata(table->schema()->metadata()),
                    "Attach parquet metadata");
    }
    arrow_check(writer->WriteTable(*table, std::max<int64_t>(1, std::min<int64_t>(table->num_rows(), 65536))),
                "Write parquet table");
    arrow_check(writer->Close(), "Close parquet writer");
    arrow_check(sink->Close(), "Close parquet output");
    });
}

std::shared_ptr<arrow::Array> build_string_array(const std::vector<std::string>& values) {
    arrow::StringBuilder builder;
    arrow_check(builder.Reserve(static_cast<int64_t>(values.size())), "Reserve string builder");
    for (const auto& v : values) arrow_check(builder.Append(v), "Append string");
    return arrow_unwrap(builder.Finish(), "Finish string array");
}

std::shared_ptr<arrow::Array> build_double_array(const std::vector<double>& values) {
    arrow::DoubleBuilder builder;
    arrow_check(builder.Reserve(static_cast<int64_t>(values.size())), "Reserve double builder");
    for (double v : values) arrow_check(builder.Append(v), "Append double");
    return arrow_unwrap(builder.Finish(), "Finish double array");
}

std::shared_ptr<arrow::Array> build_int32_array(const std::vector<int>& values) {
    arrow::Int32Builder builder;
    arrow_check(builder.Reserve(static_cast<int64_t>(values.size())), "Reserve int32 builder");
    for (int v : values) arrow_check(builder.Append(v), "Append int32");
    return arrow_unwrap(builder.Finish(), "Finish int32 array");
}

std::shared_ptr<arrow::Array> build_bool_array(const std::vector<bool>& values) {
    arrow::BooleanBuilder builder;
    arrow_check(builder.Reserve(static_cast<int64_t>(values.size())), "Reserve bool builder");
    for (bool v : values) arrow_check(builder.Append(v), "Append bool");
    return arrow_unwrap(builder.Finish(), "Finish bool array");
}

std::shared_ptr<arrow::Array> build_binary_array(const std::vector<std::string>& values) {
    arrow::BinaryBuilder builder;
    arrow_check(builder.Reserve(static_cast<int64_t>(values.size())), "Reserve binary builder");
    for (const auto& v : values) {
        arrow_check(builder.Append(reinterpret_cast<const std::uint8_t*>(v.data()),
                                   static_cast<int32_t>(v.size())), "Append binary");
    }
    return arrow_unwrap(builder.Finish(), "Finish binary array");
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

static nlohmann::json polygons_to_geojson_json(
    const PolygonCollection& polygons,
    PolygonFormat format
) {
    nlohmann::json out;

    const bool is_feature = (format == PolygonFormat::FeatureCollection);
    const bool is_legacy = (format == PolygonFormat::GeometryCollectionLegacy);
    if (is_feature) {
        out["type"] = "FeatureCollection";
        out["features"] = nlohmann::json::array();
    } else {
        out["type"] = "GeometryCollection";
        out["geometries"] = nlohmann::json::array();
    }

    for (const auto& [cell_name, poly] : polygons) {
        const int nv = (poly.cols() > 0) ? static_cast<int>(poly.cols()) : 0;
        if (is_feature && nv < 3) {
            continue;
        }

        nlohmann::json ring = nlohmann::json::array();
        for (int j = 0; j < nv; ++j) {
            ring.push_back({poly(0, j), poly(1, j)});
        }
        if (nv > 0) {
            const bool already_closed =
                (std::abs(poly(0, nv - 1) - poly(0, 0)) < 1e-9) &&
                (std::abs(poly(1, nv - 1) - poly(1, 0)) < 1e-9);
            if (!already_closed) {
                ring.push_back({poly(0, 0), poly(1, 0)});
            }
        }

        nlohmann::json geom = {
            {"type", "Polygon"},
            {"coordinates", nlohmann::json::array({ring})}
        };

        if (is_feature) {
            out["features"].push_back({
                {"type", "Feature"},
                {"id", cell_name},
                {"geometry", geom},
                {"properties", {
                    {"cell", cell_name}
                }}
            });
        } else {
            nlohmann::json cell = is_legacy ? nlohmann::json(legacy_polygon_cell_id(cell_name))
                                            : nlohmann::json(cell_name);
            out["geometries"].push_back({
                {"type", "Polygon"},
                {"coordinates", nlohmann::json::array({ring})},
                {"cell", cell}
            });
        }
    }

    return out;
}

// ============================================================================
// save_matrix_to_loom  —  C API implementation (avoids C++ ABI issues)
// ============================================================================
//
// Loom spec: https://linnarssonlab.org/loompy/format/index.html
//
// Layout produced (mirrors Julia's save_matrix_to_loom):
//   /matrix            float32  n_genes × n_cells  (chunked, shuffle+deflate)
//   /row_attrs/Name    variable-length UTF-8 strings  [n_genes]
//   /col_attrs/Name    variable-length UTF-8 strings  [n_cells]
//   /col_attrs/CellID  float64  [n_cells]   (1-based indices)
//   /col_attrs/<key>   float64[] or vlen-string[] per extra attribute
//   /attrs/LOOM_SPEC_VERSION  "3.0.0"

// RAII wrappers so we don't leak handles on exceptions.
struct HidGuard {
    hid_t id;
    explicit HidGuard(hid_t h) : id(h) {}
    ~HidGuard() { if (id >= 0) H5Idec_ref(id); }
    operator hid_t() const { return id; }
};

static void check(hid_t id, const char* ctx) {
    if (id < 0) throw std::runtime_error(std::string("HDF5 error: ") + ctx);
}
static void check(herr_t err, const char* ctx) {
    if (err < 0) throw std::runtime_error(std::string("HDF5 error: ") + ctx);
}

// Write a 1-D array of variable-length UTF-8 strings.
static void write_vlen_strings(hid_t grp, const char* name,
                                const std::vector<std::string>& strs) {
    hid_t stype = H5Tcopy(H5T_C_S1);
    H5Tset_size(stype, H5T_VARIABLE);
    H5Tset_cset(stype, H5T_CSET_UTF8);

    hsize_t dim = strs.size();
    hid_t space = H5Screate_simple(1, &dim, nullptr);
    hid_t ds = H5Dcreate2(grp, name, stype, space,
                           H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(ds, name);

    std::vector<const char*> ptrs(strs.size());
    for (size_t i = 0; i < strs.size(); ++i) ptrs[i] = strs[i].c_str();
    check(H5Dwrite(ds, stype, H5S_ALL, H5S_ALL, H5P_DEFAULT, ptrs.data()), name);

    H5Dclose(ds);
    H5Sclose(space);
    H5Tclose(stype);
}

// Write a 1-D array of float64.
static void write_doubles(hid_t grp, const char* name,
                           const std::vector<double>& vals) {
    hsize_t dim = vals.size();
    hid_t space = H5Screate_simple(1, &dim, nullptr);
    hid_t ds = H5Dcreate2(grp, name, H5T_NATIVE_DOUBLE, space,
                           H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(ds, name);
    check(H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals.data()), name);
    H5Dclose(ds);
    H5Sclose(space);
}

// Write a cells x genes matrix as a Loom genes x cells float32 dataset
// (chunked, shuffle + deflate-3). The non-zero count has no limit: HDF5
// dimensions are 64-bit and the writer streams cell blocks.
template<class StorageIndex>
static void write_loom_matrix(hid_t loc, const char* name,
                              const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix) {
    const std::int64_t n_cells = static_cast<std::int64_t>(matrix.rows());
    const int n_genes = static_cast<int>(matrix.cols());
    {
        hsize_t dims[2]  = { static_cast<hsize_t>(n_genes),
                             static_cast<hsize_t>(n_cells) };
        constexpr int cell_block = 128;
        hsize_t chunk[2] = { static_cast<hsize_t>(std::min(n_genes, 256)),
                             static_cast<hsize_t>(std::min<std::int64_t>(n_cells, cell_block)) };

        hid_t space  = H5Screate_simple(2, dims, nullptr);
        hid_t plist  = H5Pcreate(H5P_DATASET_CREATE);
        H5Pset_chunk(plist, 2, chunk);
        H5Pset_shuffle(plist);
        H5Pset_deflate(plist, 3);

        hid_t ds = H5Dcreate2(loc, name, H5T_NATIVE_FLOAT, space,
                               H5P_DEFAULT, plist, H5P_DEFAULT);
        check(ds, (std::string("create ") + name).c_str());

        // Write Loom rows as genes. The input matrix stays cells x genes to
        // match the other count-matrix writers.
        std::vector<float> block_buf(static_cast<size_t>(n_genes) * static_cast<size_t>(cell_block), 0.0f);
        hsize_t block_offset[2] = {0, 0};

        for (std::int64_t block_start = 0; block_start < n_cells; block_start += cell_block) {
            int n_block_cols = static_cast<int>(std::min<std::int64_t>(cell_block, n_cells - block_start));
            std::fill(block_buf.begin(), block_buf.begin() + static_cast<size_t>(n_genes) * static_cast<size_t>(n_block_cols), 0.0f);
            for (int local_col = 0; local_col < n_block_cols; ++local_col) {
                std::int64_t cell = block_start + local_col;
                for (typename Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>::InnerIterator it(matrix, cell); it; ++it) {
                    // gene IDs are 32-bit by design (a panel has far fewer than 2^31 genes)
                    const int gene = static_cast<int>(it.col());
                    block_buf[static_cast<size_t>(gene) * static_cast<size_t>(n_block_cols) + static_cast<size_t>(local_col)] = it.value();
                }
            }

            hsize_t block_dims[2] = {
                static_cast<hsize_t>(n_genes),
                static_cast<hsize_t>(n_block_cols)
            };
            block_offset[1] = static_cast<hsize_t>(block_start);

            hid_t file_space = H5Dget_space(ds);
            H5Sselect_hyperslab(file_space, H5S_SELECT_SET,
                                block_offset, nullptr, block_dims, nullptr);
            hid_t mem_space = H5Screate_simple(2, block_dims, nullptr);
            check(H5Dwrite(ds, H5T_NATIVE_FLOAT, mem_space, file_space, H5P_DEFAULT,
                           block_buf.data()), name);
            H5Sclose(mem_space);
            H5Sclose(file_space);
        }

        H5Dclose(ds);
        H5Pclose(plist);
        H5Sclose(space);
    }

}

template<class StorageIndex>
static void write_loom_file(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,  // n_cells × n_genes
    const std::vector<std::string>& gene_names,
    const std::vector<std::string>& cell_names,
    const std::string& path,
    const LoomColAttrs& col_attrs,
    const LoomLayersT<StorageIndex>& layers
) {
    int n_cells = static_cast<int>(matrix.rows());
    int n_genes = static_cast<int>(matrix.cols());

    if (static_cast<int>(gene_names.size()) != n_genes)
        throw std::runtime_error("save_matrix_to_loom: gene_names length mismatch");
    if (static_cast<int>(cell_names.size()) != n_cells)
        throw std::runtime_error("save_matrix_to_loom: cell_names length mismatch");
    for (const auto& [key, val] : col_attrs) {
        size_t attr_len = std::holds_alternative<std::vector<std::string>>(val)
            ? std::get<std::vector<std::string>>(val).size()
            : std::get<std::vector<double>>(val).size();
        if (attr_len != static_cast<size_t>(n_cells)) {
            throw std::runtime_error("save_matrix_to_loom: col_attrs '" + key + "' length mismatch");
        }
    }

    // Open file
    hid_t fid = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    check(fid, "H5Fcreate");

    // ---- /matrix (float32, chunked, shuffle + deflate-3) ----
    write_loom_matrix(fid, "matrix", matrix);

    // ---- /attrs ----
    {
        hid_t grp = H5Gcreate2(fid, "attrs", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(grp, "create /attrs");
        write_vlen_strings(grp, "LOOM_SPEC_VERSION", {"3.0.0"});
        H5Gclose(grp);
    }

    // ---- /row_attrs ----
    {
        hid_t grp = H5Gcreate2(fid, "row_attrs", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(grp, "create /row_attrs");
        write_vlen_strings(grp, "Name", gene_names);
        H5Gclose(grp);
    }

    // ---- /col_attrs ----
    {
        hid_t grp = H5Gcreate2(fid, "col_attrs", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(grp, "create /col_attrs");

        write_vlen_strings(grp, "Name", cell_names);

        std::vector<double> cell_ids(n_cells);
        for (int i = 0; i < n_cells; ++i) cell_ids[i] = i + 1.0;
        write_doubles(grp, "CellID", cell_ids);

        for (const auto& [key, val] : col_attrs) {
            if (std::holds_alternative<std::vector<std::string>>(val)) {
                write_vlen_strings(grp, key.c_str(),
                                   std::get<std::vector<std::string>>(val));
            } else {
                write_doubles(grp, key.c_str(),
                              std::get<std::vector<double>>(val));
            }
        }

        H5Gclose(grp);
    }

    // ---- /layers (only when there are extra layers) ----
    if (!layers.empty()) {
        hid_t grp = H5Gcreate2(fid, "layers", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(grp, "create /layers");
        for (const auto& [name, layer] : layers) {
            if (layer->rows() != n_cells || layer->cols() != n_genes)
                throw std::runtime_error("save_matrix_to_loom: layer '" + name + "' shape mismatch");
            write_loom_matrix(grp, name.c_str(), *layer);
        }
        H5Gclose(grp);
    }

    check(H5Fclose(fid), "H5Fclose (flushing the file)");
}

template<class StorageIndex>
void save_matrix_to_loom(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
    const std::vector<std::string>& gene_names,
    const std::vector<std::string>& cell_names,
    const std::string& path,
    const LoomColAttrs& col_attrs,
    const LoomLayersT<StorageIndex>& layers
) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_loom_file(matrix, gene_names, cell_names, tmp, col_attrs, layers);
    });
}

template void save_matrix_to_loom<int>(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, int>&, const std::vector<std::string>&,
    const std::vector<std::string>&, const std::string&, const LoomColAttrs&,
    const LoomLayersT<int>&);
template void save_matrix_to_loom<std::int64_t>(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, std::int64_t>&,
    const std::vector<std::string>&, const std::vector<std::string>&, const std::string&,
    const LoomColAttrs&, const LoomLayersT<std::int64_t>&);

void save_matrix_to_loom(
    const Eigen::SparseMatrix<float>& matrix,
    const std::vector<std::string>& gene_names,
    const std::vector<std::string>& cell_names,
    const std::string& path,
    const LoomColAttrs& col_attrs
) {
    Eigen::SparseMatrix<float, Eigen::RowMajor> row_major(matrix);
    save_matrix_to_loom(row_major, gene_names, cell_names, path, col_attrs);
}


// ============================================================================
// Streaming count-matrix writers (rows from a block-wise merge)
// ============================================================================

namespace {

namespace fs = std::filesystem;

void check_row(const CountMatrixRow& row, std::int32_t last_cell, int n_genes) {
    if (row.cell <= last_cell) {
        throw std::runtime_error("streaming count matrix: rows are not in cell order");
    }
    for (std::size_t i = 0; i < row.genes.size(); ++i) {
        if (row.genes[i] < 0 || row.genes[i] >= n_genes) {
            throw std::runtime_error("streaming count matrix: a gene id is out of range");
        }
        if (i > 0 && row.genes[i] <= row.genes[i - 1]) {
            throw std::runtime_error("streaming count matrix: the genes of a row are not ascending");
        }
    }
}

void write_loom_matrix_rows(hid_t loc, const char* name, CountMatrixRowSource& rows,
                            std::int64_t n_cells, int n_genes) {
    hsize_t dims[2] = {static_cast<hsize_t>(n_genes), static_cast<hsize_t>(n_cells)};
    constexpr int cell_block = 128;
    hsize_t chunk[2] = {static_cast<hsize_t>(std::min(n_genes, 256)),
                        static_cast<hsize_t>(std::min<std::int64_t>(n_cells, cell_block))};

    hid_t space = H5Screate_simple(2, dims, nullptr);
    hid_t plist = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(plist, 2, chunk);
    H5Pset_shuffle(plist);
    H5Pset_deflate(plist, 3);
    hid_t ds = H5Dcreate2(loc, name, H5T_NATIVE_FLOAT, space, H5P_DEFAULT, plist, H5P_DEFAULT);
    check(ds, (std::string("create ") + name).c_str());

    std::vector<float> block_buf(
        static_cast<std::size_t>(n_genes) * static_cast<std::size_t>(cell_block), 0.0f);
    bool have = n_cells > 0 && rows.next();
    std::int32_t last_cell = 0;
    for (std::int64_t block_start = 0; block_start < n_cells; block_start += cell_block) {
        const int n_block = static_cast<int>(
            std::min<std::int64_t>(cell_block, n_cells - block_start));
        std::fill(block_buf.begin(),
                  block_buf.begin() + static_cast<std::size_t>(n_genes) *
                                          static_cast<std::size_t>(n_block),
                  0.0f);
        while (have) {
            const CountMatrixRow& row = rows.row();
            check_row(row, last_cell, n_genes);
            if (row.cell > block_start + n_block) break;
            if (row.cell <= block_start) {
                throw std::runtime_error("streaming count matrix: a cell is out of range");
            }
            const int local = static_cast<int>(row.cell - 1 - block_start);
            for (std::size_t i = 0; i < row.genes.size(); ++i) {
                block_buf[static_cast<std::size_t>(row.genes[i]) *
                              static_cast<std::size_t>(n_block) +
                          static_cast<std::size_t>(local)] = row.values[i];
            }
            last_cell = row.cell;
            have = rows.next();
        }
        hsize_t block_dims[2] = {static_cast<hsize_t>(n_genes),
                                 static_cast<hsize_t>(n_block)};
        hsize_t block_offset[2] = {0, static_cast<hsize_t>(block_start)};
        hid_t file_space = H5Dget_space(ds);
        H5Sselect_hyperslab(file_space, H5S_SELECT_SET, block_offset, nullptr,
                            block_dims, nullptr);
        hid_t mem_space = H5Screate_simple(2, block_dims, nullptr);
        check(H5Dwrite(ds, H5T_NATIVE_FLOAT, mem_space, file_space, H5P_DEFAULT,
                       block_buf.data()), name);
        H5Sclose(mem_space);
        H5Sclose(file_space);
    }
    if (have) throw std::runtime_error("streaming count matrix: a cell is out of range");
    H5Dclose(ds);
    H5Pclose(plist);
    H5Sclose(space);
}

void write_loom_file_rows(CountMatrixRowSource& matrix, CountMatrixRowSource* expected,
                          std::int64_t n_cells, int n_genes,
                          const std::vector<std::string>& gene_names,
                          const std::vector<std::string>& cell_names,
                          const std::string& path, const LoomColAttrs& col_attrs) {
    if (static_cast<int>(gene_names.size()) != n_genes)
        throw std::runtime_error("save_matrix_to_loom: gene_names length mismatch");
    if (static_cast<std::int64_t>(cell_names.size()) != n_cells)
        throw std::runtime_error("save_matrix_to_loom: cell_names length mismatch");
    for (const auto& [key, val] : col_attrs) {
        const std::size_t attr_len = std::holds_alternative<std::vector<std::string>>(val)
            ? std::get<std::vector<std::string>>(val).size()
            : std::get<std::vector<double>>(val).size();
        if (attr_len != static_cast<std::size_t>(n_cells)) {
            throw std::runtime_error("save_matrix_to_loom: col_attrs '" + key +
                                     "' length mismatch");
        }
    }

    hid_t fid = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    check(fid, "H5Fcreate");
    write_loom_matrix_rows(fid, "matrix", matrix, n_cells, n_genes);
    {
        hid_t grp = H5Gcreate2(fid, "attrs", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(grp, "create /attrs");
        write_vlen_strings(grp, "LOOM_SPEC_VERSION", {"3.0.0"});
        H5Gclose(grp);
    }
    {
        hid_t grp = H5Gcreate2(fid, "row_attrs", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(grp, "create /row_attrs");
        write_vlen_strings(grp, "Name", gene_names);
        H5Gclose(grp);
    }
    {
        hid_t grp = H5Gcreate2(fid, "col_attrs", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(grp, "create /col_attrs");
        write_vlen_strings(grp, "Name", cell_names);
        std::vector<double> cell_ids(static_cast<std::size_t>(n_cells));
        for (std::int64_t i = 0; i < n_cells; ++i) cell_ids[static_cast<std::size_t>(i)] = i + 1.0;
        write_doubles(grp, "CellID", cell_ids);
        for (const auto& [key, val] : col_attrs) {
            if (std::holds_alternative<std::vector<std::string>>(val)) {
                write_vlen_strings(grp, key.c_str(), std::get<std::vector<std::string>>(val));
            } else {
                write_doubles(grp, key.c_str(), std::get<std::vector<double>>(val));
            }
        }
        H5Gclose(grp);
    }
    if (expected) {
        hid_t grp = H5Gcreate2(fid, "layers", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(grp, "create /layers");
        write_loom_matrix_rows(grp, "expected", *expected, n_cells, n_genes);
        H5Gclose(grp);
    }
    check(H5Fclose(fid), "H5Fclose (flushing the file)");
}

void write_10x_dataset(hid_t grp, const char* name, hid_t type, hsize_t n) {
    hid_t space = H5Screate_simple(1, &n, nullptr);
    hid_t ds = H5Dcreate2(grp, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(ds, name);
    H5Sclose(space);
    H5Dclose(ds);
}

void write_10x_h5_rows(CountMatrixRowSource& rows, std::int64_t nnz, std::int64_t n_cells,
                       int n_genes, const std::vector<std::string>& gene_names,
                       const std::vector<std::string>& cell_names, const std::string& path,
                       bool integer_values) {
    if (static_cast<int>(gene_names.size()) != n_genes)
        throw std::runtime_error("save_matrix_to_10x_h5: gene_names length mismatch");
    if (static_cast<std::int64_t>(cell_names.size()) != n_cells)
        throw std::runtime_error("save_matrix_to_10x_h5: cell_names length mismatch");

    hid_t fid = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    check(fid, "H5Fcreate 10x h5");
    hid_t matrix_grp = H5Gcreate2(fid, "matrix", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(matrix_grp, "create /matrix");
    hid_t features_grp = H5Gcreate2(matrix_grp, "features", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(features_grp, "create /matrix/features");
    write_vlen_strings(matrix_grp, "barcodes", cell_names);
    write_vlen_strings(features_grp, "id", gene_names);
    write_vlen_strings(features_grp, "name", gene_names);
    write_vlen_strings(features_grp, "feature_type",
                       std::vector<std::string>(gene_names.size(), "Gene Expression"));
    write_vlen_strings(features_grp, "genome", std::vector<std::string>(gene_names.size(), ""));
    H5Gclose(features_grp);

    // The 10x layout is genes x cells, cells outer: one data/indices entry per
    // non-zero in cell order and an indptr over cells. Both datasets are
    // written through fixed-size blocks, so no array grows with the piece.
    const hsize_t nnz_dim = static_cast<hsize_t>(nnz);
    const hid_t data_type = integer_values ? H5T_NATIVE_INT32 : H5T_NATIVE_FLOAT;
    write_10x_dataset(matrix_grp, "data", data_type, nnz_dim);
    write_10x_dataset(matrix_grp, "indices", H5T_NATIVE_INT32, nnz_dim);
    const hsize_t indptr_dim = static_cast<hsize_t>(n_cells) + 1;
    write_10x_dataset(matrix_grp, "indptr", H5T_NATIVE_INT64, indptr_dim);
    const hsize_t shape_dim = 2;
    hid_t shape_space = H5Screate_simple(1, &shape_dim, nullptr);
    hid_t shape_ds = H5Dcreate2(matrix_grp, "shape", H5T_NATIVE_INT64, shape_space,
                                H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(shape_ds, "shape");
    const std::int64_t shape[2] = {static_cast<std::int64_t>(n_genes), n_cells};
    check(H5Dwrite(shape_ds, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, shape), "shape");
    H5Dclose(shape_ds);
    H5Sclose(shape_space);

    hid_t data_ds = H5Dopen2(matrix_grp, "data", H5P_DEFAULT);
    hid_t index_ds = H5Dopen2(matrix_grp, "indices", H5P_DEFAULT);
    hid_t indptr_ds = H5Dopen2(matrix_grp, "indptr", H5P_DEFAULT);

    constexpr std::size_t kFlush = 1 << 16;
    std::vector<std::int32_t> data_int;
    std::vector<float> data_float;
    std::vector<std::int32_t> indices;
    std::vector<std::int64_t> indptr;
    data_int.reserve(kFlush);
    data_float.reserve(kFlush);
    indices.reserve(kFlush);
    indptr.reserve(kFlush);
    std::int64_t data_written = 0;
    std::int64_t indptr_written = 0;
    std::int64_t nnz_written = 0;

    auto flush_entries = [&]() {
        if (indices.empty()) return;
        const hsize_t n = static_cast<hsize_t>(indices.size());
        const hsize_t offset = static_cast<hsize_t>(data_written);
        hid_t file_space = H5Dget_space(data_ds);
        H5Sselect_hyperslab(file_space, H5S_SELECT_SET, &offset, nullptr, &n, nullptr);
        hid_t mem_space = H5Screate_simple(1, &n, nullptr);
        if (integer_values) {
            check(H5Dwrite(data_ds, H5T_NATIVE_INT32, mem_space, file_space, H5P_DEFAULT,
                           data_int.data()), "data");
        } else {
            check(H5Dwrite(data_ds, H5T_NATIVE_FLOAT, mem_space, file_space, H5P_DEFAULT,
                           data_float.data()), "data");
        }
        H5Sclose(mem_space);
        H5Sclose(file_space);
        hid_t index_space = H5Dget_space(index_ds);
        H5Sselect_hyperslab(index_space, H5S_SELECT_SET, &offset, nullptr, &n, nullptr);
        mem_space = H5Screate_simple(1, &n, nullptr);
        check(H5Dwrite(index_ds, H5T_NATIVE_INT32, mem_space, index_space, H5P_DEFAULT,
                       indices.data()), "indices");
        H5Sclose(mem_space);
        H5Sclose(index_space);
        data_written += static_cast<std::int64_t>(n);
        indices.clear();
        data_int.clear();
        data_float.clear();
    };
    auto flush_indptr = [&]() {
        if (indptr.empty()) return;
        const hsize_t n = static_cast<hsize_t>(indptr.size());
        const hsize_t offset = static_cast<hsize_t>(indptr_written);
        hid_t file_space = H5Dget_space(indptr_ds);
        H5Sselect_hyperslab(file_space, H5S_SELECT_SET, &offset, nullptr, &n, nullptr);
        hid_t mem_space = H5Screate_simple(1, &n, nullptr);
        check(H5Dwrite(indptr_ds, H5T_NATIVE_INT64, mem_space, file_space, H5P_DEFAULT,
                       indptr.data()), "indptr");
        H5Sclose(mem_space);
        H5Sclose(file_space);
        indptr_written += static_cast<std::int64_t>(n);
        indptr.clear();
    };

    bool have = n_cells > 0 && rows.next();
    std::int32_t last_cell = 0;
    for (std::int64_t cell = 1; cell <= n_cells; ++cell) {
        if (have) {
            const CountMatrixRow& row = rows.row();
            check_row(row, last_cell, n_genes);
            if (row.cell < cell) {
                throw std::runtime_error("streaming count matrix: a cell is out of range");
            }
            if (row.cell == cell) {
                for (std::size_t i = 0; i < row.genes.size(); ++i) {
                    indices.push_back(row.genes[i]);
                    if (integer_values) {
                        data_int.push_back(static_cast<std::int32_t>(std::lround(row.values[i])));
                    } else {
                        data_float.push_back(row.values[i]);
                    }
                }
                nnz_written += static_cast<std::int64_t>(row.genes.size());
                last_cell = row.cell;
                have = rows.next();
            }
        }
        indptr.push_back(nnz_written);
        if (indices.size() >= kFlush) flush_entries();
        if (indptr.size() >= kFlush) flush_indptr();
    }
    if (have) throw std::runtime_error("streaming count matrix: a cell is out of range");
    flush_entries();
    flush_indptr();
    if (nnz_written != nnz) {
        throw std::runtime_error("streaming count matrix: the non-zero count differs from nnz");
    }
    H5Dclose(indptr_ds);
    H5Dclose(index_ds);
    H5Dclose(data_ds);
    H5Gclose(matrix_grp);
    check(H5Fclose(fid), "H5Fclose (flushing the file)");
}

void write_matrix_tsv_rows(CountMatrixRowSource& rows, std::int64_t n_cells, int n_genes,
                           const std::vector<std::string>& gene_names,
                           const std::vector<std::string>& cell_names,
                           const std::string& path) {
    if (static_cast<int>(gene_names.size()) != n_genes)
        throw std::runtime_error("save_matrix_to_tsv: gene_names length mismatch");
    if (static_cast<std::int64_t>(cell_names.size()) != n_cells)
        throw std::runtime_error("save_matrix_to_tsv: cell_names length mismatch");

    // TSV is gene-major, the fragments are cell-major. Transpose one cell block
    // at a time into a temporary dense block file, then stream the gene rows
    // from it. The temporary file is at most one cell x gene dense matrix on
    // disk, never in memory; the output itself is that dense matrix as text.
    const std::int64_t target_block_bytes = std::int64_t{64} << 20;
    const std::int64_t by_bytes = std::max<std::int64_t>(
        1, target_block_bytes / (static_cast<std::int64_t>(n_genes) * 4));
    const std::int64_t block_cells = std::min<std::int64_t>(by_bytes, 16384);
    const std::string blocks_path = path + ".blocks";
    std::error_code ec;
    fs::remove(blocks_path, ec);
    try {
        {
            std::ofstream blocks(blocks_path, std::ios::binary | std::ios::trunc);
            if (!blocks) throw std::runtime_error("save_matrix_to_tsv: cannot open " + blocks_path);
            std::vector<float> block(
                static_cast<std::size_t>(n_genes) * static_cast<std::size_t>(block_cells), 0.0f);
            bool have = n_cells > 0 && rows.next();
            std::int32_t last_cell = 0;
            for (std::int64_t block_start = 0; block_start < n_cells;
                 block_start += block_cells) {
                const std::int64_t n_block =
                    std::min<std::int64_t>(block_cells, n_cells - block_start);
                std::fill(block.begin(),
                          block.begin() + static_cast<std::size_t>(n_genes) *
                                              static_cast<std::size_t>(n_block),
                          0.0f);
                while (have) {
                    const CountMatrixRow& row = rows.row();
                    check_row(row, last_cell, n_genes);
                    if (row.cell > block_start + n_block) break;
                    if (row.cell <= block_start) {
                        throw std::runtime_error(
                            "streaming count matrix: a cell is out of range");
                    }
                    const std::int64_t local = row.cell - 1 - block_start;
                    for (std::size_t i = 0; i < row.genes.size(); ++i) {
                        block[static_cast<std::size_t>(row.genes[i]) *
                                  static_cast<std::size_t>(n_block) +
                              static_cast<std::size_t>(local)] = row.values[i];
                    }
                    last_cell = row.cell;
                    have = rows.next();
                }
                blocks.write(reinterpret_cast<const char*>(block.data()),
                             static_cast<std::streamsize>(
                                 sizeof(float) * static_cast<std::size_t>(n_genes) *
                                 static_cast<std::size_t>(n_block)));
                if (!blocks) throw std::runtime_error("save_matrix_to_tsv: write failed");
            }
            if (have) throw std::runtime_error("streaming count matrix: a cell is out of range");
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
            for (std::int64_t block_start = 0; block_start < n_cells;
                 block_start += block_cells) {
                const std::int64_t n_block =
                    std::min<std::int64_t>(block_cells, n_cells - block_start);
                const std::int64_t offset =
                    block_start * static_cast<std::int64_t>(n_genes) *
                        static_cast<std::int64_t>(sizeof(float)) +
                    static_cast<std::int64_t>(gi) * n_block *
                        static_cast<std::int64_t>(sizeof(float));
                blocks.seekg(static_cast<std::streamoff>(offset));
                blocks.read(reinterpret_cast<char*>(row.data()),
                            static_cast<std::streamsize>(sizeof(float) *
                                                         static_cast<std::size_t>(n_block)));
                if (!blocks) throw std::runtime_error("save_matrix_to_tsv: read failed");
                for (std::int64_t i = 0; i < n_block; ++i) {
                    f << '\t' << static_cast<double>(row[static_cast<std::size_t>(i)]);
                }
            }
            f << '\n';
        }
        close_checked(f, path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(blocks_path, ignored);
        throw;
    }
    fs::remove(blocks_path, ec);
}

}  // namespace

void save_matrix_rows_to_loom(CountMatrixRowSource& matrix, CountMatrixRowSource* expected,
                              std::int64_t n_cells, int n_genes,
                              const std::vector<std::string>& gene_names,
                              const std::vector<std::string>& cell_names,
                              const std::string& path, const LoomColAttrs& col_attrs) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_loom_file_rows(matrix, expected, n_cells, n_genes, gene_names, cell_names,
                             tmp, col_attrs);
    });
}

void save_matrix_rows_to_10x_h5(CountMatrixRowSource& matrix, std::int64_t nnz,
                                std::int64_t n_cells, int n_genes,
                                const std::vector<std::string>& gene_names,
                                const std::vector<std::string>& cell_names,
                                const std::string& path, bool integer_values) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_10x_h5_rows(matrix, nnz, n_cells, n_genes, gene_names, cell_names, tmp,
                          integer_values);
    });
}

void save_matrix_rows_to_tsv(CountMatrixRowSource& matrix, std::int64_t n_cells, int n_genes,
                             const std::vector<std::string>& gene_names,
                             const std::vector<std::string>& cell_names,
                             const std::string& path) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_matrix_tsv_rows(matrix, n_cells, n_genes, gene_names, cell_names, tmp);
    });
}

template<class StorageIndex>
static void write_10x_h5_file(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,  // n_cells x n_genes
    const std::vector<std::string>& gene_names,
    const std::vector<std::string>& cell_names,
    const std::string& path,
    bool integer_values
) {
    const int n_cells = static_cast<int>(matrix.rows());
    const int n_genes = static_cast<int>(matrix.cols());

    // 10x stores genes x cells with the offsets over cells: a column-major
    // genes x cells matrix has outerIndexPtr over cells and innerIndexPtr
    // over genes (which fit int32). The non-zero count is 64-bit.
    Eigen::SparseMatrix<float, Eigen::ColMajor, StorageIndex> feature_by_cell(matrix.transpose());
    feature_by_cell.makeCompressed();

    const std::int64_t nnz = static_cast<std::int64_t>(feature_by_cell.nonZeros());
    std::vector<int32_t> data(integer_values ? static_cast<std::size_t>(nnz) : 0);
    std::vector<float> data_float(integer_values ? 0 : static_cast<std::size_t>(nnz));
    std::vector<int32_t> indices(static_cast<std::size_t>(nnz));
    std::vector<int64_t> indptr(static_cast<std::size_t>(n_cells) + 1);
    for (std::int64_t k = 0; k < nnz; ++k) {
        if (integer_values) {
            data[k] = static_cast<int32_t>(std::lround(feature_by_cell.valuePtr()[k]));
        } else {
            data_float[k] = feature_by_cell.valuePtr()[k];
        }
        indices[k] = static_cast<int32_t>(feature_by_cell.innerIndexPtr()[k]);
    }
    for (int k = 0; k < n_cells + 1; ++k) {
        indptr[static_cast<std::size_t>(k)] =
            static_cast<int64_t>(feature_by_cell.outerIndexPtr()[k]);
    }
    std::vector<int64_t> shape = {
        static_cast<int64_t>(n_genes), static_cast<int64_t>(n_cells)
    };

    hid_t fid = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    check(fid, "H5Fcreate 10x h5");

    hid_t matrix_grp = H5Gcreate2(fid, "matrix", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(matrix_grp, "create /matrix");
    hid_t features_grp = H5Gcreate2(matrix_grp, "features", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(features_grp, "create /matrix/features");

    write_vlen_strings(matrix_grp, "barcodes", cell_names);
    write_vlen_strings(features_grp, "id", gene_names);
    write_vlen_strings(features_grp, "name", gene_names);
    write_vlen_strings(features_grp, "feature_type", std::vector<std::string>(gene_names.size(), "Gene Expression"));
    write_vlen_strings(features_grp, "genome", std::vector<std::string>(gene_names.size(), ""));

    auto write_int32 = [](hid_t grp, const char* name, const std::vector<int32_t>& vals) {
        hsize_t dim = vals.size();
        hid_t space = H5Screate_simple(1, &dim, nullptr);
        hid_t ds = H5Dcreate2(grp, name, H5T_NATIVE_INT32, space,
                              H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(ds, name);
        check(H5Dwrite(ds, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals.data()), name);
        H5Dclose(ds);
        H5Sclose(space);
    };
    auto write_int64 = [](hid_t grp, const char* name, const std::vector<int64_t>& vals) {
        hsize_t dim = vals.size();
        hid_t space = H5Screate_simple(1, &dim, nullptr);
        hid_t ds = H5Dcreate2(grp, name, H5T_NATIVE_INT64, space,
                              H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(ds, name);
        check(H5Dwrite(ds, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals.data()), name);
        H5Dclose(ds);
        H5Sclose(space);
    };

    if (integer_values) {
        write_int32(matrix_grp, "data", data);
    } else {
        hsize_t dim = data_float.size();
        hid_t space = H5Screate_simple(1, &dim, nullptr);
        hid_t ds = H5Dcreate2(matrix_grp, "data", H5T_NATIVE_FLOAT, space,
                              H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        check(ds, "data");
        check(H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data_float.data()), "data");
        H5Dclose(ds);
        H5Sclose(space);
    }
    write_int32(matrix_grp, "indices", indices);
    write_int64(matrix_grp, "indptr", indptr);
    write_int64(matrix_grp, "shape", shape);

    H5Gclose(features_grp);
    H5Gclose(matrix_grp);
    check(H5Fclose(fid), "H5Fclose (flushing the file)");
}

template<class StorageIndex>
void save_matrix_to_10x_h5(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
    const std::vector<std::string>& gene_names,
    const std::vector<std::string>& cell_names,
    const std::string& path,
    bool integer_values
) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_10x_h5_file(matrix, gene_names, cell_names, tmp, integer_values);
    });
}

template void save_matrix_to_10x_h5<int>(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, int>&, const std::vector<std::string>&,
    const std::vector<std::string>&, const std::string&, bool);
template void save_matrix_to_10x_h5<std::int64_t>(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, std::int64_t>&,
    const std::vector<std::string>&, const std::vector<std::string>&, const std::string&, bool);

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
        p.segmentation_report = base + "/segmentation_report.html";
        p.dataset_report     = base + "/dataset_report.html";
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
    p.segmentation_report = base + "/segmentation_report.html";
    p.dataset_report     = base + "/dataset_report.html";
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
// save_segmented_df — per-molecule CSV
// ============================================================================

static void write_segmented_df_csv(const MoleculeData& data,
                       const std::vector<int>& assignment,
                       const std::vector<std::string>& gene_names,
                       const std::string& path,
                       const std::vector<std::string>* ncv_color,
                       const std::vector<double>* assignment_confidence,
                       const std::vector<int>* cluster) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("save_segmented_df: cannot open " + path);

    bool has_z    = data.is_3d();
    bool has_conf = !data.confidence.empty();
    bool has_col  = ncv_color && !ncv_color->empty();
    bool has_ac   = assignment_confidence && !assignment_confidence->empty();
    bool has_cl   = cluster && !cluster->empty();
    bool has_tid  = data.source_transcript_id.size() == static_cast<size_t>(data.n_molecules());
    // The prior label every molecule was loaded with, as the segmentation used
    // it (0 = no prior label). Present whenever the run had a prior.
    bool has_pr   = !data.prior_segmentation.empty() &&
                    data.prior_segmentation.size() == static_cast<size_t>(data.n_molecules());

    // Header
    if (has_tid) f << "transcript_id,";
    f << "cell,gene,x,y";
    if (has_z)    f << ",z";
    if (has_conf) f << ",confidence";
    if (has_cl)   f << ",cluster";
    if (has_col)  f << ",ncv_color";
    if (has_ac)   f << ",assignment_confidence";
    if (has_pr)   f << ",prior_segmentation";
    f << ",is_noise\n";

    const std::int64_t n = data.n_molecules();
    for (std::int64_t i = 0; i < n; ++i) {
        int cell = assignment[i];
        std::string cell_name = (cell > 0) ? ("cell_" + std::to_string(cell)) : "0";
        int g = data.gene[i];
        std::string gene_name = (g > 0 && g <= static_cast<int>(gene_names.size()))
                                ? gene_names[g - 1] : std::to_string(g);

        if (has_tid) f << data.source_transcript_id[i] << ',';
        f << cell_name << ',' << gene_name << ',' << data.x[i] << ',' << data.y[i];
        if (has_z)    f << ',' << data.z[i];
        if (has_conf) f << ',' << data.confidence[i];
        if (has_cl)   f << ',' << (*cluster)[i];
        if (has_col)  f << ',' << (*ncv_color)[i];
        if (has_ac)   f << ',' << (*assignment_confidence)[i];
        if (has_pr)   f << ',' << data.prior_segmentation[i];
        if (has_tid) {
            f << ',' << (cell == 0 ? "true" : "false") << '\n';
        } else {
            f << ',' << (cell == 0 ? 1 : 0) << '\n';
        }
    }
    close_checked(f, path);
}

void save_segmented_df(const MoleculeData& data,
                       const std::vector<int>& assignment,
                       const std::vector<std::string>& gene_names,
                       const std::string& path,
                       const std::vector<std::string>* ncv_color,
                       const std::vector<double>* assignment_confidence,
                       const std::vector<int>* cluster) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_segmented_df_csv(data, assignment, gene_names, tmp, ncv_color, assignment_confidence, cluster);
    });
}

void save_segmented_df_parquet(const MoleculeData& data,
                               const std::vector<int>& assignment,
                               const std::vector<std::string>& gene_names,
                               const std::string& path,
                               const std::vector<std::string>* ncv_color,
                               const std::vector<double>* assignment_confidence,
                               const std::vector<int>* cluster) {
    const bool has_z = data.is_3d();
    const bool has_conf = !data.confidence.empty();
    const bool has_col = ncv_color && !ncv_color->empty();
    const bool has_ac = assignment_confidence && !assignment_confidence->empty();
    const bool has_cl = cluster && !cluster->empty();
    const std::int64_t n = data.n_molecules();
    const bool has_pr = !data.prior_segmentation.empty() &&
                        data.prior_segmentation.size() == static_cast<size_t>(n);

    std::vector<std::string> cells(static_cast<std::size_t>(n));
    std::vector<std::string> genes(static_cast<std::size_t>(n));
    std::vector<bool> is_noise(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        int cell = assignment[i];
        cells[i] = (cell > 0) ? ("cell_" + std::to_string(cell)) : "0";
        int g = data.gene[i];
        genes[i] = (g > 0 && g <= static_cast<int>(gene_names.size()))
                 ? gene_names[g - 1] : std::to_string(g);
        is_noise[i] = (cell == 0);
    }

    std::vector<std::shared_ptr<arrow::Field>> fields = {
        arrow::field("cell", arrow::utf8()),
        arrow::field("gene", arrow::utf8()),
        arrow::field("x", arrow::float64()),
        arrow::field("y", arrow::float64())
    };
    std::vector<std::shared_ptr<arrow::Array>> arrays = {
        build_string_array(cells),
        build_string_array(genes),
        build_double_array(data.x),
        build_double_array(data.y)
    };
    if (has_z) {
        fields.push_back(arrow::field("z", arrow::float64()));
        arrays.push_back(build_double_array(data.z));
    }
    if (has_conf) {
        fields.push_back(arrow::field("confidence", arrow::float64()));
        arrays.push_back(build_double_array(data.confidence));
    }
    if (has_cl) {
        fields.push_back(arrow::field("cluster", arrow::int32()));
        arrays.push_back(build_int32_array(*cluster));
    }
    if (has_col) {
        fields.push_back(arrow::field("ncv_color", arrow::utf8()));
        arrays.push_back(build_string_array(*ncv_color));
    }
    if (has_ac) {
        fields.push_back(arrow::field("assignment_confidence", arrow::float64()));
        arrays.push_back(build_double_array(*assignment_confidence));
    }
    if (has_pr) {
        fields.push_back(arrow::field("prior_segmentation", arrow::int32()));
        arrays.push_back(build_int32_array(data.prior_segmentation));
    }
    fields.push_back(arrow::field("is_noise", arrow::boolean()));
    arrays.push_back(build_bool_array(is_noise));

    write_parquet_table(make_table(fields, arrays), path);
}

// ============================================================================
// save_cell_stat_df — per-cell CSV
// ============================================================================

static void write_cell_stat_csv(const Eigen::MatrixXd& stats,
                       const std::vector<std::string>& cell_names,
                       const std::vector<std::string>& col_names,
                       const std::string& path,
                       const std::vector<std::string>* qc_flags) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("save_cell_stat_df: cannot open " + path);

    f << "cell";
    for (const auto& c : col_names) f << ',' << c;
    if (qc_flags) f << ",qc_flags";
    f << '\n';

    int nr = static_cast<int>(stats.rows());
    int nc = static_cast<int>(stats.cols());
    for (int r = 0; r < nr; ++r) {
        f << cell_names[r];
        for (int c = 0; c < nc; ++c) f << ',' << stats(r, c);
        if (qc_flags) f << ',' << (*qc_flags)[r];
        f << '\n';
    }
    close_checked(f, path);
}

void save_cell_stat_df(const Eigen::MatrixXd& stats,
                       const std::vector<std::string>& cell_names,
                       const std::vector<std::string>& col_names,
                       const std::string& path,
                       const std::vector<std::string>* qc_flags) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_cell_stat_csv(stats, cell_names, col_names, tmp, qc_flags);
    });
}

void save_cell_stat_df_parquet(const Eigen::MatrixXd& stats,
                               const std::vector<std::string>& cell_names,
                               const std::vector<std::string>& col_names,
                               const std::string& path,
                               const std::vector<std::string>* qc_flags) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;

    fields.push_back(arrow::field("cell", arrow::utf8()));
    arrays.push_back(build_string_array(cell_names));

    for (int c = 0; c < stats.cols(); ++c) {
        std::vector<double> col(stats.rows());
        for (int r = 0; r < stats.rows(); ++r) col[r] = stats(r, c);
        fields.push_back(arrow::field(col_names[c], arrow::float64()));
        arrays.push_back(build_double_array(col));
    }

    if (qc_flags) {
        fields.push_back(arrow::field("qc_flags", arrow::utf8()));
        arrays.push_back(build_string_array(*qc_flags));
    }

    write_parquet_table(make_table(fields, arrays), path);
}

void save_cell_stats_rows(CellStatsRowSource& rows, const std::vector<std::string>& col_names,
                          OutputStyle style, const std::string& path) {
    // The row-group layout of save_cell_stat_df_parquet: parquet's arrow writer
    // splits a table into record batches of this many rows.
    constexpr std::size_t kBatchRows = 65536;
    write_file_atomically(path, [&](const std::string& tmp) {
        if (style != OutputStyle::Parquet) {
            std::ofstream f(tmp);
            if (!f) throw std::runtime_error("save_cell_stat_df: cannot open " + tmp);
            f << "cell";
            for (const auto& c : col_names) f << ',' << c;
            f << ",qc_flags\n";
            std::vector<CellStatsTableRow> block;
            while (rows.next(&block, kBatchRows)) {
                for (const auto& row : block) {
                    f << row.name;
                    for (double v : row.values) f << ',' << v;
                    f << ',' << row.qc_flags << '\n';
                }
            }
            close_checked(f, tmp);
            return;
        }
        std::vector<std::shared_ptr<arrow::Field>> fields;
        fields.push_back(arrow::field("cell", arrow::utf8()));
        for (const auto& name : col_names) fields.push_back(arrow::field(name, arrow::float64()));
        fields.push_back(arrow::field("qc_flags", arrow::utf8()));
        const auto schema = std::make_shared<arrow::Schema>(fields);
        auto sink = arrow_unwrap(arrow::io::FileOutputStream::Open(tmp), "Open parquet output");
        auto writer = arrow_unwrap(
            parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink),
            "Open parquet writer");
        std::vector<CellStatsTableRow> block;
        while (rows.next(&block, kBatchRows)) {
            std::vector<std::string> names;
            std::vector<std::string> flags;
            std::vector<std::vector<double>> columns(col_names.size());
            names.reserve(block.size());
            flags.reserve(block.size());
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
                for (std::size_t c = 0; c < col_names.size(); ++c) {
                    columns[c].push_back(row.values[c]);
                }
            }
            std::vector<std::shared_ptr<arrow::Array>> arrays;
            arrays.push_back(build_string_array(names));
            for (auto& column : columns) arrays.push_back(build_double_array(column));
            arrays.push_back(build_string_array(flags));
            const auto batch = arrow::RecordBatch::Make(
                schema, static_cast<std::int64_t>(block.size()), arrays);
            arrow_check(writer->WriteRecordBatch(*batch), "Write parquet table");
        }
        arrow_check(writer->Close(), "Close parquet writer");
        arrow_check(sink->Close(), "Close parquet output");
    });
}

// ============================================================================
// save_matrix_to_tsv
// ============================================================================

template<class StorageIndex>
static void write_matrix_tsv(
    const Eigen::SparseMatrix<double, Eigen::RowMajor, StorageIndex>& matrix,
    const std::vector<std::string>& gene_names,
    const std::vector<std::string>& cell_names,
    const std::string& path) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("save_matrix_to_tsv: cannot open " + path);

    const int n_cells = static_cast<int>(matrix.rows());
    const int n_genes = static_cast<int>(matrix.cols());
    if (static_cast<int>(gene_names.size()) != n_genes)
        throw std::runtime_error("save_matrix_to_tsv: gene_names length mismatch");
    if (static_cast<int>(cell_names.size()) != n_cells)
        throw std::runtime_error("save_matrix_to_tsv: cell_names length mismatch");

    // Header: cell names
    f << "gene";
    for (const auto& cn : cell_names) f << '\t' << cn;
    f << '\n';

    // Write one row per gene. Internally counts are stored as n_cells x n_genes,
    // so transpose first to get a gene x cell sparse matrix with cheap row access.
    Eigen::SparseMatrix<double, Eigen::RowMajor, StorageIndex> rm(matrix.transpose());
    for (int gi = 0; gi < n_genes; ++gi) {
        f << gene_names[gi];
        // Dense row output (sparse matrix — iterate nonzeros + fill zeros).
        std::vector<double> row(cell_names.size(), 0.0);
        for (typename Eigen::SparseMatrix<double, Eigen::RowMajor, StorageIndex>::InnerIterator
                 it(rm, gi); it; ++it) {
            row[it.col()] = it.value();
        }
        for (double v : row) f << '\t' << v;
        f << '\n';
    }
    close_checked(f, path);
}

template<class StorageIndex>
void save_matrix_to_tsv(
    const Eigen::SparseMatrix<double, Eigen::RowMajor, StorageIndex>& matrix,
    const std::vector<std::string>& gene_names,
    const std::vector<std::string>& cell_names,
    const std::string& path) {
    write_file_atomically(path, [&](const std::string& tmp) {
        write_matrix_tsv(matrix, gene_names, cell_names, tmp);
    });
}

template void save_matrix_to_tsv<int>(
    const Eigen::SparseMatrix<double, Eigen::RowMajor, int>&, const std::vector<std::string>&,
    const std::vector<std::string>&, const std::string&);
template void save_matrix_to_tsv<std::int64_t>(
    const Eigen::SparseMatrix<double, Eigen::RowMajor, std::int64_t>&,
    const std::vector<std::string>&, const std::vector<std::string>&, const std::string&);

// Column-major int32 input (tests, small matrices): transpose once.
void save_matrix_to_tsv(const Eigen::SparseMatrix<double>& matrix,
                        const std::vector<std::string>& gene_names,
                        const std::vector<std::string>& cell_names,
                        const std::string& path) {
    write_file_atomically(path, [&](const std::string& tmp) {
        Eigen::SparseMatrix<double, Eigen::RowMajor, int> rm(matrix);
        write_matrix_tsv(rm, gene_names, cell_names, tmp);
    });
}

// ============================================================================
// save_polygons_geojson
// ============================================================================

void save_polygons_geojson(const PolygonCollection& polygons,
                            const std::string& path,
                            const std::string& format) {
    const PolygonFormat fmt = parse_polygon_format(format);
    if (fmt == PolygonFormat::None || polygons.empty()) return;

    const std::string text = polygons_to_geojson_json(polygons, fmt).dump();
    write_file_atomically(path, [&](const std::string& tmp) {
        std::ofstream f(tmp);
        if (!f) throw std::runtime_error("save_polygons_geojson: cannot open " + tmp);
        f << text;
        close_checked(f, tmp);
    });
}

void save_polygons_geoparquet(const PolygonCollection& polygons,
                              const std::string& path,
                              const std::string& geometry_name) {
    if (polygons.empty()) return;

    std::vector<std::string> cells;
    std::vector<int> n_vertices;
    std::vector<std::string> wkbs;
    cells.reserve(polygons.size());
    n_vertices.reserve(polygons.size());
    wkbs.reserve(polygons.size());

    for (const auto& [cell_name, poly] : polygons) {
        auto vertices = polygon_vertices(poly);
        if (vertices.size() < 4) continue;
        cells.push_back(cell_name);
        n_vertices.push_back(static_cast<int>(vertices.size() - 1));
        wkbs.push_back(polygon_to_wkb(vertices));
    }
    if (cells.empty()) return;

    auto metadata = make_geoparquet_metadata(geometry_name);
    auto table = make_table(
        {
            arrow::field("cell", arrow::utf8()),
            arrow::field("n_vertices", arrow::int32()),
            arrow::field(geometry_name, arrow::binary())
        },
        {
            build_string_array(cells),
            build_int32_array(n_vertices),
            build_binary_array(wkbs)
        },
        metadata
    );
    write_parquet_table(table, path);
}

void save_polygon_stack_geojson(const PolygonStack& polygons,
                                const OutputPaths& out_paths,
                                const std::string& format) {
    const PolygonFormat fmt = parse_polygon_format(format);
    if (fmt == PolygonFormat::None || polygons.empty()) return;

    nlohmann::json by_layer = nlohmann::json::object();
    bool has_3d = false;

    for (const auto& [layer_name, poly] : polygons) {
        if (layer_name == "2d") {
            save_polygons_geojson(poly, out_paths.polygons_2d, format);
            continue;
        }
        by_layer[layer_name] = polygons_to_geojson_json(poly, fmt);
        has_3d = true;
    }

    if (!has_3d) return;

    const std::string text = by_layer.dump();
    write_file_atomically(out_paths.polygons_3d, [&](const std::string& tmp) {
        std::ofstream f(tmp);
        if (!f) throw std::runtime_error("save_polygon_stack_geojson: cannot open " + tmp);
        f << text;
        close_checked(f, tmp);
    });
}

void save_polygon_stack_geoparquet(const PolygonStack& polygons,
                                   const OutputPaths& out_paths,
                                   const std::string& geometry_name) {
    if (polygons.empty()) return;

    PolygonCollection combined_2d;
    std::vector<std::string> cells;
    std::vector<std::string> layers;
    std::vector<std::string> wkbs;
    std::vector<int> n_vertices;

    for (const auto& [layer_name, poly] : polygons) {
        if (layer_name == "2d") {
            combined_2d = poly;
            continue;
        }
        for (const auto& [cell_name, geom] : poly) {
            auto vertices = polygon_vertices(geom);
            if (vertices.size() < 4) continue;
            cells.push_back(cell_name);
            layers.push_back(layer_name);
            n_vertices.push_back(static_cast<int>(vertices.size() - 1));
            wkbs.push_back(polygon_to_wkb(vertices));
        }
    }

    if (!combined_2d.empty()) {
        save_polygons_geoparquet(combined_2d, out_paths.polygons_2d, geometry_name);
    }
    if (cells.empty()) return;

    auto metadata = make_geoparquet_metadata(geometry_name);
    auto table = make_table(
        {
            arrow::field("cell", arrow::utf8()),
            arrow::field("layer", arrow::utf8()),
            arrow::field("n_vertices", arrow::int32()),
            arrow::field(geometry_name, arrow::binary())
        },
        {
            build_string_array(cells),
            build_string_array(layers),
            build_int32_array(n_vertices),
            build_binary_array(wkbs)
        },
        metadata
    );
    write_parquet_table(table, out_paths.polygons_3d);
}

} // namespace baysor
