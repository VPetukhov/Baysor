#include "baysor/reporting/component_merge.h"

#include "baysor/reporting/output.h"
#include "baysor/utils/checkpoint_io.h"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <hdf5.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

namespace {

// ============================================================================
// Helpers
// ============================================================================

template<class T>
T arrow_unwrap(arrow::Result<T>&& result, const char* ctx) {
    if (!result.ok()) throw std::runtime_error(std::string(ctx) + ": " + result.status().ToString());
    return std::move(*result);
}

void arrow_check(const arrow::Status& status, const char* ctx) {
    if (!status.ok()) throw std::runtime_error(std::string(ctx) + ": " + status.ToString());
}

std::vector<std::string> split_fields(const std::string& line, char sep) {
    std::vector<std::string> fields;
    std::size_t begin = 0;
    while (true) {
        const std::size_t end = line.find(sep, begin);
        if (end == std::string::npos) {
            fields.push_back(line.substr(begin));
            return fields;
        }
        fields.push_back(line.substr(begin, end - begin));
        begin = end + 1;
    }
}

void strip_cr(std::string& line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
}

/// Output columns: the columns of the first input, then each column only
/// other inputs have, inserted after the column that precedes it there (so
/// that a `z` column lands after `y`, as in a run that has it).
std::vector<std::string> union_columns(const std::vector<std::vector<std::string>>& headers) {
    std::vector<std::string> cols;
    for (const auto& h : headers) {
        for (std::size_t k = 0; k < h.size(); ++k) {
            if (std::find(cols.begin(), cols.end(), h[k]) != cols.end()) continue;
            auto at = cols.begin();
            if (k > 0) {
                at = std::find(cols.begin(), cols.end(), h[k - 1]);
                if (at != cols.end()) ++at;
            }
            cols.insert(at, h[k]);
        }
    }
    return cols;
}

/// Where the `component` column goes: right before `is_noise`, which the
/// molecule table keeps as its last column, otherwise last.
std::size_t component_position(const std::vector<std::string>& cols) {
    return static_cast<std::size_t>(std::find(cols.begin(), cols.end(), "is_noise") - cols.begin());
}

/// Index of each output column in `header` (-1 if absent).
std::vector<int> column_positions(const std::vector<std::string>& cols,
                                  const std::vector<std::string>& header) {
    std::vector<int> pos(cols.size(), -1);
    for (std::size_t c = 0; c < cols.size(); ++c) {
        const auto it = std::find(header.begin(), header.end(), cols[c]);
        if (it != header.end()) pos[c] = static_cast<int>(it - header.begin());
    }
    return pos;
}

std::vector<int> gene_positions(const std::vector<std::string>& genes,
                                const std::vector<std::string>& all_genes) {
    std::vector<int> pos(genes.size());
    for (std::size_t g = 0; g < genes.size(); ++g) {
        const auto it = std::lower_bound(all_genes.begin(), all_genes.end(), genes[g]);
        if (it == all_genes.end() || *it != genes[g]) {
            throw std::runtime_error("gene '" + genes[g] + "' is missing from the merged gene list");
        }
        pos[g] = static_cast<int>(it - all_genes.begin());
    }
    return pos;
}

// ============================================================================
// HDF5
// ============================================================================

void h5check(hid_t id, const std::string& ctx) {
    if (id < 0) throw std::runtime_error("HDF5 error: " + ctx);
}
void h5check(herr_t err, const std::string& ctx, int) {
    if (err < 0) throw std::runtime_error("HDF5 error: " + ctx);
}

/// Closes an HDF5 handle of any kind.
struct H5Handle {
    hid_t id = -1;
    H5Handle() = default;
    explicit H5Handle(hid_t h) : id(h) {}
    H5Handle(const H5Handle&) = delete;
    H5Handle& operator=(const H5Handle&) = delete;
    H5Handle(H5Handle&& o) noexcept : id(o.id) { o.id = -1; }
    H5Handle& operator=(H5Handle&& o) noexcept { std::swap(id, o.id); return *this; }
    ~H5Handle() { if (id >= 0) H5Idec_ref(id); }
    operator hid_t() const { return id; }
};

H5Handle open_h5(const std::string& path) {
    H5Handle f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
    h5check(f, "cannot open '" + path + "'");
    return f;
}

bool h5_exists(hid_t loc, const std::string& path) {
    // Check every component of the path (H5Lexists needs the parents).
    std::size_t pos = 0;
    while (true) {
        const std::size_t next = path.find('/', pos);
        const std::string prefix = path.substr(0, next);
        if (H5Lexists(loc, prefix.c_str(), H5P_DEFAULT) <= 0) return false;
        if (next == std::string::npos) return true;
        pos = next + 1;
    }
}

std::vector<hsize_t> dataset_dims(hid_t ds) {
    H5Handle space(H5Dget_space(ds));
    h5check(space, "dataset space");
    const int rank = H5Sget_simple_extent_ndims(space);
    std::vector<hsize_t> dims(static_cast<std::size_t>(std::max(rank, 0)));
    if (rank > 0) H5Sget_simple_extent_dims(space, dims.data(), nullptr);
    return dims;
}

std::vector<std::string> read_strings(hid_t loc, const std::string& name) {
    H5Handle ds(H5Dopen2(loc, name.c_str(), H5P_DEFAULT));
    h5check(ds, "open " + name);
    H5Handle space(H5Dget_space(ds));
    const hssize_t n = H5Sget_simple_extent_npoints(space);
    H5Handle ftype(H5Dget_type(ds));
    std::vector<std::string> out(static_cast<std::size_t>(std::max<hssize_t>(n, 0)));
    if (n <= 0) return out;
    if (H5Tis_variable_str(ftype) > 0) {
        H5Handle mtype(H5Tcopy(H5T_C_S1));
        H5Tset_size(mtype, H5T_VARIABLE);
        H5Tset_cset(mtype, H5Tget_cset(ftype));
        std::vector<char*> buf(out.size(), nullptr);
        h5check(H5Dread(ds, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), "read " + name, 0);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = buf[i] ? buf[i] : "";
        H5Treclaim(mtype, space, H5P_DEFAULT, buf.data());
    } else {
        const std::size_t size = H5Tget_size(ftype);
        H5Handle mtype(H5Tcopy(H5T_C_S1));
        H5Tset_size(mtype, size);
        H5Tset_cset(mtype, H5Tget_cset(ftype));
        std::vector<char> buf(out.size() * size);
        h5check(H5Dread(ds, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), "read " + name, 0);
        for (std::size_t i = 0; i < out.size(); ++i) {
            const char* s = buf.data() + i * size;
            out[i] = std::string(s, strnlen(s, size));
        }
    }
    return out;
}

template<class T>
std::vector<T> read_numbers(hid_t loc, const std::string& name, hid_t mem_type) {
    H5Handle ds(H5Dopen2(loc, name.c_str(), H5P_DEFAULT));
    h5check(ds, "open " + name);
    H5Handle space(H5Dget_space(ds));
    const hssize_t n = H5Sget_simple_extent_npoints(space);
    std::vector<T> out(static_cast<std::size_t>(std::max<hssize_t>(n, 0)));
    if (!out.empty()) h5check(H5Dread(ds, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()), "read " + name, 0);
    return out;
}

void write_strings(hid_t loc, const std::string& name, const std::vector<std::string>& strs) {
    H5Handle stype(H5Tcopy(H5T_C_S1));
    H5Tset_size(stype, H5T_VARIABLE);
    H5Tset_cset(stype, H5T_CSET_UTF8);
    hsize_t dim = strs.size();
    H5Handle space(H5Screate_simple(1, &dim, nullptr));
    H5Handle ds(H5Dcreate2(loc, name.c_str(), stype, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    h5check(ds, "create " + name);
    std::vector<const char*> ptrs(strs.size());
    for (std::size_t i = 0; i < strs.size(); ++i) ptrs[i] = strs[i].c_str();
    h5check(H5Dwrite(ds, stype, H5S_ALL, H5S_ALL, H5P_DEFAULT, ptrs.data()), "write " + name, 0);
}

template<class T>
void write_numbers(hid_t loc, const std::string& name, const std::vector<T>& vals, hid_t type) {
    hsize_t dim = vals.size();
    H5Handle space(H5Screate_simple(1, &dim, nullptr));
    H5Handle ds(H5Dcreate2(loc, name.c_str(), type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    h5check(ds, "create " + name);
    if (!vals.empty()) h5check(H5Dwrite(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals.data()), "write " + name, 0);
}

H5Handle create_group(hid_t loc, const std::string& name) {
    H5Handle g(H5Gcreate2(loc, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    h5check(g, "create group " + name);
    return g;
}

/// Names of the members of a group (empty if the group does not exist).
std::vector<std::string> group_members(hid_t file, const std::string& group) {
    std::vector<std::string> names;
    if (!h5_exists(file, group)) return names;
    H5Handle g(H5Gopen2(file, group.c_str(), H5P_DEFAULT));
    h5check(g, "open group " + group);
    H5G_info_t info;
    h5check(H5Gget_info(g, &info), "group info " + group, 0);
    for (hsize_t i = 0; i < info.nlinks; ++i) {
        const ssize_t len = H5Lget_name_by_idx(g, ".", H5_INDEX_NAME, H5_ITER_INC, i, nullptr, 0, H5P_DEFAULT);
        std::string name(static_cast<std::size_t>(std::max<ssize_t>(len, 0)), '\0');
        H5Lget_name_by_idx(g, ".", H5_INDEX_NAME, H5_ITER_INC, i, name.data(), name.size() + 1, H5P_DEFAULT);
        names.push_back(name);
    }
    return names;
}

/// Value class of a 1-D column attribute: 's' strings, 'd' numbers, '?' other.
char dataset_class(hid_t loc, const std::string& name) {
    H5Handle ds(H5Dopen2(loc, name.c_str(), H5P_DEFAULT));
    if (ds < 0) return '?';
    H5Handle type(H5Dget_type(ds));
    switch (H5Tget_class(type)) {
        case H5T_STRING: return 's';
        case H5T_INTEGER:
        case H5T_FLOAT: return 'd';
        default: return '?';
    }
}

// ============================================================================
// Loom
// ============================================================================

struct LoomInput {
    H5Handle file;
    std::vector<int> gene_pos;   ///< component gene -> merged gene
    std::int64_t n_genes = 0;
    std::int64_t n_cells = 0;
};

/// Copy a genes x cells matrix of every input into `out_name` (merged genes
/// x all cells), in blocks of cells.
void copy_loom_matrix(std::vector<LoomInput>& inputs, const std::string& in_name, hid_t out_loc,
                      const std::string& out_name, std::int64_t n_genes, std::int64_t n_cells) {
    constexpr std::int64_t cell_block = 128;
    hsize_t dims[2] = {static_cast<hsize_t>(n_genes), static_cast<hsize_t>(n_cells)};
    hsize_t chunk[2] = {static_cast<hsize_t>(std::max<std::int64_t>(1, std::min<std::int64_t>(n_genes, 256))),
                        static_cast<hsize_t>(std::max<std::int64_t>(1, std::min(n_cells, cell_block)))};
    H5Handle space(H5Screate_simple(2, dims, nullptr));
    H5Handle plist(H5Pcreate(H5P_DATASET_CREATE));
    H5Pset_chunk(plist, 2, chunk);
    H5Pset_shuffle(plist);
    H5Pset_deflate(plist, 3);
    H5Handle out(H5Dcreate2(out_loc, out_name.c_str(), H5T_NATIVE_FLOAT, space, H5P_DEFAULT, plist, H5P_DEFAULT));
    h5check(out, "create " + out_name);

    std::vector<float> in_buf, out_buf;
    std::int64_t offset = 0;
    for (auto& in : inputs) {
        H5Handle ds(H5Dopen2(in.file, in_name.c_str(), H5P_DEFAULT));
        h5check(ds, "open " + in_name);
        const auto in_dims = dataset_dims(ds);
        if (in_dims.size() != 2 || static_cast<std::int64_t>(in_dims[0]) != in.n_genes ||
                static_cast<std::int64_t>(in_dims[1]) != in.n_cells) {
            throw std::runtime_error("unexpected shape of " + in_name);
        }
        for (std::int64_t start = 0; start < in.n_cells; start += cell_block) {
            const std::int64_t nb = std::min(cell_block, in.n_cells - start);
            in_buf.assign(static_cast<std::size_t>(in.n_genes * nb), 0.0f);
            out_buf.assign(static_cast<std::size_t>(n_genes * nb), 0.0f);
            if (in.n_genes > 0) {
                hsize_t off[2] = {0, static_cast<hsize_t>(start)};
                hsize_t cnt[2] = {static_cast<hsize_t>(in.n_genes), static_cast<hsize_t>(nb)};
                H5Handle fspace(H5Dget_space(ds));
                H5Sselect_hyperslab(fspace, H5S_SELECT_SET, off, nullptr, cnt, nullptr);
                H5Handle mspace(H5Screate_simple(2, cnt, nullptr));
                h5check(H5Dread(ds, H5T_NATIVE_FLOAT, mspace, fspace, H5P_DEFAULT, in_buf.data()),
                        "read " + in_name, 0);
            }
            for (std::int64_t g = 0; g < in.n_genes; ++g) {
                std::copy_n(in_buf.begin() + g * nb, nb,
                            out_buf.begin() + static_cast<std::int64_t>(in.gene_pos[static_cast<std::size_t>(g)]) * nb);
            }
            hsize_t off[2] = {0, static_cast<hsize_t>(offset + start)};
            hsize_t cnt[2] = {static_cast<hsize_t>(n_genes), static_cast<hsize_t>(nb)};
            H5Handle fspace(H5Dget_space(out));
            H5Sselect_hyperslab(fspace, H5S_SELECT_SET, off, nullptr, cnt, nullptr);
            H5Handle mspace(H5Screate_simple(2, cnt, nullptr));
            h5check(H5Dwrite(out, H5T_NATIVE_FLOAT, mspace, fspace, H5P_DEFAULT, out_buf.data()),
                    "write " + out_name, 0);
        }
        offset += in.n_cells;
    }
}

} // namespace

// ============================================================================
// Names
// ============================================================================

std::string offset_cell_name(const std::string& name, std::int64_t offset) {
    if (name.empty() || name == "0") return name;
    if (name.size() > 5 && name.compare(0, 5, "cell_") == 0) {
        std::int64_t n = 0;
        for (std::size_t i = 5; i < name.size(); ++i) {
            const char c = name[i];
            if (c < '0' || c > '9') {
                throw std::runtime_error("unexpected cell name '" + name + "' in a component output");
            }
            n = n * 10 + (c - '0');
        }
        return "cell_" + std::to_string(n + offset);
    }
    throw std::runtime_error("unexpected cell name '" + name + "' in a component output");
}

std::vector<std::string> union_gene_names(const std::vector<std::vector<std::string>>& lists) {
    std::vector<std::string> genes;
    for (const auto& l : lists) genes.insert(genes.end(), l.begin(), l.end());
    std::sort(genes.begin(), genes.end());
    genes.erase(std::unique(genes.begin(), genes.end()), genes.end());
    return genes;
}

// ============================================================================
// CSV tables
// ============================================================================

std::int64_t merge_csv_tables(const std::vector<ComponentFile>& inputs, const std::string& out_path) {
    std::vector<std::vector<std::string>> headers;
    for (const auto& in : inputs) {
        std::ifstream f(in.path);
        if (!f) throw std::runtime_error("cannot open '" + in.path + "'");
        std::string line;
        std::getline(f, line);
        strip_cr(line);
        headers.push_back(split_fields(line, ','));
        const auto& h = headers.back();
        if (std::find(h.begin(), h.end(), "cell") == h.end()) {
            throw std::runtime_error("'" + in.path + "' has no 'cell' column");
        }
        if (std::find(h.begin(), h.end(), "component") != h.end()) {
            throw std::runtime_error("'" + in.path + "' already has a 'component' column");
        }
    }
    const std::vector<std::string> cols = union_columns(headers);
    const std::size_t component_at = component_position(cols);

    std::int64_t n_rows = 0;
    write_file_atomically(out_path, [&](const std::string& tmp) {
        std::ofstream out(tmp, std::ios::binary);
        if (!out) throw std::runtime_error("cannot open '" + tmp + "'");
        for (std::size_t c = 0; c <= cols.size(); ++c) {
            if (c == component_at) out << (c ? "," : "") << "component";
            if (c < cols.size()) out << (c || component_at == 0 ? "," : "") << cols[c];
        }
        out << '\n';
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& in = inputs[i];
            const auto& header = headers[i];
            // The fast path rewrites the cell field and adds the component
            // before the last field (is_noise) or after it.
            const bool same = header == cols && component_at + 1 >= cols.size();
            const auto pos = column_positions(cols, header);
            const std::size_t cell_col = static_cast<std::size_t>(
                std::find(header.begin(), header.end(), "cell") - header.begin());
            const std::string component = std::to_string(in.component);

            std::ifstream f(in.path, std::ios::binary);
            std::string line;
            std::getline(f, line);  // header
            while (std::getline(f, line)) {
                strip_cr(line);
                if (line.empty()) continue;
                if (same) {
                    // Only the cell field changes; the fields before it are
                    // numbers (transcript_id), so the commas can be counted.
                    std::size_t begin = 0;
                    for (std::size_t k = 0; k < cell_col; ++k) {
                        begin = line.find(',', begin);
                        if (begin == std::string::npos) {
                            throw std::runtime_error("malformed row in '" + in.path + "'");
                        }
                        ++begin;
                    }
                    std::size_t end = line.find(',', begin);
                    if (end == std::string::npos) end = line.size();
                    out.write(line.data(), static_cast<std::streamsize>(begin));
                    out << offset_cell_name(line.substr(begin, end - begin), in.cell_offset);
                    if (component_at == cols.size()) {
                        out.write(line.data() + end, static_cast<std::streamsize>(line.size() - end));
                        out << ',' << component;
                    } else {
                        // Before the last field; the cell field is not the last one.
                        const std::size_t last = line.rfind(',');
                        if (last == std::string::npos || last < end) {
                            throw std::runtime_error("malformed row in '" + in.path + "'");
                        }
                        out.write(line.data() + end, static_cast<std::streamsize>(last - end));
                        out << ',' << component;
                        out.write(line.data() + last, static_cast<std::streamsize>(line.size() - last));
                    }
                } else {
                    auto fields = split_fields(line, ',');
                    if (fields.size() != header.size()) {
                        throw std::runtime_error("row with " + std::to_string(fields.size()) +
                                                 " fields under a header of " +
                                                 std::to_string(header.size()) + " in '" + in.path + "'");
                    }
                    fields[cell_col] = offset_cell_name(fields[cell_col], in.cell_offset);
                    for (std::size_t c = 0; c <= cols.size(); ++c) {
                        if (c == component_at) out << (c ? "," : "") << component;
                        if (c == cols.size()) break;
                        if (c || component_at == 0) out << ',';
                        if (pos[c] >= 0) out << fields[static_cast<std::size_t>(pos[c])];
                    }
                }
                out << '\n';
                ++n_rows;
            }
            if (f.bad()) throw std::runtime_error("cannot read '" + in.path + "'");
        }
        close_checked(out, tmp);
    });
    return n_rows;
}

// ============================================================================
// Parquet tables
// ============================================================================

namespace {

std::unique_ptr<parquet::arrow::FileReader> open_parquet(const std::string& path) {
    auto input = arrow_unwrap(arrow::io::ReadableFile::Open(path), "open parquet input");
    parquet::arrow::FileReaderBuilder builder;
    arrow_check(builder.Open(input), "open parquet file");
    // One batch at a time: with pre-buffering the reader pulls a whole row
    // group's column chunks into memory before decoding the first row, and a
    // merge that walks many files would hold one row group per file at once
    // (the polygons of a whole kidney peak at 2.4 GiB that way).
    parquet::ArrowReaderProperties properties;
    properties.set_pre_buffer(false);
    builder.properties(properties);
    auto reader = arrow_unwrap(builder.Build(), "parquet reader");
    reader->set_batch_size(65536);
    return reader;
}

/// Returns the merge's buffers to the system: Arrow's pool keeps freed blocks,
/// so a merge over many files would show the sum of its files as resident.
void release_arrow_memory() {
    arrow::default_memory_pool()->ReleaseUnused();
}

std::shared_ptr<arrow::Array> offset_cell_array(const std::shared_ptr<arrow::Array>& arr,
                                                std::int64_t offset) {
    if (arr->type_id() != arrow::Type::STRING) {
        throw std::runtime_error("the 'cell' column is not a string column");
    }
    const auto& strings = static_cast<const arrow::StringArray&>(*arr);
    arrow::StringBuilder builder;
    arrow_check(builder.Reserve(strings.length()), "reserve strings");
    for (std::int64_t i = 0; i < strings.length(); ++i) {
        if (strings.IsNull(i)) {
            arrow_check(builder.AppendNull(), "append null");
        } else {
            arrow_check(builder.Append(offset_cell_name(std::string(strings.GetView(i)), offset)),
                        "append string");
        }
    }
    return arrow_unwrap(builder.Finish(), "finish strings");
}

} // namespace

std::int64_t merge_parquet_tables(const std::vector<ComponentFile>& inputs, const std::string& out_path) {
    std::vector<std::shared_ptr<arrow::Schema>> schemas;
    for (const auto& in : inputs) {
        auto reader = open_parquet(in.path);
        std::shared_ptr<arrow::Schema> schema;
        arrow_check(reader->GetSchema(&schema), "read parquet schema");
        if (schema->GetFieldIndex("cell") < 0) throw std::runtime_error("'" + in.path + "' has no 'cell' column");
        if (schema->GetFieldIndex("component") >= 0) {
            throw std::runtime_error("'" + in.path + "' already has a 'component' column");
        }
        schemas.push_back(schema);
    }
    if (schemas.empty()) throw std::runtime_error("no tables to merge");

    std::vector<std::vector<std::string>> names;
    for (const auto& s : schemas) names.push_back(s->field_names());
    const std::vector<std::string> cols = union_columns(names);
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (const auto& name : cols) {
        std::shared_ptr<arrow::Field> field;
        for (const auto& s : schemas) {
            const auto f = s->GetFieldByName(name);
            if (!f) continue;
            if (field && !field->type()->Equals(f->type())) {
                throw std::runtime_error("column '" + name + "' has different types in the component outputs");
            }
            if (!field) field = f;
        }
        fields.push_back(field->WithNullable(true));
    }
    const std::size_t component_at = component_position(cols);
    fields.insert(fields.begin() + static_cast<std::ptrdiff_t>(component_at), arrow::field("component", arrow::int32()));
    const auto metadata = schemas.front()->metadata();
    const auto schema = arrow::schema(fields, metadata);

    std::int64_t n_rows = 0;
    write_file_atomically(out_path, [&](const std::string& tmp) {
        auto sink = arrow_unwrap(arrow::io::FileOutputStream::Open(tmp), "open parquet output");
        auto writer = arrow_unwrap(
            parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink),
            "open parquet writer");
        if (metadata) arrow_check(writer->AddKeyValueMetadata(metadata), "attach parquet metadata");
        for (const auto& in : inputs) {
            auto reader = open_parquet(in.path);
            std::vector<int> groups(static_cast<std::size_t>(reader->num_row_groups()));
            for (std::size_t g = 0; g < groups.size(); ++g) groups[g] = static_cast<int>(g);
            auto batches = arrow_unwrap(reader->GetRecordBatchReader(groups), "parquet batches");
            while (true) {
                std::shared_ptr<arrow::RecordBatch> batch;
                arrow_check(batches->ReadNext(&batch), "read parquet batch");
                if (!batch) break;
                const std::int64_t n = batch->num_rows();
                std::vector<std::shared_ptr<arrow::Array>> columns;
                for (std::size_t c = 0; c < cols.size(); ++c) {
                    const int idx = batch->schema()->GetFieldIndex(cols[c]);
                    const auto& field = fields[c < component_at ? c : c + 1];
                    if (idx < 0) {
                        columns.push_back(arrow_unwrap(arrow::MakeArrayOfNull(field->type(), n), "null column"));
                    } else if (cols[c] == "cell") {
                        columns.push_back(offset_cell_array(batch->column(idx), in.cell_offset));
                    } else {
                        columns.push_back(batch->column(idx));
                    }
                }
                arrow::Int32Builder component;
                arrow_check(component.AppendValues(std::vector<std::int32_t>(static_cast<std::size_t>(n), in.component)),
                            "component column");
                columns.insert(columns.begin() + static_cast<std::ptrdiff_t>(component_at),
                               arrow_unwrap(component.Finish(), "component column"));
                const auto out_batch = arrow::RecordBatch::Make(schema, n, columns);
                arrow_check(writer->WriteRecordBatch(*out_batch), "write parquet batch");
                n_rows += n;
            }
        }
        arrow_check(writer->Close(), "close parquet writer");
        arrow_check(sink->Close(), "close parquet output");
    });
    release_arrow_memory();
    return n_rows;
}

std::int64_t concat_parquet_tables(const std::vector<std::string>& paths, const std::string& out_path) {
    if (paths.empty()) throw std::runtime_error("no tables to concatenate");
    std::shared_ptr<arrow::Schema> schema;
    for (const auto& path : paths) {
        std::shared_ptr<arrow::Schema> own;
        arrow_check(open_parquet(path)->GetSchema(&own), "read parquet schema");
        if (!schema) {
            schema = own;
        } else if (!schema->Equals(*own, /*check_metadata=*/false)) {
            throw std::runtime_error("'" + path + "' has another schema than '" + paths.front() + "'");
        }
    }
    std::int64_t n_rows = 0;
    write_file_atomically(out_path, [&](const std::string& tmp) {
        auto sink = arrow_unwrap(arrow::io::FileOutputStream::Open(tmp), "open parquet output");
        auto writer = arrow_unwrap(
            parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink),
            "open parquet writer");
        if (schema->metadata()) arrow_check(writer->AddKeyValueMetadata(schema->metadata()), "attach parquet metadata");
        for (const auto& path : paths) {
            auto reader = open_parquet(path);
            std::vector<int> groups(static_cast<std::size_t>(reader->num_row_groups()));
            for (std::size_t g = 0; g < groups.size(); ++g) groups[g] = static_cast<int>(g);
            auto batches = arrow_unwrap(reader->GetRecordBatchReader(groups), "parquet batches");
            while (true) {
                std::shared_ptr<arrow::RecordBatch> batch;
                arrow_check(batches->ReadNext(&batch), "read parquet batch");
                if (!batch) break;
                arrow_check(writer->WriteRecordBatch(*batch), "write parquet batch");
                n_rows += batch->num_rows();
            }
        }
        arrow_check(writer->Close(), "close parquet writer");
        arrow_check(sink->Close(), "close parquet output");
    });
    release_arrow_memory();
    return n_rows;
}

// ============================================================================
// GeoJSON polygons
// ============================================================================

namespace {

/// Renames the cell of one member of a FeatureCollection (a feature with
/// `id` and `properties.cell`) or a GeometryCollection (a geometry with a
/// string or integer `cell`).
void rename_member(nlohmann::json& m, std::int64_t offset) {
    if (m.contains("id") && m["id"].is_string()) m["id"] = offset_cell_name(m["id"].get<std::string>(), offset);
    if (m.contains("properties") && m["properties"].contains("cell") && m["properties"]["cell"].is_string()) {
        m["properties"]["cell"] = offset_cell_name(m["properties"]["cell"].get<std::string>(), offset);
    }
    if (m.contains("cell")) {
        if (m["cell"].is_number_integer()) {
            m["cell"] = m["cell"].get<std::int64_t>() + offset;
        } else if (m["cell"].is_string()) {
            m["cell"] = offset_cell_name(m["cell"].get<std::string>(), offset);
        }
    }
}

/// Streams the members (features or geometries) of a GeoJSON polygon file
/// without building the whole document: `on_member(layer, member)` for each
/// one ("" as the layer of a 2D file), `on_layer(layer)` for each layer of a
/// 3D file ({layer: collection}).
void for_each_polygon(const std::string& path, bool stack,
                      const std::function<void(const std::string&)>& on_layer,
                      const std::function<void(const std::string&, nlohmann::json&)>& on_member) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open '" + path + "'");
    using Event = nlohmann::json::parse_event_t;
    const int member_depth = stack ? 3 : 2;
    std::string layer;
    auto callback = [&](int depth, Event event, nlohmann::json& parsed) {
        if (stack && depth == 1 && event == Event::key) {
            layer = parsed.get<std::string>();
            on_layer(layer);
        }
        if (depth == member_depth && event == Event::object_end) {
            on_member(layer, parsed);
            return false;  // not kept in the document
        }
        return true;
    };
    // What is left of the document: the collection(s) without members.
    const nlohmann::json rest = nlohmann::json::parse(f, callback);
    (void)rest;
}

} // namespace

void merge_geojson_polygons(const std::vector<ComponentFile>& inputs, const std::string& out_path,
                            const std::string& format, bool stack) {
    const bool features = parse_polygon_format(format) == PolygonFormat::FeatureCollection;
    const std::string key = features ? "features" : "geometries";
    const std::string type = features ? "FeatureCollection" : "GeometryCollection";
    // The layout of save_polygons_geojson (nlohmann's sorted keys).
    const std::string head = "{\"" + key + "\":[";
    const std::string tail = "],\"type\":\"" + type + "\"}";

    if (!stack) {
        write_file_atomically(out_path, [&](const std::string& tmp) {
            std::ofstream out(tmp, std::ios::binary);
            if (!out) throw std::runtime_error("cannot open '" + tmp + "'");
            out << head;
            bool first = true;
            for (const auto& in : inputs) {
                for_each_polygon(in.path, false, [](const std::string&) {},
                                 [&](const std::string&, nlohmann::json& m) {
                    rename_member(m, in.cell_offset);
                    out << (first ? "" : ",") << m.dump();
                    first = false;
                });
            }
            out << tail;
            close_checked(out, tmp);
        });
        release_arrow_memory();
        return;
    }

    // 3D: {layer: collection}. Each component's file is read once; the
    // members of each layer go to a scratch file next to the output, which
    // is then copied under its key (in key order, as nlohmann writes them).
    std::map<std::string, std::string> layer_files;
    std::map<std::string, bool> layer_empty;
    auto cleanup = [&]() {
        for (const auto& [layer, path] : layer_files) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    };
    try {
        for (const auto& in : inputs) {
            std::string current;
            std::ofstream part;
            auto open_layer = [&](const std::string& layer) {
                if (part.is_open()) close_checked(part, layer_files[current]);
                auto it = layer_files.find(layer);
                if (it == layer_files.end()) {
                    const std::string path = out_path + ".layer" + std::to_string(layer_files.size()) + ".tmp";
                    it = layer_files.emplace(layer, path).first;
                    layer_empty[layer] = true;
                    part.open(path, std::ios::binary | std::ios::trunc);
                } else {
                    part.open(it->second, std::ios::binary | std::ios::app);
                }
                if (!part) throw std::runtime_error("cannot open '" + it->second + "'");
                current = layer;
            };
            for_each_polygon(in.path, true, open_layer, [&](const std::string& layer, nlohmann::json& m) {
                rename_member(m, in.cell_offset);
                part << (layer_empty[layer] ? "" : ",") << m.dump();
                layer_empty[layer] = false;
            });
            if (part.is_open()) close_checked(part, layer_files[current]);
        }
        write_file_atomically(out_path, [&](const std::string& tmp) {
            std::ofstream out(tmp, std::ios::binary);
            if (!out) throw std::runtime_error("cannot open '" + tmp + "'");
            out << '{';
            bool first = true;
            for (const auto& [layer, path] : layer_files) {
                out << (first ? "" : ",") << nlohmann::json(layer).dump() << ':' << head;
                std::ifstream part(path, std::ios::binary);
                if (part.peek() != std::ifstream::traits_type::eof()) out << part.rdbuf();
                out << tail;
                first = false;
            }
            out << '}';
            close_checked(out, tmp);
        });
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

// ============================================================================
// Count matrices
// ============================================================================

void merge_loom_files(const std::vector<ComponentFile>& inputs, const std::string& out_path) {
    std::vector<LoomInput> loom(inputs.size());
    std::vector<std::vector<std::string>> genes(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        loom[i].file = open_h5(inputs[i].path);
        genes[i] = read_strings(loom[i].file, "row_attrs/Name");
        H5Handle ds(H5Dopen2(loom[i].file, "matrix", H5P_DEFAULT));
        h5check(ds, "open matrix of '" + inputs[i].path + "'");
        const auto dims = dataset_dims(ds);
        if (dims.size() != 2 || dims[0] != genes[i].size()) {
            throw std::runtime_error("unexpected matrix shape in '" + inputs[i].path + "'");
        }
        loom[i].n_genes = static_cast<std::int64_t>(dims[0]);
        loom[i].n_cells = static_cast<std::int64_t>(dims[1]);
    }
    const auto all_genes = union_gene_names(genes);
    std::int64_t n_cells = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        loom[i].gene_pos = gene_positions(genes[i], all_genes);
        n_cells += loom[i].n_cells;
    }
    const auto n_genes = static_cast<std::int64_t>(all_genes.size());

    // Column attributes present in every input with the same value class.
    std::vector<std::pair<std::string, char>> attrs;
    for (const auto& name : group_members(loom.front().file, "col_attrs")) {
        if (name == "Name" || name == "CellID" || name == "component") continue;
        const char cls = dataset_class(loom.front().file, "col_attrs/" + name);
        bool everywhere = cls != '?';
        for (std::size_t i = 1; i < loom.size() && everywhere; ++i) {
            everywhere = h5_exists(loom[i].file, "col_attrs/" + name) &&
                         dataset_class(loom[i].file, "col_attrs/" + name) == cls;
        }
        if (everywhere) attrs.emplace_back(name, cls);
    }
    // Layers present in every input.
    std::vector<std::string> layers;
    for (const auto& name : group_members(loom.front().file, "layers")) {
        bool everywhere = true;
        for (std::size_t i = 1; i < loom.size() && everywhere; ++i) {
            everywhere = h5_exists(loom[i].file, "layers/" + name);
        }
        if (everywhere) layers.push_back(name);
    }

    write_file_atomically(out_path, [&](const std::string& tmp) {
        H5Handle fid(H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
        h5check(fid, "create '" + tmp + "'");
        copy_loom_matrix(loom, "matrix", fid, "matrix", n_genes, n_cells);
        {
            auto g = create_group(fid, "attrs");
            write_strings(g, "LOOM_SPEC_VERSION", {"3.0.0"});
        }
        {
            auto g = create_group(fid, "row_attrs");
            write_strings(g, "Name", all_genes);
        }
        {
            auto g = create_group(fid, "col_attrs");
            std::vector<std::string> names;
            std::vector<double> component;
            names.reserve(static_cast<std::size_t>(n_cells));
            component.reserve(static_cast<std::size_t>(n_cells));
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                for (const auto& n : read_strings(loom[i].file, "col_attrs/Name")) {
                    names.push_back(offset_cell_name(n, inputs[i].cell_offset));
                }
                component.insert(component.end(), static_cast<std::size_t>(loom[i].n_cells),
                                 static_cast<double>(inputs[i].component));
            }
            if (static_cast<std::int64_t>(names.size()) != n_cells) {
                throw std::runtime_error("cell names do not match the count matrices");
            }
            write_strings(g, "Name", names);
            std::vector<double> ids(static_cast<std::size_t>(n_cells));
            for (std::size_t k = 0; k < ids.size(); ++k) ids[k] = static_cast<double>(k + 1);
            write_numbers(g, "CellID", ids, H5T_NATIVE_DOUBLE);
            for (const auto& [name, cls] : attrs) {
                if (cls == 's') {
                    std::vector<std::string> values;
                    for (auto& in : loom) {
                        auto v = read_strings(in.file, "col_attrs/" + name);
                        values.insert(values.end(), v.begin(), v.end());
                    }
                    write_strings(g, name, values);
                } else {
                    std::vector<double> values;
                    for (auto& in : loom) {
                        auto v = read_numbers<double>(in.file, "col_attrs/" + name, H5T_NATIVE_DOUBLE);
                        values.insert(values.end(), v.begin(), v.end());
                    }
                    write_numbers(g, name, values, H5T_NATIVE_DOUBLE);
                }
            }
            write_numbers(g, "component", component, H5T_NATIVE_DOUBLE);
        }
        if (!layers.empty()) {
            auto g = create_group(fid, "layers");
            for (const auto& name : layers) {
                copy_loom_matrix(loom, "layers/" + name, g, name, n_genes, n_cells);
            }
        }
        h5check(H5Fflush(fid, H5F_SCOPE_GLOBAL), "flush '" + tmp + "'", 0);
    });
}

void merge_10x_h5_files(const std::vector<ComponentFile>& inputs, const std::string& out_path) {
    struct Input {
        H5Handle file;
        std::vector<int> gene_pos;
        std::vector<std::int64_t> indptr;
    };
    std::vector<Input> h5(inputs.size());
    std::vector<std::vector<std::string>> genes(inputs.size());
    bool integer_data = true;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        h5[i].file = open_h5(inputs[i].path);
        genes[i] = read_strings(h5[i].file, "matrix/features/name");
        h5[i].indptr = read_numbers<std::int64_t>(h5[i].file, "matrix/indptr", H5T_NATIVE_INT64);
        if (h5[i].indptr.empty()) throw std::runtime_error("empty indptr in '" + inputs[i].path + "'");
        H5Handle ds(H5Dopen2(h5[i].file, "matrix/data", H5P_DEFAULT));
        h5check(ds, "open matrix/data of '" + inputs[i].path + "'");
        H5Handle type(H5Dget_type(ds));
        const bool is_int = H5Tget_class(type) == H5T_INTEGER;
        if (i == 0) integer_data = is_int;
        else if (is_int != integer_data) throw std::runtime_error("count matrices of different value types");
    }
    const auto all_genes = union_gene_names(genes);
    std::int64_t n_cells = 0, nnz = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        h5[i].gene_pos = gene_positions(genes[i], all_genes);
        n_cells += static_cast<std::int64_t>(h5[i].indptr.size()) - 1;
        nnz += h5[i].indptr.back();
    }

    write_file_atomically(out_path, [&](const std::string& tmp) {
        H5Handle fid(H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
        h5check(fid, "create '" + tmp + "'");
        auto matrix = create_group(fid, "matrix");
        {
            auto features = create_group(matrix, "features");
            std::vector<std::string> barcodes;
            barcodes.reserve(static_cast<std::size_t>(n_cells));
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                for (const auto& b : read_strings(h5[i].file, "matrix/barcodes")) {
                    barcodes.push_back(offset_cell_name(b, inputs[i].cell_offset));
                }
            }
            write_strings(matrix, "barcodes", barcodes);
            write_strings(features, "id", all_genes);
            write_strings(features, "name", all_genes);
            write_strings(features, "feature_type", std::vector<std::string>(all_genes.size(), "Gene Expression"));
            write_strings(features, "genome", std::vector<std::string>(all_genes.size(), ""));
        }
        const hid_t value_type = integer_data ? H5T_NATIVE_INT32 : H5T_NATIVE_FLOAT;
        hsize_t dim = static_cast<hsize_t>(nnz);
        H5Handle space(H5Screate_simple(1, &dim, nullptr));
        H5Handle data_ds(H5Dcreate2(matrix, "data", value_type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
        h5check(data_ds, "create data");
        H5Handle index_ds(H5Dcreate2(matrix, "indices", H5T_NATIVE_INT32, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
        h5check(index_ds, "create indices");

        constexpr std::int64_t block = 1 << 20;
        std::vector<std::int32_t> int_buf, index_buf;
        std::vector<float> float_buf;
        std::int64_t out_offset = 0;
        std::vector<std::int64_t> indptr;
        indptr.reserve(static_cast<std::size_t>(n_cells) + 1);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            for (std::size_t k = 0; k + 1 < h5[i].indptr.size(); ++k) indptr.push_back(h5[i].indptr[k] + out_offset);
            H5Handle in_data(H5Dopen2(h5[i].file, "matrix/data", H5P_DEFAULT));
            H5Handle in_index(H5Dopen2(h5[i].file, "matrix/indices", H5P_DEFAULT));
            h5check(in_data, "open data");
            h5check(in_index, "open indices");
            const std::int64_t n = h5[i].indptr.back();
            for (std::int64_t start = 0; start < n; start += block) {
                const auto cnt = static_cast<hsize_t>(std::min(block, n - start));
                hsize_t in_off = static_cast<hsize_t>(start);
                hsize_t out_off = static_cast<hsize_t>(out_offset + start);
                H5Handle mspace(H5Screate_simple(1, &cnt, nullptr));
                auto copy = [&](hid_t in_ds, hid_t out_ds, hid_t type, void* buf, const char* what) {
                    H5Handle fspace(H5Dget_space(in_ds));
                    H5Sselect_hyperslab(fspace, H5S_SELECT_SET, &in_off, nullptr, &cnt, nullptr);
                    h5check(H5Dread(in_ds, type, mspace, fspace, H5P_DEFAULT, buf), std::string("read ") + what, 0);
                    if (out_ds == index_ds) {
                        for (hsize_t k = 0; k < cnt; ++k) {
                            index_buf[k] = h5[i].gene_pos.at(static_cast<std::size_t>(index_buf[k]));
                        }
                    }
                    H5Handle ospace(H5Dget_space(out_ds));
                    H5Sselect_hyperslab(ospace, H5S_SELECT_SET, &out_off, nullptr, &cnt, nullptr);
                    h5check(H5Dwrite(out_ds, type, mspace, ospace, H5P_DEFAULT, buf), std::string("write ") + what, 0);
                };
                if (integer_data) {
                    int_buf.resize(cnt);
                    copy(in_data, data_ds, H5T_NATIVE_INT32, int_buf.data(), "data");
                } else {
                    float_buf.resize(cnt);
                    copy(in_data, data_ds, H5T_NATIVE_FLOAT, float_buf.data(), "data");
                }
                index_buf.resize(cnt);
                copy(in_index, index_ds, H5T_NATIVE_INT32, index_buf.data(), "indices");
            }
            out_offset += n;
        }
        indptr.push_back(nnz);
        write_numbers(matrix, "indptr", indptr, H5T_NATIVE_INT64);
        write_numbers(matrix, "shape", std::vector<std::int64_t>{static_cast<std::int64_t>(all_genes.size()), n_cells},
                      H5T_NATIVE_INT64);
        h5check(H5Fflush(fid, H5F_SCOPE_GLOBAL), "flush '" + tmp + "'", 0);
    });
}

void merge_tsv_count_matrices(const std::vector<ComponentFile>& inputs, const std::string& out_path) {
    struct Input {
        std::ifstream f;
        std::vector<std::string> cells;
        std::string line;   ///< the next gene row, empty at the end
        std::string gene;
        void advance() {
            line.clear();
            gene.clear();
            while (std::getline(f, line)) {
                strip_cr(line);
                if (!line.empty()) break;
            }
            if (line.empty()) return;
            gene = line.substr(0, line.find('\t'));
        }
    };
    std::vector<Input> tsv(inputs.size());
    std::vector<std::vector<std::string>> genes(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        // Gene list first (the first field of every row), then reopen.
        {
            std::ifstream f(inputs[i].path);
            if (!f) throw std::runtime_error("cannot open '" + inputs[i].path + "'");
            std::string line;
            std::getline(f, line);
            while (std::getline(f, line)) {
                strip_cr(line);
                if (!line.empty()) genes[i].push_back(line.substr(0, line.find('\t')));
            }
        }
        tsv[i].f.open(inputs[i].path);
        std::string header;
        std::getline(tsv[i].f, header);
        strip_cr(header);
        auto fields = split_fields(header, '\t');
        tsv[i].cells.assign(fields.begin() + 1, fields.end());
        tsv[i].advance();
    }
    const auto all_genes = union_gene_names(genes);
    write_file_atomically(out_path, [&](const std::string& tmp) {
        std::ofstream out(tmp, std::ios::binary);
        if (!out) throw std::runtime_error("cannot open '" + tmp + "'");
        out << "gene";
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            for (const auto& c : tsv[i].cells) out << '\t' << offset_cell_name(c, inputs[i].cell_offset);
        }
        out << '\n';
        for (const auto& gene : all_genes) {
            out << gene;
            for (auto& in : tsv) {
                if (!in.line.empty() && in.gene == gene) {
                    out.write(in.line.data() + gene.size(), static_cast<std::streamsize>(in.line.size() - gene.size()));
                    in.advance();
                } else {
                    for (std::size_t c = 0; c < in.cells.size(); ++c) out << "\t0";
                }
            }
            out << '\n';
        }
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (!tsv[i].line.empty()) throw std::runtime_error("gene rows out of order in '" + inputs[i].path + "'");
        }
        close_checked(out, tmp);
    });
}

std::vector<std::string> count_matrix_gene_names(const std::string& path) {
    const std::string ext = std::filesystem::path(path).extension().string();
    if (ext == ".loom") {
        auto f = open_h5(path);
        return read_strings(f, "row_attrs/Name");
    }
    if (ext == ".h5") {
        auto f = open_h5(path);
        return read_strings(f, "matrix/features/name");
    }
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open '" + path + "'");
    std::vector<std::string> genes;
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        strip_cr(line);
        if (!line.empty()) genes.push_back(line.substr(0, line.find('\t')));
    }
    return genes;
}

} // namespace baysor
