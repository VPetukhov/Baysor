#include "baysor/chunked/component_merge.h"

#include "baysor/data_loading/data.h"
#include "baysor/reporting/output.h"
#include "baysor/utils/checkpoint_io.h"

#include "../reporting/output_internal.h"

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

using namespace output_detail;

namespace {

// ============================================================================
// Helpers
// ============================================================================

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
        h5check(H5Dread(ds, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), "read " + name);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = buf[i] ? buf[i] : "";
        H5Treclaim(mtype, space, H5P_DEFAULT, buf.data());
    } else {
        const std::size_t size = H5Tget_size(ftype);
        H5Handle mtype(H5Tcopy(H5T_C_S1));
        H5Tset_size(mtype, size);
        H5Tset_cset(mtype, H5Tget_cset(ftype));
        std::vector<char> buf(out.size() * size);
        h5check(H5Dread(ds, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), "read " + name);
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
    if (!out.empty()) h5check(H5Dread(ds, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()), "read " + name);
    return out;
}

/// Names of the members of a group (empty if the group does not exist).
std::vector<std::string> group_members(hid_t file, const std::string& group) {
    std::vector<std::string> names;
    if (!h5_exists(file, group)) return names;
    H5Handle g(H5Gopen2(file, group.c_str(), H5P_DEFAULT));
    h5check(g, "open group " + group);
    H5G_info_t info;
    h5check(H5Gget_info(g, &info), "group info " + group);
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

} // namespace

// ============================================================================
// Names
// ============================================================================

std::string offset_cell_name(const std::string& name, std::int64_t offset) {
    if (name.empty() || name == "0") return name;
    const std::int64_t id = cell_id_from_name(name);
    if (id <= 0 || name.compare(0, 5, "cell_") != 0) {
        throw std::runtime_error("unexpected cell name '" + name + "' in a component output");
    }
    return cell_name(id + offset);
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
        ParquetFile file(tmp, schema);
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
                arrow_check(file.writer->WriteRecordBatch(*out_batch), "write parquet batch");
                n_rows += n;
            }
        }
        file.close();
    });
    release_reader_memory();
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
        ParquetFile file(tmp, schema);
        for (const auto& path : paths) {
            auto reader = open_parquet(path);
            std::vector<int> groups(static_cast<std::size_t>(reader->num_row_groups()));
            for (std::size_t g = 0; g < groups.size(); ++g) groups[g] = static_cast<int>(g);
            auto batches = arrow_unwrap(reader->GetRecordBatchReader(groups), "parquet batches");
            while (true) {
                std::shared_ptr<arrow::RecordBatch> batch;
                arrow_check(batches->ReadNext(&batch), "read parquet batch");
                if (!batch) break;
                arrow_check(file.writer->WriteRecordBatch(*batch), "write parquet batch");
                n_rows += batch->num_rows();
            }
        }
        file.close();
    });
    release_reader_memory();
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
                            PolygonFormat fmt, bool stack) {
    // The layout of save_polygons_geojson (nlohmann's sorted keys).
    const std::string head = geojson_head(fmt);
    const std::string tail = geojson_tail(fmt);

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
        release_reader_memory();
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

namespace {

/// One 1-D range of an HDF5 dataset.
template <class T>
void read_h5_range(hid_t ds, hid_t mem_type, std::int64_t start, std::int64_t count, T* out,
                   const char* what) {
    if (count <= 0) return;
    H5Handle fspace(H5Dget_space(ds));
    const hsize_t off = static_cast<hsize_t>(start);
    const hsize_t cnt = static_cast<hsize_t>(count);
    h5check(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, &off, nullptr, &cnt, nullptr), what);
    H5Handle mspace(H5Screate_simple(1, &cnt, nullptr));
    h5check(mspace, what);
    h5check(H5Dread(ds, mem_type, mspace, fspace, H5P_DEFAULT, out), what);
}

/// The rows of several Loom matrices in cell order, genes mapped onto the
/// union list.
class LoomMatrixRows : public CountMatrixRowSource {
public:
    LoomMatrixRows(const std::vector<ComponentFile>& inputs,
                   const std::vector<std::vector<int>>& gene_pos,
                   const std::vector<std::pair<std::int64_t, std::int64_t>>& sizes,
                   const std::string& in_name)
        : name_(in_name) {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            Input in;
            in.file = open_h5(inputs[i].path);
            in.ds = H5Handle(H5Dopen2(in.file, in_name.c_str(), H5P_DEFAULT));
            h5check(in.ds, "open " + in_name + " of '" + inputs[i].path + "'");
            const auto dims = dataset_dims(in.ds);
            if (dims.size() != 2 || static_cast<std::int64_t>(dims[0]) != sizes[i].first ||
                static_cast<std::int64_t>(dims[1]) != sizes[i].second) {
                throw std::runtime_error("unexpected shape of " + in_name + " in '" +
                                         inputs[i].path + "'");
            }
            in.n_genes = sizes[i].first;
            in.n_cells = sizes[i].second;
            in.gene_pos = gene_pos[i];
            inputs_.push_back(std::move(in));
        }
    }

    bool next() override {
        while (true) {
            if (input_ >= inputs_.size()) return false;
            Input& in = inputs_[input_];
            if (cell_ >= in.n_cells) {
                global_offset_ += in.n_cells;
                ++input_;
                cell_ = 0;
                block_start_ = 0;
                block_n_ = 0;
                continue;
            }
            if (cell_ >= block_start_ + block_n_) {
                block_start_ = cell_;
                block_n_ = std::min<std::int64_t>(128, in.n_cells - block_start_);
                block_.assign(static_cast<std::size_t>(in.n_genes * block_n_), 0.0f);
                if (in.n_genes > 0) {
                    H5Handle fspace(H5Dget_space(in.ds));
                    const hsize_t off[2] = {0, static_cast<hsize_t>(block_start_)};
                    const hsize_t cnt[2] = {static_cast<hsize_t>(in.n_genes),
                                            static_cast<hsize_t>(block_n_)};
                    h5check(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, off, nullptr, cnt, nullptr),
                            "select " + name_);
                    H5Handle mspace(H5Screate_simple(2, cnt, nullptr));
                    h5check(H5Dread(in.ds, H5T_NATIVE_FLOAT, mspace, fspace, H5P_DEFAULT,
                                    block_.data()), "read " + name_);
                }
            }
            const std::int64_t local = cell_ - block_start_;
            row_.cell = static_cast<std::int32_t>(global_offset_ + cell_ + 1);
            row_.genes.clear();
            row_.values.clear();
            for (std::int64_t g = 0; g < in.n_genes; ++g) {
                const float v = block_[static_cast<std::size_t>(g * block_n_ + local)];
                if (v == 0.0f) continue;
                row_.genes.push_back(in.gene_pos[static_cast<std::size_t>(g)]);
                row_.values.push_back(v);
            }
            ++cell_;
            return true;
        }
    }
    const CountMatrixRow& row() const override { return row_; }

private:
    struct Input {
        H5Handle file;
        H5Handle ds;
        std::int64_t n_genes = 0, n_cells = 0;
        std::vector<int> gene_pos;
    };
    std::string name_;
    std::vector<Input> inputs_;
    std::size_t input_ = 0;
    std::int64_t global_offset_ = 0;
    std::int64_t cell_ = 0;
    std::int64_t block_start_ = 0, block_n_ = 0;
    std::vector<float> block_;
    CountMatrixRow row_;
};

/// The rows of several 10x matrices in cell order, genes mapped onto the union
/// list.
class TenxMatrixRows : public CountMatrixRowSource {
    struct Input {
        H5Handle file;
        H5Handle data_ds;
        H5Handle index_ds;
        std::int64_t n_cells = 0;
        std::int64_t nnz = 0;
        std::vector<std::int64_t> indptr;
        std::vector<int> gene_pos;
    };
public:
    TenxMatrixRows(const std::vector<ComponentFile>& inputs,
                   const std::vector<std::vector<int>>& gene_pos,
                   const std::vector<std::int64_t>& n_cells, bool integer_data)
        : integer_data_(integer_data) {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            Input in;
            in.file = open_h5(inputs[i].path);
            in.n_cells = n_cells[i];
            in.indptr = read_numbers<std::int64_t>(in.file, "matrix/indptr", H5T_NATIVE_INT64);
            if (static_cast<std::int64_t>(in.indptr.size()) != in.n_cells + 1) {
                throw std::runtime_error("unexpected indptr in '" + inputs[i].path + "'");
            }
            in.nnz = in.indptr.back();
            in.data_ds = H5Handle(H5Dopen2(in.file, "matrix/data", H5P_DEFAULT));
            in.index_ds = H5Handle(H5Dopen2(in.file, "matrix/indices", H5P_DEFAULT));
            h5check(in.data_ds, "open matrix/data of '" + inputs[i].path + "'");
            h5check(in.index_ds, "open matrix/indices of '" + inputs[i].path + "'");
            in.gene_pos = gene_pos[i];
            inputs_.push_back(std::move(in));
        }
    }

    bool next() override {
        while (true) {
            if (input_ >= inputs_.size()) return false;
            Input& in = inputs_[input_];
            if (cell_ >= in.n_cells) {
                global_offset_ += in.n_cells;
                ++input_;
                cell_ = 0;
                buf_start_ = 0;
                buf_count_ = 0;
                continue;
            }
            row_.cell = static_cast<std::int32_t>(global_offset_ + cell_ + 1);
            row_.genes.clear();
            row_.values.clear();
            std::int64_t pos = in.indptr[static_cast<std::size_t>(cell_)];
            const std::int64_t end = in.indptr[static_cast<std::size_t>(cell_ + 1)];
            if (end < pos || end > in.nnz) {
                throw std::runtime_error("bad indptr in a split component count matrix");
            }
            while (pos < end) {
                if (pos < buf_start_ || pos >= buf_start_ + buf_count_) load_block(in, pos);
                const std::int64_t take = std::min(end, buf_start_ + buf_count_) - pos;
                const std::int64_t at = pos - buf_start_;
                for (std::int64_t k = 0; k < take; ++k) {
                    const std::int64_t idx = at + k;
                    const int gene = in.gene_pos.at(
                        static_cast<std::size_t>(indices_[static_cast<std::size_t>(idx)]));
                    row_.genes.push_back(gene);
                    row_.values.push_back(integer_data_
                        ? static_cast<float>(data_int_[static_cast<std::size_t>(idx)])
                        : data_float_[static_cast<std::size_t>(idx)]);
                }
                pos += take;
            }
            ++cell_;
            return true;
        }
    }
    const CountMatrixRow& row() const override { return row_; }

private:
    void load_block(Input& in, std::int64_t pos) {
        constexpr std::int64_t kBlock = 1 << 20;
        buf_start_ = pos;
        buf_count_ = std::min(kBlock, in.nnz - pos);
        indices_.resize(static_cast<std::size_t>(buf_count_));
        read_h5_range<std::int32_t>(in.index_ds, H5T_NATIVE_INT32, pos, buf_count_,
                                    indices_.data(), "read matrix/indices");
        if (integer_data_) {
            data_int_.resize(static_cast<std::size_t>(buf_count_));
            read_h5_range<std::int32_t>(in.data_ds, H5T_NATIVE_INT32, pos, buf_count_,
                                        data_int_.data(), "read matrix/data");
        } else {
            data_float_.resize(static_cast<std::size_t>(buf_count_));
            read_h5_range<float>(in.data_ds, H5T_NATIVE_FLOAT, pos, buf_count_,
                                 data_float_.data(), "read matrix/data");
        }
    }

    bool integer_data_ = true;
    std::vector<Input> inputs_;
    std::size_t input_ = 0;
    std::int64_t global_offset_ = 0;
    std::int64_t cell_ = 0;
    std::int64_t buf_start_ = 0, buf_count_ = 0;
    std::vector<std::int32_t> indices_;
    std::vector<std::int32_t> data_int_;
    std::vector<float> data_float_;
    CountMatrixRow row_;
};

/// The rows of several gene-major TSV count matrices in cell order. Each input
/// is transposed once into a temporary dense float file (gene x cell, in the
/// same order), so the merge streams blocks of cells without holding a piece.
class TsvMatrixRows : public CountMatrixRowSource {
public:
    TsvMatrixRows(const std::vector<ComponentFile>& inputs,
                  const std::vector<std::vector<int>>& gene_pos,
                  const std::string& cache_prefix) {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            Input in;
            in.cache = cache_prefix + "." + std::to_string(i) + ".tmp";
            in.gene_pos = gene_pos[i];
            std::ifstream f(inputs[i].path);
            if (!f) throw std::runtime_error("cannot open '" + inputs[i].path + "'");
            std::string header;
            std::getline(f, header);
            strip_cr(header);
            auto fields = split_fields(header, '\t');
            in.n_cells = static_cast<std::int64_t>(fields.size()) - 1;
            if (in.n_cells < 0) throw std::runtime_error("bad TSV header in '" + inputs[i].path + "'");
            std::ofstream cache(in.cache, std::ios::binary | std::ios::trunc);
            if (!cache) throw std::runtime_error("cannot create '" + in.cache + "'");
            std::string line;
            std::int64_t n_genes = 0;
            std::vector<float> row(static_cast<std::size_t>(in.n_cells));
            while (std::getline(f, line)) {
                strip_cr(line);
                if (line.empty()) continue;
                auto v = split_fields(line, '\t');
                if (static_cast<std::int64_t>(v.size()) != in.n_cells + 1) {
                    throw std::runtime_error("row with " + std::to_string(v.size()) +
                                             " fields in '" + inputs[i].path + "'");
                }
                for (std::int64_t c = 0; c < in.n_cells; ++c) {
                    row[static_cast<std::size_t>(c)] =
                        std::strtof(v[static_cast<std::size_t>(c + 1)].c_str(), nullptr);
                }
                cache.write(reinterpret_cast<const char*>(row.data()),
                            static_cast<std::streamsize>(row.size() * sizeof(float)));
                if (!cache) throw std::runtime_error("cannot write '" + in.cache + "'");
                ++n_genes;
            }
            cache.close();
            in.n_genes = n_genes;
            inputs_.push_back(std::move(in));
        }
    }
    ~TsvMatrixRows() override {
        std::error_code ec;
        for (const auto& in : inputs_) std::filesystem::remove(in.cache, ec);
    }

    bool next() override {
        while (true) {
            if (input_ >= inputs_.size()) return false;
            Input& in = inputs_[input_];
            if (cell_ >= in.n_cells) {
                global_offset_ += in.n_cells;
                ++input_;
                cell_ = 0;
                block_start_ = 0;
                block_n_ = 0;
                data_.close();
                data_.clear();
                continue;
            }
            if (cell_ >= block_start_ + block_n_) {
                if (!data_.is_open()) {
                    data_.open(in.cache, std::ios::binary);
                    if (!data_) throw std::runtime_error("cannot read '" + in.cache + "'");
                }
                block_start_ = cell_;
                block_n_ = std::min<std::int64_t>(128, in.n_cells - block_start_);
                block_.assign(static_cast<std::size_t>(in.n_genes * block_n_), 0.0f);
                for (std::int64_t g = 0; g < in.n_genes; ++g) {
                    const auto off = static_cast<std::streamoff>(
                        (g * in.n_cells + block_start_) * static_cast<std::int64_t>(sizeof(float)));
                    data_.seekg(off);
                    data_.read(reinterpret_cast<char*>(
                                   block_.data() + static_cast<std::size_t>(g * block_n_)),
                               static_cast<std::streamsize>(block_n_ * sizeof(float)));
                    if (!data_) throw std::runtime_error("truncated transpose cache");
                }
            }
            const std::int64_t local = cell_ - block_start_;
            row_.cell = static_cast<std::int32_t>(global_offset_ + cell_ + 1);
            row_.genes.clear();
            row_.values.clear();
            for (std::int64_t g = 0; g < in.n_genes; ++g) {
                const float v = block_[static_cast<std::size_t>(g * block_n_ + local)];
                if (v == 0.0f) continue;
                row_.genes.push_back(in.gene_pos[static_cast<std::size_t>(g)]);
                row_.values.push_back(v);
            }
            ++cell_;
            return true;
        }
    }
    const CountMatrixRow& row() const override { return row_; }

private:
    struct Input {
        std::string cache;
        std::int64_t n_genes = 0, n_cells = 0;
        std::vector<int> gene_pos;
    };
    std::vector<Input> inputs_;
    std::size_t input_ = 0;
    std::int64_t global_offset_ = 0;
    std::int64_t cell_ = 0;
    std::int64_t block_start_ = 0, block_n_ = 0;
    std::ifstream data_;
    std::vector<float> block_;
    CountMatrixRow row_;
};

} // namespace

void merge_loom_files(const std::vector<ComponentFile>& inputs, const std::string& out_path) {
    std::vector<std::vector<std::string>> genes(inputs.size());
    std::vector<std::vector<std::string>> cells(inputs.size());
    std::vector<std::pair<std::int64_t, std::int64_t>> sizes(inputs.size());
    std::vector<H5Handle> files;
    files.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        files.push_back(open_h5(inputs[i].path));
        genes[i] = read_strings(files[i], "row_attrs/Name");
        cells[i] = read_strings(files[i], "col_attrs/Name");
        H5Handle ds(H5Dopen2(files[i], "matrix", H5P_DEFAULT));
        h5check(ds, "open matrix of '" + inputs[i].path + "'");
        const auto dims = dataset_dims(ds);
        if (dims.size() != 2 || dims[0] != genes[i].size()) {
            throw std::runtime_error("unexpected matrix shape in '" + inputs[i].path + "'");
        }
        sizes[i] = {static_cast<std::int64_t>(dims[0]), static_cast<std::int64_t>(dims[1])};
        if (static_cast<std::size_t>(sizes[i].second) != cells[i].size()) {
            throw std::runtime_error("cell names do not match the count matrix in '" +
                                     inputs[i].path + "'");
        }
    }
    const auto all_genes = union_gene_names(genes);
    std::int64_t n_cells = 0;
    for (const auto& s : sizes) n_cells += s.second;
    const auto n_genes = static_cast<std::int64_t>(all_genes.size());
    std::vector<std::vector<int>> gene_pos(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) gene_pos[i] = gene_positions(genes[i], all_genes);

    // Column attributes present in every input with the same value class.
    std::vector<std::pair<std::string, char>> attrs;
    for (const auto& name : group_members(files.front(), "col_attrs")) {
        if (name == "Name" || name == "CellID" || name == "component") continue;
        const char cls = dataset_class(files.front(), "col_attrs/" + name);
        bool everywhere = cls != '?';
        for (std::size_t i = 1; i < files.size() && everywhere; ++i) {
            everywhere = h5_exists(files[i], "col_attrs/" + name) &&
                         dataset_class(files[i], "col_attrs/" + name) == cls;
        }
        if (everywhere) attrs.emplace_back(name, cls);
    }
    std::vector<std::string> layers;
    for (const auto& name : group_members(files.front(), "layers")) {
        bool everywhere = true;
        for (std::size_t i = 1; i < files.size() && everywhere; ++i) {
            everywhere = h5_exists(files[i], "layers/" + name);
        }
        if (everywhere) layers.push_back(name);
    }

    std::vector<std::string> all_cells;
    std::vector<double> component;
    all_cells.reserve(static_cast<std::size_t>(n_cells));
    component.reserve(static_cast<std::size_t>(n_cells));
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        for (const auto& name : cells[i]) {
            all_cells.push_back(offset_cell_name(name, inputs[i].cell_offset));
        }
        component.insert(component.end(), static_cast<std::size_t>(sizes[i].second),
                         static_cast<double>(inputs[i].component));
    }
    if (static_cast<std::int64_t>(all_cells.size()) != n_cells) {
        throw std::runtime_error("cell names do not match the count matrices");
    }
    LoomColAttrs col_attrs;
    for (const auto& [name, cls] : attrs) {
        if (cls == 's') {
            std::vector<std::string> values;
            for (std::size_t i = 0; i < files.size(); ++i) {
                auto v = read_strings(files[i], "col_attrs/" + name);
                values.insert(values.end(), v.begin(), v.end());
            }
            col_attrs[name] = std::move(values);
        } else {
            std::vector<double> values;
            for (std::size_t i = 0; i < files.size(); ++i) {
                auto v = read_numbers<double>(files[i], "col_attrs/" + name, H5T_NATIVE_DOUBLE);
                values.insert(values.end(), v.begin(), v.end());
            }
            col_attrs[name] = std::move(values);
        }
    }
    col_attrs["component"] = component;

    LoomMatrixRows matrix_rows(inputs, gene_pos, sizes, "matrix");
    std::vector<std::unique_ptr<LoomMatrixRows>> layer_sources;
    LoomLayerRows layer_rows;
    for (const auto& name : layers) {
        layer_sources.push_back(std::make_unique<LoomMatrixRows>(
            inputs, gene_pos, sizes, "layers/" + name));
        layer_rows.emplace_back(name, layer_sources.back().get());
    }
    save_matrix_rows_to_loom(matrix_rows, layer_rows, n_cells,
                             static_cast<int>(n_genes), all_genes, all_cells, out_path,
                             col_attrs);
}

void merge_10x_h5_files(const std::vector<ComponentFile>& inputs, const std::string& out_path) {
    std::vector<std::vector<std::string>> genes(inputs.size());
    std::vector<std::vector<std::string>> cells(inputs.size());
    std::vector<std::int64_t> n_cells(inputs.size());
    std::int64_t nnz = 0;
    bool integer_data = true;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        H5Handle file = open_h5(inputs[i].path);
        genes[i] = read_strings(file, "matrix/features/name");
        cells[i] = read_strings(file, "matrix/barcodes");
        const auto indptr = read_numbers<std::int64_t>(file, "matrix/indptr", H5T_NATIVE_INT64);
        if (indptr.size() < 2 || indptr.size() - 1 != cells[i].size()) {
            throw std::runtime_error("unexpected indptr in '" + inputs[i].path + "'");
        }
        H5Handle ds(H5Dopen2(file, "matrix/data", H5P_DEFAULT));
        h5check(ds, "open matrix/data of '" + inputs[i].path + "'");
        H5Handle type(H5Dget_type(ds));
        const bool is_int = H5Tget_class(type) == H5T_INTEGER;
        if (i == 0) integer_data = is_int;
        else if (is_int != integer_data) throw std::runtime_error("count matrices of different value types");
        n_cells[i] = static_cast<std::int64_t>(cells[i].size());
        nnz += indptr.back();
    }
    const auto all_genes = union_gene_names(genes);
    std::vector<std::vector<int>> gene_pos(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) gene_pos[i] = gene_positions(genes[i], all_genes);
    std::int64_t total_cells = 0;
    std::vector<std::string> all_cells;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        total_cells += n_cells[i];
        for (const auto& b : cells[i]) {
            all_cells.push_back(offset_cell_name(b, inputs[i].cell_offset));
        }
    }
    TenxMatrixRows rows(inputs, gene_pos, n_cells, integer_data);
    save_matrix_rows_to_10x_h5(rows, nnz, total_cells, static_cast<int>(all_genes.size()),
                               all_genes, all_cells, out_path, integer_data);
}

void merge_tsv_count_matrices(const std::vector<ComponentFile>& inputs, const std::string& out_path) {
    std::vector<std::vector<std::string>> genes(inputs.size());
    std::vector<std::vector<std::string>> cells(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        std::ifstream f(inputs[i].path);
        if (!f) throw std::runtime_error("cannot open '" + inputs[i].path + "'");
        std::string line;
        std::getline(f, line);
        strip_cr(line);
        auto header = split_fields(line, '\t');
        cells[i].assign(header.begin() + 1, header.end());
        while (std::getline(f, line)) {
            strip_cr(line);
            if (!line.empty()) genes[i].push_back(line.substr(0, line.find('\t')));
        }
    }
    const auto all_genes = union_gene_names(genes);
    std::vector<std::vector<int>> gene_pos(inputs.size());
    std::vector<std::string> all_cells;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        gene_pos[i] = gene_positions(genes[i], all_genes);
        for (const auto& c : cells[i]) all_cells.push_back(offset_cell_name(c, inputs[i].cell_offset));
    }
    TsvMatrixRows rows(inputs, gene_pos, out_path + ".tsvsrc");
    save_matrix_rows_to_tsv(rows, static_cast<std::int64_t>(all_cells.size()),
                            static_cast<int>(all_genes.size()), all_genes, all_cells, out_path);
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
