#include "baysor/chunked/chunk_polygon_merge.h"

#include "baysor/data_loading/data.h"
#include "baysor/reporting/output.h"
#include "baysor/utils/file_io.h"

#include "../reporting/output_internal.h"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/file_reader.h>
#include <parquet/arrow/writer.h>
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

std::string offset_cell_name(const std::string& name, std::int64_t offset) {
    if (name.empty()) return name;
    const std::int64_t id = cell_id_from_name(name);
    const std::size_t prefix_len = sizeof(kCellNamePrefix) - 1;
    if (id <= 0 || name.compare(0, prefix_len, kCellNamePrefix) != 0) {
        throw std::runtime_error("unexpected cell name '" + name + "' in a section output");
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

std::int64_t write_polygon_table(const std::vector<SectionFile>& inputs,
                                 const std::string& out_path, bool with_section) {
    if (inputs.empty()) throw std::runtime_error("no tables to merge");
    if (!with_section && inputs.size() == 1 && inputs.front().cell_offset == 0) {
        const auto metadata = parquet::ParquetFileReader::OpenFile(inputs.front().path)->metadata();
        if (metadata->num_row_groups() <= 1) {
            const std::int64_t n_rows = metadata->num_rows();
            std::error_code ec;
            std::filesystem::copy_file(inputs.front().path, out_path,
                                       std::filesystem::copy_options::overwrite_existing, ec);
            if (ec) {
                throw std::runtime_error("cannot copy '" + inputs.front().path + "' to '" +
                                         out_path + "': " + ec.message());
            }
            return n_rows;
        }
    }
    std::shared_ptr<arrow::Schema> schema;
    for (const auto& in : inputs) {
        std::shared_ptr<arrow::Schema> own;
        arrow_check(open_parquet(in.path)->GetSchema(&own), "read parquet schema");
        if (own->GetFieldIndex("cell") < 0) {
            throw std::runtime_error("'" + in.path + "' has no 'cell' column");
        }
        if (own->GetFieldIndex("section") >= 0) {
            throw std::runtime_error("'" + in.path + "' already has a 'section' column");
        }
        if (!schema) {
            schema = own;
        } else if (!schema->Equals(*own, /*check_metadata=*/false)) {
            throw std::runtime_error("'" + in.path + "' has another schema than '" +
                                     inputs.front().path + "'");
        }
    }
    std::vector<std::shared_ptr<arrow::Field>> fields = schema->fields();
    if (with_section) fields.push_back(arrow::field("section", arrow::int32()));
    const auto out_schema = arrow::schema(fields, schema->metadata());
    const int cell_index = schema->GetFieldIndex("cell");
    const int n_fields = schema->num_fields();

    std::int64_t n_rows = 0;
    write_file_atomically(out_path, [&](const std::string& tmp) {
        ParquetFile file(tmp, out_schema);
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
                if (!with_section && in.cell_offset == 0) {
                    arrow_check(file.writer->WriteRecordBatch(*batch), "write parquet batch");
                    n_rows += n;
                    continue;
                }
                std::vector<std::shared_ptr<arrow::Array>> columns;
                columns.reserve(static_cast<std::size_t>(n_fields) + (with_section ? 1 : 0));
                for (int c = 0; c < n_fields; ++c) {
                    if (c == cell_index && in.cell_offset != 0) {
                        columns.push_back(offset_cell_array(batch->column(c), in.cell_offset));
                    } else {
                        columns.push_back(batch->column(c));
                    }
                }
                if (with_section) {
                    arrow::Int32Builder section;
                    arrow_check(section.AppendValues(
                                    std::vector<std::int32_t>(static_cast<std::size_t>(n),
                                                              in.section)),
                                "section column");
                    columns.push_back(arrow_unwrap(section.Finish(), "section column"));
                }
                const auto out_batch = arrow::RecordBatch::Make(out_schema, n, columns);
                arrow_check(file.writer->WriteRecordBatch(*out_batch), "write parquet batch");
                n_rows += n;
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

namespace {

/// Appends the members of a GeoJSON polygon file whose cells need no renaming
/// (`cell_offset == 0`): the bytes between `head` and `tail` are copied
/// verbatim after checking the layout, so the fragment is not parsed.
void append_geojson_payload(const std::string& path, const std::string& head,
                            const std::string& tail, std::ostream& out, bool* first) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open '" + path + "'");
    const std::streamoff end = f.tellg();
    if (end < 0 || static_cast<std::size_t>(end) < head.size() + tail.size()) {
        throw std::runtime_error("polygon fragment '" + path + "' has an unexpected layout");
    }
    const std::size_t size = static_cast<std::size_t>(end);
    std::string part(head.size(), '\0');
    f.seekg(0);
    f.read(part.data(), static_cast<std::streamsize>(part.size()));
    if (!f || part != head) {
        throw std::runtime_error("polygon fragment '" + path + "' has an unexpected layout");
    }
    part.assign(tail.size(), '\0');
    f.seekg(static_cast<std::streamoff>(size - tail.size()));
    f.read(part.data(), static_cast<std::streamsize>(part.size()));
    if (!f || part != tail) {
        throw std::runtime_error("polygon fragment '" + path + "' has an unexpected layout");
    }
    const std::size_t middle = size - head.size() - tail.size();
    if (middle == 0) return;
    out << (*first ? "" : ",");
    *first = false;
    f.seekg(static_cast<std::streamoff>(head.size()));
    std::vector<char> buffer(std::size_t{1} << 20);
    std::size_t left = middle;
    while (left > 0) {
        const std::size_t n = std::min(left, buffer.size());
        f.read(buffer.data(), static_cast<std::streamsize>(n));
        if (!f || f.gcount() != static_cast<std::streamsize>(n)) {
            throw std::runtime_error("polygon fragment '" + path + "' is truncated");
        }
        out.write(buffer.data(), static_cast<std::streamsize>(n));
        left -= n;
    }
}

} // namespace

void merge_geojson_polygons(const std::vector<SectionFile>& inputs, const std::string& out_path,
                            PolygonFormat fmt, bool stack) {
    // The layout of save_polygons_geojson (nlohmann's sorted keys).
    const std::string head = geojson_head(fmt);
    const std::string tail = geojson_tail(fmt);

    if (!stack) {
        if (inputs.size() == 1 && inputs.front().cell_offset == 0) {
            std::error_code ec;
            std::filesystem::copy_file(inputs.front().path, out_path,
                                       std::filesystem::copy_options::overwrite_existing, ec);
            if (ec) {
                throw std::runtime_error("cannot copy '" + inputs.front().path + "' to '" +
                                         out_path + "': " + ec.message());
            }
            return;
        }
        write_file_atomically(out_path, [&](const std::string& tmp) {
            std::ofstream out(tmp, std::ios::binary);
            if (!out) throw std::runtime_error("cannot open '" + tmp + "'");
            out << head;
            bool first = true;
            for (const auto& in : inputs) {
                if (in.cell_offset == 0) {
                    append_geojson_payload(in.path, head, tail, out, &first);
                    continue;
                }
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

    // 3D: {layer: collection}. Each section's file is read once; the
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


} // namespace baysor
