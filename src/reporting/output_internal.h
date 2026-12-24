#pragma once

// Arrow and HDF5 helpers shared by the writers of output.cpp and the polygon
// merge of chunk_polygon_merge.cpp.

#include "baysor/reporting/output.h"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <hdf5.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace baysor::output_detail {

template<class T>
T arrow_unwrap(arrow::Result<T>&& result, const char* ctx) {
    if (!result.ok()) throw std::runtime_error(std::string(ctx) + ": " + result.status().ToString());
    return std::move(*result);
}

inline void arrow_check(const arrow::Status& status, const char* ctx) {
    if (!status.ok()) throw std::runtime_error(std::string(ctx) + ": " + status.ToString());
}

/// One Arrow array of `values` (`Builder` is the Arrow builder of the type).
template<class Builder, class Values>
std::shared_ptr<arrow::Array> build_array(const Values& values) {
    Builder builder;
    arrow_check(builder.Reserve(static_cast<std::int64_t>(values.size())), "Reserve array builder");
    for (const auto& v : values) arrow_check(builder.Append(v), "Append to array");
    return arrow_unwrap(builder.Finish(), "Finish array");
}

/// A Parquet file being written: the sink and the writer, with row groups of
/// kParquetRowGroupRows rows.
struct ParquetFile {
    std::shared_ptr<arrow::io::FileOutputStream> sink;
    std::unique_ptr<parquet::arrow::FileWriter> writer;

    ParquetFile(const std::string& path, const std::shared_ptr<arrow::Schema>& schema) {
        sink = arrow_unwrap(arrow::io::FileOutputStream::Open(path), "Open parquet output");
        writer = arrow_unwrap(
            parquet::arrow::FileWriter::Open(
                *schema, arrow::default_memory_pool(), sink,
                parquet::WriterProperties::Builder().max_row_group_length(kParquetRowGroupRows)->build()),
            "Open parquet writer");
        if (schema->metadata()) {
            arrow_check(writer->AddKeyValueMetadata(schema->metadata()), "Attach parquet metadata");
        }
    }
    void close() {
        arrow_check(writer->Close(), "Close parquet writer");
        arrow_check(sink->Close(), "Close parquet output");
    }
};

inline void h5check(hid_t id, const std::string& ctx) {
    if (id < 0) throw std::runtime_error("HDF5 error: " + ctx);
}
inline void h5check(herr_t err, const std::string& ctx) {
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

/// A new file; `close_h5_file` flushes it and reports a failure.
inline H5Handle create_h5_file(const std::string& path) {
    H5Handle f(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
    h5check(f, "H5Fcreate");
    return f;
}
inline void close_h5_file(H5Handle& f) {
    const hid_t id = std::exchange(f.id, -1);
    h5check(H5Fclose(id), "H5Fclose (flushing the file)");
}

inline H5Handle create_group(hid_t loc, const std::string& name) {
    H5Handle g(H5Gcreate2(loc, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    h5check(g, "create group " + name);
    return g;
}

/// A 1-D dataset of `n` elements of `type`, not written yet.
inline H5Handle create_dataset(hid_t loc, const std::string& name, hid_t type, hsize_t n) {
    H5Handle space(H5Screate_simple(1, &n, nullptr));
    h5check(space, "space of " + name);
    H5Handle ds(H5Dcreate2(loc, name.c_str(), type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    h5check(ds, "create " + name);
    return ds;
}

/// A 1-D array of variable-length UTF-8 strings.
inline void write_strings(hid_t loc, const std::string& name, const std::vector<std::string>& strs) {
    H5Handle stype(H5Tcopy(H5T_C_S1));
    H5Tset_size(stype, H5T_VARIABLE);
    H5Tset_cset(stype, H5T_CSET_UTF8);
    const H5Handle ds = create_dataset(loc, name, stype, strs.size());
    std::vector<const char*> ptrs(strs.size());
    for (std::size_t i = 0; i < strs.size(); ++i) ptrs[i] = strs[i].c_str();
    h5check(H5Dwrite(ds, stype, H5S_ALL, H5S_ALL, H5P_DEFAULT, ptrs.data()), "write " + name);
}

/// A 1-D array of numbers of the native `type`.
template<class T>
void write_numbers(hid_t loc, const std::string& name, const std::vector<T>& vals, hid_t type) {
    const H5Handle ds = create_dataset(loc, name, type, vals.size());
    if (!vals.empty()) {
        h5check(H5Dwrite(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals.data()), "write " + name);
    }
}

/// Write `data` (`count` elements of the native `type`, `rank` dimensions) at
/// `offset` of the dataset.
inline void write_block(hid_t ds, hid_t type, int rank, const hsize_t* offset,
                        const hsize_t* count, const void* data, const std::string& ctx) {
    H5Handle file_space(H5Dget_space(ds));
    h5check(H5Sselect_hyperslab(file_space, H5S_SELECT_SET, offset, nullptr, count, nullptr), ctx);
    H5Handle mem_space(H5Screate_simple(rank, count, nullptr));
    h5check(mem_space, ctx);
    h5check(H5Dwrite(ds, type, mem_space, file_space, H5P_DEFAULT, data), ctx);
}

}  // namespace baysor::output_detail
