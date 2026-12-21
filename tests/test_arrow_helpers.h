// Arrow array builders and a Parquet writer shared by the data-loading tests.
#pragma once

#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "test_cov_helpers.h"

namespace baysor_test {
namespace arrow_test {

// ---------------------------------------------------------------------------
// Arrow array builders
// ---------------------------------------------------------------------------

template <class T> struct is_optional : std::false_type {};
template <class T> struct is_optional<std::optional<T>> : std::true_type {};

template <class Builder>
std::shared_ptr<arrow::Array> finish(Builder& b) {
    std::shared_ptr<arrow::Array> out;
    EXPECT_TRUE(b.Finish(&out).ok());
    return out;
}

// Array of `values`; std::nullopt entries become nulls.
template <class Builder, class T>
std::shared_ptr<arrow::Array> build(const std::vector<T>& values) {
    Builder b;
    for (const auto& v : values) {
        if constexpr (is_optional<T>::value) EXPECT_TRUE((v ? b.Append(*v) : b.AppendNull()).ok());
        else EXPECT_TRUE(b.Append(v).ok());
    }
    return finish(b);
}

inline auto arr_f64(const std::vector<double>& v) { return build<arrow::DoubleBuilder>(v); }
inline auto arr_f64_nulls(const std::vector<std::optional<double>>& v) { return build<arrow::DoubleBuilder>(v); }
inline auto arr_f32(const std::vector<float>& v) { return build<arrow::FloatBuilder>(v); }
inline auto arr_i64(const std::vector<int64_t>& v) { return build<arrow::Int64Builder>(v); }
inline auto arr_i64_nulls(const std::vector<std::optional<int64_t>>& v) { return build<arrow::Int64Builder>(v); }
inline auto arr_i32(const std::vector<int32_t>& v) { return build<arrow::Int32Builder>(v); }
inline auto arr_i16(const std::vector<int16_t>& v) { return build<arrow::Int16Builder>(v); }
inline auto arr_i8(const std::vector<int8_t>& v) { return build<arrow::Int8Builder>(v); }
inline auto arr_u64(const std::vector<uint64_t>& v) { return build<arrow::UInt64Builder>(v); }
inline auto arr_u32(const std::vector<uint32_t>& v) { return build<arrow::UInt32Builder>(v); }
inline auto arr_u16(const std::vector<uint16_t>& v) { return build<arrow::UInt16Builder>(v); }
inline auto arr_u8(const std::vector<uint8_t>& v) { return build<arrow::UInt8Builder>(v); }
inline auto arr_str(const std::vector<std::string>& v) { return build<arrow::StringBuilder>(v); }
inline auto arr_str_nulls(const std::vector<std::optional<std::string>>& v) {
    return build<arrow::StringBuilder>(v);
}
inline auto arr_lstr(const std::vector<std::string>& v) { return build<arrow::LargeStringBuilder>(v); }
inline auto arr_bin(const std::vector<std::string>& v) { return build<arrow::BinaryBuilder>(v); }

// Dictionary-encoded array: `indices` (-1 = null) into `values`.
template <class IndexBuilder = arrow::Int8Builder>
std::shared_ptr<arrow::Array> arr_dict(const std::shared_ptr<arrow::Array>& values,
                                       const std::vector<int>& indices) {
    IndexBuilder b;
    for (int i : indices) EXPECT_TRUE((i < 0 ? b.AppendNull() : b.Append(i)).ok());
    auto result = arrow::DictionaryArray::FromArrays(finish(b), values);
    EXPECT_TRUE(result.ok()) << result.status().ToString();
    return result.ValueOrDie();
}

inline std::shared_ptr<arrow::Array> arr_list_i32(const std::vector<std::vector<int32_t>>& rows) {
    auto vb = std::make_shared<arrow::Int32Builder>();
    arrow::ListBuilder lb(arrow::default_memory_pool(), vb);
    for (const auto& row : rows) {
        EXPECT_TRUE(lb.Append(true).ok());
        for (int32_t v : row) EXPECT_TRUE(vb->Append(v).ok());
    }
    return finish(lb);
}

// ---------------------------------------------------------------------------
// Parquet writer (optionally storing the Arrow schema so that dictionary and
// large_string columns survive the roundtrip)
// ---------------------------------------------------------------------------

using Columns = std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>;

inline std::string write_parquet(const fs::path& path, const Columns& columns,
                                 bool store_schema = false, int64_t row_group_size = 3) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto& [col, arr] : columns) {
        fields.push_back(arrow::field(col, arr->type()));
        arrays.push_back(arr);
    }
    auto table = arrow::Table::Make(arrow::schema(fields), arrays);
    auto sink = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
    auto arrow_props = store_schema
        ? parquet::ArrowWriterProperties::Builder().store_schema()->build()
        : parquet::default_arrow_writer_properties();
    auto status = parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink,
                                             row_group_size, parquet::default_writer_properties(),
                                             arrow_props);
    EXPECT_TRUE(status.ok()) << status.ToString();
    EXPECT_TRUE(sink->Close().ok());
    return path.string();
}

inline std::string write_parquet(const TempDir& dir, const std::string& name,
                                 const Columns& columns, bool store_schema = false,
                                 int64_t row_group_size = 3) {
    return write_parquet(dir.path / name, columns, store_schema, row_group_size);
}

/// The whole Parquet table of `path` (EXPECTs on open/read failures).
inline std::shared_ptr<arrow::Table> read_parquet_table(const std::string& path) {
    auto infile = arrow::io::ReadableFile::Open(path);
    EXPECT_TRUE(infile.ok()) << path;
    auto reader = parquet::arrow::OpenFile(*infile, arrow::default_memory_pool());
    EXPECT_TRUE(reader.ok()) << path;
    std::shared_ptr<arrow::Table> table;
    EXPECT_TRUE((*reader)->ReadTable(&table).ok()) << path;
    return table;
}

}  // namespace arrow_test
}  // namespace baysor_test
