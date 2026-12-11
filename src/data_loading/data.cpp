#include "baysor/data_loading/data.h"
#include "baysor/data_loading/atera.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/utils/general.h"
#include "baysor/utils/docs_links.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/csv/api.h>
#include <arrow/io/api.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/util/bit_util.h>
#include <arrow/util/compression.h>
#include <arrow/util/value_parsing.h>
#include <parquet/arrow/reader.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <climits>
#include <limits>
#include <numeric>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace baysor {

// ============================================================================
// Helpers: extract columns from Arrow Table
// ============================================================================

namespace {

/// Stop at load time (before the expensive stages allocate per-molecule
/// buffers) instead of overflowing a size product hours later. Molecule IDs are
/// 32- or 64-bit depending on the data size (molecule_index.h), so this is now
/// only the int64 arithmetic bound, far above any real machine.
void check_molecule_limit(std::size_t n) {
    check_molecule_count(static_cast<std::int64_t>(n));
}

/// Get file extension, lowercased
std::string file_extension(const std::string& path) {
    auto dot = path.rfind('.');
    if (dot == std::string::npos) return "";
    std::string ext = path.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext;
}

/// Compression of a tabular input file. `.csv.gz` / `.tsv.gz` (and the same
/// with `.zst`) are decompressed with Arrow's streaming codec; everything else
/// is read directly. This fixes the Xenium-manifest fallback to
/// `transcripts.csv.gz` (pain-points B4/B5).
enum class InputCompression { None, Gzip, Zstd };

struct InputFormat {
    std::string extension;  ///< csv, tsv, parquet, pq (after stripping .gz/.zst)
    InputCompression compression = InputCompression::None;
    bool compressed() const { return compression != InputCompression::None; }
};

InputFormat input_format(const std::string& path) {
    InputFormat f;
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    auto strip_suffix = [&](const char* suffix, InputCompression kind) {
        const std::size_t n = std::char_traits<char>::length(suffix);
        if (lower.size() > n && lower.compare(lower.size() - n, n, suffix) == 0) {
            f.compression = kind;
            lower = lower.substr(0, lower.size() - n);
            return true;
        }
        return false;
    };
    if (!strip_suffix(".gz", InputCompression::Gzip)) {
        strip_suffix(".zst", InputCompression::Zstd);
    }
    f.extension = file_extension(lower);
    return f;
}

/// Macro-like helper: check Arrow status/result
#define ARROW_CHECK_OK(expr)                                                   \
    do {                                                                        \
        auto _s = (expr);                                                       \
        if (!_s.ok())                                                           \
            throw std::runtime_error(std::string("Arrow error: ") +            \
                                     _s.ToString());                            \
    } while (0)

template <typename T>
T arrow_unwrap(arrow::Result<T>&& result) {
    if (!result.ok()) {
        throw std::runtime_error(std::string("Arrow error: ") + result.status().ToString());
    }
    return std::move(*result);
}

/// Codec kept alive for the whole process: CompressedInputStream does not own
/// the codec it is handed.
arrow::util::Codec* shared_codec(InputCompression compression) {
    static std::shared_ptr<arrow::util::Codec> gzip =
        arrow_unwrap(arrow::util::Codec::Create(arrow::Compression::GZIP));
    static std::shared_ptr<arrow::util::Codec> zstd =
        arrow_unwrap(arrow::util::Codec::Create(arrow::Compression::ZSTD));
    return compression == InputCompression::Zstd ? zstd.get() : gzip.get();
}

/// Open the raw file, wrapped in a streaming decompressor for `.gz` / `.zst`.
std::shared_ptr<arrow::io::InputStream> open_input_stream(const std::string& path,
                                                          InputCompression compression) {
    auto raw = arrow_unwrap(arrow::io::ReadableFile::Open(path));
    if (compression == InputCompression::None) return raw;
    return arrow_unwrap(
        arrow::io::CompressedInputStream::Make(shared_codec(compression), raw));
}

/// Read a CSV file into an Arrow Table
std::shared_ptr<arrow::Table> read_csv_arrow(const std::string& path, InputCompression compression) {
    auto input = open_input_stream(path, compression);
    auto read_options = arrow::csv::ReadOptions::Defaults();
    auto parse_options = arrow::csv::ParseOptions::Defaults();
    auto convert_options = arrow::csv::ConvertOptions::Defaults();
    // Let Arrow auto-detect types
    auto reader = arrow_unwrap(
        arrow::csv::TableReader::Make(arrow::io::default_io_context(),
                                       input, read_options, parse_options, convert_options));
    return arrow_unwrap(reader->Read());
}

/// Read a Parquet file into an Arrow Table
std::shared_ptr<arrow::Table> read_parquet_arrow(const std::string& path) {
    auto input = arrow_unwrap(arrow::io::ReadableFile::Open(path));
    parquet::arrow::FileReaderBuilder builder;
    ARROW_CHECK_OK(builder.Open(input));
    auto reader = arrow_unwrap(builder.Build());
    std::shared_ptr<arrow::Table> table;
    ARROW_CHECK_OK(reader->ReadTable(&table));
    return table;
}

/// Read a tabular file (detect format by extension, transparently gunzip `.gz`)
std::shared_ptr<arrow::Table> read_table(const std::string& path) {
    const InputFormat fmt = input_format(path);
    if (fmt.extension == "csv" || fmt.extension == "tsv") {
        return read_csv_arrow(path, fmt.compression);
    } else if (fmt.extension == "parquet" || fmt.extension == "pq") {
        if (fmt.compressed()) {
            throw std::runtime_error(
                "Unsupported file format: " + path +
                ". Parquet is already compressed internally; pass the .parquet file itself.");
        }
        return read_parquet_arrow(path);
    } else {
        throw std::runtime_error("Unsupported file format: ." + fmt.extension +
                                 ". Provide a CSV/CSV.gz or Parquet file.");
    }
}

/// Check that a column exists in the table
int find_column_index(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    auto schema = table->schema();
    int idx = schema->GetFieldIndex(name);
    if (idx < 0) {
        throw std::runtime_error("Column '" + name + "' not found in the data. "
                                 "Available columns: " +
                                 schema->ToString());
    }
    return idx;
}

/// Parse a string as double; returns NaN for empty or unparsable values.
double parse_double_or_nan(std::string_view s) {
    double value;
    // The same locale-independent parser as Arrow's CSV numeric converter,
    // without allocating a scalar/string or going through std::stod.
    return arrow::internal::ParseValue<arrow::DoubleType>(s.data(), s.size(), &value)
        ? value : std::numeric_limits<double>::quiet_NaN();
}

/// Extract a double column from an Arrow table (handles chunked arrays, int/float types).
/// Null and unparsable values become NaN; the caller validates and drops them.
std::vector<double> extract_double_column(const std::shared_ptr<arrow::Table>& table,
                                           const std::string& name) {
    int idx = find_column_index(table, name);
    auto chunked = table->column(idx);
    int64_t n = chunked->length();
    std::vector<double> result(n);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    int64_t offset = 0;
    for (int c = 0; c < chunked->num_chunks(); ++c) {
        auto chunk = chunked->chunk(c);
        int64_t len = chunk->length();

        // Handle different numeric types
        if (chunk->type_id() == arrow::Type::DOUBLE) {
            auto arr = std::static_pointer_cast<arrow::DoubleArray>(chunk);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = arr->IsValid(i) ? arr->Value(i) : nan;
            }
        } else if (chunk->type_id() == arrow::Type::FLOAT) {
            auto arr = std::static_pointer_cast<arrow::FloatArray>(chunk);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = arr->IsValid(i) ? static_cast<double>(arr->Value(i)) : nan;
            }
        } else if (chunk->type_id() == arrow::Type::INT64) {
            auto arr = std::static_pointer_cast<arrow::Int64Array>(chunk);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = arr->IsValid(i) ? static_cast<double>(arr->Value(i)) : nan;
            }
        } else if (chunk->type_id() == arrow::Type::INT32) {
            auto arr = std::static_pointer_cast<arrow::Int32Array>(chunk);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = arr->IsValid(i) ? static_cast<double>(arr->Value(i)) : nan;
            }
        } else if (chunk->type_id() == arrow::Type::INT16) {
            auto arr = std::static_pointer_cast<arrow::Int16Array>(chunk);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = arr->IsValid(i) ? static_cast<double>(arr->Value(i)) : nan;
            }
        } else if (chunk->type_id() == arrow::Type::STRING) {
            auto arr = std::static_pointer_cast<arrow::StringArray>(chunk);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = arr->IsValid(i)
                    ? parse_double_or_nan(arr->GetView(i)) : nan;
            }
        } else if (chunk->type_id() == arrow::Type::LARGE_STRING) {
            auto arr = std::static_pointer_cast<arrow::LargeStringArray>(chunk);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = arr->IsValid(i)
                    ? parse_double_or_nan(arr->GetView(i)) : nan;
            }
        } else if (chunk->type_id() == arrow::Type::DICTIONARY) {
            // Dictionary-encoded strings (common for Parquet string columns).
            auto dict_arr = std::static_pointer_cast<arrow::DictionaryArray>(chunk);
            auto values = dict_arr->dictionary();
            for (int64_t i = 0; i < len; ++i) {
                if (!dict_arr->IsValid(i)) { result[offset + i] = nan; continue; }
                auto scalar = arrow_unwrap(dict_arr->GetScalar(i));
                result[offset + i] = parse_double_or_nan(scalar->ToString());
            }
        } else {
            // Try casting to double
            auto maybe_casted = arrow::compute::Cast(*chunk, arrow::TypeHolder(arrow::float64()));
            if (!maybe_casted.ok()) {
                throw std::runtime_error("Cannot convert column '" + name +
                                         "' to double: " + maybe_casted.status().ToString());
            }
            auto casted = std::static_pointer_cast<arrow::DoubleArray>(*maybe_casted);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = casted->IsValid(i) ? casted->Value(i) : nan;
            }
        }
        offset += len;
    }
    return result;
}

/// Extract a string column from an Arrow table (handles string, large_string, dict types)
std::vector<std::string> extract_string_column(const std::shared_ptr<arrow::Table>& table,
                                                const std::string& name) {
    int idx = find_column_index(table, name);
    auto chunked = table->column(idx);
    int64_t n = chunked->length();
    std::vector<std::string> result(n);

    int64_t offset = 0;
    for (int c = 0; c < chunked->num_chunks(); ++c) {
        auto chunk = chunked->chunk(c);
        int64_t len = chunk->length();

        if (chunk->type_id() == arrow::Type::STRING) {
            auto arr = std::static_pointer_cast<arrow::StringArray>(chunk);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = arr->IsValid(i) ? arr->GetString(i) : "";
            }
        } else if (chunk->type_id() == arrow::Type::LARGE_STRING) {
            auto arr = std::static_pointer_cast<arrow::LargeStringArray>(chunk);
            for (int64_t i = 0; i < len; ++i) {
                result[offset + i] = arr->IsValid(i) ? arr->GetString(i) : "";
            }
        } else if (chunk->type_id() == arrow::Type::DICTIONARY) {
            // Dictionary-encoded strings (common in Parquet)
            auto dict_arr = std::static_pointer_cast<arrow::DictionaryArray>(chunk);
            auto dict_values = std::static_pointer_cast<arrow::StringArray>(dict_arr->dictionary());
            auto indices = dict_arr->indices();

            // Handle different index types
            if (indices->type_id() == arrow::Type::INT32) {
                auto idx_arr = std::static_pointer_cast<arrow::Int32Array>(indices);
                for (int64_t i = 0; i < len; ++i) {
                    if (!dict_arr->IsNull(i)) {
                        result[offset + i] = dict_values->GetString(idx_arr->Value(i));
                    }
                }
            } else if (indices->type_id() == arrow::Type::INT16) {
                auto idx_arr = std::static_pointer_cast<arrow::Int16Array>(indices);
                for (int64_t i = 0; i < len; ++i) {
                    if (!dict_arr->IsNull(i)) {
                        result[offset + i] = dict_values->GetString(idx_arr->Value(i));
                    }
                }
            } else if (indices->type_id() == arrow::Type::INT8) {
                auto idx_arr = std::static_pointer_cast<arrow::Int8Array>(indices);
                for (int64_t i = 0; i < len; ++i) {
                    if (!dict_arr->IsNull(i)) {
                        result[offset + i] = dict_values->GetString(idx_arr->Value(i));
                    }
                }
            } else {
                // Fallback: cast indices
                auto idx_arr = std::static_pointer_cast<arrow::Int64Array>(
                    arrow_unwrap(arrow::compute::Cast(*indices, arrow::TypeHolder(arrow::int64()))));
                for (int64_t i = 0; i < len; ++i) {
                    if (!dict_arr->IsNull(i)) {
                        result[offset + i] = dict_values->GetString(
                            static_cast<int>(idx_arr->Value(i)));
                    }
                }
            }
        } else {
            // Numeric column used as gene — convert to string
            for (int64_t i = 0; i < len; ++i) {
                if (!chunk->IsValid(i)) { result[offset + i] = ""; continue; }
                auto scalar = arrow_unwrap(chunk->GetScalar(i));
                result[offset + i] = scalar->ToString();
            }
        }
        offset += len;
    }
    return result;
}

/// Check if a column exists
bool has_column(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    return table->schema()->GetFieldIndex(name) >= 0;
}

int find_column_index(const std::shared_ptr<arrow::Schema>& schema, const std::string& name) {
    int idx = schema->GetFieldIndex(name);
    if (idx < 0) {
        throw std::runtime_error("Column '" + name + "' not found in the data. "
                                 "Available columns: " + schema->ToString());
    }
    return idx;
}

bool has_column(const std::shared_ptr<arrow::Schema>& schema, const std::string& name) {
    return schema->GetFieldIndex(name) >= 0;
}

std::shared_ptr<parquet::arrow::FileReader> open_parquet_reader(const std::string& path) {
    auto input = arrow_unwrap(arrow::io::ReadableFile::Open(path));
    parquet::arrow::FileReaderBuilder builder;
    ARROW_CHECK_OK(builder.Open(input));
    auto reader = arrow_unwrap(builder.Build());
    reader->set_use_threads(true);
    reader->set_batch_size(65536);
    return reader;
}

std::shared_ptr<arrow::Schema> get_parquet_schema(
    const std::shared_ptr<parquet::arrow::FileReader>& reader
) {
    std::shared_ptr<arrow::Schema> schema;
    ARROW_CHECK_OK(reader->GetSchema(&schema));
    return schema;
}

/// Integer value of text that is a complete number: exact for integers, the
/// rounded double otherwise (as the CSV loader reads ids). An incomplete parse
/// such as "12ab" throws instead of silently giving 12; the loader decides the
/// whole column is text before any id is read.
int64_t text_int64_value(const std::string& text) {
    int64_t integer = 0;
    if (arrow::internal::ParseValue<arrow::Int64Type>(text.data(), text.size(), &integer)) {
        return integer;
    }
    double value = 0.0;
    if (arrow::internal::ParseValue<arrow::DoubleType>(text.data(), text.size(), &value)) {
        return static_cast<int64_t>(std::llround(value));
    }
    throw std::invalid_argument("not a number");
}

struct NumericArrayView {
    enum class Kind {
        Invalid,
        Double,
        Float,
        Int64,
        Int32,
        Int16,
        Int8,
        UInt64,
        UInt32,
        UInt16,
        UInt8,
        String,
        LargeString,
        Fallback
    };

    const uint8_t* null_bitmap = nullptr;
    int64_t offset = 0;
    Kind kind = Kind::Invalid;
    const arrow::DoubleArray* double_arr = nullptr;
    const arrow::FloatArray* float_arr = nullptr;
    const arrow::Int64Array* int64_arr = nullptr;
    const arrow::Int32Array* int32_arr = nullptr;
    const arrow::Int16Array* int16_arr = nullptr;
    const arrow::Int8Array* int8_arr = nullptr;
    const arrow::UInt64Array* uint64_arr = nullptr;
    const arrow::UInt32Array* uint32_arr = nullptr;
    const arrow::UInt16Array* uint16_arr = nullptr;
    const arrow::UInt8Array* uint8_arr = nullptr;
    const arrow::StringArray* string_arr = nullptr;
    const arrow::LargeStringArray* large_string_arr = nullptr;
    std::shared_ptr<arrow::Array> fallback;

    NumericArrayView() = default;
    explicit NumericArrayView(const std::shared_ptr<arrow::Array>& arr) { reset(arr); }

    void reset(const std::shared_ptr<arrow::Array>& arr) {
        null_bitmap = nullptr;
        offset = 0;
        kind = Kind::Invalid;
        double_arr = nullptr;
        float_arr = nullptr;
        int64_arr = nullptr;
        int32_arr = nullptr;
        int16_arr = nullptr;
        int8_arr = nullptr;
        uint64_arr = nullptr;
        uint32_arr = nullptr;
        uint16_arr = nullptr;
        uint8_arr = nullptr;
        string_arr = nullptr;
        large_string_arr = nullptr;
        fallback.reset();

        if (!arr) return;

        null_bitmap = arr->null_bitmap_data();
        offset = arr->offset();
        switch (arr->type_id()) {
            case arrow::Type::DOUBLE:
                double_arr = static_cast<const arrow::DoubleArray*>(arr.get());
                kind = Kind::Double;
                break;
            case arrow::Type::FLOAT:
                float_arr = static_cast<const arrow::FloatArray*>(arr.get());
                kind = Kind::Float;
                break;
            case arrow::Type::INT64:
                int64_arr = static_cast<const arrow::Int64Array*>(arr.get());
                kind = Kind::Int64;
                break;
            case arrow::Type::INT32:
                int32_arr = static_cast<const arrow::Int32Array*>(arr.get());
                kind = Kind::Int32;
                break;
            case arrow::Type::INT16:
                int16_arr = static_cast<const arrow::Int16Array*>(arr.get());
                kind = Kind::Int16;
                break;
            case arrow::Type::INT8:
                int8_arr = static_cast<const arrow::Int8Array*>(arr.get());
                kind = Kind::Int8;
                break;
            case arrow::Type::UINT64:
                uint64_arr = static_cast<const arrow::UInt64Array*>(arr.get());
                kind = Kind::UInt64;
                break;
            case arrow::Type::UINT32:
                uint32_arr = static_cast<const arrow::UInt32Array*>(arr.get());
                kind = Kind::UInt32;
                break;
            case arrow::Type::UINT16:
                uint16_arr = static_cast<const arrow::UInt16Array*>(arr.get());
                kind = Kind::UInt16;
                break;
            case arrow::Type::UINT8:
                uint8_arr = static_cast<const arrow::UInt8Array*>(arr.get());
                kind = Kind::UInt8;
                break;
            case arrow::Type::STRING:
                string_arr = static_cast<const arrow::StringArray*>(arr.get());
                kind = Kind::String;
                break;
            case arrow::Type::LARGE_STRING:
                large_string_arr = static_cast<const arrow::LargeStringArray*>(arr.get());
                kind = Kind::LargeString;
                break;
            default:
                fallback = arr;
                kind = Kind::Fallback;
                break;
        }
    }

    bool is_valid(int64_t i) const {
        if (kind == Kind::Invalid) return false;
        return !null_bitmap || arrow::bit_util::GetBit(null_bitmap, offset + i);
    }

    double value(int64_t i) const {
        if (!is_valid(i)) return std::numeric_limits<double>::quiet_NaN();
        switch (kind) {
            case Kind::Double: return double_arr->Value(i);
            case Kind::Float: return static_cast<double>(float_arr->Value(i));
            case Kind::Int64: return static_cast<double>(int64_arr->Value(i));
            case Kind::Int32: return static_cast<double>(int32_arr->Value(i));
            case Kind::Int16: return static_cast<double>(int16_arr->Value(i));
            case Kind::Int8: return static_cast<double>(int8_arr->Value(i));
            case Kind::UInt64: return static_cast<double>(uint64_arr->Value(i));
            case Kind::UInt32: return static_cast<double>(uint32_arr->Value(i));
            case Kind::UInt16: return static_cast<double>(uint16_arr->Value(i));
            case Kind::UInt8: return static_cast<double>(uint8_arr->Value(i));
            case Kind::String:
            case Kind::LargeString: {
                const auto text = kind == Kind::String ? string_arr->GetView(i) : large_string_arr->GetView(i);
                double v;
                if (!arrow::internal::ParseValue<arrow::DoubleType>(text.data(), text.size(), &v)) {
                    throw std::invalid_argument("not a number");
                }
                return v;
            }
            case Kind::Fallback: {
                auto scalar = arrow_unwrap(fallback->GetScalar(i));
                return std::stod(scalar->ToString());
            }
            case Kind::Invalid: break; // GCOVR_EXCL_LINE: unreachable
        }
        return std::numeric_limits<double>::quiet_NaN(); // GCOVR_EXCL_LINE: unreachable
    }

    int64_t int64_value(int64_t i) const {
        if (!is_valid(i)) return -1;
        switch (kind) {
            case Kind::Int64: return int64_arr->Value(i);
            case Kind::Int32: return static_cast<int64_t>(int32_arr->Value(i));
            case Kind::Int16: return static_cast<int64_t>(int16_arr->Value(i));
            case Kind::Int8: return static_cast<int64_t>(int8_arr->Value(i));
            case Kind::UInt64: return static_cast<int64_t>(uint64_arr->Value(i));
            case Kind::UInt32: return static_cast<int64_t>(uint32_arr->Value(i));
            case Kind::UInt16: return static_cast<int64_t>(uint16_arr->Value(i));
            case Kind::UInt8: return static_cast<int64_t>(uint8_arr->Value(i));
            case Kind::Double: return static_cast<int64_t>(std::llround(double_arr->Value(i)));
            case Kind::Float: return static_cast<int64_t>(std::llround(float_arr->Value(i)));
            case Kind::String: return text_int64_value(std::string(string_arr->GetView(i)));
            case Kind::LargeString: return text_int64_value(std::string(large_string_arr->GetView(i)));
            case Kind::Fallback: {
                auto scalar = arrow_unwrap(fallback->GetScalar(i));
                return text_int64_value(scalar->ToString());
            }
            case Kind::Invalid: break; // GCOVR_EXCL_LINE: unreachable
        }
        return -1; // GCOVR_EXCL_LINE: unreachable
    }
};

struct StringArrayView {
    enum class Kind {
        Invalid,
        String,
        LargeString,
        DictionaryString,
        DictionaryLargeString,
        Fallback
    };

    const uint8_t* null_bitmap = nullptr;
    int64_t offset = 0;
    Kind kind = Kind::Invalid;
    const arrow::StringArray* string_arr = nullptr;
    const arrow::LargeStringArray* large_string_arr = nullptr;
    NumericArrayView dict_indices;
    // Binary base classes, so binary dictionary values decode as text too.
    const arrow::BinaryArray* dict_string_arr = nullptr;
    const arrow::LargeBinaryArray* dict_large_string_arr = nullptr;
    std::shared_ptr<arrow::Array> fallback;

    StringArrayView() = default;
    explicit StringArrayView(const std::shared_ptr<arrow::Array>& arr) { reset(arr); }

    void reset(const std::shared_ptr<arrow::Array>& arr) {
        null_bitmap = nullptr;
        offset = 0;
        kind = Kind::Invalid;
        string_arr = nullptr;
        large_string_arr = nullptr;
        dict_indices = NumericArrayView();
        dict_string_arr = nullptr;
        dict_large_string_arr = nullptr;
        fallback.reset();

        if (!arr) return;

        null_bitmap = arr->null_bitmap_data();
        offset = arr->offset();
        switch (arr->type_id()) {
            case arrow::Type::STRING:
                string_arr = static_cast<const arrow::StringArray*>(arr.get());
                kind = Kind::String;
                break;
            case arrow::Type::LARGE_STRING:
                large_string_arr = static_cast<const arrow::LargeStringArray*>(arr.get());
                kind = Kind::LargeString;
                break;
            case arrow::Type::DICTIONARY: {
                auto dict_arr = static_cast<const arrow::DictionaryArray*>(arr.get());
                dict_indices.reset(dict_arr->indices());
                auto dict = dict_arr->dictionary();
                if (dict->type_id() == arrow::Type::STRING ||
                        dict->type_id() == arrow::Type::BINARY) {
                    dict_string_arr = static_cast<const arrow::BinaryArray*>(dict.get());
                    kind = Kind::DictionaryString;
                } else if (dict->type_id() == arrow::Type::LARGE_STRING || // GCOVR_EXCL_LINE: parquet yields only string/binary dictionaries
                        dict->type_id() == arrow::Type::LARGE_BINARY) { // GCOVR_EXCL_LINE: parquet yields only string/binary dictionaries
                    dict_large_string_arr = static_cast<const arrow::LargeBinaryArray*>(dict.get()); // GCOVR_EXCL_LINE: parquet yields only string/binary dictionaries
                    kind = Kind::DictionaryLargeString; // GCOVR_EXCL_LINE: parquet yields only string/binary dictionaries
                } else {
                    fallback = arr; // GCOVR_EXCL_LINE: parquet yields only string/binary dictionaries
                    kind = Kind::Fallback; // GCOVR_EXCL_LINE: parquet yields only string/binary dictionaries
                }
                break;
            }
            default:
                fallback = arr;
                kind = Kind::Fallback;
                break;
        }
    }

    bool is_valid(int64_t i) const {
        if (kind == Kind::Invalid) return false;
        return !null_bitmap || arrow::bit_util::GetBit(null_bitmap, offset + i);
    }

    bool is_dictionary() const {
        return kind == Kind::DictionaryString || kind == Kind::DictionaryLargeString;
    }

    int64_t dictionary_length() const {
        if (kind == Kind::DictionaryString && dict_string_arr) return dict_string_arr->length();
        if (kind == Kind::DictionaryLargeString && dict_large_string_arr) return dict_large_string_arr->length(); // GCOVR_EXCL_LINE: parquet yields only string/binary dictionaries
        return 0; // GCOVR_EXCL_LINE: unreachable
    }

    int64_t dictionary_index(int64_t i) const {
        if (!is_dictionary() || !is_valid(i)) return -1;
        return dict_indices.int64_value(i);
    }

    std::string dictionary_value(int64_t dict_idx) const {
        if (dict_idx < 0) return "";
        if (kind == Kind::DictionaryString && dict_string_arr) {
            return std::string(dict_string_arr->GetView(dict_idx));
        }
        if (kind == Kind::DictionaryLargeString && dict_large_string_arr) { // GCOVR_EXCL_LINE: parquet yields only string/binary dictionaries
            return std::string(dict_large_string_arr->GetView(dict_idx)); // GCOVR_EXCL_LINE: parquet yields only string/binary dictionaries
        }
        return ""; // GCOVR_EXCL_LINE: unreachable
    }

    std::string value(int64_t i) const {
        if (!is_valid(i)) return "";
        switch (kind) {
            case Kind::String:
                return std::string(string_arr->GetView(i));
            case Kind::LargeString:
                return std::string(large_string_arr->GetView(i));
            case Kind::DictionaryString:
            case Kind::DictionaryLargeString:
                return dictionary_value(dictionary_index(i));
            case Kind::Fallback: {
                auto scalar = arrow_unwrap(fallback->GetScalar(i));
                return scalar->ToString();
            }
            case Kind::Invalid: // GCOVR_EXCL_LINE: unreachable
                break; // GCOVR_EXCL_LINE: unreachable
        }
        return ""; // GCOVR_EXCL_LINE: unreachable
    }
};

// ============================================================================
// Input row validation
// ============================================================================

/// Fraction of hard-invalid rows accepted without --ignore-input-errors.
/// 0.1 % keeps single dropouts in large tables usable while stopping files
/// that are structurally broken.
constexpr double kMaxInvalidRowFraction = 0.001;
/// Absolute floor: up to this many hard-invalid rows are always accepted, so a
/// handful of broken rows in a tiny file still counts as "few".
constexpr int64_t kMinInvalidRowFloor = 10;
/// Example row numbers recorded per (column, problem) pair.
constexpr std::size_t kMaxProblemExamples = 3;

enum class ProblemKind { Null, NonFinite, Unparsable, Empty };

const char* problem_kind_name(ProblemKind kind) {
    switch (kind) {
        case ProblemKind::Null: return "null";
        case ProblemKind::NonFinite: return "non-finite";
        case ProblemKind::Unparsable: return "unparsable";
        case ProblemKind::Empty: return "empty";
    }
    return "invalid"; // GCOVR_EXCL_LINE: unreachable
}

struct ProblemRecord {
    std::string column;
    ProblemKind kind;
    int64_t count = 0;
    std::vector<int64_t> examples;
};

/// Accumulates per-column problem counts and the number of distinct bad rows.
/// Row numbers are 1-based data rows (the CSV header is not counted). The
/// caller maintains `bad_rows` (the union of hard-invalid rows).
class InputValidator {
public:
    int64_t total_rows = 0;
    int64_t bad_rows = 0;

    /// Record one problem. Soft problems are reported but the row is kept.
    void record(const std::string& column, ProblemKind kind, int64_t row) {
        ProblemRecord* rec = find_or_add(column, kind);
        rec->count++;
        if (rec->examples.size() < kMaxProblemExamples) rec->examples.push_back(row);
    }

    const std::vector<ProblemRecord>& problems() const { return problems_; }
    bool empty() const { return problems_.empty(); }

    /// Forget the problems of a column that turned out to hold text and is
    /// therefore ignored whole: it is then treated as if it were absent, so it
    /// is not validated either. Only soft columns can be dropped, so
    /// `bad_rows` stays correct.
    void drop_column(const std::string& column) {
        problems_.erase(
            std::remove_if(problems_.begin(), problems_.end(),
                           [&](const ProblemRecord& p) { return p.column == column; }),
            problems_.end());
    }

    /// Human-readable "column: N kind (rows a, b, ...)" list.
    std::string details() const {
        std::string out;
        for (const auto& p : problems_) {
            if (!out.empty()) out += "; ";
            out += p.column + ": " + std::to_string(p.count) + " " + problem_kind_name(p.kind) + " (";
            out += p.examples.size() == 1 ? "row " : "rows ";
            for (size_t i = 0; i < p.examples.size(); ++i) {
                if (i) out += ", ";
                out += std::to_string(p.examples[i]);
            }
            if (p.count > static_cast<int64_t>(p.examples.size())) out += ", ...";
            out += ")";
        }
        return out;
    }

    /// Maximum accepted number of hard-invalid rows before stopping.
    int64_t limit() const {
        if (total_rows <= 0) return kMinInvalidRowFloor;
        const double fraction = kMaxInvalidRowFraction * static_cast<double>(total_rows);
        return std::max<int64_t>(kMinInvalidRowFloor, static_cast<int64_t>(std::ceil(fraction)));
    }

private:
    ProblemRecord* find_or_add(const std::string& column, ProblemKind kind) {
        for (auto& p : problems_) {
            if (p.column == column && p.kind == kind) return &p;
        }
        problems_.push_back({column, kind, 0, {}});
        return &problems_.back();
    }

    std::vector<ProblemRecord> problems_;
};

/// Inspect one numeric value. Sets `kind` and returns true when invalid.
bool numeric_problem(const NumericArrayView& v, int64_t i, ProblemKind& kind) {
    if (!v.is_valid(i)) {
        kind = ProblemKind::Null;
        return true;
    }
    double value = 0.0;
    try {
        value = v.value(i);
    } catch (...) {
        kind = ProblemKind::Unparsable;
        return true;
    }
    if (!std::isfinite(value)) {
        kind = ProblemKind::NonFinite;
        return true;
    }
    return false;
}

/// CSV null markers ("", "NA", "null", ...), the strings Arrow's CSV reader
/// turns into nulls. Text values of the automatically read optional columns
/// are judged by them in Parquet too, so both formats agree on what is null.
const std::vector<std::string>& text_null_markers() {
    static const std::vector<std::string> markers =
        arrow::csv::ConvertOptions::Defaults().null_values;
    return markers;
}

bool is_text_null_marker(const std::string& text) {
    const auto& markers = text_null_markers();
    return std::find(markers.begin(), markers.end(), text) != markers.end();
}

/// A number must parse completely: "12ab" is text, not 12.
bool text_is_number(const std::string& text) {
    double value = 0.0;
    return arrow::internal::ParseValue<arrow::DoubleType>(text.data(), text.size(), &value);
}

/// Whether an optional input column can be used as numbers:
/// every value is a number, a null or a null marker. A single other value makes
/// the whole column text, so a late value cannot change how earlier rows were
/// read.
bool column_is_numeric(const std::shared_ptr<arrow::Array>& arr) {
    if (!arr) return false;
    const auto type = arr->type_id();
    if (arrow::is_integer(type) || arrow::is_floating(type)) return true;
    StringArrayView view(arr);
    for (int64_t i = 0; i < arr->length(); ++i) {
        if (!view.is_valid(i)) continue;
        const std::string text = view.value(i);
        if (is_text_null_marker(text) || text_is_number(text)) continue;
        return false;
    }
    return true;
}

/// Info line for an optional column that holds text: Baysor ignores it whole.
void log_ignored_optional_column(const std::string& name) {
    if (name == "transcript_id") {
        spdlog::info("Column 'transcript_id' holds non-numeric values; it is not used as molecule ids.");
    } else {
        spdlog::info("Column '{}' holds non-numeric values; it is ignored.", name);
    }
}

/// Inspect one string value: null and empty are reported separately.
bool string_problem(const StringArrayView& v, int64_t i, ProblemKind& kind) {
    if (!v.is_valid(i)) {
        kind = ProblemKind::Null;
        return true;
    }
    if (v.kind == StringArrayView::Kind::Fallback && v.fallback &&
        (arrow::is_integer(v.fallback->type_id()) || arrow::is_floating(v.fallback->type_id()) ||
         v.fallback->type_id() == arrow::Type::BOOL)) return false;
    if (v.value(i).empty()) {
        kind = ProblemKind::Empty;
        return true;
    }
    return false;
}

/// Log the accumulated problems, or stop when too many hard-invalid rows were
/// found and --ignore-input-errors is not set.
void handle_input_problems(const InputValidator& validator, bool ignore_errors) {
    if (validator.total_rows == 0) {
        throw InputValidationError(
            "Input table has no data rows. Check that the file contains molecules and "
            "that the column names are correct.");
    }
    if (validator.empty()) return;
    const std::string details = validator.details();
    if (validator.bad_rows == validator.total_rows) {
        throw InputValidationError(
            "All " + std::to_string(validator.total_rows) + " input rows are invalid "
            "(problems: " + details + "). Nothing to segment; fix the input file.");
    }
    if (validator.bad_rows > 0 && !ignore_errors && validator.bad_rows > validator.limit()) {
        throw InputValidationError(
            "Input validation failed: " + std::to_string(validator.bad_rows) + " of " +
            std::to_string(validator.total_rows) + " rows are invalid (limit " +
            std::to_string(validator.limit()) + "). Problems: " + details +
            ". Fix the input file, or pass --ignore-input-errors (config key "
            "`ignore_input_errors`) to drop the invalid rows and continue.");
    }
    if (validator.bad_rows > 0) {
        const double pct = validator.total_rows > 0
            ? 100.0 * static_cast<double>(validator.bad_rows) / static_cast<double>(validator.total_rows)
            : 0.0;
        spdlog::warn("Dropped {} invalid rows out of {} ({:.3f}%). Problems: {}",
                     validator.bad_rows, validator.total_rows, pct, details);
    } else {
        spdlog::warn("Input problems (rows kept): {}", details);
    }
}

std::vector<std::regex> compile_gene_patterns(const std::vector<std::string>& patterns) {
    std::vector<std::regex> regexes;
    regexes.reserve(patterns.size());
    for (const auto& pat : patterns) {
        std::string re_str;
        for (char c : pat) {
            switch (c) {
                case '*': re_str += ".*"; break;
                case '?': re_str += "."; break;
                case '.': re_str += "\\."; break;
                case '+': re_str += "\\+"; break;
                case '(': re_str += "\\("; break;
                case ')': re_str += "\\)"; break;
                case '[': re_str += "\\["; break;
                case ']': re_str += "\\]"; break;
                case '{': re_str += "\\{"; break;
                case '}': re_str += "\\}"; break;
                case '^': re_str += "\\^"; break;
                case '$': re_str += "\\$"; break;
                case '|': re_str += "\\|"; break;
                case '\\': re_str += "\\\\"; break;
                default: re_str += c; break;
            }
        }
        regexes.emplace_back(re_str, std::regex::ECMAScript);
    }
    return regexes;
}

bool matches_any_gene_pattern(const std::string& gene, const std::vector<std::regex>& regexes) {
    for (const auto& re : regexes) {
        if (std::regex_match(gene, re)) return true;
    }
    return false;
}

struct Pass1Summary {
    std::vector<std::string> gene_names;
    std::unordered_map<std::string, int> gene_id_map;
    int64_t kept_rows = 0;
    InputValidator validator;

    /// Optional columns read automatically when present: whether every value is
    /// a number (nulls and null markers allowed). A false flag means the column
    /// holds text and the loader ignores it whole.
    struct OptionalColumns {
        bool transcript_id = false;
        bool confidence = false;
        bool cluster = false;
        bool nuclei_probs = false;
    } optional;
};

struct ParquetScanPlan {
    int x = -1;
    int y = -1;
    int z = -1;
    int gene = -1;
    int qv = -1;
    int transcript_id = -1;
    int prior = -1;
    int prior_fov = -1;
    int confidence = -1;
    int cluster = -1;
    int nuclei_probs = -1;
};

/// A numeric column of that name. `transcript_id` is a molecule id only when
/// its values are numbers: MERSCOPE uses the name for the gene's transcript
/// (e.g. ENST...).
bool has_numeric_column(const std::shared_ptr<arrow::Schema>& schema, const std::string& name) {
    auto field = schema->GetFieldByName(name);
    if (!field) return false;
    return arrow::is_integer(field->type()->id()) || arrow::is_floating(field->type()->id());
}

/// `[molecules] coordinate_scale` (config only): input units to
/// micrometres, x and y only.
void scale_coordinates(std::vector<double>& x, std::vector<double>& y, double scale) {
    if (scale == 1.0) return;
    for (auto& v : x) v *= scale;
    for (auto& v : y) v *= scale;
}

/// Prior label of a cell id that is unique only within its field of view
/// (`[prior] fov_column`): "<fov>_<cell>"; the unassigned label stays as is.
std::string fov_prior_label(const std::string& fov, const std::string& cell,
                            const std::string& unassigned_label) {
    if (is_unassigned_prior_value(cell, unassigned_label)) return cell;
    return fov + "_" + cell;
}

bool row_passes_static_filters(
    double x,
    double y,
    bool has_z,
    double z,
    bool has_qv,
    double qv,
    const MoleculeInputOptions& opts
) {
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    if (x < opts.x_min || x > opts.x_max) return false;
    if (y < opts.y_min || y > opts.y_max) return false;
    if (has_z) {
        if (!std::isfinite(z)) return false;
        if (z < opts.z_min || z > opts.z_max) return false;
    }
    if (has_qv && opts.min_qv >= 0.0) {
        if (!std::isfinite(qv) || qv < opts.min_qv) return false;
    }
    if (opts.keep_xy && !opts.keep_xy(x, y)) return false;
    return true;
}

ParquetScanPlan make_parquet_scan_plan(
    const std::shared_ptr<arrow::Schema>& schema,
    const MoleculeInputOptions& opts,
    const std::string& prior_column_name,
    const std::string& prior_fov_column = ""
) {
    ParquetScanPlan plan;
    plan.x = find_column_index(schema, opts.x_col);
    plan.y = find_column_index(schema, opts.y_col);
    plan.gene = find_column_index(schema, opts.gene_col);
    if (!opts.force_2d && has_column(schema, opts.z_col)) {
        plan.z = find_column_index(schema, opts.z_col);
    }
    if (opts.min_qv >= 0.0 && has_column(schema, opts.qv_col)) {
        plan.qv = find_column_index(schema, opts.qv_col);
    }
    if (has_column(schema, "transcript_id")) plan.transcript_id = find_column_index(schema, "transcript_id");
    if (!prior_column_name.empty()) {
        plan.prior = find_column_index(schema, prior_column_name);
        if (!prior_fov_column.empty()) plan.prior_fov = find_column_index(schema, prior_fov_column);
    }
    if (has_column(schema, "confidence")) plan.confidence = find_column_index(schema, "confidence");
    if (has_column(schema, "cluster")) plan.cluster = find_column_index(schema, "cluster");
    if (has_column(schema, "nuclei_probs")) {
        plan.nuclei_probs = find_column_index(schema, "nuclei_probs");
    }
    return plan;
}

std::vector<int> all_row_groups(const std::shared_ptr<parquet::arrow::FileReader>& reader) {
    std::vector<int> groups(reader->num_row_groups());
    std::iota(groups.begin(), groups.end(), 0);
    return groups;
}

/// Validate one Parquet row. Returns true when the row is hard-invalid and must
/// be dropped; soft problems (prior, confidence) are recorded but kept.
bool validate_parquet_row(
    InputValidator& validator,
    const NumericArrayView& x,
    const NumericArrayView& y,
    const NumericArrayView& z,
    const NumericArrayView& qv,
    const NumericArrayView& confidence,
    const StringArrayView& gene,
    const StringArrayView& prior,
    bool has_z,
    bool validate_qv,
    bool has_confidence,
    bool has_prior,
    const std::string& prior_name,
    int64_t i,
    int64_t row
) {
    ProblemKind kind;
    bool hard = false;
    if (numeric_problem(x, i, kind)) { validator.record("x", kind, row); hard = true; }
    if (numeric_problem(y, i, kind)) { validator.record("y", kind, row); hard = true; }
    if (has_z && numeric_problem(z, i, kind)) { validator.record("z", kind, row); hard = true; }
    if (validate_qv && numeric_problem(qv, i, kind)) { validator.record("qv", kind, row); hard = true; }
    if (string_problem(gene, i, kind)) { validator.record("gene", kind, row); hard = true; }
    if (has_confidence && numeric_problem(confidence, i, kind)) {
        validator.record("confidence", kind, row);
    }
    if (has_prior && string_problem(prior, i, kind)) {
        validator.record(prior_name, kind, row);
    }
    if (hard) ++validator.bad_rows;
    return hard;
}

enum class CsvColumnRole { HardNumeric, SoftNumeric, Gene, SoftPrior };

struct CsvColumnSpec {
    std::string name;
    CsvColumnRole role;
};

/// Validate CSV/Arrow table columns. Marks hard-invalid rows in `bad`.
void validate_csv_columns(
    const std::shared_ptr<arrow::Table>& table,
    const std::vector<CsvColumnSpec>& specs,
    InputValidator& validator,
    std::vector<uint8_t>& bad
) {
    const int64_t total = table->num_rows();
    static const auto null_values = arrow::csv::ConvertOptions::Defaults().null_values;
    const int64_t row_base = validator.total_rows;
    validator.total_rows += total;
    bad.assign(static_cast<size_t>(total), 0);

    for (const auto& spec : specs) {
        const int idx = find_column_index(table, spec.name);
        auto chunked = table->column(idx);
        int64_t offset = 0;
        for (int c = 0; c < chunked->num_chunks(); ++c) {
            auto chunk = chunked->chunk(c);
            const int64_t len = chunk->length();
            NumericArrayView num_view(chunk);
            StringArrayView str_view(chunk);
            for (int64_t i = 0; i < len; ++i) {
                const int64_t row = row_base + offset + i + 1;
                ProblemKind kind;
                if (spec.role == CsvColumnRole::HardNumeric ||
                        spec.role == CsvColumnRole::SoftNumeric) {
                    bool null_text = false;
                    if (chunk->type_id() == arrow::Type::STRING) {
                        const auto text = str_view.value(i);
                        null_text = std::find(null_values.begin(), null_values.end(), text) != null_values.end();
                    }
                    if (null_text || numeric_problem(num_view, i, kind)) {
                        if (null_text) kind = ProblemKind::Null;
                        validator.record(spec.name, kind, row);
                        if (spec.role == CsvColumnRole::HardNumeric) bad[offset + i] = 1;
                    }
                } else if (spec.role == CsvColumnRole::Gene) {
                    if (string_problem(str_view, i, kind)) {
                        validator.record(spec.name, kind, row);
                        bad[offset + i] = 1;
                    }
                } else {  // SoftPrior
                    if (string_problem(str_view, i, kind)) {
                        validator.record(spec.name, kind, row);
                    }
                }
            }
            offset += len;
        }
    }
    validator.bad_rows += static_cast<int64_t>(std::count(bad.begin(), bad.end(), uint8_t{1}));
}

Pass1Summary scan_parquet_pass1(
    const std::string& path,
    const MoleculeInputOptions& opts,
    const std::string& prior_column_name,
    bool load_prior_column
) {
    auto reader = open_parquet_reader(path);
    auto schema = get_parquet_schema(reader);
    auto plan = make_parquet_scan_plan(schema, opts, load_prior_column ? prior_column_name : "");

    const bool validate_qv = plan.qv >= 0 && opts.min_qv >= 0.0;
    const bool scale_xy = opts.coordinate_scale != 1.0;
    const bool has_prior = plan.prior >= 0;
    const bool has_confidence = plan.confidence >= 0;

    // The optional columns are all-or-nothing: one text value makes the loader
    // ignore the whole column. Numeric-typed columns are numbers by
    // construction; only text-typed ones need their values checked, over every
    // row (including rows outside the crop or dropped by filters), so a crop
    // never changes whether a column is used. Confidence is decoded anyway for
    // its validation.
    Pass1Summary::OptionalColumns optional;
    optional.transcript_id = plan.transcript_id >= 0;
    optional.confidence = has_confidence;
    optional.cluster = plan.cluster >= 0;
    optional.nuclei_probs = plan.nuclei_probs >= 0;
    auto needs_text_scan = [&](const char* name, int idx) {
        return idx >= 0 && !has_numeric_column(schema, name);
    };
    const bool scan_transcript_id = needs_text_scan("transcript_id", plan.transcript_id);
    const bool scan_confidence = needs_text_scan("confidence", plan.confidence);
    const bool scan_cluster = needs_text_scan("cluster", plan.cluster);
    const bool scan_nuclei = needs_text_scan("nuclei_probs", plan.nuclei_probs);

    std::vector<int> projected = {plan.x, plan.y};
    if (plan.z >= 0) projected.push_back(plan.z);
    projected.push_back(plan.gene);
    if (plan.qv >= 0) projected.push_back(plan.qv);
    if (has_prior) projected.push_back(plan.prior);
    if (has_confidence) projected.push_back(plan.confidence);
    if (scan_transcript_id) projected.push_back(plan.transcript_id);
    if (scan_cluster) projected.push_back(plan.cluster);
    if (scan_nuclei) projected.push_back(plan.nuclei_probs);

    auto batch_reader = arrow_unwrap(reader->GetRecordBatchReader(all_row_groups(reader), projected));

    std::unordered_map<std::string, int64_t> gene_counts;
    Pass1Summary summary;
    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
        ARROW_CHECK_OK(batch_reader->ReadNext(&batch));
        if (!batch) break;

        int col = 0;
        auto x_arr = batch->column(col++);
        auto y_arr = batch->column(col++);
        std::shared_ptr<arrow::Array> z_arr;
        if (plan.z >= 0) z_arr = batch->column(col++);
        auto gene_arr = batch->column(col++);
        std::shared_ptr<arrow::Array> qv_arr;
        if (plan.qv >= 0) qv_arr = batch->column(col++);
        std::shared_ptr<arrow::Array> prior_arr;
        if (has_prior) prior_arr = batch->column(col++);
        std::shared_ptr<arrow::Array> confidence_arr;
        if (has_confidence) confidence_arr = batch->column(col++);
        std::shared_ptr<arrow::Array> transcript_id_arr;
        if (scan_transcript_id) transcript_id_arr = batch->column(col++);
        std::shared_ptr<arrow::Array> cluster_arr;
        if (scan_cluster) cluster_arr = batch->column(col++);
        std::shared_ptr<arrow::Array> nuclei_probs_arr;
        if (scan_nuclei) nuclei_probs_arr = batch->column(col++);

        if (scan_transcript_id && optional.transcript_id) {
            optional.transcript_id = column_is_numeric(transcript_id_arr);
        }
        if (scan_confidence && optional.confidence) {
            optional.confidence = column_is_numeric(confidence_arr);
        }
        if (scan_cluster && optional.cluster) {
            optional.cluster = column_is_numeric(cluster_arr);
        }
        if (scan_nuclei && optional.nuclei_probs) {
            optional.nuclei_probs = column_is_numeric(nuclei_probs_arr);
        }
        // Once a text confidence column is known to be ignored, its problems are
        // dropped at the end of this pass; do not collect more of them.
        const bool validate_confidence = has_confidence && optional.confidence;

        const bool has_z = plan.z >= 0;
        const bool has_qv = plan.qv >= 0;
        NumericArrayView x_view(x_arr);
        NumericArrayView y_view(y_arr);
        NumericArrayView z_view(z_arr);
        NumericArrayView qv_view(qv_arr);
        NumericArrayView confidence_view(confidence_arr);
        StringArrayView gene_view(gene_arr);
        StringArrayView prior_view(prior_arr);

        if (gene_view.is_dictionary()) {
            std::vector<int64_t> batch_gene_counts(
                static_cast<size_t>(gene_view.dictionary_length()), 0);
            for (int64_t i = 0; i < batch->num_rows(); ++i) {
                const int64_t row = ++summary.validator.total_rows;
                if (validate_parquet_row(summary.validator, x_view, y_view, z_view, qv_view,
                                         confidence_view, gene_view, prior_view, has_z,
                                         validate_qv, validate_confidence, has_prior,
                                         prior_column_name, i, row)) {
                    continue;
                }

                double x = x_view.value(i);
                double y = y_view.value(i);
                if (scale_xy) { x *= opts.coordinate_scale; y *= opts.coordinate_scale; }
                double z = has_z ? z_view.value(i) * opts.z_coordinate_scale : 0.0;
                double qv = has_qv ? qv_view.value(i) : 0.0;
                if (!row_passes_static_filters(x, y, has_z, z, has_qv, qv, opts)) continue;

                int64_t dict_idx = gene_view.dictionary_index(i);
                if (dict_idx >= 0 && dict_idx < static_cast<int64_t>(batch_gene_counts.size())) {
                    batch_gene_counts[static_cast<size_t>(dict_idx)]++;
                }
            }

            for (size_t dict_idx = 0; dict_idx < batch_gene_counts.size(); ++dict_idx) {
                int64_t count = batch_gene_counts[dict_idx];
                if (count == 0) continue;
                gene_counts[gene_view.dictionary_value(static_cast<int64_t>(dict_idx))] += count;
            }
        } else {
            for (int64_t i = 0; i < batch->num_rows(); ++i) {
                const int64_t row = ++summary.validator.total_rows;
                if (validate_parquet_row(summary.validator, x_view, y_view, z_view, qv_view,
                                         confidence_view, gene_view, prior_view, has_z,
                                         validate_qv, validate_confidence, has_prior,
                                         prior_column_name, i, row)) {
                    continue;
                }

                double x = x_view.value(i);
                double y = y_view.value(i);
                if (scale_xy) { x *= opts.coordinate_scale; y *= opts.coordinate_scale; }
                double z = has_z ? z_view.value(i) * opts.z_coordinate_scale : 0.0;
                double qv = has_qv ? qv_view.value(i) : 0.0;
                if (!row_passes_static_filters(x, y, has_z, z, has_qv, qv, opts)) continue;

                auto gene = gene_view.value(i);
                if (gene.empty()) continue;
                gene_counts[gene]++;
            }
        }
    }

    auto patterns = compile_gene_patterns(split_string_list(opts.exclude_genes));
    for (const auto& [gene, count] : gene_counts) {
        if (count < opts.min_molecules_per_gene) continue;
        if (matches_any_gene_pattern(gene, patterns)) continue;
        summary.gene_names.push_back(gene);
        summary.kept_rows += count;
    }
    // A text confidence column is ignored whole, so it is not validated either.
    if (has_confidence && !optional.confidence) summary.validator.drop_column("confidence");
    summary.optional = optional;
    std::sort(summary.gene_names.begin(), summary.gene_names.end());
    summary.gene_names.erase(std::unique(summary.gene_names.begin(), summary.gene_names.end()),
                             summary.gene_names.end());
    summary.gene_id_map.reserve(summary.gene_names.size());
    for (int i = 0; i < static_cast<int>(summary.gene_names.size()); ++i) {
        summary.gene_id_map[summary.gene_names[i]] = i + 1;
    }
    return summary;
}

} // anonymous namespace

// ============================================================================
// MoleculeData methods
// ============================================================================

std::string molecule_limit_message(std::int64_t n, std::int64_t limit) {
    return "Baysor cannot run " + std::to_string(n) +
           " molecules in one go: above " + std::to_string(limit) +
           " molecules the 64-bit per-molecule size arithmetic no longer fits "
           "(no machine has that much memory). Split the slide into spatial "
           "subsets (for example by FOV/region, or with --crop) and run the "
           "parts separately. See " + docs_url("resources") + ".";
}

void check_molecule_count(std::int64_t n, std::int64_t limit) {
    if (n <= limit) return;
    throw InputValidationError(molecule_limit_message(n, limit));
}

Eigen::MatrixXd MoleculeData::position_matrix() const {
    const std::int64_t n = n_molecules();
    const int d = n_dims();
    Eigen::MatrixXd mat(d, n);
    for (std::int64_t i = 0; i < n; ++i) {
        mat(0, i) = x[i];
        mat(1, i) = y[i];
        if (d == 3) mat(2, i) = z[i];
    }
    return mat;
}

// ============================================================================
// Gene encoding
// ============================================================================

void encode_genes(MoleculeData& data, const std::vector<std::string>& gene_strings) {
    // Collect unique names and sort alphabetically
    std::set<std::string> unique_set;
    for (const auto& g : gene_strings) {
        if (!g.empty()) unique_set.insert(g);
    }

    data.gene_names.assign(unique_set.begin(), unique_set.end());

    // Build name -> 1-based ID map
    std::unordered_map<std::string, int> gene_id_map;
    gene_id_map.reserve(data.gene_names.size());
    for (int i = 0; i < static_cast<int>(data.gene_names.size()); ++i) {
        gene_id_map[data.gene_names[i]] = i + 1; // 1-based
    }

    // Encode
    data.gene.resize(gene_strings.size());
    for (size_t i = 0; i < gene_strings.size(); ++i) {
        auto it = gene_id_map.find(gene_strings[i]);
        data.gene[i] = (it != gene_id_map.end()) ? it->second : 0;
    }
}

// ============================================================================
// Gene filtering
// ============================================================================

namespace {

/// Keeps the molecules whose `keep(i)` is true, in place: element i moves to
/// the running write position, so no per-molecule index array is materialised
/// (that array would be 4-8 bytes per molecule before the run's molecule-ID
/// type is known).
void compact_molecules(MoleculeData& data,
                               const std::function<bool(std::int64_t)>& keep) {
    const std::int64_t n = data.n_molecules();
    std::int64_t kept = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (!keep(i)) continue;
        if (kept != i) {
            data.x[static_cast<std::size_t>(kept)] = data.x[static_cast<std::size_t>(i)];
            data.y[static_cast<std::size_t>(kept)] = data.y[static_cast<std::size_t>(i)];
            if (!data.z.empty()) {
                data.z[static_cast<std::size_t>(kept)] = data.z[static_cast<std::size_t>(i)];
            }
            if (!data.confidence.empty()) {
                data.confidence[static_cast<std::size_t>(kept)] =
                    data.confidence[static_cast<std::size_t>(i)];
            }
            if (!data.cluster.empty()) {
                data.cluster[static_cast<std::size_t>(kept)] =
                    data.cluster[static_cast<std::size_t>(i)];
            }
            if (!data.prior_segmentation.empty()) {
                data.prior_segmentation[static_cast<std::size_t>(kept)] =
                    data.prior_segmentation[static_cast<std::size_t>(i)];
            }
            if (!data.nuclei_probs.empty()) {
                data.nuclei_probs[static_cast<std::size_t>(kept)] =
                    data.nuclei_probs[static_cast<std::size_t>(i)];
            }
            if (!data.source_transcript_id.empty()) {
                data.source_transcript_id[static_cast<std::size_t>(kept)] =
                    data.source_transcript_id[static_cast<std::size_t>(i)];
            }
            if (!data.input_row.empty()) {
                data.input_row[static_cast<std::size_t>(kept)] =
                    data.input_row[static_cast<std::size_t>(i)];
            }
            data.gene[static_cast<std::size_t>(kept)] = data.gene[static_cast<std::size_t>(i)];
        }
        ++kept;
    }
    const auto shrink = [kept](auto& vec) {
        vec.resize(static_cast<std::size_t>(kept));
    };
    shrink(data.x); shrink(data.y); shrink(data.z);
    shrink(data.confidence); shrink(data.cluster); shrink(data.prior_segmentation);
    shrink(data.nuclei_probs); shrink(data.source_transcript_id);
    shrink(data.input_row);
    shrink(data.gene);
}

} // namespace

void filter_genes_by_count(MoleculeData& data, int min_molecules_per_gene) {
    if (min_molecules_per_gene <= 1) return; // nothing to filter

    int n_genes = data.n_genes();
    const std::int64_t n = data.n_molecules();

    // Count molecules per gene
    std::vector<int> gene_counts(n_genes, 0);
    for (std::int64_t i = 0; i < n; ++i) {
        int g = data.gene[i];
        if (g > 0 && g <= n_genes) gene_counts[g - 1]++;
    }

    // Find genes passing the threshold
    std::unordered_set<int> passing_genes;
    for (int g = 0; g < n_genes; ++g) {
        if (gene_counts[g] >= min_molecules_per_gene) {
            passing_genes.insert(g + 1); // 1-based
        }
    }

    if (static_cast<int>(passing_genes.size()) == n_genes) return; // all pass

    // Re-encode genes: the names of the kept molecules in order, collected
    // while compacting in place (no per-molecule index array, in either mode).
    std::vector<std::string> kept_gene_strings;
    kept_gene_strings.reserve(static_cast<std::size_t>(n));
    compact_molecules(data, [&](std::int64_t i) {
        const int g = data.gene[static_cast<std::size_t>(i)];
        if (!passing_genes.count(g)) return false;
        kept_gene_strings.push_back(data.gene_names[static_cast<std::size_t>(g - 1)]);
        return true;
    });

    // Clear old gene data and re-encode
    data.gene.clear();
    data.gene_names.clear();
    encode_genes(data, kept_gene_strings);
}

void filter_genes_by_pattern(MoleculeData& data, const std::vector<std::string>& patterns) {
    if (patterns.empty()) return;

    int n_genes = data.n_genes();
    const std::int64_t n = data.n_molecules();

    // Convert wildcard patterns to regexes
    // Julia uses Regex() directly, where users write "Blank*" meaning "Blank.*"
    // We support shell-glob style: * -> .*, ? -> .
    std::vector<std::regex> regexes;
    regexes.reserve(patterns.size());
    for (const auto& pat : patterns) {
        // Escape regex special chars except * and ?
        std::string re_str;
        for (char c : pat) {
            switch (c) {
                case '*': re_str += ".*"; break;
                case '?': re_str += "."; break;
                case '.': re_str += "\\."; break;
                case '+': re_str += "\\+"; break;
                case '(': re_str += "\\("; break;
                case ')': re_str += "\\)"; break;
                case '[': re_str += "\\["; break;
                case ']': re_str += "\\]"; break;
                case '{': re_str += "\\{"; break;
                case '}': re_str += "\\}"; break;
                case '^': re_str += "\\^"; break;
                case '$': re_str += "\\$"; break;
                case '|': re_str += "\\|"; break;
                case '\\': re_str += "\\\\"; break;
                default: re_str += c; break;
            }
        }
        regexes.emplace_back(re_str, std::regex::ECMAScript);
    }

    // Find gene names matching any pattern
    std::unordered_set<int> excluded_genes; // 1-based
    std::vector<std::string> excluded_names; // GCOVR_EXCL_LINE: gcov artifact
    for (int g = 0; g < n_genes; ++g) {
        const auto& name = data.gene_names[g];
        for (const auto& re : regexes) {
            if (std::regex_match(name, re)) {
                excluded_genes.insert(g + 1);
                excluded_names.push_back(name);
                break;
            }
        }
    }

    if (excluded_genes.empty()) return;

    // Filter molecules in place: keep those NOT matching excluded genes
    // (see compact_molecules: no per-molecule index array in either mode).
    std::vector<std::string> kept_gene_strings;
    kept_gene_strings.reserve(static_cast<std::size_t>(n));
    compact_molecules(data, [&](std::int64_t i) {
        const int g = data.gene[static_cast<std::size_t>(i)];
        if (excluded_genes.count(g)) return false;
        kept_gene_strings.push_back(data.gene_names[static_cast<std::size_t>(g - 1)]);
        return true;
    });

    data.gene.clear();
    data.gene_names.clear();
    encode_genes(data, kept_gene_strings);
}

// ============================================================================
// Read a single string column (for prior segmentation column references)
// ============================================================================

std::vector<std::string> read_string_column(const std::string& path, const std::string& col_name) {
    auto table = read_table(path);
    return extract_string_column(table, col_name);
}

std::vector<double> read_double_column(const std::string& path, const std::string& col_name) {
    auto table = read_table(path);
    return extract_double_column(table, col_name);
}

namespace {

ColumnKind column_kind(const std::shared_ptr<arrow::DataType>& type) {
    auto t = type;
    if (t->id() == arrow::Type::DICTIONARY) {
        t = std::static_pointer_cast<arrow::DictionaryType>(t)->value_type();
    }
    if (arrow::is_integer(t->id())) return ColumnKind::Integer;
    if (arrow::is_floating(t->id())) return ColumnKind::Float;
    switch (t->id()) {
        case arrow::Type::STRING:
        case arrow::Type::LARGE_STRING:
        case arrow::Type::BINARY:
        case arrow::Type::LARGE_BINARY:
            return ColumnKind::String;
        case arrow::Type::BOOL:
            return ColumnKind::Bool;
        default:
            return ColumnKind::Other;
    }
}

}  // namespace

std::vector<TableColumn> peek_table_columns(const std::string& path) {
    const InputFormat fmt = input_format(path);
    std::shared_ptr<arrow::Schema> schema;
    if ((fmt.extension == "parquet" || fmt.extension == "pq") && !fmt.compressed()) {
        schema = get_parquet_schema(open_parquet_reader(path));
    } else if (fmt.extension == "csv" || fmt.extension == "tsv") {
        auto read_options = arrow::csv::ReadOptions::Defaults();
        read_options.block_size = 1 << 20;
        auto stream = arrow_unwrap(arrow::csv::StreamingReader::Make(
            arrow::io::default_io_context(), open_input_stream(path, fmt.compression),
            read_options, arrow::csv::ParseOptions::Defaults(),
            arrow::csv::ConvertOptions::Defaults()));
        schema = stream->schema();
    } else {
        throw std::runtime_error("Unsupported file format: " + path +
                                 ". Provide a CSV/CSV.gz or Parquet file.");
    }
    std::vector<TableColumn> columns;
    for (const auto& field : schema->fields()) {
        columns.push_back({field->name(), column_kind(field->type())});
    }
    return columns;
}

bool column_sample_has_fraction(const std::string& path, const std::string& column) {
    const auto fmt = input_format(path);
    std::shared_ptr<arrow::RecordBatchReader> stream;
    // Keep the Parquet file reader alive while its batch reader is used.
    std::shared_ptr<parquet::arrow::FileReader> parquet_reader;
    if (fmt.extension == "parquet" || fmt.extension == "pq") {
        parquet_reader = open_parquet_reader(path);
        const auto schema = get_parquet_schema(parquet_reader);
        if (parquet_reader->num_row_groups() == 0) return false;
        stream = arrow_unwrap(parquet_reader->GetRecordBatchReader({0}, {find_column_index(schema, column)}));
    } else {
        auto read = arrow::csv::ReadOptions::Defaults();
        read.use_threads = false;
        read.block_size = 1 << 20;
        auto convert = arrow::csv::ConvertOptions::Defaults();
        convert.include_columns = {column};
        convert.column_types[column] = arrow::utf8();
        stream = arrow_unwrap(arrow::csv::StreamingReader::Make(
            arrow::io::default_io_context(), open_input_stream(path, fmt.compression), read,
            arrow::csv::ParseOptions::Defaults(), convert));
    }
    std::shared_ptr<arrow::RecordBatch> batch;
    ARROW_CHECK_OK(stream->ReadNext(&batch));
    if (!batch) return false;
    NumericArrayView view(batch->column(0));
    for (int64_t i = 0; i < batch->num_rows(); ++i) {
        try {
            const double v = view.value(i);
            if (std::isfinite(v) && std::abs(v - std::round(v)) > 1e-6) return true;
        } catch (const std::exception&) { /* validation is done by the loader */ }
    }
    return false;
}

// ============================================================================
// Cheap streaming passes: --dry-run counting and --crop auto
// ============================================================================

namespace {

/// Projection of a scan: which optional columns to decode.
struct ScanProjection {
    int x = -1;
    int y = -1;
    int z = -1;
    int gene = -1;
    int qv = -1;
    int prior = -1;
    int prior_fov = -1;
    int transcript_id = -1;
    int confidence = -1;
    int cluster = -1;
    int nuclei_probs = -1;
    std::string prior_unassigned_label = "0";
};

ScanProjection make_scan_projection(
    const std::shared_ptr<arrow::Schema>& schema,
    const MoleculeInputOptions& opts,
    const ScanColumns& columns
) {
    ScanProjection p;
    p.x = find_column_index(schema, opts.x_col);
    p.y = find_column_index(schema, opts.y_col);
    p.gene = find_column_index(schema, opts.gene_col);
    if (!opts.force_2d && has_column(schema, opts.z_col)) {
        p.z = find_column_index(schema, opts.z_col);
    }
    if (opts.min_qv >= 0.0 && has_column(schema, opts.qv_col)) {
        p.qv = find_column_index(schema, opts.qv_col);
    }
    if (columns.prior && !columns.prior_column.empty()) {
        p.prior = find_column_index(schema, columns.prior_column);
        p.prior_unassigned_label = columns.prior_unassigned_label;
        if (!columns.prior_fov_column.empty()) {
            p.prior_fov = find_column_index(schema, columns.prior_fov_column);
        }
    }
    if (columns.transcript_id && has_column(schema, "transcript_id")) {
        p.transcript_id = find_column_index(schema, "transcript_id");
    }
    if (columns.confidence && has_column(schema, "confidence")) {
        p.confidence = find_column_index(schema, "confidence");
    }
    if (columns.cluster && has_column(schema, "cluster")) {
        p.cluster = find_column_index(schema, "cluster");
    }
    if (columns.nuclei_probs && has_column(schema, "nuclei_probs")) {
        p.nuclei_probs = find_column_index(schema, "nuclei_probs");
    }
    return p;
}

/// Emit the rows of one decoded batch through the scanner callback.
/// `p` holds indices into `batch` (not into the file schema).
void scan_batch(
    const std::shared_ptr<arrow::RecordBatch>& batch,
    const ScanProjection& p,
    const MoleculeInputOptions& opts,
    const std::function<void(const ScannedRow&)>& callback,
    std::int64_t first_row
) {
    auto x_arr = batch->column(p.x);
    auto y_arr = batch->column(p.y);
    std::shared_ptr<arrow::Array> z_arr;
    if (p.z >= 0) z_arr = batch->column(p.z);
    auto gene_arr = batch->column(p.gene);
    std::shared_ptr<arrow::Array> qv_arr;
    if (p.qv >= 0) qv_arr = batch->column(p.qv);
    std::shared_ptr<arrow::Array> prior_arr;
    if (p.prior >= 0) prior_arr = batch->column(p.prior);
    std::shared_ptr<arrow::Array> prior_fov_arr;
    if (p.prior_fov >= 0) prior_fov_arr = batch->column(p.prior_fov);
    std::shared_ptr<arrow::Array> transcript_id_arr;
    if (p.transcript_id >= 0) transcript_id_arr = batch->column(p.transcript_id);
    std::shared_ptr<arrow::Array> confidence_arr;
    if (p.confidence >= 0) confidence_arr = batch->column(p.confidence);
    std::shared_ptr<arrow::Array> cluster_arr;
    if (p.cluster >= 0) cluster_arr = batch->column(p.cluster);
    std::shared_ptr<arrow::Array> nuclei_probs_arr;
    if (p.nuclei_probs >= 0) nuclei_probs_arr = batch->column(p.nuclei_probs);

    const bool has_z = p.z >= 0;
    const bool has_qv = p.qv >= 0;
    NumericArrayView x_view(x_arr);
    NumericArrayView y_view(y_arr);
    NumericArrayView z_view(z_arr);
    NumericArrayView qv_view(qv_arr);
    NumericArrayView transcript_id_view(transcript_id_arr);
    NumericArrayView confidence_view(confidence_arr);
    NumericArrayView cluster_view(cluster_arr);
    NumericArrayView nuclei_probs_view(nuclei_probs_arr);
    StringArrayView gene_view(gene_arr);
    StringArrayView prior_view(prior_arr);
    StringArrayView prior_fov_view(prior_fov_arr);

    const bool scale_xy = opts.coordinate_scale != 1.0;
    ScannedRow row;
    row.has_z = has_z;
    row.has_qv = has_qv;
    row.has_prior = p.prior >= 0;
    row.has_transcript_id = p.transcript_id >= 0;
    row.has_confidence = p.confidence >= 0;
    row.has_cluster = p.cluster >= 0;
    row.has_nuclei_probs = p.nuclei_probs >= 0;
    for (int64_t i = 0; i < batch->num_rows(); ++i) {
        const std::int64_t input_row = first_row + i;
        double x = x_view.value(i);
        double y = y_view.value(i);
        if (scale_xy) { x *= opts.coordinate_scale; y *= opts.coordinate_scale; }
        double z = has_z ? z_view.value(i) * opts.z_coordinate_scale : 0.0;
        double qv = has_qv ? qv_view.value(i) : 0.0;
        if (!row_passes_static_filters(x, y, has_z, z, has_qv, qv, opts)) continue;
        row.row = input_row;
        row.x = x;
        row.y = y;
        row.z = z;
        row.qv = qv;
        row.gene = gene_view.value(i);
        if (row.has_prior) {
            row.prior = p.prior_fov >= 0
                ? fov_prior_label(prior_fov_view.value(i), prior_view.value(i),
                                  p.prior_unassigned_label)
                : prior_view.value(i);
        }
        if (row.has_transcript_id) {
            try {
                row.transcript_id =
                    static_cast<std::uint64_t>(transcript_id_view.int64_value(i));
            } catch (const std::exception&) {
                row.has_transcript_id = false;
            }
        }
        if (row.has_confidence) row.confidence = confidence_view.value(i);
        if (row.has_cluster) row.cluster = static_cast<int>(std::llround(cluster_view.value(i)));
        if (row.has_nuclei_probs) row.nuclei_probs = nuclei_probs_view.value(i);
        callback(row);
    }
}

/// Create a streaming CSV reader restricted to the columns the scan needs.
/// Falls back to fewer columns when an optional one is absent from the file.
std::shared_ptr<arrow::RecordBatchReader> make_csv_stream(
    const std::string& path, const MoleculeInputOptions& opts, const ScanColumns& columns
) {
    auto read_options = arrow::csv::ReadOptions::Defaults();
    read_options.block_size = 1 << 23;   // fewer, larger batches
    auto parse_options = arrow::csv::ParseOptions::Defaults();

    // Mandatory columns plus the optional groups of the scan. A column that is
    // absent from the file makes the reader fail, so the attempts fall back to
    // fewer optional columns, as the original z/qv fallbacks did.
    std::vector<std::vector<std::string>> attempts;
    const bool has_z = !opts.force_2d;
    const bool has_qv = opts.min_qv >= 0.0;
    const bool has_prior = columns.prior && !columns.prior_column.empty();
    const bool has_fov = has_prior && !columns.prior_fov_column.empty();
    const bool has_tid = columns.transcript_id;
    const bool has_extra = columns.confidence || columns.cluster || columns.nuclei_probs;
    for (int drop = 0; drop < 32; ++drop) {
        std::vector<std::string> cols = {opts.x_col, opts.y_col};
        if (has_z && !(drop & 1)) cols.push_back(opts.z_col);
        cols.push_back(opts.gene_col);
        if (has_qv && !(drop & 2)) cols.push_back(opts.qv_col);
        if (has_prior && !(drop & 4)) {
            cols.push_back(columns.prior_column);
            if (has_fov) cols.push_back(columns.prior_fov_column);
        }
        if (has_tid && !(drop & 8)) cols.push_back("transcript_id");
        if (has_extra && !(drop & 16)) {
            if (columns.confidence) cols.push_back("confidence");
            if (columns.cluster) cols.push_back("cluster");
            if (columns.nuclei_probs) cols.push_back("nuclei_probs");
        }
        attempts.push_back(std::move(cols));
        // Once no optional group is left to drop, the rest are duplicates.
        if (drop == 0 && !has_z && !has_qv && !has_prior && !has_tid && !has_extra) break;
    }
    // Deduplicate while keeping the order: the full projection is tried first.
    std::vector<std::vector<std::string>> unique;
    for (auto& a : attempts) {
        if (std::find(unique.begin(), unique.end(), a) == unique.end()) unique.push_back(std::move(a));
    }
    attempts = std::move(unique);
    std::string last_error;
    const InputCompression compression = input_format(path).compression;
    for (auto& columns : attempts) {
        // A new stream per attempt: a failed Make() has already consumed the
        // header of the previous one.
        auto input = open_input_stream(path, compression);
        auto convert_options = arrow::csv::ConvertOptions::Defaults();
        convert_options.include_columns = columns;
        auto maybe = arrow::csv::StreamingReader::Make(
            arrow::io::default_io_context(), input, read_options, parse_options,
            convert_options);
        if (maybe.ok()) {
            // The stream keeps the types inferred from its first block. The
            // CosMx WTx export writes integer pixel coordinates that turn into
            // "1e+05" further down the file, so numeric columns inferred as
            // integers are read as float64 instead.
            bool promoted = false;
            for (const auto& field : (*maybe)->schema()->fields()) {
                if (field->name() != opts.gene_col && arrow::is_integer(field->type()->id())) {
                    convert_options.column_types[field->name()] = arrow::float64();
                    promoted = true;
                }
            }
            if (!promoted) return std::move(*maybe);
            auto restarted = arrow::csv::StreamingReader::Make(
                arrow::io::default_io_context(), open_input_stream(path, compression), read_options,
                parse_options, convert_options);
            if (restarted.ok()) return std::move(*restarted);
            last_error = restarted.status().ToString();  // GCOVR_EXCL_LINE: the first Make succeeded
            continue;  // GCOVR_EXCL_LINE
        }
        last_error = maybe.status().ToString();
    }
    throw std::runtime_error("Cannot read '" + path + "': " + last_error);
}

} // anonymous namespace

void scan_dataset(
    const std::string& path,
    const MoleculeInputOptions& opts,
    const std::function<void(const ScannedRow&)>& callback,
    std::int64_t* rows_out,
    const ScanColumns& columns
) {
    if (is_atera_transcripts(path)) {
        AteraReader reader(path);
        std::int64_t row = 0;
        reader.scan([&](const AteraRow& r) {
            ++row;
            const double x = r.x * opts.coordinate_scale, y = r.y * opts.coordinate_scale;
            const double z = r.z * opts.z_coordinate_scale;
            if (!reader.is_gene()[r.gene] || !row_passes_static_filters(
                    x, y, !opts.force_2d, z, true, r.qv, opts)) return;
            ScannedRow row_data;
            row_data.x = x; row_data.y = y; row_data.z = z; row_data.qv = r.qv;
            row_data.has_z = !opts.force_2d;
            row_data.has_qv = true;
            row_data.gene = reader.genes()[r.gene];
            row_data.row = row;
            row_data.has_transcript_id = true;
            row_data.transcript_id = r.transcript_id;
            if (columns.prior) {
                row_data.has_prior_id = true;
                row_data.prior_id = r.cell_id;
            }
            callback(row_data);
        }, columns.prior);
        if (rows_out) *rows_out = static_cast<std::int64_t>(reader.n_rows());
        return;
    }
    const InputFormat fmt = input_format(path);
    std::int64_t rows = 0;

    if (fmt.compressed() && (fmt.extension == "parquet" || fmt.extension == "pq")) {
        throw std::runtime_error(
            "Unsupported file format: " + path +
            ". Parquet is already compressed internally; pass the .parquet file itself.");
    }
    if (fmt.extension == "parquet" || fmt.extension == "pq") {
        auto reader = open_parquet_reader(path);
        auto schema = get_parquet_schema(reader);
        auto file_projection = make_scan_projection(schema, opts, columns);

        // The projected batch contains exactly the requested columns, in this order.
        std::vector<int> projected = {file_projection.x, file_projection.y};
        ScanProjection batch_projection;
        batch_projection.x = 0;
        batch_projection.y = 1;
        int next = 2;
        if (file_projection.z >= 0) {
            projected.push_back(file_projection.z);
            batch_projection.z = next++;
        }
        projected.push_back(file_projection.gene);
        batch_projection.gene = next++;
        if (file_projection.qv >= 0) {
            projected.push_back(file_projection.qv);
            batch_projection.qv = next++;
        }
        if (file_projection.prior >= 0) {
            projected.push_back(file_projection.prior);
            batch_projection.prior = next++;
        }
        if (file_projection.prior_fov >= 0) {
            projected.push_back(file_projection.prior_fov);
            batch_projection.prior_fov = next++;
        }
        if (file_projection.transcript_id >= 0) {
            projected.push_back(file_projection.transcript_id);
            batch_projection.transcript_id = next++;
        }
        if (file_projection.confidence >= 0) {
            projected.push_back(file_projection.confidence);
            batch_projection.confidence = next++;
        }
        if (file_projection.cluster >= 0) {
            projected.push_back(file_projection.cluster);
            batch_projection.cluster = next++;
        }
        if (file_projection.nuclei_probs >= 0) {
            projected.push_back(file_projection.nuclei_probs);
            batch_projection.nuclei_probs = next++;
        }
        batch_projection.prior_unassigned_label = file_projection.prior_unassigned_label;

        rows = reader->parquet_reader()->metadata()->num_rows();
        auto batch_reader = arrow_unwrap(reader->GetRecordBatchReader(all_row_groups(reader), projected));
        std::shared_ptr<arrow::RecordBatch> batch;
        std::int64_t row_index = 1;
        while (true) {
            ARROW_CHECK_OK(batch_reader->ReadNext(&batch));
            if (!batch) break;
            scan_batch(batch, batch_projection, opts, callback, row_index);
            row_index += batch->num_rows();
        }
    } else if (fmt.extension == "csv" || fmt.extension == "tsv") {
        auto stream = make_csv_stream(path, opts, columns);
        auto schema = stream->schema();
        ScanProjection projection;
        projection.x = find_column_index(schema, opts.x_col);
        projection.y = find_column_index(schema, opts.y_col);
        projection.gene = find_column_index(schema, opts.gene_col);
        if (!opts.force_2d) projection.z = schema->GetFieldIndex(opts.z_col);
        if (opts.min_qv >= 0.0) projection.qv = schema->GetFieldIndex(opts.qv_col);
        if (columns.prior && !columns.prior_column.empty()) {
            projection.prior = schema->GetFieldIndex(columns.prior_column);
            projection.prior_unassigned_label = columns.prior_unassigned_label;
            if (!columns.prior_fov_column.empty()) {
                projection.prior_fov = schema->GetFieldIndex(columns.prior_fov_column);
            }
        }
        if (columns.transcript_id) projection.transcript_id = schema->GetFieldIndex("transcript_id");
        if (columns.confidence) projection.confidence = schema->GetFieldIndex("confidence");
        if (columns.cluster) projection.cluster = schema->GetFieldIndex("cluster");
        if (columns.nuclei_probs) projection.nuclei_probs = schema->GetFieldIndex("nuclei_probs");

        std::shared_ptr<arrow::RecordBatch> batch;
        while (true) {
            ARROW_CHECK_OK(stream->ReadNext(&batch));
            if (!batch) break;
            scan_batch(batch, projection, opts, callback, rows + 1);
            rows += batch->num_rows();
        }
    } else {
        throw std::runtime_error("Unsupported file format: ." + fmt.extension +
                                 ". Provide a CSV/CSV.gz or Parquet file.");
    }

    if (rows_out) *rows_out = rows;
}

void release_reader_memory() {
    arrow::default_memory_pool()->ReleaseUnused();
}

std::function<bool(const std::string&)> gene_exclusion_predicate(const std::string& exclude_genes) {
    auto patterns = compile_gene_patterns(split_string_list(exclude_genes));
    return [patterns = std::move(patterns)](const std::string& gene) {
        return matches_any_gene_pattern(gene, patterns);
    };
}

DatasetSummary summarize_dataset(const std::string& path, const MoleculeInputOptions& opts) {
    DatasetSummary summary;
    std::unordered_map<std::string, std::int64_t> gene_counts;

    scan_dataset(path, opts, [&](const ScannedRow& row) {
        if (row.has_z) summary.has_z = true;
        if (row.gene.empty()) return;
        gene_counts[std::string(row.gene)]++;
    }, &summary.n_rows);

    auto patterns = compile_gene_patterns(split_string_list(opts.exclude_genes));
    for (const auto& [gene, count] : gene_counts) {
        if (count < opts.min_molecules_per_gene) continue;
        if (matches_any_gene_pattern(gene, patterns)) continue;
        summary.n_genes++;
        summary.n_molecules += count;
    }
    return summary;
}

// ============================================================================
// Main loading function
// ============================================================================

RawTableData read_tabular_file(const std::string& path, const MoleculeInputOptions& opts) {
    auto table = read_table(path);
    RawTableData raw;

    // Extract x, y (required)
    raw.x = extract_double_column(table, opts.x_col);
    raw.y = extract_double_column(table, opts.y_col);
    scale_coordinates(raw.x, raw.y, opts.coordinate_scale);

    // Extract z (optional)
    if (!opts.force_2d && has_column(table, opts.z_col)) {
        raw.z = extract_double_column(table, opts.z_col);
        if (opts.z_coordinate_scale != 1.0) {
            for (auto& z : raw.z) z *= opts.z_coordinate_scale;
        }
        raw.has_z = true;

        // Drop z if only 1 unique value
        if (!raw.z.empty()) {
            double z0 = raw.z[0];
            bool all_same = true;
            for (size_t i = 1; i < raw.z.size(); ++i) {
                if (raw.z[i] != z0) { all_same = false; break; }
            }
            if (all_same) {
                raw.z.clear();
                raw.has_z = false;
            }
        }
    }

    // Extract gene column as strings
    raw.gene_str = extract_string_column(table, opts.gene_col);

    // Stringify any non-string gene values (handles numeric gene columns)
    // Already handled in extract_string_column via scalar->ToString()

    return raw;
}

namespace {

MoleculeData load_atera(const std::string& path, const MoleculeInputOptions& opts,
                        const PriorInputOptions& prior) {
    if (opts.x_col != "x_location" || opts.y_col != "y_location" ||
        (!opts.force_2d && opts.z_col != "z_location") || opts.gene_col != "feature_name" ||
        (opts.min_qv >= 0 && opts.qv_col != "quality_score")) {
        throw std::runtime_error("Atera: fixed native fields; use --atera without overriding column names");
    }
    const bool with_prior = prior.type == PriorInputType::Column;
    if (with_prior && (prior.column_name != "cell_id" || !prior.fov_column.empty()))
        throw std::runtime_error("Atera: the only supported native prior column is :cell_id (no FOV column)");
    AteraReader reader(path);
    if (reader.n_rows() == 0) throw std::runtime_error("Atera: transcript store has no rows");
    const auto& names = reader.genes();
    auto patterns = compile_gene_patterns(split_string_list(opts.exclude_genes));
    std::vector<bool> allowed(names.size());
    std::string excluded;
    for (std::size_t g = 0; g < names.size(); ++g) {
        allowed[g] = reader.is_gene()[g] && !matches_any_gene_pattern(names[g], patterns);
        if (!reader.is_gene()[g]) excluded += (excluded.empty() ? "" : ",") + names[g];
    }
    spdlog::info("Atera: {} rows; transcript IDs {}; gene_category excludes {} features: {}",
                 reader.n_rows(), reader.stored_ids() ? "stored (all tiles)" : "generated in grid_keys order (all rows)",
                 names.size() - std::count(reader.is_gene().begin(), reader.is_gene().end(), true), excluded);
    const auto passes = [&](const AteraRow& r) {
        // Non-finite native values and rows outside the static filters are
        // dropped here, exactly as for tabular input.
        return allowed[r.gene] && row_passes_static_filters(
            r.x * opts.coordinate_scale, r.y * opts.coordinate_scale, !opts.force_2d,
            r.z * opts.z_coordinate_scale, true, r.qv, opts);
    };
    std::vector<std::int64_t> counts(names.size(), 0);
    reader.scan([&](const AteraRow& r) { if (passes(r)) ++counts[r.gene]; }, false);
    MoleculeData data;
    std::uint64_t kept = 0;
    for (std::size_t g = 0; g < names.size(); ++g) {
        if (counts[g] > 0 && counts[g] >= opts.min_molecules_per_gene) {
            data.gene_names.push_back(names[g]); kept += counts[g];
        }
    }
    // Crops of billion-row stores are supported; a full load above the
    // molecule limit stops here with the shared message.
    check_molecule_limit(static_cast<std::size_t>(kept));
    std::sort(data.gene_names.begin(), data.gene_names.end());
    std::vector<int> gene_ids(names.size(), 0);
    for (std::size_t g = 0; g < names.size(); ++g) {
        const auto it = std::lower_bound(data.gene_names.begin(), data.gene_names.end(), names[g]);
        if (it != data.gene_names.end() && *it == names[g]) gene_ids[g] = int(it - data.gene_names.begin()) + 1;
    }
    data.x.reserve(kept); data.y.reserve(kept); data.gene.reserve(kept);
    data.source_transcript_id.reserve(kept);
    if (!opts.force_2d) data.z.reserve(kept);
    if (with_prior) data.prior_segmentation.reserve(kept);
    std::unordered_map<std::uint64_t, int> prior_ids;
    std::vector<std::string> prior_names;
    std::int64_t atera_row = 0;
    reader.scan([&](const AteraRow& r) {
        ++atera_row;
        if (!gene_ids[r.gene] || !passes(r)) return;
        data.x.push_back(r.x * opts.coordinate_scale); data.y.push_back(r.y * opts.coordinate_scale);
        if (opts.record_input_rows) data.input_row.push_back(atera_row);
        if (!opts.force_2d) data.z.push_back(r.z * opts.z_coordinate_scale);
        data.gene.push_back(gene_ids[r.gene]);
        data.source_transcript_id.push_back(r.transcript_id);
        if (with_prior) {
            int label = 0;
            if (r.cell_id != UINT64_MAX) {
                auto it = prior_ids.find(r.cell_id);
                if (it == prior_ids.end()) {
                    const auto name = atera_cell_label(r.cell_id);
                    label = is_unassigned_prior_value(name, prior.unassigned_label) ? 0 : int(prior_names.size()) + 1;
                    it = prior_ids.emplace(r.cell_id, label).first;
                    if (label) prior_names.push_back(name);
                }
                label = it->second;
            }
            data.prior_segmentation.push_back(label);
        }
    }, with_prior);
    if (with_prior) {
        // Same lexical dictionary order as tabular priors, without a string
        // allocation for every transcript or loss of packed 64-bit precision.
        std::vector<std::size_t> order(prior_names.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](auto a, auto b) { return prior_names[a] < prior_names[b]; });
        std::vector<int> remap(order.size());
        for (std::size_t i = 0; i < order.size(); ++i) remap[order[i]] = int(i) + 1;
        for (auto& label : data.prior_segmentation) if (label) label = remap[label - 1];
        spdlog::info("Parsed {} prior segments ({} unassigned molecules)", order.size(),
                     std::count(data.prior_segmentation.begin(), data.prior_segmentation.end(), 0));
        filter_segmentation_labels(data.prior_segmentation, prior.min_molecules_per_segment);
    }
    if (!data.z.empty() && std::all_of(data.z.begin(), data.z.end(), [&](double z) { return z == data.z.front(); }))
        data.z.clear();
    return data;
}
} // namespace

// The converter spells packed cell IDs as signed int64; use the same decimal
// spelling without a double (adjacent IDs above 2^53 must stay distinct).
std::string atera_cell_label(std::uint64_t id) {
    if (id <= std::uint64_t(INT64_MAX)) return std::to_string(id);
    return "-" + std::to_string(~id + 1);
}

MoleculeData load_molecules(
    const std::string& path,
    const MoleculeInputOptions& opts,
    const PriorInputOptions& prior_opts
) {
    if (is_atera_transcripts(path)) return load_atera(path, opts, prior_opts);
    MoleculeData data;
    const bool load_prior_column = prior_opts.type == PriorInputType::Column && !prior_opts.column_name.empty();
    const std::string& prior_column_name = prior_opts.column_name;

    const InputFormat fmt = input_format(path);
    if (fmt.compressed() && (fmt.extension == "parquet" || fmt.extension == "pq")) {
        throw std::runtime_error(
            "Unsupported file format: " + path +
            ". Parquet is already compressed internally; pass the .parquet file itself.");
    }
    if (fmt.extension == "parquet" || fmt.extension == "pq") {
        auto pass1 = scan_parquet_pass1(
            path, opts, load_prior_column ? prior_column_name : "", load_prior_column);
        handle_input_problems(pass1.validator, opts.ignore_input_errors);
        check_molecule_limit(static_cast<std::size_t>(pass1.kept_rows));
        data.gene_names = pass1.gene_names;

        auto reader = open_parquet_reader(path);
        auto schema = get_parquet_schema(reader);
        auto plan = make_parquet_scan_plan(schema, opts, load_prior_column ? prior_column_name : "",
                                           load_prior_column ? prior_opts.fov_column : "");
        const bool scale_xy = opts.coordinate_scale != 1.0;

        // Optional columns whose values are text in any row are ignored whole,
        // exactly as if they were absent (pass 1 looked at every row).
        const auto& optional = pass1.optional;
        const bool use_transcript_ids = plan.transcript_id >= 0 && optional.transcript_id;
        const bool use_confidence = plan.confidence >= 0 && optional.confidence;
        const bool use_cluster = plan.cluster >= 0 && optional.cluster;
        const bool use_nuclei = plan.nuclei_probs >= 0 && optional.nuclei_probs;
        if (plan.transcript_id >= 0 && !use_transcript_ids) log_ignored_optional_column("transcript_id");
        if (plan.confidence >= 0 && !use_confidence) log_ignored_optional_column("confidence");
        if (plan.cluster >= 0 && !use_cluster) log_ignored_optional_column("cluster");
        if (plan.nuclei_probs >= 0 && !use_nuclei) log_ignored_optional_column("nuclei_probs");

        std::vector<int> projected = {plan.x, plan.y};
        if (plan.z >= 0) projected.push_back(plan.z);
        projected.push_back(plan.gene);
        if (plan.qv >= 0) projected.push_back(plan.qv);
        if (use_transcript_ids) projected.push_back(plan.transcript_id);
        if (plan.prior >= 0) projected.push_back(plan.prior);
        if (plan.prior_fov >= 0) projected.push_back(plan.prior_fov);
        if (use_confidence) projected.push_back(plan.confidence);
        if (use_cluster) projected.push_back(plan.cluster);
        if (use_nuclei) projected.push_back(plan.nuclei_probs);

        auto batch_reader = arrow_unwrap(reader->GetRecordBatchReader(all_row_groups(reader), projected));

        data.x.resize(pass1.kept_rows);
        data.y.resize(pass1.kept_rows);
        data.gene.resize(pass1.kept_rows);
        if (plan.z >= 0) data.z.resize(pass1.kept_rows);
        if (use_transcript_ids) data.source_transcript_id.resize(pass1.kept_rows);
        if (use_confidence) data.confidence.resize(pass1.kept_rows);
        if (use_cluster) data.cluster.resize(pass1.kept_rows);
        if (use_nuclei) data.nuclei_probs.resize(pass1.kept_rows);
        if (opts.record_input_rows) data.input_row.resize(pass1.kept_rows);

        std::vector<std::string> prior_raw;
        if (plan.prior >= 0) prior_raw.resize(pass1.kept_rows);

        int64_t out_idx = 0;
        int64_t row_idx = 0;
        InputValidator pass2_validator;  // discard problems: already reported in pass 1
        std::shared_ptr<arrow::RecordBatch> batch;
        while (true) {
            ARROW_CHECK_OK(batch_reader->ReadNext(&batch));
            if (!batch) break;

            int col = 0;
            auto x_arr = batch->column(col++);
            auto y_arr = batch->column(col++);
            std::shared_ptr<arrow::Array> z_arr;
            if (plan.z >= 0) z_arr = batch->column(col++);
            auto gene_arr = batch->column(col++);
            std::shared_ptr<arrow::Array> qv_arr;
            if (plan.qv >= 0) qv_arr = batch->column(col++);
            std::shared_ptr<arrow::Array> transcript_id_arr;
            if (use_transcript_ids) transcript_id_arr = batch->column(col++);
            std::shared_ptr<arrow::Array> prior_arr;
            if (plan.prior >= 0) prior_arr = batch->column(col++);
            std::shared_ptr<arrow::Array> prior_fov_arr;
            if (plan.prior_fov >= 0) prior_fov_arr = batch->column(col++);
            std::shared_ptr<arrow::Array> confidence_arr;
            if (use_confidence) confidence_arr = batch->column(col++);
            std::shared_ptr<arrow::Array> cluster_arr;
            if (use_cluster) cluster_arr = batch->column(col++);
            std::shared_ptr<arrow::Array> nuclei_probs_arr;
            if (use_nuclei) nuclei_probs_arr = batch->column(col++);

            const bool has_z = plan.z >= 0;
            const bool has_qv = plan.qv >= 0;
            const bool validate_qv = has_qv && opts.min_qv >= 0.0;
            NumericArrayView x_view(x_arr);
            NumericArrayView y_view(y_arr);
            NumericArrayView z_view(z_arr);
            NumericArrayView qv_view(qv_arr);
            NumericArrayView transcript_id_view(transcript_id_arr);
            NumericArrayView confidence_view(confidence_arr);
            NumericArrayView cluster_view(cluster_arr);
            NumericArrayView nuclei_probs_view(nuclei_probs_arr);
            StringArrayView gene_view(gene_arr);
            StringArrayView prior_view(prior_arr);
            StringArrayView prior_fov_view(prior_fov_arr);

            std::vector<int> dict_to_gene_id;
            if (gene_view.is_dictionary()) {
                dict_to_gene_id.assign(static_cast<size_t>(gene_view.dictionary_length()), 0);
                for (size_t dict_idx = 0; dict_idx < dict_to_gene_id.size(); ++dict_idx) {
                    auto it = pass1.gene_id_map.find(
                        gene_view.dictionary_value(static_cast<int64_t>(dict_idx)));
                    if (it != pass1.gene_id_map.end()) dict_to_gene_id[dict_idx] = it->second;
                }
            }

            for (int64_t i = 0; i < batch->num_rows(); ++i) {
                const int64_t row = ++row_idx;
                if (validate_parquet_row(pass2_validator, x_view, y_view, z_view, qv_view,
                                         confidence_view, gene_view, prior_view, has_z,
                                         validate_qv, use_confidence, plan.prior >= 0,
                                         prior_column_name, i, row)) {
                    continue;
                }

                double x = x_view.value(i);
                double y = y_view.value(i);
                if (scale_xy) { x *= opts.coordinate_scale; y *= opts.coordinate_scale; }
                double z = has_z ? z_view.value(i) * opts.z_coordinate_scale : 0.0;
                double qv = has_qv ? qv_view.value(i) : 0.0;
                if (!row_passes_static_filters(x, y, has_z, z, has_qv, qv, opts)) continue;

                int gene_id = 0;
                if (gene_view.is_dictionary()) {
                    int64_t dict_idx = gene_view.dictionary_index(i);
                    if (dict_idx >= 0 && dict_idx < static_cast<int64_t>(dict_to_gene_id.size())) {
                        gene_id = dict_to_gene_id[static_cast<size_t>(dict_idx)];
                    }
                } else {
                    auto it = pass1.gene_id_map.find(gene_view.value(i));
                    if (it != pass1.gene_id_map.end()) gene_id = it->second;
                }
                if (gene_id == 0) continue;

                data.x[out_idx] = x;
                data.y[out_idx] = y;
                if (has_z) data.z[out_idx] = z;
                data.gene[out_idx] = gene_id;
                if (!data.input_row.empty()) data.input_row[out_idx] = row;
                if (use_transcript_ids) {
                    data.source_transcript_id[out_idx] =
                        static_cast<std::uint64_t>(transcript_id_view.int64_value(i));
                }
                if (plan.prior >= 0) {
                    prior_raw[out_idx] = plan.prior_fov >= 0
                        ? fov_prior_label(prior_fov_view.value(i), prior_view.value(i),
                                          prior_opts.unassigned_label)
                        : prior_view.value(i);
                }
                if (use_confidence) {
                    data.confidence[out_idx] = confidence_view.value(i);
                }
                if (use_cluster) {
                    data.cluster[out_idx] =
                        static_cast<int>(std::llround(cluster_view.value(i)));
                }
                if (use_nuclei) {
                    data.nuclei_probs[out_idx] = nuclei_probs_view.value(i);
                }
                ++out_idx;
            }
        }

        data.x.resize(out_idx);
        data.y.resize(out_idx);
        data.gene.resize(out_idx);
        if (!data.z.empty()) data.z.resize(out_idx);
        if (!data.source_transcript_id.empty()) data.source_transcript_id.resize(out_idx);
        if (!data.confidence.empty()) data.confidence.resize(out_idx);
        if (!data.cluster.empty()) data.cluster.resize(out_idx);
        if (!data.nuclei_probs.empty()) data.nuclei_probs.resize(out_idx);
        if (!data.input_row.empty()) data.input_row.resize(out_idx);

        if (!data.z.empty()) {
            bool all_same = true;
            double z0 = data.z.front();
            for (size_t i = 1; i < data.z.size(); ++i) {
                if (data.z[i] != z0) { all_same = false; break; }
            }
            if (all_same) data.z.clear();
        }

        if (load_prior_column && !prior_raw.empty()) {
            prior_raw.resize(out_idx);
            data.prior_segmentation = encode_prior_labels(
                prior_raw, prior_opts.unassigned_label, prior_opts.min_molecules_per_segment);
        }
        check_molecule_limit(data.x.size());
        return data;
    }

    if (fmt.extension != "csv" && fmt.extension != "tsv") {
        throw std::runtime_error("Unsupported file format: ." + fmt.extension +
                                 ". Provide a CSV/CSV.gz or Parquet file.");
    }

    // One bounded, projected CSV pass. Numeric columns are read as text so a
    // late exponent, null or malformed value cannot invalidate Arrow's frozen
    // first-block type inference. Validation still sees every input row, even
    // outside the crop. Only static-filter survivors are appended.
    const auto columns = peek_table_columns(path);
    auto present = [&](const std::string& name) {
        return std::any_of(columns.begin(), columns.end(), [&](const TableColumn& c) { return c.name == name; });
    };
    const bool has_z = !opts.force_2d && present(opts.z_col);
    const bool has_qv = opts.min_qv >= 0.0 && present(opts.qv_col);
    // Optional columns read automatically when present. A column whose first
    // block already reads as text is ignored without reading it at all;
    // otherwise its values are checked batch by batch, because the frozen
    // first-block type cannot tell whether a late value is text.
    auto optional_column = [&](const std::string& name) {
        auto it = std::find_if(columns.begin(), columns.end(),
                               [&](const TableColumn& c) { return c.name == name; });
        if (it == columns.end()) return false;
        if (it->kind == ColumnKind::String) {
            log_ignored_optional_column(name);
            return false;
        }
        return true;
    };
    bool has_confidence = optional_column("confidence");
    bool has_cluster = optional_column("cluster");
    bool has_nuclei = optional_column("nuclei_probs");
    bool has_ids = false;
    for (const auto& c : columns) {
        if (c.name == "transcript_id") {
            has_ids = c.kind == ColumnKind::Integer || c.kind == ColumnKind::Float;
            if (!has_ids) log_ignored_optional_column("transcript_id");
        }
    }
    std::vector<CsvColumnSpec> specs = {{opts.x_col, CsvColumnRole::HardNumeric},
                                       {opts.y_col, CsvColumnRole::HardNumeric},
                                       {opts.gene_col, CsvColumnRole::Gene}};
    if (has_z) specs.push_back({opts.z_col, CsvColumnRole::HardNumeric});
    if (has_qv) specs.push_back({opts.qv_col, CsvColumnRole::HardNumeric});
    if (load_prior_column) specs.push_back({prior_column_name, CsvColumnRole::SoftPrior});
    auto convert = arrow::csv::ConvertOptions::Defaults();
    auto project = [&](const std::string& name, bool numeric = false) {
        if (std::find(convert.include_columns.begin(), convert.include_columns.end(), name) == convert.include_columns.end()) {
            convert.include_columns.push_back(name);
        }
        if (numeric) convert.column_types[name] = arrow::utf8();
    };
    for (const auto& spec : specs) {
        project(spec.name, spec.role == CsvColumnRole::HardNumeric || spec.role == CsvColumnRole::SoftNumeric);
    }
    if (has_ids) project("transcript_id", true);
    if (has_confidence) project("confidence", true);
    if (has_cluster) project("cluster", true);
    if (has_nuclei) project("nuclei_probs", true);
    if (load_prior_column && !prior_opts.fov_column.empty()) project(prior_opts.fov_column);
    auto read = arrow::csv::ReadOptions::Defaults();
    read.use_threads = false; // no unbounded readahead, independent of file size
    read.block_size = 1 << 23;
    auto stream = arrow_unwrap(arrow::csv::StreamingReader::Make(
        arrow::io::default_io_context(), open_input_stream(path, fmt.compression), read,
        arrow::csv::ParseOptions::Defaults(), convert));

    InputValidator validator;
    auto patterns = compile_gene_patterns(split_string_list(opts.exclude_genes));
    std::unordered_map<std::string, bool> excluded;
    std::vector<std::string> gene_strings, prior_raw;
    // CSV historically encodes / filters priors BEFORE gene filtering. Counts
    // and sorted labels include excluded genes, without retaining their rows.
    std::unordered_map<std::string, int64_t> prior_counts;
    int64_t unassigned = 0, static_kept = 0;
    double first_static_z = 0.0;
    bool static_z_varies = false;
    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
        ARROW_CHECK_OK(stream->ReadNext(&batch));
        if (!batch) break;
        auto table = arrow_unwrap(arrow::Table::FromRecordBatches({batch}));
        const std::int64_t row_base = validator.total_rows;
        std::vector<uint8_t> bad;
        // A text value in any row (even outside the crop or dropped by the
        // filters) disables the whole optional column, as if it were absent.
        auto keep_numeric_column = [&](const char* name, bool& enabled) {
            if (!enabled) return;
            if (column_is_numeric(batch->GetColumnByName(name))) return;
            enabled = false;
            log_ignored_optional_column(name);
        };
        keep_numeric_column("transcript_id", has_ids);
        keep_numeric_column("confidence", has_confidence);
        keep_numeric_column("cluster", has_cluster);
        keep_numeric_column("nuclei_probs", has_nuclei);
        if (!has_ids) data.source_transcript_id.clear();
        if (!has_confidence) data.confidence.clear();
        if (!has_cluster) data.cluster.clear();
        if (!has_nuclei) data.nuclei_probs.clear();
        auto batch_specs = specs;
        if (has_confidence) batch_specs.push_back({"confidence", CsvColumnRole::SoftNumeric});
        validate_csv_columns(table, batch_specs, validator, bad);
        auto x = extract_double_column(table, opts.x_col);
        auto y = extract_double_column(table, opts.y_col);
        scale_coordinates(x, y, opts.coordinate_scale);
        auto genes = extract_string_column(table, opts.gene_col);
        auto numeric = [&](const std::string& name, bool enabled) {
            return enabled ? extract_double_column(table, name) : std::vector<double>{};
        };
        auto z = numeric(opts.z_col, has_z);
        if (opts.z_coordinate_scale != 1.0) for (auto& v : z) v *= opts.z_coordinate_scale;
        auto qv = numeric(opts.qv_col, has_qv);
        auto confidence = numeric("confidence", has_confidence);
        auto cluster = numeric("cluster", has_cluster);
        auto nuclei = numeric("nuclei_probs", has_nuclei);
        auto ids = numeric("transcript_id", has_ids);
        StringArrayView prior_view(load_prior_column ? batch->GetColumnByName(prior_column_name) : nullptr);
        StringArrayView fov_view(load_prior_column && !prior_opts.fov_column.empty()
            ? batch->GetColumnByName(prior_opts.fov_column) : nullptr);
        for (size_t i = 0; i < x.size(); ++i) {
            if (bad[i] || !row_passes_static_filters(x[i], y[i], has_z, has_z ? z[i] : 0.0,
                                                     has_qv, has_qv ? qv[i] : 0.0, opts)) continue;
            if (has_z) {
                if (static_kept == 0) first_static_z = z[i];
                else if (z[i] != first_static_z) static_z_varies = true;
            }
            ++static_kept;
            std::string prior;
            if (load_prior_column) {
                prior = prior_view.value(i);
                if (!prior_opts.fov_column.empty()) prior = fov_prior_label(fov_view.value(i), prior, prior_opts.unassigned_label);
                if (is_unassigned_prior_value(prior, prior_opts.unassigned_label)) ++unassigned;
                else ++prior_counts[prior];
            }
            auto entry = excluded.find(genes[i]);
            if (entry == excluded.end()) entry = excluded.emplace(genes[i], matches_any_gene_pattern(genes[i], patterns)).first;
            if (entry->second) continue;
            data.x.push_back(x[i]);
            data.y.push_back(y[i]);
            if (has_z) data.z.push_back(z[i]);
            gene_strings.push_back(std::move(genes[i]));
            if (opts.record_input_rows) data.input_row.push_back(row_base + static_cast<std::int64_t>(i) + 1);
            if (has_ids) data.source_transcript_id.push_back(static_cast<std::uint64_t>(std::llround(ids[i])));
            if (has_confidence) data.confidence.push_back(confidence[i]);
            if (has_cluster) data.cluster.push_back(static_cast<int>(std::round(cluster[i])));
            if (has_nuclei) data.nuclei_probs.push_back(nuclei[i]);
            if (load_prior_column) prior_raw.push_back(std::move(prior));
        }
    }
    // A text confidence column is ignored whole, so it is not validated either
    // (this also drops warnings recorded before a late text value was seen).
    if (!has_confidence) validator.drop_column("confidence");
    handle_input_problems(validator, opts.ignore_input_errors);
    check_molecule_limit(data.x.size());
    // CSV historically collapses z before gene filtering. Control-only z
    // variation must therefore still keep a 3D vector after excluding it.
    if (!static_z_varies) data.z.clear();
    encode_genes(data, gene_strings);
    if (load_prior_column && static_kept > 0) {
        std::vector<std::string> labels;
        for (const auto& entry : prior_counts) labels.push_back(entry.first);
        std::sort(labels.begin(), labels.end());
        std::unordered_map<std::string, int> label_ids;
        for (size_t i = 0; i < labels.size(); ++i) {
            label_ids[labels[i]] = prior_counts.at(labels[i]) >= prior_opts.min_molecules_per_segment ? static_cast<int>(i + 1) : 0;
        }
        data.prior_segmentation.reserve(prior_raw.size());
        for (const auto& label : prior_raw) {
            auto it = label_ids.find(label);
            data.prior_segmentation.push_back(it == label_ids.end() ? 0 : it->second);
        }
        if (unassigned == 0) spdlog::warn("No unassigned molecules found in the prior segmentation. Did you specify the unassigned label correctly ('{}')?", prior_opts.unassigned_label);
        spdlog::info("Parsed {} prior segments ({} unassigned molecules)", labels.size(), unassigned);
    }
    filter_genes_by_count(data, opts.min_molecules_per_gene);
    check_molecule_limit(data.x.size());
    return data;
}

} // namespace baysor
