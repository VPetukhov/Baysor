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
#include <array>
#include <cmath>
#include <climits>
#include <deque>
#include <limits>
#include <numeric>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

namespace baysor {

// ============================================================================
// Helpers: extract columns from Arrow Table
// ============================================================================

namespace {

/// Compression of a tabular input file. `.csv.gz` / `.tsv.gz` (and the same
/// with `.zst`) are decompressed with Arrow's streaming codec; everything else
/// is read directly.
enum class InputCompression { None, Gzip, Zstd };

struct InputFormat {
    std::string extension;  ///< csv, tsv, parquet, pq (after stripping .gz/.zst)
    InputCompression compression = InputCompression::None;
    bool parquet() const { return extension == "parquet" || extension == "pq"; }
    /// Comma-separated, or tab-separated for `.tsv`.
    arrow::csv::ParseOptions parse_options() const {
        auto options = arrow::csv::ParseOptions::Defaults();
        if (extension == "tsv") options.delimiter = '\t';
        return options;
    }
};

/// The format of a tabular input from its extension. Throws for anything
/// but CSV/TSV (plain or compressed) and uncompressed Parquet.

InputFormat input_format(const std::string& path) {
    InputFormat f;
    std::string lower = to_lower(path);
    if (ends_with(lower, ".gz")) f.compression = InputCompression::Gzip;
    else if (ends_with(lower, ".zst")) f.compression = InputCompression::Zstd;
    if (f.compression != InputCompression::None) lower.erase(lower.rfind('.'));
    f.extension = file_extension(lower);
    if (f.parquet() && f.compression != InputCompression::None) {
        throw std::runtime_error(
            "Unsupported file format: " + path +
            ". Parquet is already compressed internally; pass the .parquet file itself.");
    }
    if (!f.parquet() && f.extension != "csv" && f.extension != "tsv") {
        throw std::runtime_error("Unsupported file format: ." + f.extension +
                                 ". Provide a CSV, TSV, CSV.gz/TSV.gz, CSV.zst/TSV.zst or Parquet file.");
    }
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

/// A CSV reader over an in-memory copy of the file's first `block_size`
/// bytes, plus one so that block is not taken for the last: its first batch
/// (and so its inferred types) is the one a reader over the file decodes.
/// Unlike a reader over the file, it can be dropped after its first batch
/// once `drain`ed: Arrow's read-ahead of a file reader would still be
/// reading the file it closes.
arrow::Result<std::shared_ptr<arrow::csv::StreamingReader>> probe_csv(
    const std::string& path, const InputFormat& fmt, const arrow::csv::ReadOptions& read_options,
    const arrow::csv::ConvertOptions& convert_options) {
    auto input = open_input_stream(path, fmt.compression);
    auto first_block = arrow_unwrap(input->Read(static_cast<int64_t>(read_options.block_size) + 1));
    ARROW_CHECK_OK(input->Close());
    return arrow::csv::StreamingReader::Make(
        arrow::io::default_io_context(), std::make_shared<arrow::io::BufferReader>(first_block),
        read_options, fmt.parse_options(), convert_options);
}

/// Read a probe to its end (the rest of its one block; errors of the cut
/// last row are irrelevant), so no read-ahead task outlives it.
void drain(arrow::RecordBatchReader& reader) {
    std::shared_ptr<arrow::RecordBatch> batch;
    while (reader.ReadNext(&batch).ok() && batch) {}
}

/// Read a CSV file into an Arrow Table
std::shared_ptr<arrow::Table> read_csv_arrow(const std::string& path, const InputFormat& fmt) {
    auto input = open_input_stream(path, fmt.compression);
    // Let Arrow auto-detect types
    auto reader = arrow_unwrap(
        arrow::csv::TableReader::Make(arrow::io::default_io_context(), input,
                                       arrow::csv::ReadOptions::Defaults(), fmt.parse_options(),
                                       arrow::csv::ConvertOptions::Defaults()));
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
    return fmt.parquet() ? read_parquet_arrow(path) : read_csv_arrow(path, fmt);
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
int64_t text_int64_value(std::string_view text) {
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

/// Calls `f(array)` with `a` as its typed integer or floating-point array
/// class (`type` is `a.type_id()`); false for any other type.
template <typename F>
bool visit_number_array(arrow::Type::type type, const arrow::Array& a, F&& f) {
    switch (type) {
        case arrow::Type::DOUBLE: f(static_cast<const arrow::DoubleArray&>(a)); return true;
        case arrow::Type::FLOAT: f(static_cast<const arrow::FloatArray&>(a)); return true;
        case arrow::Type::INT64: f(static_cast<const arrow::Int64Array&>(a)); return true;
        case arrow::Type::INT32: f(static_cast<const arrow::Int32Array&>(a)); return true;
        case arrow::Type::INT16: f(static_cast<const arrow::Int16Array&>(a)); return true;
        case arrow::Type::INT8: f(static_cast<const arrow::Int8Array&>(a)); return true;
        case arrow::Type::UINT64: f(static_cast<const arrow::UInt64Array&>(a)); return true;
        case arrow::Type::UINT32: f(static_cast<const arrow::UInt32Array&>(a)); return true;
        case arrow::Type::UINT16: f(static_cast<const arrow::UInt16Array&>(a)); return true;
        case arrow::Type::UINT8: f(static_cast<const arrow::UInt8Array&>(a)); return true;
        default: return false;
    }
}

bool is_text_type(arrow::Type::type type) {
    return type == arrow::Type::STRING || type == arrow::Type::LARGE_STRING;
}

bool is_bytes_type(arrow::Type::type type) {
    return is_text_type(type) || type == arrow::Type::BINARY || type == arrow::Type::LARGE_BINARY;
}

/// Cell `i` of a string or binary array (`is_bytes_type`).
std::string_view bytes_cell(const arrow::Array& a, int64_t i) {
    const auto type = a.type_id();
    return type == arrow::Type::STRING || type == arrow::Type::BINARY
        ? static_cast<const arrow::BinaryArray&>(a).GetView(i)
        : static_cast<const arrow::LargeBinaryArray&>(a).GetView(i);
}

/// The text Arrow gives cell `i` of an array of any other type.
std::string scalar_text(const arrow::Array& a, int64_t i) {
    return arrow_unwrap(a.GetScalar(i))->ToString();
}

/// Read access to one Arrow array, shared by the numeric and string views:
/// the array (null when the column is absent), its type and its validity.
struct ArrayView {
    const arrow::Array* arr = nullptr;
    arrow::Type::type type = arrow::Type::NA;
    const uint8_t* null_bitmap = nullptr;
    int64_t offset = 0;

    ArrayView() = default;
    explicit ArrayView(const std::shared_ptr<arrow::Array>& a) : arr(a.get()) {
        if (!arr) return;
        type = arr->type_id();
        null_bitmap = arr->null_bitmap_data();
        offset = arr->offset();
    }

    bool is_valid(int64_t i) const {
        return arr && (!null_bitmap || arrow::bit_util::GetBit(null_bitmap, offset + i));
    }
};

/// Numbers of one array: integer and floating-point arrays directly, text
/// parsed (a cell that is not a complete number throws), any other type
/// through the text of its scalar.
struct NumericArrayView : ArrayView {
    using ArrayView::ArrayView;

    /// The number of valid cell `i`; false when it is not a number.
    bool parse(int64_t i, double& v) const {
        if (visit_number_array(type, *arr, [&](const auto& a) { v = static_cast<double>(a.Value(i)); })) {
            return true;
        }
        if (is_text_type(type)) {
            const auto text = bytes_cell(*arr, i);
            return arrow::internal::ParseValue<arrow::DoubleType>(text.data(), text.size(), &v);
        }
        try {
            v = std::stod(scalar_text(*arr, i));
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }

    double value(int64_t i) const {
        double v = std::numeric_limits<double>::quiet_NaN();
        if (is_valid(i) && !parse(i, v)) throw std::invalid_argument("not a number");
        return v;
    }

    /// The value, or NaN when the cell is null or not a number.
    double value_or_nan(int64_t i) const {
        double v = 0.0;
        return is_valid(i) && parse(i, v) ? v : std::numeric_limits<double>::quiet_NaN();
    }

    int64_t int64_value(int64_t i) const {
        if (!is_valid(i)) return -1;
        int64_t v = 0;
        if (visit_number_array(type, *arr, [&](const auto& a) {
                const auto x = a.Value(i);
                if constexpr (std::is_floating_point_v<decltype(x)>) v = std::llround(x);
                else v = static_cast<int64_t>(x);
            })) {
            return v;
        }
        return is_text_type(type) ? text_int64_value(bytes_cell(*arr, i))
                                  : text_int64_value(scalar_text(*arr, i));
    }

    /// An exact molecule id: integers as they are; text as an unsigned or a
    /// signed 64-bit integer, else a complete number rounded (`1e5`). A null,
    /// a null marker or any other text gives UINT64_MAX, the "no id" value.
    std::uint64_t id_value(int64_t i) const {
        constexpr std::uint64_t kNoId = std::numeric_limits<std::uint64_t>::max();
        if (!is_valid(i)) return kNoId;
        std::uint64_t id = kNoId;
        if (visit_number_array(type, *arr, [&](const auto& a) {
                const auto x = a.Value(i);
                if constexpr (std::is_floating_point_v<decltype(x)>) {
                    if (std::isfinite(x)) id = static_cast<std::uint64_t>(std::llround(x));
                } else {
                    id = static_cast<std::uint64_t>(x);
                }
            })) {
            return id;
        }
        std::string spelled;
        const std::string_view text = is_text_type(type) ? bytes_cell(*arr, i)
                                                         : std::string_view(spelled = scalar_text(*arr, i));
        int64_t signed_id = 0;
        double value = 0.0;
        if (arrow::internal::ParseValue<arrow::UInt64Type>(text.data(), text.size(), &id)) return id;
        if (arrow::internal::ParseValue<arrow::Int64Type>(text.data(), text.size(), &signed_id)) {
            return static_cast<std::uint64_t>(signed_id);
        }
        if (arrow::internal::ParseValue<arrow::DoubleType>(text.data(), text.size(), &value) &&
            std::isfinite(value)) {
            return static_cast<std::uint64_t>(std::llround(value));
        }
        return kNoId;
    }
};

/// Text of one array: string and binary arrays directly, dictionaries with
/// string or binary values by index, integers in decimal, any other type
/// through the text of its scalar.
struct StringArrayView : ArrayView {
    const arrow::Array* dictionary = nullptr;  ///< values of a text dictionary
    NumericArrayView dict_indices;

    StringArrayView() = default;
    explicit StringArrayView(const std::shared_ptr<arrow::Array>& a) : ArrayView(a) {
        if (type != arrow::Type::DICTIONARY) return;
        const auto& dict_arr = static_cast<const arrow::DictionaryArray&>(*arr);
        if (!is_bytes_type(dict_arr.dictionary()->type_id())) return;
        dictionary = dict_arr.dictionary().get();
        dict_indices = NumericArrayView(dict_arr.indices());
    }

    bool is_dictionary() const { return dictionary != nullptr; }
    int64_t dictionary_length() const { return dictionary->length(); }

    int64_t dictionary_index(int64_t i) const {
        if (!is_dictionary() || !is_valid(i)) return -1;
        return dict_indices.int64_value(i);
    }

    std::string dictionary_value(int64_t dict_idx) const {
        return dict_idx < 0 ? "" : std::string(bytes_cell(*dictionary, dict_idx));
    }

    std::string value(int64_t i) const {
        if (!is_valid(i)) return "";
        if (is_bytes_type(type)) return std::string(bytes_cell(*arr, i));
        if (is_dictionary()) return dictionary_value(dictionary_index(i));
        std::string text;
        if (arrow::is_integer(type) &&
                visit_number_array(type, *arr, [&](const auto& a) {
                    if constexpr (std::is_integral_v<decltype(a.Value(i))>) text = std::to_string(a.Value(i));
                })) {
            return text;
        }
        return scalar_text(*arr, i);
    }

    /// The text of cell `i` without a copy for string, binary and dictionary
    /// arrays; any other type is spelled into `buffer`. Empty for a null.
    std::string_view view(int64_t i, std::string& buffer) const {
        if (!is_valid(i)) return {};
        if (is_bytes_type(type)) return bytes_cell(*arr, i);
        if (is_dictionary()) {
            const int64_t d = dictionary_index(i);
            return d < 0 ? std::string_view{} : bytes_cell(*dictionary, d);
        }
        buffer = value(i);
        return buffer;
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

/// CSV null markers ("", "NA", "null", ...), the strings Arrow's CSV reader
/// turns into nulls. Text values are judged by them in Parquet too, so both
/// formats agree on what is null.
bool is_text_null_marker(std::string_view text) {
    static const std::vector<std::string> values = arrow::csv::ConvertOptions::Defaults().null_values;
    static const std::unordered_set<std::string_view> markers(values.begin(), values.end());
    return markers.count(text) > 0;
}

/// Inspect one numeric value, parsing it once: `value` receives it (NaN when
/// it is not a number). Sets `kind` and returns true when the value is null
/// (or a null spelling), unparsable or non-finite.
bool numeric_problem(const NumericArrayView& v, int64_t i, ProblemKind& kind, double& value) {
    value = std::numeric_limits<double>::quiet_NaN();
    if (!v.is_valid(i)) {
        kind = ProblemKind::Null;
        return true;
    }
    const bool parsed = v.parse(i, value);
    if (parsed && std::isfinite(value)) return false;
    if (!parsed) value = std::numeric_limits<double>::quiet_NaN();
    if (is_text_type(v.type) && is_text_null_marker(bytes_cell(*v.arr, i))) kind = ProblemKind::Null;
    else kind = parsed ? ProblemKind::NonFinite : ProblemKind::Unparsable;
    return true;
}

/// A number must parse completely: "12ab" is text, not 12.
bool text_is_number(std::string_view text) {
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
    std::string buffer;
    for (int64_t i = 0; i < arr->length(); ++i) {
        if (!view.is_valid(i)) continue;
        const std::string_view text = view.view(i, buffer);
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
    if (arrow::is_integer(v.type) || arrow::is_floating(v.type) || v.type == arrow::Type::BOOL) {
        return false;
    }
    std::string buffer;
    if (v.view(i, buffer).empty()) {
        kind = ProblemKind::Empty;
        return true;
    }
    return false;
}

/// Stop when too many hard-invalid rows were found and --ignore-input-errors
/// is not set (or there are no valid rows); otherwise log the problems when
/// `warn` is set.
void handle_input_problems(const InputValidator& validator, bool ignore_errors, bool warn = true) {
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
    if (!warn) return;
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

/// A numeric column of that name. `transcript_id` is a molecule id only when
/// its values are numbers: MERSCOPE uses the name for the gene's transcript
/// (e.g. ENST...).
bool has_numeric_column(const std::shared_ptr<arrow::Schema>& schema, const std::string& name) {
    auto field = schema->GetFieldByName(name);
    if (!field) return false;
    return arrow::is_integer(field->type()->id()) || arrow::is_floating(field->type()->id());
}

/// A z column with a single value carries no depth: the data are 2D.
void drop_constant_z(std::vector<double>& z) {
    if (std::adjacent_find(z.begin(), z.end(), std::not_equal_to<>()) == z.end()) z.clear();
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

/// The input columns of a reader.
enum Role { kX, kY, kZ, kGene, kQv, kPrior, kPriorFov, kTranscriptId, kConfidence, kCluster, kRoles };

/// The columns a reader decodes, by role (an empty name is not decoded).
/// Batches are looked up by name, so the decoded order does not matter.
struct Projection {
    std::array<std::string, kRoles> names;

    /// Decode `name` as `role`. A required column that is absent throws; an
    /// optional one is skipped.
    void add(Role role, const std::shared_ptr<arrow::Schema>& schema, const std::string& name,
             bool optional = false) {
        if (optional ? has_column(schema, name) : find_column_index(schema, name) >= 0) names[role] = name;
    }
    bool has(Role role) const { return !names[role].empty(); }
    std::shared_ptr<arrow::Array> column(const arrow::RecordBatch& batch, Role role) const {
        return has(role) ? batch.GetColumnByName(names[role]) : nullptr;
    }

    /// Every row group of a Parquet file, decoding the projected columns.
    std::unique_ptr<arrow::RecordBatchReader> read(parquet::arrow::FileReader& reader,
                                                   const std::shared_ptr<arrow::Schema>& schema) const {
        std::vector<int> groups(reader.num_row_groups());
        std::iota(groups.begin(), groups.end(), 0);
        std::vector<int> columns;
        for (const auto& name : names) {
            if (name.empty()) continue;
            const int idx = find_column_index(schema, name);
            if (std::find(columns.begin(), columns.end(), idx) == columns.end()) columns.push_back(idx);
        }
        return arrow_unwrap(reader.GetRecordBatchReader(groups, columns));
    }
};

/// x, y and the gene; z and qv when present and used; the prior column (and
/// its FOV column) when named. `optional_prior` skips an absent prior column.
Projection molecule_projection(const std::shared_ptr<arrow::Schema>& schema, const MoleculeInputOptions& opts,
                               const std::string& prior_column, const std::string& prior_fov_column = "",
                               bool optional_prior = false) {
    Projection p;
    p.add(kX, schema, opts.x_col);
    p.add(kY, schema, opts.y_col);
    p.add(kGene, schema, opts.gene_col);
    if (!opts.force_2d) p.add(kZ, schema, opts.z_col, true);
    if (opts.min_qv >= 0.0) p.add(kQv, schema, opts.qv_col, true);
    if (!prior_column.empty()) {
        p.add(kPrior, schema, prior_column, optional_prior);
        if (!prior_fov_column.empty()) p.add(kPriorFov, schema, prior_fov_column, optional_prior);
    }
    return p;
}

/// The validated columns of one batch: x, y and the gene always; z, qv,
/// confidence and the prior only when present (an absent view is skipped).
struct RowViews {
    NumericArrayView x, y, z, qv, confidence;
    StringArrayView gene, prior;

    RowViews() = default;
    /// Views of the projected columns (confidence only when `with_confidence`).
    RowViews(const arrow::RecordBatch& batch, const Projection& p, bool with_confidence)
        : x(p.column(batch, kX)), y(p.column(batch, kY)), z(p.column(batch, kZ)), qv(p.column(batch, kQv)),
          confidence(with_confidence ? p.column(batch, kConfidence) : nullptr),
          gene(p.column(batch, kGene)), prior(p.column(batch, kPrior)) {}
};

/// The numbers of one row: x and y (`[molecules] coordinate_scale`) and z
/// (`z_coordinate_scale`) in micrometres, z and qv 0 when absent, an invalid
/// confidence NaN.
struct RowValues {
    double x = 0, y = 0, z = 0, qv = 0, confidence = 0;
};

/// Validate row `i` (data row `row`) and apply the static filters. Problems
/// are recorded under the column names; a hard one (x, y, z, qv, gene) counts
/// the row as bad, soft ones (confidence, prior) keep it. Returns true when
/// the row is kept, with its numbers in `v`.
bool read_row(InputValidator& validator, const RowViews& views, const MoleculeInputOptions& opts,
              const std::string& prior_name, int64_t i, int64_t row, RowValues& v) {
    ProblemKind kind;
    bool hard = false;
    auto number = [&](const NumericArrayView& view, const std::string& name, bool is_hard, double& value) {
        if (view.arr && numeric_problem(view, i, kind, value)) {
            validator.record(name, kind, row);
            hard = hard || is_hard;
        }
    };
    number(views.x, opts.x_col, true, v.x);
    number(views.y, opts.y_col, true, v.y);
    number(views.z, opts.z_col, true, v.z);
    number(views.qv, opts.qv_col, true, v.qv);
    if (string_problem(views.gene, i, kind)) {
        validator.record(opts.gene_col, kind, row);
        hard = true;
    }
    number(views.confidence, "confidence", false, v.confidence);
    if (views.prior.arr && string_problem(views.prior, i, kind)) validator.record(prior_name, kind, row);
    if (hard) {
        ++validator.bad_rows;
        return false;
    }
    v.x *= opts.coordinate_scale;
    v.y *= opts.coordinate_scale;
    v.z *= opts.z_coordinate_scale;
    return row_passes_static_filters(v.x, v.y, views.z.arr != nullptr, v.z,
                                     views.qv.arr != nullptr, v.qv, opts);
}

} // anonymous namespace

// ============================================================================
// MoleculeData methods
// ============================================================================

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
    shrink(data.source_transcript_id);
    shrink(data.input_row);
    shrink(data.gene);
}

} // namespace

void filter_genes_by_count(MoleculeData& data, int min_molecules_per_gene) {
    const int n_genes = data.n_genes();
    std::vector<std::int64_t> counts(static_cast<std::size_t>(n_genes), 0);
    for (int g : data.gene) {
        if (g > 0 && g <= n_genes) ++counts[static_cast<std::size_t>(g - 1)];
    }
    // The kept genes by name; new_id maps an old id to its rank (0: dropped).
    std::vector<int> kept;
    for (int g = 0; g < n_genes; ++g) {
        if (min_molecules_per_gene <= 1 || counts[static_cast<std::size_t>(g)] >= min_molecules_per_gene) {
            kept.push_back(g);
        }
    }
    std::sort(kept.begin(), kept.end(), [&](int a, int b) { return data.gene_names[a] < data.gene_names[b]; });
    std::vector<int> new_id(static_cast<std::size_t>(n_genes) + 1, 0);
    std::vector<std::string> names;
    names.reserve(kept.size());
    for (std::size_t rank = 0; rank < kept.size(); ++rank) {
        new_id[static_cast<std::size_t>(kept[rank]) + 1] = static_cast<int>(rank) + 1;
        names.push_back(std::move(data.gene_names[static_cast<std::size_t>(kept[rank])]));
    }
    data.gene_names = std::move(names);
    for (int& g : data.gene) g = g > 0 && g <= n_genes ? new_id[static_cast<std::size_t>(g)] : 0;
    // Molecules of dropped genes go, and then those without a gene too.
    if (static_cast<int>(kept.size()) < n_genes) {
        compact_molecules(data, [&](std::int64_t i) { return data.gene[static_cast<std::size_t>(i)] != 0; });
    }
}

// ============================================================================
// Read a single string column (for prior segmentation column references)
// ============================================================================

std::vector<std::string> read_string_column(const std::string& path, const std::string& col_name) {
    auto table = read_table(path);
    std::vector<std::string> values;
    values.reserve(static_cast<size_t>(table->num_rows()));
    for (const auto& chunk : table->column(find_column_index(table->schema(), col_name))->chunks()) {
        StringArrayView view(chunk);
        for (int64_t i = 0; i < chunk->length(); ++i) values.push_back(view.value(i));
    }
    return values;
}

/// Null and unparsable values become NaN.
std::vector<double> read_double_column(const std::string& path, const std::string& col_name) {
    auto table = read_table(path);
    std::vector<double> values;
    values.reserve(static_cast<size_t>(table->num_rows()));
    for (auto chunk : table->column(find_column_index(table->schema(), col_name))->chunks()) {
        if (!is_text_type(chunk->type_id()) &&
                !visit_number_array(chunk->type_id(), *chunk, [](const auto&) {})) {
            // Dictionaries, booleans, ...: Arrow's cast.
            auto cast = arrow::compute::Cast(*chunk, arrow::TypeHolder(arrow::float64()));
            if (!cast.ok()) {
                throw std::runtime_error("Cannot convert column '" + col_name +
                                         "' to double: " + cast.status().ToString());
            }
            chunk = *cast;
        }
        NumericArrayView view(chunk);
        for (int64_t i = 0; i < chunk->length(); ++i) values.push_back(view.value_or_nan(i));
    }
    return values;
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

/// The header of a CSV table, with the types Arrow infers from its first block.
std::shared_ptr<arrow::Schema> csv_header(const std::string& path, const InputFormat& fmt) {
    auto read_options = arrow::csv::ReadOptions::Defaults();
    read_options.block_size = 1 << 20;
    auto probe = arrow_unwrap(probe_csv(path, fmt, read_options, arrow::csv::ConvertOptions::Defaults()));
    auto schema = probe->schema();
    drain(*probe);
    return schema;
}

}  // namespace

std::vector<TableColumn> peek_table_columns(const std::string& path) {
    const InputFormat fmt = input_format(path);
    const std::shared_ptr<arrow::Schema> schema =
        fmt.parquet() ? get_parquet_schema(open_parquet_reader(path)) : csv_header(path, fmt);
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
    if (fmt.parquet()) {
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
        stream = arrow_unwrap(probe_csv(path, fmt, read, convert));
    }
    std::shared_ptr<arrow::RecordBatch> batch;
    ARROW_CHECK_OK(stream->ReadNext(&batch));
    if (!fmt.parquet()) drain(*stream);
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
// MoleculeTable: one reader for every pass over the input
// ============================================================================

namespace {

/// Strings numbered in first-seen order; a lookup does not copy the string.
class StringInterner {
public:
    int find_or_add(std::string_view s) {
        const auto it = index_.find(s);
        if (it != index_.end()) return it->second;
        store_.emplace_back(s);
        names_.push_back(store_.back());
        const int id = static_cast<int>(names_.size()) - 1;
        index_.emplace(store_.back(), id);
        return id;
    }
    const std::vector<std::string>& names() const { return names_; }

private:
    std::deque<std::string> store_;  ///< stable storage of the keys
    std::vector<std::string> names_;
    std::unordered_map<std::string_view, int> index_;
};

constexpr std::array<const char*, 3> kOptionalNames = {"transcript_id", "confidence", "cluster"};
constexpr std::array<Role, 3> kOptionalRoles = {kTranscriptId, kConfidence, kCluster};

/// A streaming CSV reader of the projected columns, every column as text:
/// numbers are parsed per value, so a late exponent, null or malformed value
/// cannot break a type Arrow inferred from the first block.
std::shared_ptr<arrow::RecordBatchReader> open_csv_stream(const std::string& path, const InputFormat& fmt,
                                                          const Projection& p) {
    auto convert = arrow::csv::ConvertOptions::Defaults();
    for (const auto& name : p.names) {
        if (name.empty() || convert.column_types.count(name)) continue;
        convert.include_columns.push_back(name);
        convert.column_types[name] = arrow::utf8();
    }
    auto read = arrow::csv::ReadOptions::Defaults();
    read.use_threads = false;  // no unbounded read-ahead, independent of file size
    read.block_size = 1 << 23;
    return arrow_unwrap(arrow::csv::StreamingReader::Make(
        arrow::io::default_io_context(), open_input_stream(path, fmt.compression), read,
        fmt.parse_options(), convert));
}

}  // namespace

struct MoleculeTable::Impl {
    std::string path;
    MoleculeInputOptions opts;
    InputFormat fmt;
    std::unique_ptr<AteraReader> atera;
    /// Parquet schema, or the CSV header with the types of its first block.
    std::shared_ptr<arrow::Schema> schema;
    StringInterner genes;
    /// Per optional column: present and no text value seen yet.
    std::array<bool, 3> numeric{};
    std::array<bool, 3> reported{};
    InputValidator validator;
    std::string gene_buffer, prior_buffer;

    void report_text_column(std::size_t c) {
        if (reported[c]) return;
        reported[c] = true;
        log_ignored_optional_column(kOptionalNames[c]);
    }

    void scan_atera(const ScanColumns& columns, const std::function<void(const TableRow&)>& callback) {
        validator = InputValidator{};
        const bool with_z = !opts.force_2d;
        const bool with_ids = columns.transcript_id && !columns.census;
        const auto& is_gene = atera->is_gene();
        std::int64_t n = 0;
        TableRow row;
        row.has_prior_id = columns.prior;
        row.has_transcript_id = with_ids;
        atera->scan([&](const AteraRow& r) {
            ++n;
            // Non-finite native values and rows outside the static filters are
            // dropped here, exactly as for tabular input.
            const double x = r.x * opts.coordinate_scale, y = r.y * opts.coordinate_scale;
            const double z = r.z * opts.z_coordinate_scale;
            if (!is_gene[r.gene] || !row_passes_static_filters(x, y, with_z, z, true, r.qv, opts)) return;
            row.x = x;
            row.y = y;
            row.z = with_z ? z : 0.0;
            row.qv = r.qv;
            row.row = n;
            row.gene = static_cast<int>(r.gene);
            row.prior_id = r.cell_id;
            row.transcript_id = r.transcript_id;
            callback(row);
        }, columns.prior, with_ids);
        validator.total_rows = n;
    }
};

MoleculeTable::MoleculeTable(const std::string& path, const MoleculeInputOptions& opts)
    : impl_(std::make_unique<Impl>()) {
    Impl& t = *impl_;
    t.path = path;
    t.opts = opts;
    if (is_atera_transcripts(path)) {
        t.atera = std::make_unique<AteraReader>(path);
        t.numeric = {true, false, false};
        return;
    }
    t.fmt = input_format(path);
    t.schema = t.fmt.parquet() ? get_parquet_schema(open_parquet_reader(path)) : csv_header(path, t.fmt);
    for (std::size_t c = 0; c < kOptionalNames.size(); ++c) {
        const auto field = t.schema->GetFieldByName(kOptionalNames[c]);
        // A CSV column whose first block already holds text is ignored
        // without reading it.
        t.numeric[c] = field && (t.fmt.parquet() || column_kind(field->type()) != ColumnKind::String);
    }
}

MoleculeTable::~MoleculeTable() = default;

const std::vector<std::string>& MoleculeTable::gene_names() const {
    return impl_->atera ? impl_->atera->genes() : impl_->genes.names();
}
bool MoleculeTable::is_csv() const { return !impl_->atera && !impl_->fmt.parquet(); }
bool MoleculeTable::is_atera() const { return impl_->atera != nullptr; }
bool MoleculeTable::has_z() const {
    return !impl_->opts.force_2d && (impl_->atera || ::baysor::has_column(impl_->schema, impl_->opts.z_col));
}
bool MoleculeTable::has_column(const std::string& name) const {
    return !impl_->atera && ::baysor::has_column(impl_->schema, name);
}
bool MoleculeTable::numeric(OptionalColumn column) const {
    return impl_->numeric[static_cast<std::size_t>(column)];
}
std::int64_t MoleculeTable::n_rows() const { return impl_->validator.total_rows; }
void MoleculeTable::check_input(bool warn) const {
    handle_input_problems(impl_->validator, impl_->opts.ignore_input_errors, warn);
}

void MoleculeTable::for_each_row(const ScanColumns& columns,
                                 const std::function<void(const TableRow&)>& callback) {
    Impl& t = *impl_;
    if (t.atera) {
        t.scan_atera(columns, callback);
        return;
    }
    const bool prior = columns.prior && !columns.prior_column.empty();
    Projection p = molecule_projection(t.schema, t.opts, prior ? columns.prior_column : "",
                                       prior ? columns.prior_fov_column : "");
    // The optional columns: decoded while they hold numbers; text-typed ones
    // are checked batch by batch over every row (also rows outside the crop or
    // dropped by the filters), so the crop never changes whether one is used.
    const std::array<bool, 3> wanted = {columns.transcript_id, columns.confidence, columns.cluster};
    std::array<bool, 3> checked{};
    for (std::size_t c = 0; c < wanted.size(); ++c) {
        if (!wanted[c] || !::baysor::has_column(t.schema, kOptionalNames[c])) continue;
        if (!t.numeric[c]) {
            t.report_text_column(c);
            continue;
        }
        const bool typed = t.fmt.parquet() && has_numeric_column(t.schema, kOptionalNames[c]);
        // A census validates confidence; it only checks the other two.
        if (columns.census && typed && kOptionalRoles[c] != kConfidence) continue;
        p.add(kOptionalRoles[c], t.schema, kOptionalNames[c]);
        checked[c] = !typed;
    }
    std::shared_ptr<parquet::arrow::FileReader> parquet_reader;  // alive while its batches are read
    std::shared_ptr<arrow::RecordBatchReader> stream;
    if (t.fmt.parquet()) {
        parquet_reader = open_parquet_reader(t.path);
        stream = p.read(*parquet_reader, t.schema);
    } else {
        stream = open_csv_stream(t.path, t.fmt, p);
    }

    t.validator = InputValidator{};
    TableRow row;
    std::vector<int> dict_genes;
    std::string fov_buffer;
    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
        ARROW_CHECK_OK(stream->ReadNext(&batch));
        if (!batch) break;
        for (std::size_t c = 0; c < checked.size(); ++c) {
            if (!checked[c] || !t.numeric[c]) continue;
            if (column_is_numeric(p.column(*batch, kOptionalRoles[c]))) continue;
            t.numeric[c] = false;
            t.report_text_column(c);
        }
        // A confidence column known to be text is not validated either.
        const RowViews views(*batch, p, t.numeric[1]);
        NumericArrayView ids(t.numeric[0] ? p.column(*batch, kTranscriptId) : nullptr);
        NumericArrayView cluster(t.numeric[2] ? p.column(*batch, kCluster) : nullptr);
        StringArrayView fov(p.column(*batch, kPriorFov));
        row.has_prior = views.prior.arr != nullptr;
        row.has_transcript_id = ids.arr != nullptr;
        row.has_confidence = views.confidence.arr != nullptr;
        row.has_cluster = cluster.arr != nullptr;
        // Dictionary genes are interned once per dictionary entry.
        dict_genes.assign(views.gene.is_dictionary() ? static_cast<std::size_t>(views.gene.dictionary_length()) : 0, -1);
        for (int64_t i = 0; i < batch->num_rows(); ++i) {
            const int64_t n = ++t.validator.total_rows;
            RowValues v;
            if (!read_row(t.validator, views, t.opts, columns.prior_column, i, n, v)) continue;
            row.x = v.x;
            row.y = v.y;
            row.z = v.z;
            row.qv = v.qv;
            row.row = n;
            if (views.gene.is_dictionary()) {
                const int64_t d = views.gene.dictionary_index(i);
                int& g = dict_genes[static_cast<std::size_t>(d)];
                if (g < 0) g = t.genes.find_or_add(bytes_cell(*views.gene.dictionary, d));
                row.gene = g;
            } else {
                row.gene = t.genes.find_or_add(views.gene.view(i, t.gene_buffer));
            }
            if (row.has_prior) {
                if (fov.arr) {
                    t.prior_buffer = fov_prior_label(fov.value(i), views.prior.value(i),
                                                     columns.prior_unassigned_label);
                    row.prior = t.prior_buffer;
                } else {
                    row.prior = views.prior.view(i, t.prior_buffer);
                }
            }
            if (row.has_transcript_id) row.transcript_id = ids.id_value(i);
            if (row.has_confidence) row.confidence = v.confidence;
            if (row.has_cluster) {
                const double c = cluster.value_or_nan(i);
                row.cluster = std::isfinite(c) ? static_cast<int>(std::llround(c)) : 0;
            }
            callback(row);
        }
    }
    // A text confidence column is ignored whole, so it is not validated
    // either (this drops the problems recorded before a late text value).
    if (p.has(kConfidence) && !t.numeric[1]) t.validator.drop_column("confidence");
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
    MoleculeTable table(path, opts);
    std::vector<std::int64_t> counts;
    bool any_row = false;
    table.for_each_row(ScanColumns{}, [&](const TableRow& row) {
        any_row = true;
        if (static_cast<std::size_t>(row.gene) >= counts.size()) counts.resize(static_cast<std::size_t>(row.gene) + 1, 0);
        ++counts[static_cast<std::size_t>(row.gene)];
    });
    table.check_input(false);
    summary.n_rows = table.n_rows();
    summary.has_z = any_row && table.has_z();
    const auto excluded = gene_exclusion_predicate(opts.exclude_genes);
    for (std::size_t g = 0; g < counts.size(); ++g) {
        if (counts[g] == 0 || counts[g] < opts.min_molecules_per_gene) continue;
        if (excluded(table.gene_names()[g])) continue;
        summary.n_genes++;
        summary.n_molecules += counts[g];
    }
    return summary;
}

// ============================================================================
// Main loading function
// ============================================================================

namespace {

/// Atera stores have fixed native fields and one native prior column.
void check_atera_options(const MoleculeTable& table, const MoleculeInputOptions& opts,
                         const PriorInputOptions& prior, bool with_prior, const std::string& path) {
    if (opts.x_col != "x_location" || opts.y_col != "y_location" ||
        (!opts.force_2d && opts.z_col != "z_location") || opts.gene_col != "feature_name" ||
        (opts.min_qv >= 0 && opts.qv_col != "quality_score")) {
        throw std::runtime_error("Atera: fixed native fields; use --atera without overriding column names");
    }
    if (with_prior && (prior.column_name != "cell_id" || !prior.fov_column.empty()))
        throw std::runtime_error("Atera: the only supported native prior column is :cell_id (no FOV column)");
    AteraReader reader(path);
    if (reader.n_rows() == 0) throw std::runtime_error("Atera: transcript store has no rows");
    const auto& names = table.gene_names();
    std::string excluded;
    for (std::size_t g = 0; g < names.size(); ++g) {
        if (!reader.is_gene()[g]) excluded += (excluded.empty() ? "" : ",") + names[g];
    }
    spdlog::info("Atera: {} rows; transcript IDs {}; gene_category excludes {} features: {}",
                 reader.n_rows(), reader.stored_ids() ? "stored (all tiles)" : "generated in grid_keys order (all rows)",
                 names.size() - std::count(reader.is_gene().begin(), reader.is_gene().end(), true), excluded);
}

/// Prior labels of the loaded molecules: a provisional id per distinct label
/// while the rows are read (0 = unassigned), numbered at the end in lexical
/// order of the labels.
class PriorLabels {
public:
    explicit PriorLabels(std::string unassigned_label) : unassigned_label_(std::move(unassigned_label)) {}

    int add(const TableRow& r) {
        if (r.has_prior_id) {
            // Keyed by the 64-bit id: no string per molecule, adjacent ids
            // above 2^53 stay distinct.
            if (r.prior_id == std::numeric_limits<std::uint64_t>::max()) return 0;
            auto it = by_id_.find(r.prior_id);
            if (it == by_id_.end()) it = by_id_.emplace(r.prior_id, provisional(atera_cell_label(r.prior_id))).first;
            return it->second;
        }
        return r.has_prior ? provisional(r.prior) : 0;
    }

    /// Number the labels of `labels` (provisional ids) 1..N in lexical order
    /// and zero those with fewer than `min_molecules_per_segment` molecules.
    /// The counts are those of `labels` unless `counts` (by provisional id,
    /// index 0 = unassigned) is given.
    void finish(std::vector<int>& labels, int min_molecules_per_segment,
                const std::vector<std::int64_t>* counts = nullptr) const {
        std::vector<std::int64_t> own;
        if (!counts) {
            own.assign(names_.names().size() + 1, 0);
            for (int l : labels) ++own[static_cast<std::size_t>(l)];
            counts = &own;
        }
        std::vector<int> present;
        for (std::size_t k = 1; k < counts->size(); ++k) {
            if ((*counts)[k] > 0) present.push_back(static_cast<int>(k));
        }
        const auto& names = names_.names();
        std::sort(present.begin(), present.end(),
                  [&](int a, int b) { return names[static_cast<std::size_t>(a - 1)] < names[static_cast<std::size_t>(b - 1)]; });
        std::vector<int> final_id(counts->size(), 0);
        for (std::size_t rank = 0; rank < present.size(); ++rank) {
            const auto k = static_cast<std::size_t>(present[rank]);
            final_id[k] = (*counts)[k] >= min_molecules_per_segment ? static_cast<int>(rank) + 1 : 0;
        }
        for (int& l : labels) l = final_id[static_cast<std::size_t>(l)];
        const std::int64_t unassigned = (*counts)[0];
        if (unassigned == 0) {
            spdlog::warn("No unassigned molecules found in the prior segmentation. Did you specify the "
                         "unassigned label correctly ('{}')?", unassigned_label_);
        }
        spdlog::info("Parsed {} prior segments ({} unassigned molecules)", present.size(), unassigned);
    }

    std::size_t size() const { return names_.names().size(); }

private:
    int provisional(std::string_view name) {
        const int k = names_.find_or_add(name);
        if (static_cast<std::size_t>(k) >= assigned_.size()) {
            assigned_.push_back(!is_unassigned_prior_value(names_.names()[static_cast<std::size_t>(k)],
                                                           unassigned_label_));
        }
        return assigned_[static_cast<std::size_t>(k)] ? k + 1 : 0;
    }

    std::string unassigned_label_;
    StringInterner names_;
    std::vector<bool> assigned_;
    std::unordered_map<std::uint64_t, int> by_id_;
};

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
    MoleculeTable table(path, opts);
    const bool with_prior = prior_opts.type == PriorInputType::Column && !prior_opts.column_name.empty();
    if (table.is_atera()) check_atera_options(table, opts, prior_opts, with_prior, path);
    ScanColumns columns;
    columns.prior = with_prior;
    columns.prior_column = prior_opts.column_name;
    columns.prior_fov_column = prior_opts.fov_column;
    columns.prior_unassigned_label = prior_opts.unassigned_label;
    columns.transcript_id = columns.confidence = columns.cluster = true;
    const auto excluded = gene_exclusion_predicate(opts.exclude_genes);

    MoleculeData data;
    // Table gene index -> data gene id (1-based; 0: the gene is dropped).
    std::vector<int> gene_ids;
    // Parquet and Atera count the kept rows first (a cheap pass), so every
    // column is allocated once at its size and the gene list is final. CSV
    // is read once and compacted by filter_genes_by_count at the end.
    const bool census = !table.is_csv();
    if (census) {
        ScanColumns census_columns = columns;  // the prior is decoded for its validation
        census_columns.census = true;
        std::vector<std::int64_t> counts;
        table.for_each_row(census_columns, [&](const TableRow& r) {
            if (static_cast<std::size_t>(r.gene) >= counts.size()) counts.resize(static_cast<std::size_t>(r.gene) + 1, 0);
            ++counts[static_cast<std::size_t>(r.gene)];
        });
        table.check_input(true);
        const auto& names = table.gene_names();
        std::int64_t kept = 0;
        for (std::size_t g = 0; g < counts.size(); ++g) {
            if (counts[g] == 0 || counts[g] < opts.min_molecules_per_gene || excluded(names[g])) continue;
            data.gene_names.push_back(names[g]);
            kept += counts[g];
        }
        std::sort(data.gene_names.begin(), data.gene_names.end());
        gene_ids.assign(counts.size(), 0);
        for (std::size_t g = 0; g < counts.size(); ++g) {
            const auto it = std::lower_bound(data.gene_names.begin(), data.gene_names.end(), names[g]);
            if (it != data.gene_names.end() && *it == names[g]) gene_ids[g] = static_cast<int>(it - data.gene_names.begin()) + 1;
        }
        const auto n = static_cast<std::size_t>(kept);
        data.x.reserve(n);
        data.y.reserve(n);
        data.gene.reserve(n);
        if (table.has_z()) data.z.reserve(n);
        if (opts.record_input_rows) data.input_row.reserve(n);
        if (table.numeric(OptionalColumn::TranscriptId)) data.source_transcript_id.reserve(n);
        if (table.numeric(OptionalColumn::Confidence)) data.confidence.reserve(n);
        if (table.numeric(OptionalColumn::Cluster)) data.cluster.reserve(n);
        if (with_prior) data.prior_segmentation.reserve(n);
    }

    PriorLabels priors(prior_opts.unassigned_label);
    // CSV priors are counted, and the z collapse is decided, over every row
    // that passes the static filters, rows of excluded genes included.
    const bool csv_static_rule = !census;
    std::vector<std::int64_t> static_prior_counts;
    std::int64_t static_kept = 0;
    double first_static_z = 0.0;
    bool static_z_varies = false;
    const bool has_z = table.has_z();
    table.for_each_row(columns, [&](const TableRow& r) {
        if (static_cast<std::size_t>(r.gene) >= gene_ids.size()) {
            if (census) return;
            // New genes get provisional ids in first-seen order.
            const auto& names = table.gene_names();
            for (std::size_t g = gene_ids.size(); g < names.size(); ++g) {
                if (excluded(names[g])) {
                    gene_ids.push_back(0);
                } else {
                    data.gene_names.push_back(names[g]);
                    gene_ids.push_back(data.n_genes());
                }
            }
        }
        const int gene = gene_ids[static_cast<std::size_t>(r.gene)];
        if (gene == 0 && !csv_static_rule) return;
        const int prior = with_prior ? priors.add(r) : 0;
        if (csv_static_rule) {
            if (has_z) {
                if (static_kept == 0) first_static_z = r.z;
                else if (r.z != first_static_z) static_z_varies = true;
            }
            ++static_kept;
            if (with_prior) {
                if (static_cast<std::size_t>(prior) >= static_prior_counts.size()) {
                    static_prior_counts.resize(priors.size() + 1, 0);
                }
                ++static_prior_counts[static_cast<std::size_t>(prior)];
            }
        }
        if (gene == 0) return;
        data.x.push_back(r.x);
        data.y.push_back(r.y);
        if (has_z) data.z.push_back(r.z);
        data.gene.push_back(gene);
        if (opts.record_input_rows) data.input_row.push_back(r.row);
        if (r.has_transcript_id) data.source_transcript_id.push_back(r.transcript_id);
        if (r.has_confidence) data.confidence.push_back(r.confidence);
        if (r.has_cluster) data.cluster.push_back(r.cluster);
        if (with_prior) data.prior_segmentation.push_back(prior);
    });
    // An optional column that turned out to hold text is ignored whole.
    if (!table.numeric(OptionalColumn::TranscriptId)) std::vector<std::uint64_t>().swap(data.source_transcript_id);
    if (!table.numeric(OptionalColumn::Confidence)) std::vector<double>().swap(data.confidence);
    if (!table.numeric(OptionalColumn::Cluster)) std::vector<int>().swap(data.cluster);

    if (census) {
        drop_constant_z(data.z);
        if (with_prior && data.n_molecules() > 0) {
            priors.finish(data.prior_segmentation, prior_opts.min_molecules_per_segment);
        }
        return data;
    }
    table.check_input(true);
    if (!static_z_varies) data.z.clear();
    if (with_prior && static_kept > 0) {
        static_prior_counts.resize(priors.size() + 1, 0);
        priors.finish(data.prior_segmentation, prior_opts.min_molecules_per_segment, &static_prior_counts);
    }
    filter_genes_by_count(data, opts.min_molecules_per_gene);
    return data;
}

} // namespace baysor
