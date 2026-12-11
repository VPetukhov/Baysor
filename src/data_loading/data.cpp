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

/// Stop at load time (before the expensive stages allocate per-molecule
/// buffers) instead of overflowing a size product hours later. Molecule IDs are
/// 32- or 64-bit depending on the data size (molecule_index.h), so this is now
/// only the int64 arithmetic bound, far above any real machine.
void check_molecule_limit(std::size_t n) {
    check_molecule_count(static_cast<std::int64_t>(n));
}

/// Compression of a tabular input file. `.csv.gz` / `.tsv.gz` (and the same
/// with `.zst`) are decompressed with Arrow's streaming codec; everything else
/// is read directly.
enum class InputCompression { None, Gzip, Zstd };

struct InputFormat {
    std::string extension;  ///< csv, tsv, parquet, pq (after stripping .gz/.zst)
    InputCompression compression = InputCompression::None;
    bool parquet() const { return extension == "parquet" || extension == "pq"; }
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
                                 ". Provide a CSV/CSV.gz or Parquet file.");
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
    const std::string& path, InputCompression compression, const arrow::csv::ReadOptions& read_options,
    const arrow::csv::ConvertOptions& convert_options) {
    auto input = open_input_stream(path, compression);
    auto first_block = arrow_unwrap(input->Read(static_cast<int64_t>(read_options.block_size) + 1));
    ARROW_CHECK_OK(input->Close());
    return arrow::csv::StreamingReader::Make(
        arrow::io::default_io_context(), std::make_shared<arrow::io::BufferReader>(first_block),
        read_options, arrow::csv::ParseOptions::Defaults(), convert_options);
}

/// Read a probe to its end (the rest of its one block; errors of the cut
/// last row are irrelevant), so no read-ahead task outlives it.
void drain(arrow::RecordBatchReader& reader) {
    std::shared_ptr<arrow::RecordBatch> batch;
    while (reader.ReadNext(&batch).ok() && batch) {}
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
    return fmt.parquet() ? read_parquet_arrow(path) : read_csv_arrow(path, fmt.compression);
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

/// `text_columns` (gene, prior) are read dictionary-encoded when stored as
/// byte arrays, as Xenium writes them: their names are then decoded once per
/// batch instead of once per row. Numeric columns are not affected.
std::shared_ptr<parquet::arrow::FileReader> open_parquet_reader(
    const std::string& path, const std::vector<std::string>& text_columns = {}) {
    auto input = arrow_unwrap(arrow::io::ReadableFile::Open(path));
    parquet::arrow::FileReaderBuilder builder;
    ARROW_CHECK_OK(builder.Open(input));
    auto properties = parquet::default_arrow_reader_properties();
    for (const auto& name : text_columns) {
        const int idx = builder.raw_reader()->metadata()->schema()->ColumnIndex(name);
        if (idx >= 0) properties.set_read_dictionary(idx, true);
    }
    auto reader = arrow_unwrap(builder.properties(properties)->Build());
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
    if (arrow::is_integer(v.type) || arrow::is_floating(v.type) || v.type == arrow::Type::BOOL) {
        return false;
    }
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

/// First pass over a Parquet input: the validation result, the kept genes and
/// rows, and which optional columns are numbers.
struct ParquetSurvey {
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
enum Role { kX, kY, kZ, kGene, kQv, kPrior, kPriorFov, kTranscriptId, kConfidence, kCluster, kNucleiProbs, kRoles };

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

ParquetSurvey survey_parquet(
    const std::string& path,
    const MoleculeInputOptions& opts,
    const std::string& prior_column_name,
    bool load_prior_column
) {
    auto reader = open_parquet_reader(path, {opts.gene_col, prior_column_name});
    auto schema = get_parquet_schema(reader);
    Projection p = molecule_projection(schema, opts, load_prior_column ? prior_column_name : "");
    p.add(kConfidence, schema, "confidence", true);  // decoded anyway for its validation

    // The optional columns are all-or-nothing: one text value makes the loader
    // ignore the whole column. Numeric-typed columns are numbers by
    // construction; only text-typed ones need their values checked, over every
    // row (including rows outside the crop or dropped by filters), so a crop
    // never changes whether a column is used.
    auto text_column = [&](const char* name) {
        return has_column(schema, name) && !has_numeric_column(schema, name);
    };
    if (text_column("transcript_id")) p.add(kTranscriptId, schema, "transcript_id");
    if (text_column("cluster")) p.add(kCluster, schema, "cluster");
    if (text_column("nuclei_probs")) p.add(kNucleiProbs, schema, "nuclei_probs");
    ParquetSurvey::OptionalColumns optional;
    optional.transcript_id = has_column(schema, "transcript_id");
    optional.confidence = p.has(kConfidence);
    optional.cluster = has_column(schema, "cluster");
    optional.nuclei_probs = has_column(schema, "nuclei_probs");

    auto batch_reader = p.read(*reader, schema);
    std::unordered_map<std::string, int64_t> gene_counts;
    ParquetSurvey summary;
    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
        ARROW_CHECK_OK(batch_reader->ReadNext(&batch));
        if (!batch) break;

        auto check = [&](bool& numeric, const char* name, Role role) {
            if (numeric && text_column(name)) numeric = column_is_numeric(p.column(*batch, role));
        };
        check(optional.transcript_id, "transcript_id", kTranscriptId);
        check(optional.confidence, "confidence", kConfidence);
        check(optional.cluster, "cluster", kCluster);
        check(optional.nuclei_probs, "nuclei_probs", kNucleiProbs);
        // Once a text confidence column is known to be ignored, its problems are
        // dropped at the end of this pass; do not collect more of them.
        const RowViews views(*batch, p, optional.confidence);
        const StringArrayView& gene_view = views.gene;

        // Dictionary genes are counted per index and named once per batch.
        std::vector<int64_t> batch_gene_counts(
            gene_view.is_dictionary() ? static_cast<size_t>(gene_view.dictionary_length()) : 0, 0);
        for (int64_t i = 0; i < batch->num_rows(); ++i) {
            const int64_t row = ++summary.validator.total_rows;
            RowValues v;
            if (!read_row(summary.validator, views, opts, prior_column_name, i, row, v)) continue;
            if (gene_view.is_dictionary()) {
                const int64_t dict_idx = gene_view.dictionary_index(i);
                if (dict_idx >= 0 && dict_idx < static_cast<int64_t>(batch_gene_counts.size())) {
                    batch_gene_counts[static_cast<size_t>(dict_idx)]++;
                }
            } else {
                auto gene = gene_view.value(i);
                if (!gene.empty()) gene_counts[gene]++;
            }
        }
        for (size_t dict_idx = 0; dict_idx < batch_gene_counts.size(); ++dict_idx) {
            if (batch_gene_counts[dict_idx] == 0) continue;
            gene_counts[gene_view.dictionary_value(static_cast<int64_t>(dict_idx))] += batch_gene_counts[dict_idx];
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
    if (p.has(kConfidence) && !optional.confidence) summary.validator.drop_column("confidence");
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

}  // namespace

std::vector<TableColumn> peek_table_columns(const std::string& path) {
    const InputFormat fmt = input_format(path);
    std::shared_ptr<arrow::Schema> schema;
    if (fmt.parquet()) {
        schema = get_parquet_schema(open_parquet_reader(path));
    } else {
        auto read_options = arrow::csv::ReadOptions::Defaults();
        read_options.block_size = 1 << 20;
        auto probe = arrow_unwrap(probe_csv(path, fmt.compression, read_options,
                                            arrow::csv::ConvertOptions::Defaults()));
        schema = probe->schema();
        drain(*probe);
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
        stream = arrow_unwrap(probe_csv(path, fmt.compression, read, convert));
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
// Cheap streaming passes: --dry-run counting and --crop auto
// ============================================================================

namespace {

/// The columns of a scan: those of `molecule_projection` and the requested
/// optional columns that are present. `optional_prior` skips an absent prior
/// column (a CSV stream lacks the columns the file lacks).
Projection scan_projection(const std::shared_ptr<arrow::Schema>& schema, const MoleculeInputOptions& opts,
                           const ScanColumns& columns, bool optional_prior) {
    const bool prior = columns.prior && !columns.prior_column.empty();
    Projection p = molecule_projection(schema, opts, prior ? columns.prior_column : "",
                                       prior ? columns.prior_fov_column : "", optional_prior);
    if (columns.transcript_id) p.add(kTranscriptId, schema, "transcript_id", true);
    if (columns.confidence) p.add(kConfidence, schema, "confidence", true);
    if (columns.cluster) p.add(kCluster, schema, "cluster", true);
    if (columns.nuclei_probs) p.add(kNucleiProbs, schema, "nuclei_probs", true);
    return p;
}

/// Emit the rows of one decoded batch through the scanner callback.
void scan_batch(
    const arrow::RecordBatch& batch,
    const Projection& p,
    const MoleculeInputOptions& opts,
    const std::function<void(const ScannedRow&)>& callback,
    std::int64_t first_row,
    const std::string& prior_unassigned_label
) {
    const RowViews views(batch, p, true);
    NumericArrayView transcript_id_view(p.column(batch, kTranscriptId));
    NumericArrayView cluster_view(p.column(batch, kCluster));
    NumericArrayView nuclei_probs_view(p.column(batch, kNucleiProbs));
    StringArrayView prior_fov_view(p.column(batch, kPriorFov));
    const bool has_z = p.has(kZ);
    const bool has_qv = p.has(kQv);

    const bool scale_xy = opts.coordinate_scale != 1.0;
    ScannedRow row;
    row.has_z = has_z;
    row.has_qv = has_qv;
    row.has_prior = p.has(kPrior);
    row.has_transcript_id = p.has(kTranscriptId);
    row.has_confidence = p.has(kConfidence);
    row.has_cluster = p.has(kCluster);
    row.has_nuclei_probs = p.has(kNucleiProbs);
    for (int64_t i = 0; i < batch.num_rows(); ++i) {
        const std::int64_t input_row = first_row + i;
        double x = views.x.value(i);
        double y = views.y.value(i);
        if (scale_xy) { x *= opts.coordinate_scale; y *= opts.coordinate_scale; }
        double z = has_z ? views.z.value(i) * opts.z_coordinate_scale : 0.0;
        double qv = has_qv ? views.qv.value(i) : 0.0;
        if (!row_passes_static_filters(x, y, has_z, z, has_qv, qv, opts)) continue;
        row.row = input_row;
        row.x = x;
        row.y = y;
        row.z = z;
        row.qv = qv;
        row.gene = views.gene.value(i);
        if (row.has_prior) {
            row.prior = p.has(kPriorFov)
                ? fov_prior_label(prior_fov_view.value(i), views.prior.value(i), prior_unassigned_label)
                : views.prior.value(i);
        }
        if (row.has_transcript_id) {
            try {
                row.transcript_id =
                    static_cast<std::uint64_t>(transcript_id_view.int64_value(i));
            } catch (const std::exception&) {
                row.has_transcript_id = false;
            }
        }
        if (row.has_confidence) row.confidence = views.confidence.value(i);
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
        // The columns and their types are decided on a probe of the first
        // block; only the stream that is returned reads the file.
        auto convert_options = arrow::csv::ConvertOptions::Defaults();
        convert_options.include_columns = columns;
        auto probe = probe_csv(path, compression, read_options, convert_options);
        if (!probe.ok()) {
            last_error = probe.status().ToString();
            continue;
        }
        // The stream keeps the types inferred from its first block. The
        // CosMx WTx export writes integer pixel coordinates that turn into
        // "1e+05" further down the file, so numeric columns inferred as
        // integers are read as float64 instead.
        for (const auto& field : (*probe)->schema()->fields()) {
            if (field->name() != opts.gene_col && arrow::is_integer(field->type()->id())) {
                convert_options.column_types[field->name()] = arrow::float64();
            }
        }
        drain(**probe);
        return arrow_unwrap(arrow::csv::StreamingReader::Make(
            arrow::io::default_io_context(), open_input_stream(path, compression), read_options,
            parse_options, convert_options));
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
            row_data.has_transcript_id = columns.transcript_id;
            row_data.transcript_id = r.transcript_id;
            if (columns.prior) {
                row_data.has_prior_id = true;
                row_data.prior_id = r.cell_id;
            }
            callback(row_data);
        }, columns.prior, columns.transcript_id);
        if (rows_out) *rows_out = static_cast<std::int64_t>(reader.n_rows());
        return;
    }
    std::shared_ptr<parquet::arrow::FileReader> parquet_reader;  // alive while its batches are read
    std::shared_ptr<arrow::RecordBatchReader> stream;
    Projection p;
    if (input_format(path).parquet()) {
        parquet_reader = open_parquet_reader(path, {opts.gene_col, columns.prior_column});
        auto schema = get_parquet_schema(parquet_reader);
        p = scan_projection(schema, opts, columns, false);
        stream = p.read(*parquet_reader, schema);
    } else {
        stream = make_csv_stream(path, opts, columns);
        p = scan_projection(stream->schema(), opts, columns, true);
    }
    std::int64_t rows = 0;
    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
        ARROW_CHECK_OK(stream->ReadNext(&batch));
        if (!batch) break;
        scan_batch(*batch, p, opts, callback, rows + 1, columns.prior_unassigned_label);
        rows += batch->num_rows();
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
    reader.scan([&](const AteraRow& r) { if (passes(r)) ++counts[r.gene]; }, false, false);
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
    drop_constant_z(data.z);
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
    if (fmt.parquet()) {
        auto survey = survey_parquet(
            path, opts, load_prior_column ? prior_column_name : "", load_prior_column);
        handle_input_problems(survey.validator, opts.ignore_input_errors);
        check_molecule_limit(static_cast<std::size_t>(survey.kept_rows));
        data.gene_names = survey.gene_names;

        auto reader = open_parquet_reader(path, {opts.gene_col, prior_column_name});
        auto schema = get_parquet_schema(reader);
        Projection p = molecule_projection(schema, opts, load_prior_column ? prior_column_name : "",
                                           load_prior_column ? prior_opts.fov_column : "");
        // Optional columns whose values are text in any row are ignored whole,
        // exactly as if they were absent (the survey looked at every row).
        auto use = [&](Role role, const char* name, bool numeric) {
            if (!has_column(schema, name)) return false;
            if (!numeric) {
                log_ignored_optional_column(name);
                return false;
            }
            p.add(role, schema, name);
            return true;
        };
        const bool use_transcript_ids = use(kTranscriptId, "transcript_id", survey.optional.transcript_id);
        const bool use_confidence = use(kConfidence, "confidence", survey.optional.confidence);
        const bool use_cluster = use(kCluster, "cluster", survey.optional.cluster);
        const bool use_nuclei = use(kNucleiProbs, "nuclei_probs", survey.optional.nuclei_probs);
        const bool has_z = p.has(kZ);
        auto batch_reader = p.read(*reader, schema);

        data.x.resize(survey.kept_rows);
        data.y.resize(survey.kept_rows);
        data.gene.resize(survey.kept_rows);
        if (has_z) data.z.resize(survey.kept_rows);
        if (use_transcript_ids) data.source_transcript_id.resize(survey.kept_rows);
        if (use_confidence) data.confidence.resize(survey.kept_rows);
        if (use_cluster) data.cluster.resize(survey.kept_rows);
        if (use_nuclei) data.nuclei_probs.resize(survey.kept_rows);
        if (opts.record_input_rows) data.input_row.resize(survey.kept_rows);

        std::vector<std::string> prior_raw;
        if (p.has(kPrior)) prior_raw.resize(survey.kept_rows);

        int64_t out_idx = 0;
        int64_t row_idx = 0;
        InputValidator skip_validator;  // only decides the skipped rows: the survey reported them
        std::shared_ptr<arrow::RecordBatch> batch;
        while (true) {
            ARROW_CHECK_OK(batch_reader->ReadNext(&batch));
            if (!batch) break;

            const RowViews views(*batch, p, true);
            const StringArrayView& gene_view = views.gene;
            NumericArrayView transcript_id_view(p.column(*batch, kTranscriptId));
            NumericArrayView cluster_view(p.column(*batch, kCluster));
            NumericArrayView nuclei_probs_view(p.column(*batch, kNucleiProbs));
            StringArrayView prior_fov_view(p.column(*batch, kPriorFov));

            std::vector<int> dict_to_gene_id;
            if (gene_view.is_dictionary()) {
                dict_to_gene_id.assign(static_cast<size_t>(gene_view.dictionary_length()), 0);
                for (size_t dict_idx = 0; dict_idx < dict_to_gene_id.size(); ++dict_idx) {
                    auto it = survey.gene_id_map.find(
                        gene_view.dictionary_value(static_cast<int64_t>(dict_idx)));
                    if (it != survey.gene_id_map.end()) dict_to_gene_id[dict_idx] = it->second;
                }
            }

            for (int64_t i = 0; i < batch->num_rows(); ++i) {
                const int64_t row = ++row_idx;
                RowValues v;
                if (!read_row(skip_validator, views, opts, prior_column_name, i, row, v)) continue;

                int gene_id = 0;
                if (gene_view.is_dictionary()) {
                    int64_t dict_idx = gene_view.dictionary_index(i);
                    if (dict_idx >= 0 && dict_idx < static_cast<int64_t>(dict_to_gene_id.size())) {
                        gene_id = dict_to_gene_id[static_cast<size_t>(dict_idx)];
                    }
                } else {
                    auto it = survey.gene_id_map.find(gene_view.value(i));
                    if (it != survey.gene_id_map.end()) gene_id = it->second;
                }
                if (gene_id == 0) continue;

                data.x[out_idx] = v.x;
                data.y[out_idx] = v.y;
                if (has_z) data.z[out_idx] = v.z;
                data.gene[out_idx] = gene_id;
                if (!data.input_row.empty()) data.input_row[out_idx] = row;
                if (use_transcript_ids) {
                    data.source_transcript_id[out_idx] =
                        static_cast<std::uint64_t>(transcript_id_view.int64_value(i));
                }
                if (p.has(kPrior)) {
                    prior_raw[out_idx] = p.has(kPriorFov)
                        ? fov_prior_label(prior_fov_view.value(i), views.prior.value(i),
                                          prior_opts.unassigned_label)
                        : views.prior.value(i);
                }
                if (use_confidence) data.confidence[out_idx] = v.confidence;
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

        drop_constant_z(data.z);

        if (load_prior_column && !prior_raw.empty()) {
            prior_raw.resize(out_idx);
            data.prior_segmentation = encode_prior_labels(
                prior_raw, prior_opts.unassigned_label, prior_opts.min_molecules_per_segment);
        }
        check_molecule_limit(data.x.size());
        return data;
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
    auto convert = arrow::csv::ConvertOptions::Defaults();
    auto project = [&](const std::string& name, bool numeric = false) {
        if (std::find(convert.include_columns.begin(), convert.include_columns.end(), name) == convert.include_columns.end()) {
            convert.include_columns.push_back(name);
        }
        if (numeric) convert.column_types[name] = arrow::utf8();
    };
    project(opts.x_col, true);
    project(opts.y_col, true);
    project(opts.gene_col);
    if (has_z) project(opts.z_col, true);
    if (has_qv) project(opts.qv_col, true);
    if (load_prior_column) project(prior_column_name);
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
    // Gene name -> provisional id (its index in data.gene_names + 1), 0 when
    // excluded; filter_genes_by_count sorts and renumbers them at the end.
    std::unordered_map<std::string, int> gene_ids;
    std::vector<std::string> prior_raw;
    // CSV priors are counted and filtered BEFORE gene filtering: counts and
    // sorted labels include excluded genes, without retaining their rows.
    std::unordered_map<std::string, int64_t> prior_counts;
    int64_t unassigned = 0, static_kept = 0;
    double first_static_z = 0.0;
    bool static_z_varies = false;
    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
        ARROW_CHECK_OK(stream->ReadNext(&batch));
        if (!batch) break;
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
        auto column = [&](const std::string& name, bool enabled) {
            return enabled ? batch->GetColumnByName(name) : nullptr;
        };
        RowViews views;
        views.x = NumericArrayView(column(opts.x_col, true));
        views.y = NumericArrayView(column(opts.y_col, true));
        views.z = NumericArrayView(column(opts.z_col, has_z));
        views.qv = NumericArrayView(column(opts.qv_col, has_qv));
        views.confidence = NumericArrayView(column("confidence", has_confidence));
        views.gene = StringArrayView(column(opts.gene_col, true));
        views.prior = StringArrayView(column(prior_column_name, load_prior_column));
        StringArrayView fov_view(column(prior_opts.fov_column, load_prior_column && !prior_opts.fov_column.empty()));
        NumericArrayView ids_view(column("transcript_id", has_ids));
        NumericArrayView cluster_view(column("cluster", has_cluster));
        NumericArrayView nuclei_view(column("nuclei_probs", has_nuclei));
        for (int64_t i = 0; i < batch->num_rows(); ++i) {
            const int64_t row = ++validator.total_rows;
            RowValues v;
            if (!read_row(validator, views, opts, prior_column_name, i, row, v)) continue;
            if (has_z) {
                if (static_kept == 0) first_static_z = v.z;
                else if (v.z != first_static_z) static_z_varies = true;
            }
            ++static_kept;
            std::string prior;
            if (load_prior_column) {
                prior = views.prior.value(i);
                if (!prior_opts.fov_column.empty()) prior = fov_prior_label(fov_view.value(i), prior, prior_opts.unassigned_label);
                if (is_unassigned_prior_value(prior, prior_opts.unassigned_label)) ++unassigned;
                else ++prior_counts[prior];
            }
            std::string gene = views.gene.value(i);
            auto entry = gene_ids.find(gene);
            if (entry == gene_ids.end()) {
                const int id = matches_any_gene_pattern(gene, patterns) ? 0 : data.n_genes() + 1;
                if (id) data.gene_names.push_back(gene);
                entry = gene_ids.emplace(std::move(gene), id).first;
            }
            if (entry->second == 0) continue;
            data.x.push_back(v.x);
            data.y.push_back(v.y);
            if (has_z) data.z.push_back(v.z);
            data.gene.push_back(entry->second);
            if (opts.record_input_rows) data.input_row.push_back(row);
            if (has_ids) data.source_transcript_id.push_back(static_cast<std::uint64_t>(std::llround(ids_view.value_or_nan(i))));
            if (has_confidence) data.confidence.push_back(v.confidence);
            if (has_cluster) data.cluster.push_back(static_cast<int>(std::round(cluster_view.value_or_nan(i))));
            if (has_nuclei) data.nuclei_probs.push_back(nuclei_view.value_or_nan(i));
            if (load_prior_column) prior_raw.push_back(std::move(prior));
        }
    }
    // A text confidence column is ignored whole, so it is not validated either
    // (this also drops warnings recorded before a late text value was seen).
    if (!has_confidence) validator.drop_column("confidence");
    handle_input_problems(validator, opts.ignore_input_errors);
    check_molecule_limit(data.x.size());
    // CSV collapses z before gene filtering: z variation that only excluded
    // genes carry still keeps a 3D vector.
    if (!static_z_varies) data.z.clear();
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
