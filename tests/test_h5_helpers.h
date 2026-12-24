// Shared HDF5 readers for the test suite: the loom / 10x files the reporting
// writers produce (string vectors, numeric vectors and dimensions).
#pragma once

#include <hdf5.h>

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace baysor_test {

/// RAII wrapper for an HDF5 handle: closes with the matching H5*close
/// function on scope exit, including early returns.
struct H5Handle {
    hid_t id = -1;
    herr_t (*closer)(hid_t) = nullptr;

    H5Handle() = default;
    H5Handle(hid_t handle, herr_t (*close_fn)(hid_t)) : id(handle), closer(close_fn) {}
    ~H5Handle() {
        if (id >= 0 && closer != nullptr) closer(id);
    }
    H5Handle(const H5Handle&) = delete;
    H5Handle& operator=(const H5Handle&) = delete;
    operator hid_t() const { return id; }
};

/// The file open read-only; an invalid handle (id < 0) when it cannot be opened.
inline H5Handle h5_open(const std::string& path) {
    hid_t id = -1;
    H5E_BEGIN_TRY { id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT); }
    H5E_END_TRY;
    return H5Handle(id, H5Fclose);
}

/// True when the dataset `name` exists in the open file `f`.
inline bool h5_has(hid_t f, const char* name) {
    htri_t exists = 0;
    H5E_BEGIN_TRY { exists = H5Lexists(f, name, H5P_DEFAULT); }
    H5E_END_TRY;
    return exists > 0;
}

/// Variable-length (UTF-8) string dataset; empty when the dataset is absent.
inline std::vector<std::string> h5_strings(hid_t f, const char* name) {
    std::vector<std::string> out;
    if (!h5_has(f, name)) return out;
    H5Handle ds(H5Dopen2(f, name, H5P_DEFAULT), H5Dclose);
    EXPECT_GE(ds.id, 0) << name;
    if (ds.id < 0) return out;
    H5Handle space(H5Dget_space(ds), H5Sclose);
    const auto n = static_cast<std::size_t>(H5Sget_simple_extent_npoints(space));
    hid_t type = H5Tcopy(H5T_C_S1);
    H5Tset_size(type, H5T_VARIABLE);
    H5Tset_cset(type, H5T_CSET_UTF8);
    std::vector<char*> buf(n, nullptr);
    EXPECT_GE(H5Dread(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()), 0) << name;
    for (const char* s : buf) out.emplace_back(s ? s : "");
    // The strings were allocated by the HDF5 library: reclaim them (otherwise
    // AddressSanitizer reports the leak); the RAII handles close afterwards.
#if H5_VERSION_GE(1, 12, 0)
    H5Treclaim(type, space, H5P_DEFAULT, buf.data());
#else
    H5Dvlen_reclaim(type, space, H5P_DEFAULT, buf.data());
#endif
    H5Tclose(type);
    return out;
}

/// The dimensions of the dataset `name`; empty when the dataset is absent.
inline std::vector<hsize_t> h5_dims(hid_t f, const char* name) {
    std::vector<hsize_t> dims;
    if (!h5_has(f, name)) return dims;
    H5Handle ds(H5Dopen2(f, name, H5P_DEFAULT), H5Dclose);
    EXPECT_GE(ds.id, 0) << name;
    if (ds.id < 0) return dims;
    H5Handle space(H5Dget_space(ds), H5Sclose);
    const int rank = H5Sget_simple_extent_ndims(space);
    dims.assign(static_cast<std::size_t>(rank > 0 ? rank : 0), 0);
    H5Sget_simple_extent_dims(space, dims.data(), nullptr);
    return dims;
}

/// The stored type class of a dataset (H5T_NO_CLASS when the file or the
/// dataset cannot be opened).
inline H5T_class_t h5_type_class(hid_t f, const char* name) {
    if (!h5_has(f, name)) return H5T_NO_CLASS;
    H5Handle ds(H5Dopen2(f, name, H5P_DEFAULT), H5Dclose);
    if (ds.id < 0) return H5T_NO_CLASS;
    H5Handle type(H5Dget_type(ds), H5Tclose);
    return H5Tget_class(type);
}

/// The HDF5 native type that reads a dataset as `T`.
template<class T> struct H5NativeType;
template<> struct H5NativeType<float> { static hid_t value() { return H5T_NATIVE_FLOAT; } };
template<> struct H5NativeType<double> { static hid_t value() { return H5T_NATIVE_DOUBLE; } };
template<> struct H5NativeType<std::int32_t> { static hid_t value() { return H5T_NATIVE_INT32; } };
template<> struct H5NativeType<std::int64_t> { static hid_t value() { return H5T_NATIVE_INT64; } };
template<> struct H5NativeType<std::uint8_t> { static hid_t value() { return H5T_NATIVE_UINT8; } };

/// The values of the dataset `name` as `T` (converted by HDF5 on read);
/// empty when the dataset is absent.
template<class T>
std::vector<T> h5_numbers(hid_t f, const char* name, hid_t type = H5NativeType<T>::value()) {
    std::vector<T> out;
    if (!h5_has(f, name)) return out;
    H5Handle ds(H5Dopen2(f, name, H5P_DEFAULT), H5Dclose);
    EXPECT_GE(ds.id, 0) << name;
    if (ds.id < 0) return out;
    H5Handle space(H5Dget_space(ds), H5Sclose);
    out.assign(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space)), T{});
    EXPECT_GE(H5Dread(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()), 0) << name;
    return out;
}

} // namespace baysor_test
