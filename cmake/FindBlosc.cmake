# c-blosc 1.x. vcpkg exports codec dependencies (important for static release
# builds); distro and conda packages usually provide just headers + libblosc.
find_package(blosc CONFIG QUIET)
if(TARGET blosc_static)
    add_library(Blosc::Blosc ALIAS blosc_static)
    set(Blosc_FOUND TRUE)
elseif(TARGET blosc_shared)
    add_library(Blosc::Blosc ALIAS blosc_shared)
    set(Blosc_FOUND TRUE)
else()
    find_path(Blosc_INCLUDE_DIR NAMES blosc.h)
    find_library(Blosc_LIBRARY NAMES blosc)
    include(FindPackageHandleStandardArgs)
    find_package_handle_standard_args(Blosc REQUIRED_VARS Blosc_LIBRARY Blosc_INCLUDE_DIR)
    if(Blosc_FOUND AND NOT TARGET Blosc::Blosc)
        add_library(Blosc::Blosc UNKNOWN IMPORTED)
        set_target_properties(Blosc::Blosc PROPERTIES
            IMPORTED_LOCATION "${Blosc_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${Blosc_INCLUDE_DIR}")
    endif()
    mark_as_advanced(Blosc_INCLUDE_DIR Blosc_LIBRARY)
endif()
