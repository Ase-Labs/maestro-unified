# CMakeLists.txt - Maestro Unified Daemon PRO build
# ==================================================
#
# Quick build (MinGW-w64 from MSYS2 or stand-alone):
#
#   cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#
# To enable OpenBLAS (typically 10-100x faster MatMul):
#
#   1) Build OpenBLAS once: see BUILD_OPENBLAS.md
#   2) Pass the path:
#
#      cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release \
#            -DOpenBLAS_ROOT=C:/openblas
#
# The build script auto-detects OpenBLAS in a few standard locations:
#   - $OpenBLAS_ROOT      (env var)
#   - C:/openblas
#   - C:/Tools/OpenBLAS
#   - C:/msys64/mingw64
# If found, HAS_CBLAS is defined and the daemon links against it.
# Otherwise the multi-threaded tiled fallback is used.
#
# The resulting executable is statically linked against libgcc/libstdc++ so
# it can be copied to other Windows machines without an MSYS runtime.

cmake_minimum_required(VERSION 3.16)
project(maestro_unified_daemon LANGUAGES CXX VERSION 2.0.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(NOT WIN32)
    message(FATAL_ERROR "Maestro Unified Daemon is Windows-only.")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-cast-function-type)
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(-O2)
    endif()
    # Static runtime so the .exe is portable to clean Windows hosts
    add_link_options(-static -static-libgcc -static-libstdc++)
elseif(MSVC)
    add_compile_options(/W3 /EHsc)
endif()

add_executable(maestro_unified_daemon
    maestro_unified_daemon.cpp
)

target_include_directories(maestro_unified_daemon PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# -----------------------------------------------------------------------------
# OpenBLAS detection
# -----------------------------------------------------------------------------
set(_blas_root "")
if(DEFINED ENV{OpenBLAS_ROOT})
    set(_blas_root "$ENV{OpenBLAS_ROOT}")
elseif(DEFINED OpenBLAS_ROOT)
    set(_blas_root "${OpenBLAS_ROOT}")
endif()

set(_blas_candidates
    "${_blas_root}"
    "C:/openblas"
    "C:/Tools/OpenBLAS"
    "C:/msys64/mingw64"
)

set(_blas_found FALSE)
foreach(_root ${_blas_candidates})
    if(NOT _root)
        continue()
    endif()
    if(EXISTS "${_root}/include/cblas.h")
        set(_blas_include "${_root}/include")
    elseif(EXISTS "${_root}/include/openblas/cblas.h")
        set(_blas_include "${_root}/include/openblas")
    else()
        continue()
    endif()
    if(EXISTS "${_root}/lib/libopenblas.a")
        set(_blas_lib "${_root}/lib/libopenblas.a")
        set(_blas_static TRUE)
    elseif(EXISTS "${_root}/lib/libopenblas.dll.a")
        set(_blas_lib "${_root}/lib/libopenblas.dll.a")
        set(_blas_static FALSE)
    else()
        continue()
    endif()
    set(_blas_found TRUE)
    break()
endforeach()

if(_blas_found)
    message(STATUS "OpenBLAS: found at ${_blas_lib}")
    target_include_directories(maestro_unified_daemon PRIVATE "${_blas_include}")
    target_link_libraries(maestro_unified_daemon PRIVATE "${_blas_lib}")
    target_compile_definitions(maestro_unified_daemon PRIVATE HAS_CBLAS=1)
    # When linking statically against OpenBLAS we need gfortran for the
    # Fortran symbols; we don't always have it. Use the C interface only.
else()
    message(STATUS "OpenBLAS: not found; using tiled multi-threaded fallback")
endif()

# -----------------------------------------------------------------------------
# Windows link libraries
# -----------------------------------------------------------------------------
target_link_libraries(maestro_unified_daemon PRIVATE
    advapi32        # SetEntriesInAclW, security descriptors
    ws2_32          # Winsock for TCP transport and HTTP metrics
    bcrypt          # HMAC-SHA256 and secure RNG
    kernel32
)

install(TARGETS maestro_unified_daemon RUNTIME DESTINATION .)
install(FILES
    maestro_unified_client.py
    maestro_unified_gpu_worker.py
    maestro_training_helpers.py
    config.json
    requirements.txt
    README.md
    DESTINATION .
)

message(STATUS "")
message(STATUS "Maestro Unified Daemon v${PROJECT_VERSION}")
message(STATUS "  Build type:    ${CMAKE_BUILD_TYPE}")
message(STATUS "  Compiler:      ${CMAKE_CXX_COMPILER}")
message(STATUS "  OpenBLAS:      ${_blas_found}")
message(STATUS "")
