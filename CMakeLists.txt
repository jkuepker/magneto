cmake_minimum_required(VERSION 3.25)

# =============================================================================
# magneto — multi-architecture C++20 + ROCm/HIP inference engine (gfx1201 / R9700)
# Target graph: docs/plans/2026-12-04-architecture.md §2.2
#
#   magneto_core_hip                  core/hip/*.cpp            (hip::host + magneto::hipblaslt PRIVATE)
#   magneto_kernels_common_device     core/kernels/*.hip        (hip::host + hip::device + hipblaslt PRIVATE)
#   magneto_kernels_common            core/kernels/*.cpp        (core_hip PUBLIC, *_device PRIVATE)
#   magneto_core_cache                core/cache/*.cpp
#   magneto_core_tokenizer            core/tokenizer/*.cpp      (simdjson)
#   magneto_core_runtime              core/runtime{,/formats}/*.cpp
#   magneto_model_<arch>_device       models/<arch>/kernels/*.hip
#   magneto_model_<arch>              models/<arch>/src/*.cpp   (core_runtime PUBLIC, *_device PRIVATE)
#   magneto_server                    core/server/*.cpp         (llhttp, fmt, simdjson)
#   magneto-serve / magneto-bench     apps/*.cpp                (+ every model module, explicit registration)
#
# Every target is created only when its sources exist, so configure succeeds at any migration stage.
# Rules: `core/` never links or includes `models/`; a model module never links another model module.
# =============================================================================

# Default ROCm root & gfx1201 architecture BEFORE project() and find_package(hip)
# (both CMAKE_HIP_ARCHITECTURES and GPU_TARGETS prevent amdgpu-arch warnings in CPU-only containers).
if(NOT DEFINED ROCM_PATH OR "${ROCM_PATH}" STREQUAL "")
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(ROCM_PATH "$ENV{ROCM_PATH}" CACHE PATH "ROCm installation root")
    else()
        set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm installation root")
    endif()
endif()

if(EXISTS "${ROCM_PATH}/include/hip/hip_runtime.h")
    set(_MAGNETO_DEFAULT_HIP ON)
else()
    set(_MAGNETO_DEFAULT_HIP OFF)
endif()

option(MAGNETO_ENABLE_HIP "Enable ROCm/HIP device compilation targeting gfx1201" ${_MAGNETO_DEFAULT_HIP})
option(MAGNETO_BUILD_TESTS "Build CTest unit & GPU test targets" ON)
set(MAGNETO_MODEL_ARCHS "inkling2;qwen4;nemochonk;muse_glimmer" CACHE STRING "Model modules under models/<arch>/ to build")

if(MAGNETO_ENABLE_HIP)
    set(CMAKE_HIP_PLATFORM "amd" CACHE STRING "HIP platform")
    set(CMAKE_HIP_ARCHITECTURES "gfx1201" CACHE STRING "Target AMD RDNA 4 GPU architecture")
    set(GPU_TARGETS "gfx1201" CACHE STRING "ROCm GPU targets")
    if(NOT CMAKE_HIP_COMPILER AND EXISTS "${ROCM_PATH}/llvm/bin/clang++")
        set(CMAKE_HIP_COMPILER "${ROCM_PATH}/llvm/bin/clang++" CACHE FILEPATH "AMD ROCm clang++ HIP compiler")
    endif()
endif()

project(magneto VERSION 0.1.0 LANGUAGES C CXX)

if(MAGNETO_ENABLE_HIP)
    enable_language(HIP)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(HipR9700)
include(CTest)

find_package(Threads REQUIRED)
find_package(PkgConfig QUIET)

magneto_setup_rocm_targets()

# -----------------------------------------------------------------------------
# Common host compiler flags: zero-warning policy (-Wall -Wextra -Werror) on every host C/C++ TU.
# Device `.hip` TUs get the same policy via `magneto_configure_hip_sources()` (cmake/HipR9700.cmake).
# -----------------------------------------------------------------------------
add_library(magneto_compile_opts INTERFACE)
target_compile_options(magneto_compile_opts INTERFACE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror;-Wno-unused-parameter;-fno-omit-frame-pointer>"
    "$<$<COMPILE_LANGUAGE:C>:-Wall;-Wextra;-Werror;-Wno-unused-parameter>"
    "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-O3>"
)

# Public frozen header interface (pure C++20, zero HIP header leakage)
add_library(magneto_headers INTERFACE)
target_include_directories(magneto_headers INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(magneto_headers INTERFACE
    magneto_compile_opts
    armature::headers
    Threads::Threads
)
if(MAGNETO_ENABLE_HIP)
    target_compile_definitions(magneto_headers INTERFACE MAGNETO_ENABLE_HIP=1)
endif()

# -----------------------------------------------------------------------------
# Third-Party C/C++ Dependencies (simdjson, fmt, llhttp)
# Multi-strategy discovery: CMake Config -> pkg-config -> /usr/local & system paths.
# Matches `magneto-rocm-dev:rocm10.2.0` (`simdjson 4.6.11`, `llhttp 9.4.3`, `fmt 9.1.0`).
# -----------------------------------------------------------------------------
function(_magneto_find_dep ALIAS_NAME DEF_NAME PKG_NAME PC_NAME HEADER LIB_NAME)
    if(TARGET magneto::${ALIAS_NAME})
        return()
    endif()

    set(_cfg_targets ${ARGN})
    find_package(${PKG_NAME} CONFIG QUIET PATHS /usr/local /usr)
    foreach(_ct IN LISTS _cfg_targets)
        if(TARGET ${_ct})
            add_library(magneto::${ALIAS_NAME} INTERFACE IMPORTED GLOBAL)
            target_link_libraries(magneto::${ALIAS_NAME} INTERFACE ${_ct})
            target_compile_definitions(magneto::${ALIAS_NAME} INTERFACE MAGNETO_HAS_${DEF_NAME}=1)
            message(STATUS "Magneto dep ${ALIAS_NAME}: CMake target ${_ct}")
            return()
        endif()
    endforeach()

    if(PkgConfig_FOUND)
        pkg_check_modules(_MAGNETO_PC_${DEF_NAME} QUIET IMPORTED_TARGET ${PC_NAME})
        if(TARGET PkgConfig::_MAGNETO_PC_${DEF_NAME})
            add_library(magneto::${ALIAS_NAME} INTERFACE IMPORTED GLOBAL)
            target_link_libraries(magneto::${ALIAS_NAME} INTERFACE PkgConfig::_MAGNETO_PC_${DEF_NAME})
            target_compile_definitions(magneto::${ALIAS_NAME} INTERFACE MAGNETO_HAS_${DEF_NAME}=1)
            message(STATUS "Magneto dep ${ALIAS_NAME}: pkg-config (${PC_NAME})")
            return()
        endif()
    endif()

    find_path(_MAGNETO_INC_${DEF_NAME}
        NAMES ${HEADER}
        PATHS /usr/local/include /usr/include /opt/homebrew/opt/${PKG_NAME}/include
    )
    find_library(_MAGNETO_LIB_${DEF_NAME}
        NAMES ${LIB_NAME}
        PATHS /usr/local/lib /usr/local/lib64 /usr/lib/x86_64-linux-gnu /usr/lib /opt/homebrew/opt/${PKG_NAME}/lib
    )
    if(_MAGNETO_INC_${DEF_NAME} AND _MAGNETO_LIB_${DEF_NAME})
        add_library(magneto::${ALIAS_NAME} INTERFACE IMPORTED GLOBAL)
        target_include_directories(magneto::${ALIAS_NAME} INTERFACE "${_MAGNETO_INC_${DEF_NAME}}")
        target_link_libraries(magneto::${ALIAS_NAME} INTERFACE "${_MAGNETO_LIB_${DEF_NAME}}")
        target_compile_definitions(magneto::${ALIAS_NAME} INTERFACE MAGNETO_HAS_${DEF_NAME}=1)
        message(STATUS "Magneto dep ${ALIAS_NAME}: ${_MAGNETO_LIB_${DEF_NAME}} (${_MAGNETO_INC_${DEF_NAME}})")
    else()
        message(STATUS "Magneto dep ${ALIAS_NAME}: NOT FOUND (optional until module populated)")
    endif()
endfunction()

_magneto_find_dep(simdjson SIMDJSON simdjson simdjson  simdjson.h simdjson simdjson::simdjson simdjson::simdjson_static)
_magneto_find_dep(fmt      FMT      fmt      fmt       fmt/core.h fmt      fmt::fmt)
_magneto_find_dep(llhttp   LLHTTP   llhttp   libllhttp llhttp.h   llhttp   llhttp::llhttp_shared llhttp::llhttp llhttp::llhttp_static)

# -----------------------------------------------------------------------------
# Armature (pinned git submodule `third_party/armature`): shared pure-C++20 CPU serving runtime
# (tokenizer / chat templates / stream parsers / JSON grammar, BLAKE3 + suffix automaton + adaptive spec,
# HTTP/SSE + OpenAI API + Prometheus). Builds 100% offline inside `magneto-rocm-dev:rocm10.2.0`:
#   - simdjson / llhttp / fmt are bridged from the `magneto::*` targets above (no FetchContent, no network),
#   - armature is a plain C++20 CXX project: no HIP flags/includes leak into it (every HIP flag in magneto is
#     target-scoped to `hip::host` / `hip::device`, never directory-scoped).
# -----------------------------------------------------------------------------
foreach(_pair IN ITEMS "SIMDJSON;simdjson" "LLHTTP;llhttp" "FMT;fmt")
    list(GET _pair 0 _arm_name)
    list(GET _pair 1 _mag_name)
    if(NOT TARGET armature::${_arm_name})
        if(NOT TARGET magneto::${_mag_name})
            message(FATAL_ERROR "armature requires ${_mag_name} (magneto::${_mag_name} not found; "
                                "FetchContent is disabled for offline builds)")
        endif()
        add_library(armature::${_arm_name} INTERFACE IMPORTED GLOBAL)
        target_link_libraries(armature::${_arm_name} INTERFACE magneto::${_mag_name})
        target_compile_definitions(armature::${_arm_name} INTERFACE ARMATURE_HAS_${_arm_name}=1)
    endif()
endforeach()
set(ARMATURE_ALLOW_FETCHCONTENT OFF CACHE BOOL "magneto builds armature fully offline" FORCE)
set(ARMATURE_BUILD_TESTS        OFF CACHE BOOL "magneto runs its own ctest suite"       FORCE)
set(ARMATURE_BUILD_EXAMPLES     OFF CACHE BOOL "magneto does not build armature examples" FORCE)
set(ARMATURE_WERROR             ON  CACHE BOOL "armature TUs build with -Wall -Wextra -Werror" FORCE)
set(_armature_default_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/armature")
if(NOT EXISTS "${_armature_default_dir}/include/armature/hash.hpp")
    foreach(_cand IN ITEMS
        "${CMAKE_CURRENT_SOURCE_DIR}/../armature"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../armature")
        if(EXISTS "${_cand}/include/armature/hash.hpp")
            get_filename_component(_armature_default_dir "${_cand}" REALPATH)
            break()
        endif()
    endforeach()
endif()
set(ARMATURE_SOURCE_DIR "${_armature_default_dir}" CACHE PATH "Path to armature source tree")
add_subdirectory("${ARMATURE_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/armature")
foreach(_t IN ITEMS headers tokenizer cache runtime server format)
    if(NOT TARGET armature::${_t})
        message(FATAL_ERROR "third_party/armature did not define armature::${_t} (submodule not checked out?)")
    endif()
endforeach()

# -----------------------------------------------------------------------------
# Module helpers
# IMPORTANT: `.hip` TUs compile ONLY in `*_device` static libs which link `hip::device` PRIVATE, so
# `-x hip --offload-arch=gfx1201` (an INTERFACE option of hip::device) never reaches GCC `.cpp` TUs.
# Every dependency is guarded with `if(TARGET ...)`: an unknown name in target_link_libraries would
# silently become `-l<name>`.
# -----------------------------------------------------------------------------

# Appends to OUT_VAR every existing target among ARGN.
function(_magneto_existing_targets OUT_VAR)
    set(_out "")
    foreach(_t IN LISTS ARGN)
        if(TARGET ${_t})
            list(APPEND _out ${_t})
        endif()
    endforeach()
    set(${OUT_VAR} "${_out}" PARENT_SCOPE)
endfunction()

# magneto_add_device_library(<target> <src_dir> [PRIVATE_INCLUDES dirs...])
#   `.hip` sources in <src_dir> -> STATIC lib (hip::host hip::device magneto::hipblaslt PRIVATE).
function(magneto_add_device_library TARGET_NAME SRC_DIR)
    cmake_parse_arguments(ARG "" "" "PRIVATE_INCLUDES" ${ARGN})
    if(NOT MAGNETO_ENABLE_HIP)
        return()
    endif()
    file(GLOB _hip_srcs CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_DIR}/*.hip")
    if(NOT _hip_srcs)
        return()
    endif()

    magneto_configure_hip_sources(${_hip_srcs})
    add_library(${TARGET_NAME} STATIC ${_hip_srcs})
    target_include_directories(${TARGET_NAME} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_DIR}"
        ${ARG_PRIVATE_INCLUDES}
    )
    target_link_libraries(${TARGET_NAME} PUBLIC magneto_headers)
    target_link_libraries(${TARGET_NAME} PRIVATE hip::host hip::device magneto::hipblaslt)
    if(MAGNETO_HAS_ROCWMMA)
        target_compile_definitions(${TARGET_NAME} PRIVATE MAGNETO_HAS_ROCWMMA=1)
    endif()
    magneto_register_device_target(${TARGET_NAME})
endfunction()

# magneto_add_host_library(<target>
#     SOURCE_DIRS dirs...          # *.cpp / *.c (GCC host TUs)
#     [DEVICE_LIB <device target>] # linked PRIVATE (or forwarded by an INTERFACE lib if no .cpp yet)
#     [PUBLIC_DEPS ...] [PRIVATE_DEPS ...] [PUBLIC_INCLUDES ...] [PRIVATE_INCLUDES ...])
function(magneto_add_host_library TARGET_NAME)
    cmake_parse_arguments(ARG "" "DEVICE_LIB"
        "SOURCE_DIRS;PUBLIC_DEPS;PRIVATE_DEPS;PUBLIC_INCLUDES;PRIVATE_INCLUDES" ${ARGN})

    set(_srcs "")
    foreach(_d IN LISTS ARG_SOURCE_DIRS)
        file(GLOB _g CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/${_d}/*.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/${_d}/*.c"
        )
        list(APPEND _srcs ${_g})
    endforeach()

    _magneto_existing_targets(_pub ${ARG_PUBLIC_DEPS})
    _magneto_existing_targets(_priv ${ARG_PRIVATE_DEPS})
    set(_dev "")
    if(ARG_DEVICE_LIB)
        if(TARGET "${ARG_DEVICE_LIB}")
            set(_dev "${ARG_DEVICE_LIB}")
        endif()
    endif()

    if(_srcs)
        add_library(${TARGET_NAME} STATIC ${_srcs})
        target_link_libraries(${TARGET_NAME} PUBLIC magneto_headers ${_pub})
        if(_priv)
            target_link_libraries(${TARGET_NAME} PRIVATE ${_priv})
        endif()
        if(_dev)
            target_link_libraries(${TARGET_NAME} PRIVATE ${_dev})
        endif()
        if(ARG_PUBLIC_INCLUDES)
            target_include_directories(${TARGET_NAME} PUBLIC ${ARG_PUBLIC_INCLUDES})
        endif()
        if(ARG_PRIVATE_INCLUDES)
            target_include_directories(${TARGET_NAME} PRIVATE ${ARG_PRIVATE_INCLUDES})
        endif()
    elseif(_dev)
        # No host wrappers yet: forward to the device lib (as the predecessor's magneto_kernels did).
        add_library(${TARGET_NAME} INTERFACE)
        target_link_libraries(${TARGET_NAME} INTERFACE magneto_headers ${_dev} ${_pub})
        if(ARG_PUBLIC_INCLUDES)
            target_include_directories(${TARGET_NAME} INTERFACE ${ARG_PUBLIC_INCLUDES})
        endif()
    else()
        return()
    endif()
    message(STATUS "Magneto module: ${TARGET_NAME}")
endfunction()

set(_core "${CMAKE_CURRENT_SOURCE_DIR}/core")
set(_models "${CMAKE_CURRENT_SOURCE_DIR}/models")

# -----------------------------------------------------------------------------
# core/hip -> magneto_core_hip (Discrete-VRAM HAL, streams, graphs, P2P, hipBLASLt)
# hip::host & magneto::hipblaslt PRIVATE so ROCm headers never leak into host consumers.
# -----------------------------------------------------------------------------
magneto_add_host_library(magneto_core_hip
    SOURCE_DIRS core/hip
    PRIVATE_DEPS hip::host magneto::hipblaslt
    PRIVATE_INCLUDES "${_core}/hip"
)

# -----------------------------------------------------------------------------
# core/kernels -> magneto_kernels_common_device (.hip) + magneto_kernels_common (.cpp host wrappers)
# -----------------------------------------------------------------------------
magneto_add_device_library(magneto_kernels_common_device core/kernels)
# HIP-off (host C++20) builds only: abort-on-call stand-ins so CPU tests and apps still link.
set(_stub_dirs "")
if(NOT MAGNETO_ENABLE_HIP)
    set(_stub_dirs core/kernels/host_stubs)
endif()
magneto_add_host_library(magneto_kernels_common
    SOURCE_DIRS core/kernels ${_stub_dirs}
    DEVICE_LIB magneto_kernels_common_device
    PUBLIC_DEPS magneto_core_hip
    PRIVATE_INCLUDES "${_core}/kernels"
)

# -----------------------------------------------------------------------------
# core/cache -> magneto_core_cache (IStatePool, ring snapshots, RadixTree/SsdStore adapters over armature::cache, blake3)
# -----------------------------------------------------------------------------
magneto_add_host_library(magneto_core_cache
    SOURCE_DIRS core/cache
    PUBLIC_DEPS magneto_core_hip magneto_kernels_common armature::cache
    PRIVATE_INCLUDES "${_core}/cache"
)

# -----------------------------------------------------------------------------
# core/tokenizer -> magneto_core_tokenizer (tiktoken / HF BPE, chat encoder base, parsers, grammar)
# -----------------------------------------------------------------------------
magneto_add_host_library(magneto_core_tokenizer
    SOURCE_DIRS core/tokenizer
    PUBLIC_DEPS armature::tokenizer magneto::simdjson
    PRIVATE_INCLUDES "${_core}/tokenizer"
)

# -----------------------------------------------------------------------------
# core/runtime -> magneto_core_runtime (registry + probe, formats/{dynamo,fitq,safetensors}, scheduler,
# spec drivers, suffix automaton, Mode B sampler host, engine, DP router)
# -----------------------------------------------------------------------------
magneto_add_host_library(magneto_core_runtime
    SOURCE_DIRS core/runtime core/runtime/formats
    PUBLIC_DEPS magneto_core_cache magneto_core_tokenizer magneto_kernels_common magneto_core_hip magneto::simdjson
                armature::cache armature::runtime armature::format
    PRIVATE_INCLUDES "${_core}/runtime"
)

# -----------------------------------------------------------------------------
# models/<arch> -> magneto_model_<arch>_device (.hip) + magneto_model_<arch> (.cpp)
# Each model sees core/kernels (shared device helpers) + its own include/kernels/src dirs;
# its public include dir (`models/<arch>/include`) is the only thing exported to apps/tests.
# -----------------------------------------------------------------------------
set(MAGNETO_MODEL_TARGETS "")
foreach(_arch IN LISTS MAGNETO_MODEL_ARCHS)
    if(NOT IS_DIRECTORY "${_models}/${_arch}")
        continue()
    endif()
    set(_mdir "${_models}/${_arch}")
    set(_pub_inc "")
    if(IS_DIRECTORY "${_mdir}/include")
        set(_pub_inc "${_mdir}/include")
    endif()

    magneto_add_device_library(magneto_model_${_arch}_device models/${_arch}/kernels
        PRIVATE_INCLUDES "${_core}/kernels" "${_mdir}/include" "${_mdir}/kernels"
    )
    set(_stub_dirs "")
    if(NOT MAGNETO_ENABLE_HIP AND IS_DIRECTORY "${_mdir}/host_stubs")
        set(_stub_dirs models/${_arch}/host_stubs)
    endif()
    magneto_add_host_library(magneto_model_${_arch}
        SOURCE_DIRS models/${_arch}/src ${_stub_dirs}
        DEVICE_LIB magneto_model_${_arch}_device
        PUBLIC_DEPS magneto_core_runtime
        PUBLIC_INCLUDES ${_pub_inc}
        PRIVATE_INCLUDES "${_core}/kernels" "${_core}/cache" "${_mdir}/kernels" "${_mdir}/src"
    )
    if(TARGET magneto_model_${_arch})
        list(APPEND MAGNETO_MODEL_TARGETS magneto_model_${_arch})
    endif()
endforeach()

# -----------------------------------------------------------------------------
# core/server -> magneto_server (epoll + eventfd HTTP/SSE, OpenAI API, Prometheus /metrics)
# -----------------------------------------------------------------------------
magneto_add_host_library(magneto_server
    SOURCE_DIRS core/server
    PUBLIC_DEPS magneto_core_runtime magneto_core_tokenizer magneto_core_cache magneto_core_hip
                armature::server armature::cache magneto::llhttp magneto::fmt magneto::simdjson
    PRIVATE_INCLUDES "${_core}/server"
)

# -----------------------------------------------------------------------------
# Executables (`magneto-serve`, `magneto-bench`): explicit model registration, link every model module.
# -----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/magneto-serve.cpp")
    if(TARGET magneto_server)
        add_executable(magneto-serve apps/magneto-serve.cpp)
        target_link_libraries(magneto-serve PRIVATE magneto_server ${MAGNETO_MODEL_TARGETS})
    else()
        message(STATUS "Magneto: apps/magneto-serve.cpp present but magneto_server has no sources yet; skipping")
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/magneto-bench.cpp")
    if(TARGET magneto_core_runtime)
        _magneto_existing_targets(_bench_extra magneto_server magneto::fmt)
        add_executable(magneto-bench apps/magneto-bench.cpp)
        target_link_libraries(magneto-bench PRIVATE magneto_core_runtime ${MAGNETO_MODEL_TARGETS} ${_bench_extra})
        target_include_directories(magneto-bench PRIVATE "${_core}/kernels" "${_models}/qwen4/kernels" "${_models}/qwen4/src"
                                                         "${_models}/nemochonk/kernels" "${_models}/nemochonk/src")
    else()
        message(STATUS "Magneto: apps/magneto-bench.cpp present but magneto_core_runtime has no sources yet; skipping")
    endif()
endif()

# -----------------------------------------------------------------------------
# CTest suites
#   core/<mod>/tests/test_*.{cpp,hip}   -> target core_<mod>_<name>   (core libs only)
#   models/<arch>/tests/test_*.{cpp,hip} -> target <arch>_<name>      (core libs + magneto_model_<arch>)
#   tests/test_*.{cpp,hip}              -> target <name>              (everything; cross-module integration)
# Labels: `gpu` if the file name matches the GPU pattern or is `.hip`, else `cpu` (`ctest -L cpu` must
# pass without /dev/kfd); plus a scope label (`core` | `model` | `integration`) and the module / arch
# name (e.g. `cache`, `inkling2`), so `ctest -L inkling2` or `ctest -L cpu -L core` select subsets.
# -----------------------------------------------------------------------------
set(MAGNETO_GPU_TEST_REGEX "(hip|kernel|gpu|model_forward|dflash|sampler|kv_pool|vram|weights_vram)")

set(_MAGNETO_CORE_TEST_LIBS
    magneto_server magneto_core_runtime magneto_core_tokenizer magneto_core_cache
    magneto_kernels_common magneto_core_hip
    magneto::simdjson magneto::llhttp magneto::fmt
)

function(_magneto_add_test SRC TARGET_NAME SCOPE_LABEL MODULE_LABEL)
    cmake_parse_arguments(ARG "" "" "LIBS;INCLUDES" ${ARGN})
    get_filename_component(_base "${SRC}" NAME_WE)
    set(_is_hip FALSE)
    if(SRC MATCHES "\\.hip$")
        set(_is_hip TRUE)
        if(NOT MAGNETO_ENABLE_HIP)
            return()
        endif()
        magneto_configure_hip_sources("${SRC}")
    endif()

    # GPU tests need the device kernels; a HIP-off build does not produce them.
    if(NOT MAGNETO_ENABLE_HIP AND _base MATCHES "${MAGNETO_GPU_TEST_REGEX}")
        return()
    endif()

    add_executable(${TARGET_NAME} "${SRC}")
    target_link_libraries(${TARGET_NAME} PRIVATE magneto_headers)
    _magneto_existing_targets(_libs ${ARG_LIBS})
    if(_libs)
        target_link_libraries(${TARGET_NAME} PRIVATE ${_libs})
    endif()
    if(ARG_INCLUDES)
        target_include_directories(${TARGET_NAME} PRIVATE ${ARG_INCLUDES})
    endif()
    if(MAGNETO_ENABLE_HIP)
        target_link_libraries(${TARGET_NAME} PRIVATE hip::host magneto::hipblaslt)
        if(_is_hip)
            target_link_libraries(${TARGET_NAME} PRIVATE hip::device)
            magneto_register_device_target(${TARGET_NAME})
        endif()
    endif()

    add_test(NAME ${TARGET_NAME} COMMAND ${TARGET_NAME})
    # Classify on the FILE basename (never on the module-prefixed target name).
    if(_base MATCHES "${MAGNETO_GPU_TEST_REGEX}" OR _is_hip)
        set(_kind gpu)
    else()
        set(_kind cpu)
    endif()
    set_tests_properties(${TARGET_NAME} PROPERTIES
        LABELS "${_kind};${SCOPE_LABEL};${MODULE_LABEL}"
        ENVIRONMENT "MAGNETO_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
    )
endfunction()

function(_magneto_glob_tests OUT_VAR DIR)
    file(GLOB _t CONFIGURE_DEPENDS "${DIR}/test_*.cpp")
    if(MAGNETO_ENABLE_HIP)
        file(GLOB _th CONFIGURE_DEPENDS "${DIR}/test_*.hip")
        list(APPEND _t ${_th})
    endif()
    set(${OUT_VAR} "${_t}" PARENT_SCOPE)
endfunction()

if(MAGNETO_BUILD_TESTS)
    # core/<mod>/tests
    file(GLOB _core_mod_dirs LIST_DIRECTORIES true "${_core}/*")
    foreach(_mdir IN LISTS _core_mod_dirs)
        if(NOT IS_DIRECTORY "${_mdir}/tests")
            continue()
        endif()
        get_filename_component(_mod "${_mdir}" NAME)
        _magneto_glob_tests(_tests "${_mdir}/tests")
        foreach(_ts IN LISTS _tests)
            get_filename_component(_tname "${_ts}" NAME_WE)
            _magneto_add_test("${_ts}" core_${_mod}_${_tname} core ${_mod}
                LIBS ${_MAGNETO_CORE_TEST_LIBS}
                INCLUDES "${_mdir}" "${_core}/kernels"
            )
        endforeach()
    endforeach()

    # models/<arch>/tests
    foreach(_arch IN LISTS MAGNETO_MODEL_ARCHS)
        set(_mdir "${_models}/${_arch}")
        if(NOT IS_DIRECTORY "${_mdir}/tests")
            continue()
        endif()
        _magneto_glob_tests(_tests "${_mdir}/tests")
        foreach(_ts IN LISTS _tests)
            get_filename_component(_tname "${_ts}" NAME_WE)
            _magneto_add_test("${_ts}" ${_arch}_${_tname} model ${_arch}
                LIBS magneto_model_${_arch} ${_MAGNETO_CORE_TEST_LIBS}
                INCLUDES "${_mdir}/include" "${_mdir}/src" "${_mdir}/kernels" "${_core}/kernels"
            )
        endforeach()
    endforeach()

    # tests/ (cross-module integration: server contract, engine e2e)
    _magneto_glob_tests(_tests "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    foreach(_ts IN LISTS _tests)
        get_filename_component(_tname "${_ts}" NAME_WE)
        _magneto_add_test("${_ts}" ${_tname} integration integration
            LIBS ${MAGNETO_MODEL_TARGETS} ${_MAGNETO_CORE_TEST_LIBS}
        )
    endforeach()
endif()

# -----------------------------------------------------------------------------
# ISA audit (PRIV=0, VSP=0, SSP=0 across 100% of compiled gfx1201 kernels). Not part of ALL.
#   cmake --build build --target magneto_isa_audit
# -----------------------------------------------------------------------------
magneto_add_isa_audit_target()
