# cmake/HipR9700.cmake — ROCm/HIP toolchain and gfx1201 (Radeon AI PRO R9700) build rules for `magneto`
#
# Verified against `magneto-rocm-dev:rocm10.2.0` (ROCm 10.2.0, AMD clang 24, CMake 3.28.3):
#   - Set BOTH `CMAKE_HIP_ARCHITECTURES="gfx1201"` and `GPU_TARGETS="gfx1201"` before `find_package(hip)`
#     to avoid `amdgpu-arch` warnings in CPU-only containers (no /dev/kfd).
#   - Link `hip::device` STRICTLY `PRIVATE` on `.hip` targets (linking `PUBLIC` leaks `-x hip` into GCC `.cpp` TUs).
#     `.hip` TUs compile ONLY in dedicated `*_device` static libs (see `magneto_add_device_library` in
#     CMakeLists.txt); CTest `.hip` tests are the only other targets allowed to link `hip::device`.
#   - NEVER link `roc::rocwmma` (ROCm 10.2's `rocwmma-targets.cmake` injects `-fopenmp` + bare `-lamd_smi`);
#     `<rocwmma/rocwmma.hpp>` is header-only under `${ROCM_PATH}/include` (already included via `hip::device`).
#   - Zero warnings: every `.hip` TU compiles with `-Wall -Wextra -Werror` (same policy as host `.cpp`,
#     including `-Wno-unused-parameter`).
#   - Enforce strict IEEE vs fast-math separation across every `.hip` TU (core/kernels, per-arch kernels, tests):
#       * Fast-math:   attn_prefill*.hip, *_wmma*.hip, wmma_*.hip  (prefill / large-batch WMMA)
#       * IEEE-strict: everything else (decode/verify GEMV, MoE SIMT, attn_decode, loop/kv/dflash/sampler ops,
#                      GDN recurrent, ...) AND `fitq_wmma.hip` (exact integer `v_wmma_i32_16x16x16_iu8` mainloop)
#   - `magneto_isa_audit` (see `magneto_add_isa_audit_target`) fails on any kernel with a non-zero private
#     segment, VGPR spill or SGPR spill (PRIV=0, VSP=0, SSP=0 gate).

include_guard(GLOBAL)

if(NOT DEFINED ROCM_PATH OR "${ROCM_PATH}" STREQUAL "")
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(ROCM_PATH "$ENV{ROCM_PATH}" CACHE PATH "ROCm installation root")
    else()
        set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm installation root")
    endif()
endif()

list(APPEND CMAKE_PREFIX_PATH
    "${ROCM_PATH}"
    "${ROCM_PATH}/lib/cmake"
    "${ROCM_PATH}/lib/cmake/hip"
    "${ROCM_PATH}/lib/cmake/hipblaslt"
    "/usr/local"
)

# Optional ccache for C/C++ (HIP ccache stays opt-in to avoid fatbin caching surprises)
option(MAGNETO_USE_CCACHE "Use ccache for C/C++ compilation when available" ON)
option(MAGNETO_CCACHE_HIP "Also wrap HIP compiler with ccache (experimental)" OFF)
if(MAGNETO_USE_CCACHE)
    find_program(MAGNETO_CCACHE_BIN ccache)
    if(MAGNETO_CCACHE_BIN)
        if(NOT CMAKE_C_COMPILER_LAUNCHER)
            set(CMAKE_C_COMPILER_LAUNCHER "${MAGNETO_CCACHE_BIN}")
        endif()
        if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
            set(CMAKE_CXX_COMPILER_LAUNCHER "${MAGNETO_CCACHE_BIN}")
        endif()
        if(MAGNETO_CCACHE_HIP AND NOT CMAKE_HIP_COMPILER_LAUNCHER)
            set(CMAKE_HIP_COMPILER_LAUNCHER "${MAGNETO_CCACHE_BIN}")
        endif()
        message(STATUS "Magneto ccache: ${MAGNETO_CCACHE_BIN} (HIP=${MAGNETO_CCACHE_HIP})")
    endif()
endif()

# Device-TU warning policy (mirrors the host `magneto_compile_opts` policy).
set(MAGNETO_HIP_WARNING_FLAGS "-Wall;-Wextra;-Werror;-Wno-unused-parameter;-Wno-unused-result"
    CACHE INTERNAL "Warning flags applied to every magneto .hip TU")

function(magneto_setup_rocm_targets)
    if(NOT MAGNETO_ENABLE_HIP)
        message(STATUS "Magneto HIP disabled (CPU-only configure)")
        return()
    endif()

    set(CMAKE_HIP_STANDARD 20 PARENT_SCOPE)
    set(CMAKE_HIP_STANDARD_REQUIRED ON PARENT_SCOPE)
    set(CMAKE_HIP_EXTENSIONS OFF PARENT_SCOPE)

    # Ensure GPU_TARGETS is populated BEFORE find_package(hip) so CPU-only containers skip amdgpu-arch probes.
    if(NOT DEFINED GPU_TARGETS OR "${GPU_TARGETS}" STREQUAL "")
        set(GPU_TARGETS "${CMAKE_HIP_ARCHITECTURES}" CACHE STRING "Target AMD GPU archs" FORCE)
    endif()

    # 1. HIP runtime targets (hip::host / hip::device)
    find_package(hip CONFIG QUIET PATHS
        "${ROCM_PATH}"
        "${ROCM_PATH}/lib/cmake"
        "${ROCM_PATH}/lib/cmake/hip"
    )
    if(NOT TARGET hip::host)
        find_library(_MAGNETO_AMDHIP_LIB
            NAMES amdhip64
            PATHS "${ROCM_PATH}/lib" "${ROCM_PATH}/lib64"
            REQUIRED
        )
        add_library(hip::host INTERFACE IMPORTED GLOBAL)
        target_include_directories(hip::host INTERFACE "${ROCM_PATH}/include")
        target_link_libraries(hip::host INTERFACE "${_MAGNETO_AMDHIP_LIB}")
        target_compile_definitions(hip::host INTERFACE __HIP_PLATFORM_AMD__=1)
        message(STATUS "Magneto hip::host fallback: ${_MAGNETO_AMDHIP_LIB}")
    else()
        message(STATUS "Magneto HIP package found (${hip_VERSION})")
    endif()

    if(NOT TARGET hip::device)
        add_library(hip::device INTERFACE IMPORTED GLOBAL)
        target_link_libraries(hip::device INTERFACE hip::host)
    endif()

    # 2. hipBLASLt target (magneto::hipblaslt -> roc::hipblaslt or direct ${ROCM_PATH}/lib/libhipblaslt.so)
    if(NOT TARGET magneto::hipblaslt)
        find_package(hipblaslt CONFIG QUIET PATHS
            "${ROCM_PATH}"
            "${ROCM_PATH}/lib/cmake"
            "${ROCM_PATH}/lib/cmake/hipblaslt"
        )
        add_library(magneto::hipblaslt INTERFACE IMPORTED GLOBAL)
        if(TARGET roc::hipblaslt)
            target_link_libraries(magneto::hipblaslt INTERFACE roc::hipblaslt)
            message(STATUS "Magneto hipBLASLt: roc::hipblaslt")
        else()
            find_library(_MAGNETO_HIPBLASLT_LIB
                NAMES hipblaslt
                PATHS "${ROCM_PATH}/lib" "${ROCM_PATH}/lib64"
                REQUIRED
            )
            find_path(_MAGNETO_HIPBLASLT_INC
                NAMES hipblaslt/hipblaslt.h
                PATHS "${ROCM_PATH}/include"
                REQUIRED
            )
            target_include_directories(magneto::hipblaslt INTERFACE "${_MAGNETO_HIPBLASLT_INC}")
            target_link_libraries(magneto::hipblaslt INTERFACE "${_MAGNETO_HIPBLASLT_LIB}")
            message(STATUS "Magneto hipBLASLt fallback: ${_MAGNETO_HIPBLASLT_LIB}")
        endif()
        target_compile_definitions(magneto::hipblaslt INTERFACE MAGNETO_HAS_HIPBLASLT=1)
    endif()

    # 3. Header-only rocWMMA detection (DO NOT link roc::rocwmma on ROCm 10.2!)
    find_path(MAGNETO_ROCWMMA_INC
        NAMES rocwmma/rocwmma.hpp
        PATHS "${ROCM_PATH}/include"
    )
    if(MAGNETO_ROCWMMA_INC)
        set(MAGNETO_HAS_ROCWMMA TRUE PARENT_SCOPE)
        message(STATUS "Magneto rocWMMA headers: ${MAGNETO_ROCWMMA_INC} (header-only; roc::rocwmma NOT linked)")
    else()
        set(MAGNETO_HAS_ROCWMMA FALSE PARENT_SCOPE)
        message(STATUS "Magneto rocWMMA headers: not found")
    endif()
endfunction()

# Classify `.hip` sources into fast-math (prefill/WMMA) vs IEEE-strict (rows-exact decode/verify/sampler),
# and apply the device warning policy (`-Wall -Wextra -Werror`) to every TU.
function(magneto_configure_hip_sources)
    set(_fast_list "")
    set(_strict_list "")

    foreach(_src IN LISTS ARGN)
        get_filename_component(_fname "${_src}" NAME)
        set_source_files_properties("${_src}" PROPERTIES LANGUAGE HIP)

        # Prefill FlashAttention and floating-point WMMA TUs permit controlled fast-math;
        # `fitq_wmma.hip` has an exact integer `v_wmma_i32_16x16x16_iu8` mainloop so keeping it
        # IEEE-strict gives 0-bit-diff prefill==decode parity with zero WMMA throughput penalty!
        # ALL decode/verify/MoE/router/loop/kv/dflash/sampler TUs stay strictly IEEE with contraction off.
        if(_fname MATCHES "(attn_prefill|_wmma|wmma_)" AND NOT _fname STREQUAL "fitq_wmma.hip" AND NOT _fname STREQUAL "fitq2_wmma.hip" AND NOT _fname STREQUAL "exl3_mul1_wmma.hip" AND NOT _fname STREQUAL "exl3_w4a8_wmma.hip")
            set_source_files_properties("${_src}" PROPERTIES
                COMPILE_OPTIONS "-O3;-ffast-math;-ffp-contract=fast;${MAGNETO_HIP_WARNING_FLAGS}"
                COMPILE_DEFINITIONS "MAGNETO_HIP_FAST_MATH=1;HIP_ENABLE_WARP_SYNC_BUILTINS=1"
            )
            list(APPEND _fast_list "${_fname}")
        else()
            set_source_files_properties("${_src}" PROPERTIES
                COMPILE_OPTIONS "-O3;-fno-fast-math;-ffp-contract=off;${MAGNETO_HIP_WARNING_FLAGS}"
                COMPILE_DEFINITIONS "MAGNETO_HIP_IEEE_STRICT=1;HIP_ENABLE_WARP_SYNC_BUILTINS=1"
            )
            list(APPEND _strict_list "${_fname}")
        endif()
    endforeach()

    if(_fast_list)
        message(STATUS "Magneto HIP fast-math TUs:   ${_fast_list}")
    endif()
    if(_strict_list)
        message(STATUS "Magneto HIP IEEE-strict TUs: ${_strict_list}")
    endif()
endfunction()

# Registers a `*_device` (or `.hip` test) target so `magneto_isa_audit` builds it before auditing.
function(magneto_register_device_target TARGET_NAME)
    set_property(GLOBAL APPEND PROPERTY MAGNETO_DEVICE_TARGETS "${TARGET_NAME}")
endfunction()

# `magneto_isa_audit`: dumps AMDHSA kernel metadata of every compiled `.hip` object under the build tree
# and fails on any `private_segment_fixed_size != 0`, VGPR spill or SGPR spill (or if zero kernels found).
# NOT part of `ALL` (CPU-only builds have no kernels); run explicitly: `cmake --build build -t magneto_isa_audit`.
function(magneto_add_isa_audit_target)
    set(_script "${CMAKE_CURRENT_SOURCE_DIR}/tools/isa_audit.py")
    find_program(MAGNETO_PYTHON3 NAMES python3)
    if(MAGNETO_PYTHON3)
        set(_py "${MAGNETO_PYTHON3}")
    else()
        set(_py "python3")
    endif()

    add_custom_target(magneto_isa_audit
        COMMAND "${_py}" "${_script}" "${CMAKE_BINARY_DIR}"
                --rocm-path "${ROCM_PATH}" --offload-arch gfx1201
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
        COMMENT "magneto ISA audit: PRIV=0, VSP=0, SSP=0 across all gfx1201 kernels"
        VERBATIM
    )

    get_property(_dev_targets GLOBAL PROPERTY MAGNETO_DEVICE_TARGETS)
    if(_dev_targets)
        add_dependencies(magneto_isa_audit ${_dev_targets})
    endif()
endfunction()
