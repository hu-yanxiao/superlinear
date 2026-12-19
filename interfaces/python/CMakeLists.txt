cmake_minimum_required(VERSION 3.18)
project(PySuperlinear LANGUAGES CXX)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(BLAS REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(DEFAULT_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(SUPERLINEAR_SOURCE_DIR "${DEFAULT_SOURCE}" CACHE PATH "Matching superlinear C++ source checkout")
set(SUPERLINEAR_SOURCE_REVISION "unknown" CACHE STRING "Audited source revision")
set(S "${SUPERLINEAR_SOURCE_DIR}")
set(EMBEDDED "${S}/interfaces/lammps/ML-SUS2")
if(SUPERLINEAR_SOURCE_REVISION STREQUAL "unknown")
  find_package(Git QUIET)
  if(GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${S}" rev-parse HEAD
      OUTPUT_VARIABLE DETECTED_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET RESULT_VARIABLE REVISION_STATUS)
    if(REVISION_STATUS EQUAL 0)
      set(SUPERLINEAR_SOURCE_REVISION "${DETECTED_REVISION}")
    endif()
  endif()
endif()
if(NOT EXISTS "${S}/dev_src/mtpr_adaptive_radial.cpp")
  message(FATAL_ERROR "SUPERLINEAR_SOURCE_DIR must contain the adaptive superlinear sources")
endif()
pybind11_add_module(_core MODULE NO_EXTRAS
  bindings/core.cpp
  "${EMBEDDED}/sus2_sl_model.cpp" "${EMBEDDED}/sus2_sl_kernel.cpp"
  "${EMBEDDED}/sus2_sl_adaptive.cpp" "${EMBEDDED}/sus2_sl_joint.cpp"
  "${EMBEDDED}/sus2_sl_radial.cpp" "${EMBEDDED}/sus2_sl_radial_math.cpp"
  "${S}/src/common/utils.cpp" "${S}/src/common/stdafx.cpp"
  "${S}/src/basic_potentials.cpp" "${S}/src/basic_mlip.cpp"
  "${S}/src/configuration.cpp" "${S}/src/neighborhoods.cpp"
  "${S}/src/radial_basis.cpp" "${S}/src/zbl.cpp" "${S}/src/zbl_pair.cpp"
  "${S}/dev_src/sus2_sl_azimuth.h"
  "${S}/dev_src/matvec_oper.cpp" "${S}/dev_src/mtpr.cpp"
  "${S}/dev_src/mtpr_sh.cpp" "${S}/dev_src/mtpr_pure_w.cpp"
  "${S}/dev_src/mtpr_fast_kernels.cpp"
  "${S}/dev_src/pure_w_execution.cpp" "${S}/dev_src/pure_w_basis_kernels.cpp"
  "${S}/dev_src/mtpr_adaptive_radial.cpp"
  "${S}/dev_src/mtpr_adaptive_initialization.cpp"
  "${S}/dev_src/sh_model_init.cpp")
target_include_directories(_core PRIVATE "${S}" "${S}/src" "${S}/src/common" "${S}/dev_src" "${S}/cblas" "${EMBEDDED}")
# The original Effect mixer and the gate / symmetric endpoint projections
# have separate guards. Both use the same LP64 CBLAS implementation.
target_compile_definitions(_core PRIVATE SUS2_SL_ENABLE_BATCH_BLAS SUS2_SL_CBLAS)
target_link_libraries(_core PRIVATE ${BLAS_LIBRARIES})
option(PYSUPERLINEAR_AVX2 "Use an AVX2/FMA CPU target for this installation" OFF)
if(PYSUPERLINEAR_AVX2)
  if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" OR
     NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    message(FATAL_ERROR "PYSUPERLINEAR_AVX2 requires an x86-64 GNU-compatible toolchain")
  endif()
  target_compile_options(_core PRIVATE -mavx2 -mfma -ffp-contract=off -fno-math-errno)
endif()
target_compile_definitions(_core PRIVATE MLIP_DEV _MLP_NOLOG
  SUPERLINEAR_SOURCE_REVISION="${SUPERLINEAR_SOURCE_REVISION}")
if(NOT MSVC)
  target_compile_options(_core PRIVATE -Wno-unused-parameter -Wno-sign-compare)
  # Never inherit approximate floating-point or interprocedural compilation
  # from the training executable's machine-specific build configuration.
  set_property(TARGET _core PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
endif()
install(TARGETS _core LIBRARY DESTINATION pysuperlinear)
