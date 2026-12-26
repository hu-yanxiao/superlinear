cmake_minimum_required(VERSION 3.25)
project(PySuperlinear LANGUAGES C CXX)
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
set(PYSUPERLINEAR_SOURCES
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
option(PYSUPERLINEAR_AVX2 "Use an AVX2/FMA CPU target for this installation" OFF)
option(PYSUPERLINEAR_CPU_DISPATCH "Build both generic and AVX2/FMA cores for one wheel" OFF)
if(PYSUPERLINEAR_AVX2 AND PYSUPERLINEAR_CPU_DISPATCH)
  message(FATAL_ERROR "Use either CPU dispatch or a fixed AVX2 target")
endif()
if(PYSUPERLINEAR_AVX2 OR PYSUPERLINEAR_CPU_DISPATCH)
  if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" OR
     NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    message(FATAL_ERROR "AVX2 builds require an x86-64 GNU-compatible toolchain")
  endif()
endif()

function(pysl_core target accelerated destination)
  pybind11_add_module(${target} MODULE NO_EXTRAS ${PYSUPERLINEAR_SOURCES})
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/bindings" "${S}" "${S}/src" "${S}/src/common" "${S}/dev_src" "${S}/cblas" "${EMBEDDED}")
  # The original Effect mixer and the gate / symmetric endpoint projections
  # have separate guards. Both use the same LP64 CBLAS implementation.
  target_compile_definitions(${target} PRIVATE SUS2_SL_ENABLE_BATCH_BLAS SUS2_SL_CBLAS
    PYSUPERLINEAR_EFFECT_EXTENSIONS MLIP_DEV _MLP_NOLOG SUPERLINEAR_SOURCE_REVISION="${SUPERLINEAR_SOURCE_REVISION}")
  target_link_libraries(${target} PRIVATE ${BLAS_LIBRARIES})
  if(accelerated)
    target_compile_options(${target} PRIVATE -mavx2 -mfma -ffp-contract=off -fno-math-errno)
    target_compile_definitions(${target} PRIVATE PYSUPERLINEAR_TARGET_AVX2)
  endif()
  if(NOT MSVC)
    target_compile_options(${target} PRIVATE -Wno-unused-parameter -Wno-sign-compare)
  endif()
  set_target_properties(${target} PROPERTIES OUTPUT_NAME "_core"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${destination}"
    INTERPROCEDURAL_OPTIMIZATION FALSE)
  install(TARGETS ${target} LIBRARY DESTINATION ${destination})
endfunction()

pysl_core(_core "${PYSUPERLINEAR_AVX2}" pysuperlinear)
if(PYSUPERLINEAR_CPU_DISPATCH)
  # The feature probe and the default module must run without AVX.
  Python_add_library(_cpu MODULE WITH_SOABI bindings/cpu.cpp)
  install(TARGETS _cpu LIBRARY DESTINATION pysuperlinear)
  pysl_core(_core_avx2 ON pysuperlinear/_avx2)
endif()

# Package phonon engines under our own namespace in every wheel.
add_subdirectory(build_support)
