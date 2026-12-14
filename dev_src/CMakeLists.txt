set(SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/eam.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/matvec_oper.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/mtpr.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/mtpr_adaptive_initialization.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/mtpr_adaptive_radial.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/mtpr_sh.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/mtpr_fast_kernels.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/mtpr_trainer.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/non_linear_regression.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sh_model_init.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sw_basis.cpp
  )

target_sources(mlp PRIVATE ${SOURCES})
target_sources(libinterface PRIVATE ${SOURCES})

add_subdirectory(mlp)
