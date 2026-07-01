# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

# ---------------------------------------------------------------------------
# create the visual-place-localization library

if(BUILD_SHARED)
  set(VPL_LIBRARY_TYPE SHARED)
else()
  set(VPL_LIBRARY_TYPE STATIC)
endif()

set(VPL_BUILD_ASSETS_DIR
  "${CMAKE_SOURCE_DIR}/assets"
  CACHE PATH
  "Path to visual place localization assets used from the build tree")
set(VPL_INSTALL_RUNTIME_ASSETS_DIR
  "${CMAKE_INSTALL_PREFIX}/share/visual_place_localization/assets"
  CACHE PATH
  "Path to visual place localization assets used by installed targets")
option(VPL_INSTALL_ASSETS
  "Install visual place localization model assets"
  ON)

add_library(visual_place_recognition ${VPL_LIBRARY_TYPE}
  src/visual_place_recognition.cpp
  src/inference.cpp
  src/inference_utils.cpp
  src/bow.cpp
  src/megaloc.cpp
)

target_include_directories(visual_place_recognition
PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/visual_place_localization>
)

target_link_libraries(visual_place_recognition
PRIVATE
  faiss
  onnxruntime
)

if(USE_GPU_DATABASE)
  target_link_libraries(visual_place_recognition
    PRIVATE
      CUDA::cublas
      CUDA::cudart
  )
endif()

if(WITH_BOW)
  target_link_libraries(visual_place_recognition PRIVATE ${OpenCV_LIBS})
endif()

target_compile_definitions(visual_place_recognition
PUBLIC
  WITH_BOW=$<BOOL:${WITH_BOW}>
  $<BUILD_INTERFACE:VPL_ASSETS_DIR=\"${VPL_BUILD_ASSETS_DIR}\">
  $<INSTALL_INTERFACE:VPL_ASSETS_DIR=\"${VPL_INSTALL_RUNTIME_ASSETS_DIR}\">
)

# ---------------------------------------------------------------------------
# install the visual_place_localization library

install(
  DIRECTORY
    ${CMAKE_CURRENT_SOURCE_DIR}/include/
  DESTINATION ${CMAKE_INSTALL_PREFIX}/include/visual_place_localization/vpl)

if(VPL_INSTALL_ASSETS)
  install(
    DIRECTORY
      ${VPL_BUILD_ASSETS_DIR}/
    DESTINATION ${CMAKE_INSTALL_PREFIX}/share/visual_place_localization/assets)
endif()
