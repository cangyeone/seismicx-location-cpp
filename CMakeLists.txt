cmake_minimum_required(VERSION 3.20)
project(SeismicXLocation VERSION 0.1.0 LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

find_package(nlohmann_json 3.10 CONFIG REQUIRED)
find_package(PROJ CONFIG REQUIRED)
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime C/C++ distribution")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS "${ONNXRUNTIME_ROOT}" ENV ONNXRUNTIME_ROOT
  PATH_SUFFIXES include include/onnxruntime onnxruntime)
find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
  HINTS "${ONNXRUNTIME_ROOT}" ENV ONNXRUNTIME_ROOT PATH_SUFFIXES lib lib64)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR "Install ONNX Runtime or set ONNXRUNTIME_ROOT to its unpacked C/C++ distribution.")
endif()

add_library(seismicx_location SHARED src/model.cpp src/engine.cpp src/uncertainty.cpp)
add_library(SeismicX::location ALIAS seismicx_location)
set_target_properties(seismicx_location PROPERTIES EXPORT_NAME location INSTALL_RPATH_USE_LINK_PATH TRUE)
target_compile_features(seismicx_location PUBLIC cxx_std_20)
target_include_directories(seismicx_location PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_include_directories(seismicx_location SYSTEM PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(seismicx_location PUBLIC nlohmann_json::nlohmann_json
  PRIVATE PROJ::proj "${ONNXRUNTIME_LIBRARY}")
if(MSVC)
  set_target_properties(seismicx_location PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS TRUE)
  target_compile_options(seismicx_location PRIVATE /W4)
else()
  target_compile_options(seismicx_location PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(seismicx-locate src/main.cpp)
target_link_libraries(seismicx-locate PRIVATE SeismicX::location)
target_compile_definitions(seismicx-locate PRIVATE
  SEISMICX_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
  SEISMICX_INSTALL_MODELS="${CMAKE_INSTALL_FULL_DATADIR}/seismicx-location/models")
if(APPLE)
  set_target_properties(seismicx-locate PROPERTIES INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(UNIX)
  set_target_properties(seismicx-locate PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()

install(TARGETS seismicx_location seismicx-locate EXPORT SeismicXLocationTargets)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(DIRECTORY models/ DESTINATION "${CMAKE_INSTALL_DATADIR}/seismicx-location/models"
  FILES_MATCHING PATTERN "*.onnx" PATTERN "*.json")
set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/SeismicXLocation")
install(EXPORT SeismicXLocationTargets NAMESPACE SeismicX:: DESTINATION "${config_dir}")
configure_package_config_file(cmake/SeismicXLocationConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/SeismicXLocationConfig.cmake" INSTALL_DESTINATION "${config_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/SeismicXLocationConfigVersion.cmake"
  COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/SeismicXLocationConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/SeismicXLocationConfigVersion.cmake" DESTINATION "${config_dir}")

if(BUILD_TESTING)
  add_executable(seismicx_tests tests/engine_test.cpp)
  target_link_libraries(seismicx_tests PRIVATE SeismicX::location)
  add_test(NAME seismicx_integration COMMAND seismicx_tests "${CMAKE_CURRENT_SOURCE_DIR}/models")
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  get_filename_component(ort_library_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
  foreach(executable seismicx-locate seismicx_tests)
    if(TARGET "${executable}")
      target_link_options("${executable}" PRIVATE
        "LINKER:-rpath-link,${ort_library_dir}"
        "LINKER:-rpath-link,$<TARGET_FILE_DIR:PROJ::proj>")
    endif()
  endforeach()
endif()
