# brewpy: pybind11 bindings generated from BREW's @mex and @python annotations.
#
#   cmake -S . -B build -DBREW_TARGET=desktop && cmake --build build
#
# Builds _brewpy<ext> and copies it next to brewpy/__init__.py so `import brewpy` works.
cmake_minimum_required(VERSION 3.20)
project(brewpy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# BREW's static library are linked into the shared _brewpy module, so it must be PIC.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BREW_TARGET "desktop" CACHE STRING "brew build target (desktop needed for sampling/clustering)")
# Python verification uses BREW's estimators and samplers, while figures are
# rendered by matplotlib.  Excluding BREW's C++ plotting layer keeps this
# binding smaller and avoids linking an unrelated desktop plotting target.
set(BREW_ENABLE_PLOTTING OFF CACHE BOOL "" FORCE)
set(BREW_BUILD_TESTS OFF CACHE BOOL "Build BREW tests with the Python bindings")
set(BREW_BUILD_EXAMPLES OFF CACHE BOOL "Build BREW examples with the Python bindings")

# the BREW static library
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/brew/CMakeLists.txt")
  message(FATAL_ERROR "BREW source is missing. Initialize the brew submodule before building: git submodule update --init --recursive")
endif()
set(BREW_PREBUILT_LIBRARY "" CACHE FILEPATH "Optional compiled BREW archive (Docker base image)")
if(BREW_PREBUILT_LIBRARY)
  find_package(Eigen3 3.4 REQUIRED NO_MODULE)
  add_library(brew STATIC IMPORTED)
  set_target_properties(brew PROPERTIES
    IMPORTED_LOCATION "${BREW_PREBUILT_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/brew/include"
    INTERFACE_LINK_LIBRARIES Eigen3::Eigen)
else()
  add_subdirectory(brew)
endif()

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

# Regenerate bindings when the native annotations or generator change.
set(GEN_DIR ${CMAKE_CURRENT_SOURCE_DIR}/generator_files)
set(GENERATED ${CMAKE_CURRENT_BINARY_DIR}/bindings_generated.cpp)
file(GLOB_RECURSE BREW_HEADERS CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/brew/include/brew/*.hpp)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${GEN_DIR}/generate_pybind.py ${GEN_DIR}/pybind_static.cpp.in ${BREW_HEADERS})
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${GEN_DIR}/generate_pybind.py
          --brew ${CMAKE_CURRENT_SOURCE_DIR}/brew --out ${GENERATED} --split
  COMMAND_ERROR_IS_FATAL ANY)
file(GLOB GENERATED_SOURCES ${CMAKE_CURRENT_BINARY_DIR}/bindings_*.cpp)
add_custom_command(
  OUTPUT ${GENERATED_SOURCES} ${CMAKE_CURRENT_BINARY_DIR}/bindings_common.hpp
         ${CMAKE_CURRENT_BINARY_DIR}/configuration_types.hpp
  COMMAND ${Python3_EXECUTABLE} ${GEN_DIR}/generate_pybind.py
          --brew ${CMAKE_CURRENT_SOURCE_DIR}/brew --out ${GENERATED} --split
  DEPENDS ${GEN_DIR}/generate_pybind.py ${GEN_DIR}/pybind_static.cpp.in ${BREW_HEADERS}
  COMMENT "Generating brewpy bindings from BREW header annotations"
  VERBATIM)

pybind11_add_module(_brewpy NO_EXTRAS ${GENERATED_SOURCES} src/configuration.cpp)
target_include_directories(_brewpy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/brew/include ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(_brewpy PRIVATE brew)

# drop the built module into the python package so `import brewpy` resolves with no install
add_custom_command(TARGET _brewpy POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:_brewpy> ${CMAKE_CURRENT_SOURCE_DIR}/brewpy/$<TARGET_FILE_NAME:_brewpy>
  COMMENT "Copying _brewpy into brewpy/")
