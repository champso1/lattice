cmake_minimum_required(VERSION 4.0)
project(lattice)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(lattice)
target_sources(lattice PRIVATE lattice.cpp)
target_sources(lattice PUBLIC
  FILE_SET lattice_headers
  TYPE HEADERS
  BASE_DIRS ${PROJECT_SOURCE_DIR}
  FILES lattice.hpp gnuplot.hpp)

set(LATTICE_EXTRA_COMPILE_FLAGS "" CACHE STRING "Extra compile flags (semicolon separated)")
option(LATTICE_MARCHNATIVE "Use -march=native" OFF)
if (LATTICE_MARCHNATIVE)
  list(APPEND LATTICE_EXTRA_COMPILE_FLAGS -march=native)
endif()
message(STATUS "lattice: using extra compile flags: ${LATTICE_EXTRA_COMPILE_FLAGS}")


if (UNIX)
  target_compile_options(lattice PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_options(lattice PUBLIC ${LATTICE_EXTRA_COMPILE_FLAGS})
else()
  target_compile_options(lattice PRIVATE /W4)
endif()

find_package(GSL REQUIRED)
target_include_directories(lattice PUBLIC ${GSL_INCLUDE_DIRS})
target_link_libraries(lattice PUBLIC ${GSL_LIBRARIES})

if (UNIX)
  find_package(TBB REQUIRED)
  target_link_libraries(lattice PUBLIC TBB::tbb)
endif()

# this shit just doesn't work as a library on windows
# installs fine on linux or from package manager
# windows I'm just handling manually
if (UNIX)
  find_package(Eigen3 REQUIRED)
  target_link_libraries(lattice PUBLIC Eigen3::Eigen)
else()
  target_include_directories(lattice PUBLIC ${PROJECT_SOURCE_DIR}/../eigen)
endif()

add_executable(main main.cpp)
target_link_libraries(main PRIVATE lattice)
target_include_directories(main PRIVATE ${PROJECT_SOURCE_DIR})

find_package(candia REQUIRED)
add_executable(shape-function shape-function.cpp)
target_link_libraries(shape-function PRIVATE lattice candia::candia)
target_include_directories(shape-function PRIVATE ${PROJECT_SOURCE_DIR})

find_package(Matplot++)
if (Matplot++_FOUND)
  message(STATUS "found matplot++")
  target_link_libraries(main PRIVATE Matplot++::matplot)
endif()

function(lattice_copy_to_build_dir base)
  foreach(file IN LISTS ARGN)
    file(RELATIVE_PATH relative_path ${base} ${file})
    configure_file(${file} ${CMAKE_CURRENT_BINARY_DIR}/${relative_path} COPYONLY)
  endforeach()
endfunction()
file(GLOB resources CONFIGURE_DEPENDS ./*.gplt)
lattice_copy_to_build_dir(${CMAKE_CURRENT_SOURCE_DIR} ${resources})


option(LATTICE_BUILD_NOTES "Build notes document with latex" OFF)
if (LATTICE_BUILD_NOTES)
  include(UseLATEX.cmake)
  find_package(LATEX COMPONENTS PDFLATEX)

  add_latex_document(notes.tex
	IMAGE_DIRS gfx/
	TARGET_NAME notes)
  set_property(TARGET notes_pdf PROPERTY COMPILER_FLAGS "-shell-escape")
endif()

