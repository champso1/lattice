cmake_minimum_required(VERSION 4.0)
project(lattice)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)

add_library(lattice)
target_sources(lattice PRIVATE lattice.cpp)
target_sources(lattice PUBLIC
  FILE_SET lattice_headers
  TYPE HEADERS
  BASE_DIRS ${PROJECT_SOURCE_DIR}
  FILES lattice.hpp)

# tune for the CPU we're building on (AVX2/AVX-512, FMA): roughly halves the cost of
# the 3x3 complex matrix products that dominate the run time. Turn off if the binary
# needs to run on a different machine than it was built on.
option(LATTICE_NATIVE_ARCH "Compile with -march=native" ON)
if (LATTICE_NATIVE_ARCH AND NOT MSVC)
  # PUBLIC since the update loop is a template instantiated in main.cpp
  target_compile_options(lattice PUBLIC -march=native)
endif()

if (UNIX)
  set(CMAKE_EXPORT_COMPILE_COMMANDS on)
  target_compile_options(lattice PRIVATE -Wall -Wextra -Wpedantic)
else()
  target_compile_options(lattice PRIVATE /W4)
endif()

find_package(GSL REQUIRED)
target_include_directories(lattice PRIVATE ${GSL_INCLUDE_DIRS})
target_link_libraries(lattice PRIVATE ${GSL_LIBRARIES})

if (UNIX)
  find_package(TBB REQUIRED)
  target_link_libraries(lattice PUBLIC TBB::tbb) # PUBLIC: the header uses std::execution::par
endif()

find_package(Eigen3 REQUIRED)
target_link_libraries(lattice PUBLIC Eigen3::Eigen)

option(LATTICE_ENABLE_TESTING "Use Catch2 to build some tests" OFF)
if (LATTICE_ENABLE_TESTING)
  find_package(Catch2 3 REQUIRED)
  
  add_executable(test test.cpp)
  target_include_directories(test PRIVATE ${PROJECT_SOURCE_DIR} ${GSL_INCLUDE_DIRS})
  target_link_libraries(test PRIVATE lattice ${GSL_LIBRARIES} TBB::tbb Eigen3::Eigen Catch2::Catch2WithMain)
endif()

add_executable(main main.cpp)
target_link_libraries(main PRIVATE lattice)
target_include_directories(main PRIVATE ${PROJECT_SOURCE_DIR})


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

