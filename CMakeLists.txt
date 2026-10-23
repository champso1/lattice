cmake_minimum_required(VERSION 4.0)
project(lattice)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)

find_package(GSL REQUIRED)

add_executable(lattice lattice.cpp)

if (UNIX)
  set(CMAKE_EXPORT_COMPILE_COMMANDS on)
  target_compile_options(lattice PRIVATE -Wall -Wextra -Wpedantic)
else()
  target_compile_options(lattice PRIVATE /W4)
endif()

target_include_directories(lattice PRIVATE ${GSL_INCLUDE_DIRS})
target_link_libraries(lattice PRIVATE ${GSL_LIBRARIES})

function(lattice_copy_to_build_dir base)
  foreach(file IN LISTS ARGN)
    file(RELATIVE_PATH relative_path ${base} ${file})
    configure_file(${file} ${CMAKE_CURRENT_BINARY_DIR}/${relative_path} COPYONLY)
  endforeach()
endfunction()
file(GLOB resources CONFIGURE_DEPENDS ./*.gplt)
lattice_copy_to_build_dir(${CMAKE_CURRENT_SOURCE_DIR} ${resources})


option(LATTICE_BUILD_NOTES "Build notes document with latex")
if (LATTICE_BUILD_NOTES)
  include(UseLATEX.cmake)
  find_package(LATEX COMPONENTS PDFLATEX)

  add_latex_document(notes.tex
	TARGET_NAME notes)
  set_property(TARGET notes_pdf PROPERTY COMPILER_FLAGS "-shell-escape")
endif()

