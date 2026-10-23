cmake_minimum_required(VERSION 4.0)
project(lattice)
set(CMAKE_EXPORT_COMPILE_COMMANDS on)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)

find_package(GSL REQUIRED)

add_executable(lattice lattice.cpp)
target_compile_options(lattice PRIVATE -Wall -Wextra -Wpedantic)

target_include_directories(lattice PRIVATE ${GSL_INCLUDE_DIRS})
target_link_libraries(lattice PRIVATE ${GSL_LIBRARIES})


include(UseLATEX.cmake)
find_package(LATEX COMPONENTS PDFLATEX)

add_latex_document(notes.tex
  TARGET_NAME notes)
set_property(TARGET notes_pdf PROPERTY COMPILER_FLAGS "-shell-escape")

