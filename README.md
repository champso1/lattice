# Lattice

Grouping together some lattice QCD stuff.

## Files

`written.pdf` contians anything handwritten that was somewhat coherent and not scribbles all over the place (which 30-40% of it was...). It is mostly related to the two non-computational exercises, which were the twisted rectangle operator (showing it retrieves the same action as the regular improved one) and showing that the Landau gauge is the gauge that maximizes <0|1/3 Tr U_mu|0>.

`notes.tex` is a LaTeX file containing some typed notes I worked on throughout the semester. The beginning is more fleshed out since I was trying to explain some of the basics and motivate some of the choices, while the latter is no more than a page or two since I started falling a bit behind and no longer needed some extensive motivation-related stuff.

`python` contains the original Python files used for the first set of exercises. Exercise 1 actually contains also a C++ file, but the rest don't. All of that functionality, I believe, was stuck into the main C++ code in the repository.

`lattice.hpp`, `utils.hpp`, `lattice.cpp`, `main.cpp` are all files for the bulk of the code in the repository. As I just mentioned it (should) implement all of the previous exercises as well as everything after it. It's definitely a mess, but I tried to comment each function as appropriate.

`shape-function.cpp` is an attempt to reproduce some of the figures from the recent paper which gave us the original idea about messing with shape functions. The procedure starts with a parametrization of the HQET shape function, matches to a QCD one, then matches to an HQLaMET shape function (with some evolution in the middle). The idea is that the sequence can actually go in reverse, with the HQLaMET result presumably being computable on the lattice, allowing us to acquire the desired HQET shape functions which can be used elsewhere. I only got the first two curves down (the initial parametrization for the HQET shape function and its evolution from m\_B to m\_b or something like that.

Everything can be built with CMake and a C++ compiler, with the core C++ code being the only thing compiled by default. `LATTICE_BUILD_NOTES=ON` will look for PDFLaTeX and build the `notex.tex` file, and `LATTICE_SHAPE_FUNCTIONS=ON` will build the shape function related code. The latter depends on my own library `Candia-v2`, which is on my Github page. It has some dependencies itself, so you may want to skip that one or just look at the code. It's not course-related nor even complete anyway.
