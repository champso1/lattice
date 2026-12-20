#!/usr/bin/bash

set -xe

gnuplot ./plot.gplt
pdflatex matrixelement.tex
pdflatex wf.tex
