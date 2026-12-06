#!/bin/bash

while true; do
    # Your command here
    echo "EXECUTING..."
    latexmk -C document.tex
    latexmk -pdf -interaction=nonstopmode document.tex

    sleep 10
done
