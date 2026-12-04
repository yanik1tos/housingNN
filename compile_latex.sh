#!/bin/bash

while true; do
    # Your command here
    echo "EXECUTING..."
    latexmk -pdf -outdir=latex latex/document.tex

    sleep 10
done
