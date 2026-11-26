#!/bin/bash

while true; do
    # Your command here
    echo "Executing..."
    latexmk -pdf -outdir latex /latex/document.tex

    sleep 10
done
