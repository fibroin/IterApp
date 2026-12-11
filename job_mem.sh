#!/usr/bin/env bash

echo "Running memory measurments"
make -B CC=gcc-12 NVCC='nvcc -ccbin /usr/bin/gcc-12' mem_check

./tests/run_mem

echo "Done!"
