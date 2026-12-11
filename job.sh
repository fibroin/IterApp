#!/usr/bin/env bash

make -B CC=gcc-12 NVCC='nvcc -ccbin /usr/bin/gcc-12' time_detailed

./tests/run_increase_nodes "_detailed"

./tests/run_increase_iterations "_detailed"

make -B CC=gcc-12 NVCC='nvcc -ccbin /usr/bin/gcc-12' iterapp

./tests/run_increase_nodes "_standard"

./tests/run_increase_iterations "_standard"
