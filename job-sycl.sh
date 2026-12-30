#!/usr/bin/env bash

make -f Makefile.sycl -B time_detailed

./tests/run_sycl_increase_nodes "_detailed"

./tests/run_sycl_increase_iterations "_detailed"

make -f Makefile.sycl -B iterapp-sycl

./tests/run_sycl_increase_nodes "_standard"

./tests/run_sycl_increase_iterations "_standard"
