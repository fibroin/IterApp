#include <vector>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <optional>
#include <math.h>
#include "device.h"
#include "host.h"
#include "utils.h"
#include "simple-kernel.hpp"

namespace sycl_ext = sycl::ext::oneapi::experimental;

static auto asyncHandler = [](sycl::exception_list exceptions) {
    for (const auto& e : exceptions) {
        try {
            std::rethrow_exception(e);
        }
        catch (const sycl::exception& e) {
            std::cerr << "Asynchronous SYCL error: "
                      << e.what() << '\n';
        }
    }
};

static sycl::queue q{ sycl::default_selector_v, asyncHandler, sycl::property::queue::in_order{}};

static DataType euclicianNormVector(DataType* vectorA, unsigned int length)
{
  DataType diffEu = 0;

  for (int i = 0; i < length; ++i) {
    diffEu += vectorA[i] * vectorA[i];
  }
  diffEu = sqrt(diffEu);

  return diffEu;
}

static DataType* gd_vector;
static DataType* device_setup(DataType* h_vector, unsigned int v_len)
{
    gd_vector = sycl::malloc_device<DataType>(v_len, q);
    if (nullptr == gd_vector) {
      throw std::runtime_error("Device memory allocation failed");
    }
    q.memcpy( gd_vector, h_vector, sizeof(DataType) * v_len );
    q.wait_and_throw();
    return gd_vector;
}

void device_teardown(void) { sycl::free(gd_vector, q); gd_vector = nullptr; }

enum time_categories {
  TOTAL_TIME,
  CUDA_DIFF_TIME,
  GRAPH_CREATION,
  TOTAL_LAUNCH_COST,
  EXEC_TIME,
};
#define TOTAL_NR_TIMES (1 + EXEC_TIME - TOTAL_TIME)
static double time_elapsed[TOTAL_NR_TIMES];
static void reset_times(void)
{
  for (int i = 0; i < TOTAL_NR_TIMES; ++i) {
    time_elapsed[i] = 0.0;
  }
}

int device_kernel_run(const struct options* opt, DataType* d_vector)
{
#ifdef TIME_DETAILED
    double time_start;
    time_start = getCpuSeconds();
#endif
    for (unsigned int i = 0; i < opt->outer_iterations; ++i) {
        for (unsigned int k = 0; k < opt->number_of_kernels; ++k) {
            q.submit(
                [&](sycl::handler& h) {
                    vectorIterMult( h, d_vector, opt->number_of_threads, opt->inner_iterations );
                }
            );
        }
    }
#ifdef TIME_DETAILED
    time_elapsed[TOTAL_LAUNCH_COST] = getCpuSeconds() - time_start;
#endif
//throw std::runtime_error("Test exception after kernel run");
    q.wait_and_throw();
#ifdef TIME_DETAILED
    time_elapsed[EXEC_TIME] = getCpuSeconds() - time_start;
#endif
  return 0;
}

static sycl_ext::command_graph g_main_graph(q.get_context(), q.get_device());
static sycl_ext::node * g_nodes;
static std::optional<sycl_ext::command_graph<sycl_ext::graph_state::executable>> g_exec_work_graph;

int device_graph_setup(const struct options* opt, DataType** d_vector)
{
#ifdef TIME_DETAILED
  double time_start = getCpuSeconds();
#endif
  std::vector<sycl_ext::node> g_nodes;
  g_nodes.reserve(opt->number_of_kernels);

  g_nodes.push_back(g_main_graph.add(
    [&](sycl::handler& h) {
      vectorIterMult( h, *d_vector, opt->number_of_threads, opt->inner_iterations );
    }
  ));

  for (unsigned int i = 1; i < opt->number_of_kernels; ++i) {
    g_nodes.push_back(g_main_graph.add(
      [&](sycl::handler& h) {
        vectorIterMult( h, *d_vector, opt->number_of_threads, opt->inner_iterations );
      }, { sycl_ext::property::node::depends_on(g_nodes.back())}
    ));
  }
  g_exec_work_graph.emplace( g_main_graph.finalize() );

 #ifdef TIME_DETAILED
  time_elapsed[GRAPH_CREATION] = getCpuSeconds() - time_start;
#endif
  return 0;
}

int device_graph_run(const struct options* opt)
{
#ifdef TIME_DETAILED
  double time_start;
  time_start = getCpuSeconds();
#endif
  for (unsigned int i = 0; i < opt->outer_iterations; ++i) {
    q.ext_oneapi_graph(*g_exec_work_graph);
  }
#ifdef TIME_DETAILED
  time_elapsed[TOTAL_LAUNCH_COST] = getCpuSeconds() - time_start;
#endif
  q.wait_and_throw();
#ifdef TIME_DETAILED
  time_elapsed[EXEC_TIME] = getCpuSeconds() - time_start;
#endif
#ifdef MEM_CHECK
  system("nvidia-smi --query-gpu=memory.used --format=csv --id=0");
#endif
  return 0;
}

void device_graph_teardown(void) { g_exec_work_graph.reset(); }

int device_run(const struct options* opt)
{
  DataType* h_vector = nullptr;
  try {
    double time_start[2] = {0, 0};
    reset_times();
    time_start[0] = getCpuSeconds();

    /* Generate host data. */
    h_vector = host_setup(opt->number_of_threads, opt->seed);
    if (nullptr == h_vector) {
      throw std::runtime_error("Host memory allocation failed");
    }
//throw std::runtime_error("test-Host memory allocation failed");

    if (opt->run_cpu) {
      cpu_kernel_run(opt, h_vector);
    } else {
      /* Setup device resources. */
      DataType* d_vector;
      d_vector = device_setup(h_vector, opt->number_of_threads);
      if (nullptr == d_vector) {
        throw std::runtime_error("SYCL device memory allocation failed");
      }
//throw std::runtime_error("test-SYCL device memory allocation failed");
      time_start[1] = getCpuSeconds();
      if (opt->run_graph) {
        device_graph_setup(opt, &d_vector);
        if (g_exec_work_graph) {
          device_graph_run(opt);
        }
      } else {
        device_kernel_run(opt, d_vector);
      }
      time_elapsed[CUDA_DIFF_TIME] = getCpuSeconds() - time_start[1];

      q.memcpy( h_vector, d_vector, sizeof(DataType) * opt->number_of_threads );
//throw std::runtime_error("Test exception after transfer back");
      q.wait_and_throw();
      /* teardown device resources. */
      device_teardown();
      if (opt->run_graph) {
        device_graph_teardown();
      }
    }
//throw std::runtime_error("Test exception after device teardown");
    DataType result = euclicianNormVector(h_vector, opt->number_of_threads);

    /* teardown host resources. */
    host_teardown();

    time_elapsed[TOTAL_TIME] = getCpuSeconds() - time_start[0];

    print_times(opt, time_elapsed, TOTAL_NR_TIMES, result);
    return 0;
  }
  //Errorhandling
  catch (const sycl::exception& e) {
    std::cerr << "SYCL error: " << e.what() << '\n';
  }
  catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
  }
  catch (...) {
    std::cerr << "Unknown error in SYCL device_run()\n";
  }
  // Cleanup after an error
  if (nullptr != gd_vector) {
std::cerr << "error-device_teardown\n";
      device_teardown();
  }
  if (nullptr != h_vector) {
std::cerr << "error-host_teardown\n";
      host_teardown();
  }
  return -1;
}
