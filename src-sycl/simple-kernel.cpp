#include <sycl/sycl.hpp>
#include "simple-kernel.hpp"
#include "utils.h"

void vectorIterMult(sycl::handler& h, DataType* v, unsigned int v_len, unsigned int iter)
{
    h.parallel_for(
        sycl::range<1>(v_len), 
        [=](sycl::id<1> idx) {
            for (unsigned int i = 0; i < iter; ++i) {
                v[idx] = 1.00005 * v[idx];
            }
        }
    );
}