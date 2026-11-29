// Shared floating-point uncertainty rule for an inclusive Monte Carlo tail.
#pragma once
#if defined(__CUDACC__)
#define CPT_INLINE __device__ __forceinline__
#else
#define CPT_INLINE inline
#endif

CPT_INLINE double score_radius(double value, double denominator,
                               double numerator_error, double denominator_error) {
    const double lower = denominator - denominator_error;
    if (!(lower > 0.0)) return 1.0 / 0.0;
    return numerator_error / sqrt(lower) +
           fabs(value) * (denominator_error / lower + 8.0 * 2.2204460492503131e-16);
}
#undef CPT_INLINE
