// SPDX-License-Identifier: BSD-3-Clause
// Host-only regression: no GPU allocation, launch or library initialization.
// c++ -std=c++17 -DAMGX_USE_HIP=1 -Iinclude -I<ROCM>/include scripts/test_hip_complex.cpp -o test_hip_complex
#include "amgx_hip_compat.h"
#include <complex>
#include <type_traits>
#ifdef NDEBUG
#undef NDEBUG // This standalone regression must also check Release builds.
#endif
#include <cassert>
#include <cmath>
#include <cstdio>
#ifndef AMGX_USE_HIP
#error "This regression requires the HIP compatibility backend"
#endif

static_assert(std::is_trivial<cuComplex>::value && std::is_standard_layout<cuComplex>::value, "POD");
static_assert(std::is_trivial<cuDoubleComplex>::value && std::is_standard_layout<cuDoubleComplex>::value, "POD");
static_assert(!std::is_convertible<cuComplex, hipComplex>::value, "no implicit vector conversion");
static_assert(!std::is_convertible<cuDoubleComplex, hipDoubleComplex>::value, "no implicit vector conversion");
void same(cuDoubleComplex value, std::complex<double> reference) {
  assert(std::abs(value.x-reference.real()) <= 1e-12 * (1+std::abs(reference.real())));
  assert(std::abs(value.y-reference.imag()) <= 1e-12 * (1+std::abs(reference.imag())));
}
int main() {
  int checks = 0;
  for(int a=-4;a<=4;++a) for(int b=-4;b<=4;++b)
    for(int c=-4;c<=4;++c) for(int d=-4;d<=4;++d) {
      auto x=make_cuDoubleComplex(a,b), y=make_cuDoubleComplex(c,d);
      std::complex<double> xx(a,b),yy(c,d);
      same(cuCadd(x,y),xx+yy); same(cuCsub(x,y),xx-yy);
      same(cuCmul(x,y),xx*yy); same(cuCfma(x,y,x),xx*yy+xx);
      same(cuConj(x),std::conj(xx));
      if(c || d) same(cuCdiv(x,y),xx/yy);
      auto xf=make_cuComplex(a,b), yf=make_cuComplex(c,d);
      same(cuComplexFloatToDouble(cuCaddf(xf,yf)),xx+yy);
      same(cuComplexFloatToDouble(cuCsubf(xf,yf)),xx-yy);
      same(cuComplexFloatToDouble(cuCmulf(xf,yf)),xx*yy);
      same(cuComplexFloatToDouble(cuCfmaf(xf,yf,xf)),xx*yy+xx);
      same(cuComplexFloatToDouble(cuConjf(xf)),std::conj(xx));
      assert(cuCrealf(xf) == a && cuCimagf(xf) == b);
      assert(cuCreal(x) == a && cuCimag(x) == b);
      auto roundtrip = cuComplexDoubleToFloat(x);
      assert(roundtrip.x == a && roundtrip.y == b);
      if(c || d) {
        auto quotient = cuCdivf(xf,yf);
        assert(std::abs(quotient.x - (xx/yy).real()) < 2e-6);
        assert(std::abs(quotient.y - (xx/yy).imag()) < 2e-6);
      }
      ++checks;
    }
  auto huge=make_cuDoubleComplex(1e300,1e300);
  same(cuCdiv(huge,huge),{1,0});
  assert(std::isfinite(cuCabs(huge)));
  assert(std::isfinite(cuCabsf(make_cuComplex(1e30f,1e30f))));
  std::printf("complex POD: %d input combinations passed, including scaled extremes\n", checks);
}
