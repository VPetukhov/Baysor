// The BMM chain instantiated for 64-bit molecule IDs (chunks above
// 2^31 - 1 rows), in its own translation unit: the code is
// bmm_algorithm.cpp; see its note on the explicit instantiations.
#define BAYSOR_BMM_WIDE_UNIT
#include "bmm_algorithm.cpp"
