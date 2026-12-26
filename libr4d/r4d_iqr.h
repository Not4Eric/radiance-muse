#pragma once
#include "../kernelcommon/rad_gpu_iqr.h"
#define R4D_IQR_HD          RAD_GPU_IQR_HD
#ifdef RAD_R4D_MUSE_ONLY
#define R4D_IQR_FORMS(X)                                                                          \
    X(kTrellisMad, 3, 0, 16, 0, kRowF32) X(kTrellisMad, 4, 0, 16, 0, kRowF32)                     \
    X(kTrellisMad, 5, 0, 16, 0, kRowF32) X(kTrellisMad, 6, 0, 16, 0, kRowF32)                     \
    X(kTrellisMad, 4, 0, 16, 0, kBf16)   X(kTable, 4, 0, 0, 0, kBf16)
#else
#define R4D_IQR_FORMS       RAD_GPU_IQR_ALL_FORMS
#endif
#define R4D_IQR_EMBED_FORMS RAD_GPU_IQR_EMBED_FORMS
namespace r4d_iqr {
using namespace rad_gpu_iqr;
constexpr uint32_t R4D_DT_IQR_W = RAD_GPU_DT_IQR_W;
constexpr uint32_t R4D_DT_IQR_S = RAD_GPU_DT_IQR_S;
RAD_GPU_IQR_HD constexpr bool built(uint32_t w) { return rad_gpu_iqr::built_all(w); }
}  // namespace r4d_iqr
