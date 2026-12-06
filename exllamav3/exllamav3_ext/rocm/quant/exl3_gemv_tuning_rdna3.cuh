#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <cstring>

namespace exl3_rdna3
{
// ROCm reports 48 workgroup processors on the RX 7900 XTX. The architecture
// name may carry feature flags after a colon.
inline bool is_7900_xtx()
{
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    return prop->multiProcessorCount == 48 && std::strncmp(prop->gcnArchName, "gfx1100", 7) == 0;
}

inline int short_k_warps(int k_tiles, int blocks)
{
    // At small grid sizes more waves per block can fetch and decode weights
    // concurrently. Grouped projections count every matrix slot in the grid.
    if (k_tiles < 32 || blocks > 192 || !is_7900_xtx()) return 4;
    return (k_tiles >= 64 && blocks <= 64) ? 16 : 8;
}

inline bool prefer_fused_gemv(int m, int k, int n)
{
    // For one short row the input rotation fits cheaply in LDS. One launch
    // then covers both rotations and the dot product.
    return m == 1 && k >= 512 && k <= 2048 && n <= 3072 && is_7900_xtx();
}
}
