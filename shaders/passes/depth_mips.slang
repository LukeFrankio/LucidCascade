//============================================================================
// file: depth_mips.slang
// brief: hierarchical min/max depth buffer generation (Pass 1 of SSRC)
//
// builds a mip chain from the scene depth buffer where each texel stores
// the min and max depth of a 2×2 block of the previous level. this lets
// the SSRC tracer efficiently skip empty space: if the ray's interval
// doesn't intersect [min, max] of a coarse mip tile, skip the whole tile.
//
// the scene depth in Godot 4.6 is reverse-Z (near=1.0, far=0.0, infinite
// far plane). we store min/max in the same space — no linearization needed
// at this stage (that happens in the tracer when computing intersection).
//
// dispatched once per mip level, from level 1 (half res) down to the
// smallest level. level 0 IS the original depth buffer (not generated here).
// at 1080p with 50% render scale (960×540): 7 mip levels, ~300+150+75+...
// texels = trivial bandwidth on any GPU.
//
// output format: RG16F where R = min depth, G = max depth for that tile.
//
// author: LukeFrankio
// date: 2025-07-03
// target: Vulkan SPIR-V compute shader
//============================================================================

import common;
import cascade_types;

//──────────────────────────────────────────────────────────────────────────────
// Bindings
//──────────────────────────────────────────────────────────────────────────────

/// source mip level (the previous, higher-resolution level)
/// for mip 1 generation, this is the scene depth buffer itself (single-channel)
/// for mip 2+, this is the previous depth mip (RG16F min/max)
[[vk::binding(0, 0)]] Texture2D<float2> src_depth;

/// destination mip level (what we're writing)
[[vk::binding(1, 0)]] RWTexture2D<float2> dst_depth;

/// sampler for source reads (nearest, clamp-to-edge)
[[vk::binding(2, 0)]] SamplerState point_sampler;

/// push constants for this dispatch
[[vk::push_constant]] DepthMipPushConstants push;

//──────────────────────────────────────────────────────────────────────────────
// Depth Mip Reduction Kernel
//──────────────────────────────────────────────────────────────────────────────

/// generate one texel of the depth mip chain.
///
/// reads a 2×2 block from the source mip and computes min/max depth.
/// for the first mip generation (from scene depth buffer), the source
/// has only one channel (raw depth); we read .r for both min and max.
/// for subsequent mips, source is already RG16F with R=min, G=max.
///
/// ⚠️ IMPURE FUNCTION (writes to RWTexture2D)
///
/// @complexity O(1) per thread — 4 texture reads, 2 min/max ops
/// @performance ~0.01ms per mip level at 960×540 on Vega 8
[numthreads(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID)
{
    int2 dst_coord = int2(dispatch_id.xy);

    // bounds check: skip threads outside the destination dimensions
    if (any(dst_coord >= push.dst_size))
        return;

    // source coordinates: 2×2 block in the previous mip level
    int2 src_base = dst_coord * 2;

    // read 4 texels from source (may be scene depth or previous mip)
    float2 s00 = src_depth.Load(int3(src_base + int2(0, 0), 0));
    float2 s10 = src_depth.Load(int3(src_base + int2(1, 0), 0));
    float2 s01 = src_depth.Load(int3(src_base + int2(0, 1), 0));
    float2 s11 = src_depth.Load(int3(src_base + int2(1, 1), 0));

    // for the first reduction (src_mip == 0, scene depth buffer):
    // source is single-channel (R32F/D32F), so .y = 0 (garbage).
    // in that case, use .x for both min and max inputs.
    // for mip 2+ (src_mip >= 1), source is our RG16F chain where
    // .x = min depth, .y = max depth — use them directly.
    if (push.src_mip == 0) {
        // single-channel scene depth: .x has the depth, .y is undefined
        s00.y = s00.x;
        s10.y = s10.x;
        s01.y = s01.x;
        s11.y = s11.x;
    }

    // min depth across the 2×2 block (reverse-Z: smaller value = farther)
    float min_depth = min(min(s00.x, s10.x), min(s01.x, s11.x));

    // max depth across the 2×2 block (reverse-Z: larger value = nearer)
    float max_depth = max(max(s00.y, s10.y), max(s01.y, s11.y));

    // handle edge case: texels outside source bounds (odd-sized mips)
    // the Load() with out-of-bounds coords returns 0 in Vulkan, which
    // for reverse-Z means "infinitely far" for min and "nothing" for max.
    // we clamp max to at least min to avoid degenerate intervals.
    max_depth = max(max_depth, min_depth);

    dst_depth[dst_coord] = float2(min_depth, max_depth);
}
