//============================================================================
// file: cascade_merge.slang
// brief: top-down interval composition across cascade levels (Pass 3 of SSRC)
//
// merges adjacent cascade levels by composing near intervals (current
// cascade) over far intervals (higher cascade). this propagates light
// from distant sources through intermediate cascades down to c0.
//
// the merge direction is top-down: start from the second-highest cascade
// and merge the highest cascade's data into it. then merge that into
// the next lower cascade, and so on until c0 has the full path.
//
// each probe in cascade k maps to 4 probes in cascade k+1 (because
// higher cascades have 4× the angular resolution — 2× per axis).
// the spatial resolution may be the same (SSRC uses viewport-sized
// probes at all levels) or decrease (sparse/hybrid tiers).
//
// the merge operation is the fundamental RC composition:
//   merged.radiance = near.radiance + near.transparency * far.radiance
//   merged.transparency = near.transparency * far.transparency
//
// this is associative, enabling shared memory optimization for c0
// when all mips fit (4 mips in 32KB with fp16 — proven by
// vudewochatburg on Discord).
//
// author: LukeFrankio
// date: 2025-07-03
// target: Vulkan SPIR-V compute shader
//============================================================================

import common;
import cascade_types;
import interval_math;
import spherical_mapping;

//──────────────────────────────────────────────────────────────────────────────
// Bindings
//──────────────────────────────────────────────────────────────────────────────

/// the cascade being merged INTO (near intervals — the target)
/// also serves as the output (merge is done in-place)
[[vk::binding(0, 0)]] RWTexture2D<float4> target_cascade;

/// the cascade being merged FROM (far intervals — the source)
/// read-only: this cascade's data has already been finalized
[[vk::binding(1, 0)]] Texture2D<float4> source_cascade;

/// bilinear sampler for interpolating source cascade probes
[[vk::binding(2, 0)]] SamplerState linear_sampler;

/// per-frame constants
[[vk::binding(0, 1)]] ConstantBuffer<FrameConstants> frame;

/// cascade configurations (uniform buffer wrapping all cascade configs)
[[vk::binding(1, 1)]] ConstantBuffer<CascadeConfigArray> cascades;

/// push constants: which levels are being merged
[[vk::push_constant]] MergePushConstants push;

//──────────────────────────────────────────────────────────────────────────────
// Merge Kernel
//──────────────────────────────────────────────────────────────────────────────

/// merge far cascade (source) into near cascade (target) for one probe.
///
/// for each direction in the target cascade:
/// 1. load the near interval from target_cascade
/// 2. map this direction to the corresponding direction(s) in the source cascade
///    (source has 4× angular resolution → 4 source directions per target direction)
/// 3. bilinearly interpolate the source intervals
/// 4. compose: merged = near.compose(far)
/// 5. write back to target_cascade
///
/// the spatial mapping between cascades:
/// - same spatial resolution in SSRC: probe (x,y) maps to the same (x,y)
/// - different in sparse/hybrid: probe maps based on world position
///
/// the angular mapping:
/// - cascade k has angular_res_k = angular_base * (branching_factor ^ k)
/// - direction d in cascade k corresponds to directions
///   d*4, d*4+1, d*4+2, d*4+3 in cascade k+1 (with branching_factor=4)
/// - we average these 4 sub-directions for the far interval
///
/// ⚠️ IMPURE FUNCTION (reads + writes textures)
///
/// @complexity O(probes × directions × 4) — 4 sub-direction lookups per merge
/// @performance target: 0.1-0.2ms per cascade merge at 50% scale on Vega 8
[numthreads(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID)
{
    int target_level = push.target_level;
    int source_level = push.source_level;

    CascadeConfig target_cfg = cascades.configs[target_level];
    CascadeConfig source_cfg = cascades.configs[source_level];

    int2 probe_id = int2(dispatch_id.xy);

    // bounds check
    if (probe_id.x >= target_cfg.spatial_res_x || probe_id.y >= target_cfg.spatial_res_y)
        return;

    int target_ang = target_cfg.angular_res;
    int source_ang = source_cfg.angular_res;
    int total_target_dirs = target_ang * target_ang;

    // compute UV for source cascade sampling (same position in SSRC)
    float2 probe_uv = (float2(probe_id) + 0.5) * float2(target_cfg.texel_size_x, target_cfg.texel_size_y);

    for (int d = 0; d < total_target_dirs; d++)
    {
        int dir_x = d % target_ang;
        int dir_y = d / target_ang;

        // load near interval from target cascade
        int2 target_coord = int2(
            probe_id.x * target_ang + dir_x,
            probe_id.y * target_ang + dir_y
        );
        RadianceInterval near_interval = RadianceInterval::from_float4(target_cascade[target_coord]);

        // if near interval is already fully opaque, no need to merge
        if (near_interval.transparency < 0.01)
            continue;

        // map target direction to source directions
        // angular branching: each target direction maps to a 2×2 block
        // in the source's angular grid
        // target_dir_index d → source block starts at (d_x*2, d_y*2) in source angular grid
        int src_dir_base_x = dir_x * 2;
        int src_dir_base_y = dir_y * 2;

        // average the 4 sub-directions from the source cascade
        RadianceInterval far_avg = RadianceInterval::identity();
        float weight_sum = 0.0;

        for (int dy = 0; dy < 2; dy++)
        {
            for (int dx = 0; dx < 2; dx++)
            {
                int src_dir_x = src_dir_base_x + dx;
                int src_dir_y = src_dir_base_y + dy;

                // clamp to source angular bounds
                if (src_dir_x >= source_ang || src_dir_y >= source_ang)
                    continue;

                // compute source texture coordinate via UV mapping
                // source cascade has different spatial resolution so we MUST
                // convert through UV space — direct probe_id copy is WRONG
                // because probe 50 in target (spatial 227) != probe 50 in
                // source (spatial 114). UV 50.5/227 = 0.222 → source probe 25.
                float2 src_uv = probe_uv * float2(source_cfg.spatial_res_x, source_cfg.spatial_res_y);
                int2 src_probe = clamp(int2(src_uv), int2(0), int2(source_cfg.spatial_res_x - 1, source_cfg.spatial_res_y - 1));

                int2 src_coord = int2(
                    src_probe.x * source_ang + src_dir_x,
                    src_probe.y * source_ang + src_dir_y
                );

                RadianceInterval sub = RadianceInterval::from_float4(
                    source_cascade.Load(int3(src_coord, 0))
                );

                // equal weight for all 4 sub-directions
                far_avg.radiance += sub.radiance;
                far_avg.transparency += sub.transparency;
                weight_sum += 1.0;
            }
        }

        // normalize average
        if (weight_sum > 0.0)
        {
            far_avg.radiance /= weight_sum;
            far_avg.transparency /= weight_sum;
        }

        // compose: near over far (front-to-back alpha compositing)
        RadianceInterval merged = near_interval.compose(far_avg);

        // write merged result back to target cascade (in-place)
        target_cascade[target_coord] = merged.to_float4();
    }
}
