//============================================================================
// file: irradiance_gather.slang
// brief: per-pixel irradiance from cascade 0 probes (Pass 4 of SSRC)
//
// this shader runs at FULL VIEWPORT RESOLUTION (not probe resolution).
// for each screen pixel:
//   1. find the 4 nearest cascade 0 probes (bilinear neighborhood)
//   2. for each probe, integrate all directional intervals against the
//      surface normal (cosine-weighted hemisphere integration)
//   3. bilinearly interpolate the 4 irradiance values based on pixel position
//   4. write the final irradiance to the output texture
//
// the irradiance at a point is the integral of incoming radiance over
// the hemisphere oriented around the surface normal:
//
//   E(x) = ∫_Ω L(x, ω) * max(dot(n, ω), 0) * dω
//
// discretized over our directional bins:
//
//   E(x) ≈ Σ_d L(x, d) * max(dot(n, decode_dir(d)), 0) * solid_angle(d)
//
// where L(x, d) comes from the merged cascade 0 intervals.
//
// the surface normal is estimated from the depth buffer using
// screen-space derivatives (cross product of ddx/ddy of view position).
//
// author: LukeFrankio
// date: 2025-07-03
// target: Vulkan SPIR-V compute shader
//============================================================================

import common;
import cascade_types;
import depth_utils;
import spherical_mapping;

//──────────────────────────────────────────────────────────────────────────────
// Bindings
//──────────────────────────────────────────────────────────────────────────────

/// merged cascade 0 — contains all directional radiance data at probe resolution
/// layout: spatial_res_x * angular_res wide, spatial_res_y * angular_res tall
[[vk::binding(0, 0)]] Texture2D<float4> c0_cascade;

/// full-resolution depth buffer (for normal estimation)
[[vk::binding(1, 0)]] Texture2D<float> depth_buffer;

/// output irradiance at full viewport resolution (rgba16f)
/// rgb = irradiance color, a = confidence/validity
[[vk::binding(2, 0)]] RWTexture2D<float4> irradiance_output;

/// bilinear sampler for probe interpolation
[[vk::binding(3, 0)]] SamplerState linear_sampler;

/// point sampler for depth lookups
[[vk::binding(4, 0)]] SamplerState point_sampler;

/// per-frame constants
[[vk::binding(0, 1)]] ConstantBuffer<FrameConstants> frame;

/// cascade 0 configuration
[[vk::binding(1, 1)]] ConstantBuffer<CascadeConfig> c0_config;

// no push constants needed — all data comes from frame/cascade constant buffers

//──────────────────────────────────────────────────────────────────────────────
// Normal Estimation
//──────────────────────────────────────────────────────────────────────────────

/// estimate surface normal from depth buffer using screen-space derivatives.
///
/// reconstructs view-space position at the current pixel and its immediate
/// neighbors (right and down), then computes the cross product of the
/// two edge vectors to get the face normal.
///
/// this gives a reasonable approximation without access to a G-buffer normal
/// texture (which godot doesn't expose in forward+).
///
/// ✨ PURE FUNCTION ✨ (reads only from textures via parameters)
///
/// @param[in] pixel integer screen-space coordinate
/// @param[in] viewport_size total viewport dimensions
/// @return normalized view-space surface normal (may be zero for sky pixels)
float3 estimate_normal(int2 pixel, int2 viewport_size)
{
    float2 inv_viewport = 1.0 / float2(viewport_size);

    // read depth at current pixel and two neighbors
    float d_c = depth_buffer.Load(int3(pixel, 0)).x;
    float d_r = depth_buffer.Load(int3(min(pixel + int2(1, 0), viewport_size - int2(1)), 0)).x;
    float d_d = depth_buffer.Load(int3(min(pixel + int2(0, 1), viewport_size - int2(1)), 0)).x;

    // skip sky pixels (depth ≈ 0 in reverse-Z means infinity)
    if (d_c < 1e-6)
        return float3(0, 0, 0);

    // reconstruct view-space positions
    float2 uv_c = (float2(pixel) + 0.5) * inv_viewport;
    float2 uv_r = (float2(pixel) + float2(1.5, 0.5)) * inv_viewport;
    float2 uv_d = (float2(pixel) + float2(0.5, 1.5)) * inv_viewport;

    float3 p_c = reconstruct_view_position(uv_c, d_c, frame.inv_projection_matrix);
    float3 p_r = reconstruct_view_position(uv_r, d_r, frame.inv_projection_matrix);
    float3 p_d = reconstruct_view_position(uv_d, d_d, frame.inv_projection_matrix);

    // cross product of screen-space edges → surface normal
    float3 edge_x = p_r - p_c;
    float3 edge_y = p_d - p_c;
    float3 normal = normalize(cross(edge_x, edge_y));

    return normal;
}

//──────────────────────────────────────────────────────────────────────────────
// Probe Irradiance Integration
//──────────────────────────────────────────────────────────────────────────────

/// integrate all directional intervals of a c0 probe into irradiance.
///
/// for each direction in the probe's angular grid:
///   - decode the 2D direction vector
///   - compute cosine weight: max(dot(normal, direction), 0)
///   - multiply radiance by weight and solid angle
///   - accumulate into irradiance sum
///
/// the 2D directions from our equal-area octahedral mapping are already
/// normalized hemisphere directions, so the cosine weighting is straightforward.
///
/// ✨ PURE FUNCTION ✨ (reads from texture only)
///
/// @param[in] probe_id spatial coordinates of the probe in cascade 0
/// @param[in] normal view-space surface normal at the pixel
/// @param[in] angular_res angular resolution of cascade 0
/// @return rgb irradiance (sum of cosine-weighted radiance from all directions)
float3 integrate_probe(int2 probe_id, float3 normal, int angular_res)
{
    float3 irradiance = float3(0.0);
    // must match the trace shader: direction_from_index_3d maps onto
    // equal-area sphere cells, each subtending the same solid angle
    float omega = solid_angle_per_direction(angular_res);

    for (int dy = 0; dy < angular_res; dy++)
    {
        for (int dx = 0; dx < angular_res; dx++)
        {
            // linear direction index — must match trace's layout:
            //   texel_x = probe_x * ang + dx  →  dx = d % ang
            //   texel_y = probe_y * ang + dy  →  dy = d / ang
            int dir_index = dy * angular_res + dx;

            // decode direction using the SAME mapping as trace shader
            // (equal-area 3D sphere, NOT 2D circle)
            float3 dir_3d = direction_from_index_3d(dir_index, angular_res);

            // cosine weight: how much this direction contributes to
            // irradiance at the surface (Lambert's law)
            float cos_theta = max(dot(dir_3d, normal), 0.0);

            if (cos_theta < 0.001)
                continue;

            // load radiance for this direction from cascade texture
            int2 texel = int2(
                probe_id.x * angular_res + dx,
                probe_id.y * angular_res + dy
            );
            float4 interval = c0_cascade.Load(int3(texel, 0));
            float3 radiance = interval.rgb;

            // cosine-weighted contribution (Lambert's reflectance integral)
            // dE = L(d) * cos(θ) * dω
            irradiance += radiance * cos_theta * omega;
        }
    }

    return irradiance;
}

//──────────────────────────────────────────────────────────────────────────────
// Gather Kernel
//──────────────────────────────────────────────────────────────────────────────

/// main gather shader: per-pixel bilinear interpolation of c0 probe irradiance.
///
/// for each pixel at full viewport resolution:
/// 1. estimate the surface normal from depth
/// 2. find which c0 probes surround this pixel (2×2 neighborhood)
/// 3. integrate radiance for each of the 4 neighbor probes
/// 4. bilinearly interpolate based on sub-probe position
/// 5. write final irradiance to output
///
/// this is the most expensive per-pixel operation (4 probe integrations ×
/// angular_res² directions each), but the angular resolution is typically
/// small (4×4 = 16 directions) so total cost is 64 texture loads per pixel.
///
/// ⚠️ IMPURE FUNCTION (reads textures, writes output)
///
/// @complexity O(viewport_pixels × 4_probes × angular_res²)
/// @performance target: 3-4ms at 50% scale on Vega 8
[numthreads(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID)
{
    int2 pixel = int2(dispatch_id.xy);
    int2 viewport_size = int2(frame.viewport_size);

    // bounds check
    if (pixel.x >= viewport_size.x || pixel.y >= viewport_size.y)
        return;

    // step 1: estimate surface normal
    float3 normal = estimate_normal(pixel, viewport_size);

    // sky pixels: no irradiance needed
    if (length(normal) < 0.5)
    {
        irradiance_output[pixel] = float4(0, 0, 0, 0);
        return;
    }

    // step 2: find surrounding c0 probes
    int angular_res = c0_config.angular_res;
    int2 spatial_res = int2(c0_config.spatial_res_x, c0_config.spatial_res_y);

    // pixel position in probe-space (continuous coordinates)
    float2 probe_pos = (float2(pixel) + 0.5) / float2(viewport_size) * float2(spatial_res) - 0.5;

    // bottom-left probe of the 2×2 neighborhood
    int2 probe_bl = int2(floor(probe_pos));
    float2 frac = probe_pos - float2(probe_bl);

    // step 3: integrate irradiance for 4 surrounding probes
    float3 irr_00 = float3(0.0);
    float3 irr_10 = float3(0.0);
    float3 irr_01 = float3(0.0);
    float3 irr_11 = float3(0.0);

    int2 p00 = clamp(probe_bl + int2(0, 0), int2(0), spatial_res - int2(1));
    int2 p10 = clamp(probe_bl + int2(1, 0), int2(0), spatial_res - int2(1));
    int2 p01 = clamp(probe_bl + int2(0, 1), int2(0), spatial_res - int2(1));
    int2 p11 = clamp(probe_bl + int2(1, 1), int2(0), spatial_res - int2(1));

    irr_00 = integrate_probe(p00, normal, angular_res);
    irr_10 = integrate_probe(p10, normal, angular_res);
    irr_01 = integrate_probe(p01, normal, angular_res);
    irr_11 = integrate_probe(p11, normal, angular_res);

    // step 4: bilinear interpolation
    float3 irr_x0 = lerp(irr_00, irr_10, frac.x);
    float3 irr_x1 = lerp(irr_01, irr_11, frac.x);
    float3 irradiance = lerp(irr_x0, irr_x1, frac.y);

    // step 5: output (rgb = irradiance, a = 1.0 for valid pixels)
    irradiance_output[pixel] = float4(irradiance, 1.0);
}
