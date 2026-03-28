//============================================================================
// file: composite.slang
// brief: final compositing pass — blend irradiance with scene (Pass 5 of SSRC)
//
// this is the last pass in the SSRC pipeline. it reads the per-pixel
// irradiance computed by the gather pass and blends it into the scene
// color using physically-based indirect lighting:
//
//   output = scene_color + albedo × irradiance × gi_intensity
//
// albedo estimation: since godot's forward+ renderer doesn't expose a
// separate albedo buffer, we estimate albedo from the scene color by
// dividing out the average luminance. this is a common approximation
// that works well for diffuse surfaces but may over-saturate specular
// highlights. for SSRC tier this is acceptable — later tiers can use
// the G-buffer decomposition from SpecificationCallback.
//
// this pass also handles all debug visualization modes:
//   - cascade level overlay (color-coded per-level view)
//   - interval length visualization (heatmap showing trace distances)
//   - direction heatmap (angular distribution of radiance)
//   - irradiance-only (raw irradiance without scene color)
//   - merge boundaries (shows cascade spatial boundaries)
//
// author: LukeFrankio
// date: 2025-07-03
// target: Vulkan SPIR-V compute shader
//============================================================================

import common;
import cascade_types;

//──────────────────────────────────────────────────────────────────────────────
// Debug View Constants
//──────────────────────────────────────────────────────────────────────────────

static const int DEBUG_NONE             = 0;
static const int DEBUG_IRRADIANCE_ONLY  = 1;
static const int DEBUG_CASCADE_OVERLAY  = 2;
static const int DEBUG_INTERVAL_LENGTH  = 3;
static const int DEBUG_DIRECTION_HEATMAP = 4;
static const int DEBUG_MERGE_BOUNDARY   = 5;
static const int DEBUG_DEPTH_BUFFER     = 6;

//──────────────────────────────────────────────────────────────────────────────
// Bindings
//──────────────────────────────────────────────────────────────────────────────

/// scene color buffer — godot's main color attachment.
/// used as a storage image for both reading (imageLoad) and writing (imageStore).
/// this follows the official godot CompositorEffect pattern — one image2D for
/// both reading the existing scene and writing the composited output. perfectly
/// legal in a compute shader since we only access each pixel once and there's
/// no simultaneous read/write conflict (each thread owns its pixel).
[[vk::binding(0, 0)]] RWTexture2D<float4> color_image;

/// irradiance texture computed by the gather pass (rgba16f)
[[vk::binding(1, 0)]] Texture2D<float4> irradiance_input;

/// depth buffer for debug views
[[vk::binding(2, 0)]] Texture2D<float> depth_buffer;

/// cascade 0 texture for debug views
[[vk::binding(3, 0)]] Texture2D<float4> c0_cascade;

/// point sampler
[[vk::binding(4, 0)]] SamplerState point_sampler;

/// per-frame constants
[[vk::binding(0, 1)]] ConstantBuffer<FrameConstants> frame;

/// cascade 0 config for debug views
[[vk::binding(1, 1)]] ConstantBuffer<CascadeConfig> c0_config;

/// push constants
[[vk::push_constant]] CompositePushConstants push;

//──────────────────────────────────────────────────────────────────────────────
// Utility Functions
//──────────────────────────────────────────────────────────────────────────────

/// compute luminance of an RGB color using standard ITU-R BT.709 weights.
///
/// ✨ PURE FUNCTION ✨
///
/// @param[in] color linear RGB color
/// @return scalar luminance value
float luminance(float3 color)
{
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

/// estimate albedo from scene color by removing direct lighting contribution.
///
/// this is a rough approximation: scene_color ≈ albedo × direct_lighting,
/// so albedo ≈ scene_color / luminance(scene_color). this preserves the
/// chrominance while normalizing the brightness.
///
/// clamped to avoid division by zero and excessive amplification in dark areas.
///
/// ✨ PURE FUNCTION ✨
///
/// @param[in] scene_rgb linear scene color (after direct lighting)
/// @return estimated diffuse albedo [0, 1] per channel
float3 estimate_albedo(float3 scene_rgb)
{
    float lum = luminance(scene_rgb);

    // for very dark pixels, assume neutral albedo (prevents noise amplification)
    if (lum < 0.01)
        return float3(0.5);

    // normalize to remove direct lighting intensity
    float3 albedo = scene_rgb / lum;

    // clamp to physically plausible range (no surface reflects > 100%)
    return clamp(albedo, float3(0.0), float3(1.0));
}

/// turbo-style heatmap color (warm colors = high, cool = low).
///
/// ✨ PURE FUNCTION ✨
///
/// @param[in] t value in [0, 1]
/// @return RGB color from blue (0) → green (0.5) → red (1)
float3 heatmap(float t)
{
    t = saturate(t);
    float3 color;
    color.r = saturate(1.5 - abs(t - 1.0) * 3.0);
    color.g = saturate(1.5 - abs(t - 0.5) * 3.0);
    color.b = saturate(1.5 - abs(t - 0.0) * 3.0);
    return color;
}

/// color-coded cascade level visualization.
///
/// ✨ PURE FUNCTION ✨
///
/// @param[in] level cascade level index (0-7)
/// @return distinct RGB color for this cascade level
float3 cascade_color(int level)
{
    // distinct colors for each cascade level
    switch (level)
    {
        case 0: return float3(1.0, 0.2, 0.2);  // red — finest/nearest
        case 1: return float3(1.0, 0.6, 0.1);  // orange
        case 2: return float3(1.0, 1.0, 0.1);  // yellow
        case 3: return float3(0.1, 1.0, 0.1);  // green
        case 4: return float3(0.1, 1.0, 1.0);  // cyan
        case 5: return float3(0.2, 0.4, 1.0);  // blue
        case 6: return float3(0.7, 0.2, 1.0);  // purple
        case 7: return float3(1.0, 0.2, 0.8);  // magenta — coarsest/farthest
        default: return float3(0.5);
    }
}

//──────────────────────────────────────────────────────────────────────────────
// Debug View Rendering
//──────────────────────────────────────────────────────────────────────────────

/// render the appropriate debug view for the current pixel.
///
/// ⚠️ IMPURE FUNCTION (reads textures)
///
/// @param[in] pixel screen coordinate
/// @param[in] scene original scene color
/// @param[in] irradiance computed irradiance at this pixel
/// @return final debug color
float3 render_debug_view(int2 pixel, float3 scene, float3 irradiance)
{
    int debug_mode = frame.debug_view;

    switch (debug_mode)
    {
        case DEBUG_IRRADIANCE_ONLY:
        {
            // show raw irradiance (tone-mapped for display)
            return irradiance / (irradiance + 1.0);
        }

        case DEBUG_CASCADE_OVERLAY:
        {
            // overlay cascade level colors based on probe spatial boundaries
            int2 viewport = int2(frame.viewport_size);
            int2 spatial = int2(c0_config.spatial_res_x, c0_config.spatial_res_y);
            int2 probe_coord = pixel * spatial / viewport;

            // determine which cascade this pixel primarily maps to
            // (based on the angular resolution needed for accurate GI at this distance)
            float depth = depth_buffer.Load(int3(pixel, 0)).x;
            int level = clamp(int(log2(max(1.0 / max(depth, 0.001), 1.0))), 0, int(frame.cascade_count) - 1);

            float3 level_color = cascade_color(level);
            return lerp(scene, level_color, 0.5);
        }

        case DEBUG_INTERVAL_LENGTH:
        {
            // heatmap of irradiance magnitude (proxy for how much indirect light)
            float intensity = luminance(irradiance);
            return heatmap(saturate(intensity * 5.0));
        }

        case DEBUG_DIRECTION_HEATMAP:
        {
            // show directional distribution of c0 radiance at this pixel
            int angular = c0_config.angular_res;
            int2 spatial = int2(c0_config.spatial_res_x, c0_config.spatial_res_y);
            int2 viewport = int2(frame.viewport_size);

            int2 probe = clamp(pixel * spatial / viewport, int2(0), spatial - int2(1));

            float max_rad = 0.001;
            float total_rad = 0.0;
            for (int dy = 0; dy < angular; dy++)
            {
                for (int dx = 0; dx < angular; dx++)
                {
                    int2 texel = int2(probe.x * angular + dx, probe.y * angular + dy);
                    float3 rad = c0_cascade.Load(int3(texel, 0)).rgb;
                    float l = luminance(rad);
                    max_rad = max(max_rad, l);
                    total_rad += l;
                }
            }
            return heatmap(saturate(total_rad / (angular * angular * max_rad)));
        }

        case DEBUG_MERGE_BOUNDARY:
        {
            // highlight probe grid boundaries
            int2 spatial = int2(c0_config.spatial_res_x, c0_config.spatial_res_y);
            int2 viewport = int2(frame.viewport_size);

            float2 probe_pos = float2(pixel) / float2(viewport) * float2(spatial);
            float2 frac = frac(probe_pos);

            // thin lines at probe boundaries
            float boundary = 0.0;
            if (frac.x < 0.05 || frac.x > 0.95 || frac.y < 0.05 || frac.y > 0.95)
                boundary = 1.0;

            return lerp(scene, float3(0, 1, 1), boundary * 0.7);
        }

        case DEBUG_DEPTH_BUFFER:
        {
            // linearized depth visualization
            float d = depth_buffer.Load(int3(pixel, 0)).x;
            // reverse-Z: 1.0 = near, 0.0 = far
            float linear = d; // already in a viewable range for visualization
            return float3(linear);
        }

        default:
            return scene; // should never reach here
    }
}

//──────────────────────────────────────────────────────────────────────────────
// Composite Kernel
//──────────────────────────────────────────────────────────────────────────────

/// compositing pass: blend irradiance with scene color.
///
/// the physically-based indirect lighting equation:
///   output = scene_color + albedo × irradiance × gi_intensity
///
/// this is additive because scene_color already contains direct lighting.
/// the indirect contribution is multiplied by the surface albedo (how much
/// light the surface reflects) and the gi_intensity user control.
///
/// the additive blend means GI only makes the scene brighter, never darker.
/// this is physically correct for adding indirect illumination on top of
/// direct illumination.
///
/// ⚠️ IMPURE FUNCTION (reads + writes scene color)
///
/// @complexity O(viewport_pixels) — one read + one write per pixel
/// @performance target: 0.1-0.2ms at any scale on Vega 8 (trivially cheap)
[numthreads(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID)
{
    int2 pixel = int2(dispatch_id.xy);
    int2 viewport_size = int2(frame.viewport_size);

    // bounds check
    if (pixel.x >= viewport_size.x || pixel.y >= viewport_size.y)
        return;

    // read inputs — color_image is the same RWTexture2D used for output
    // this follows the godot pattern: imageLoad + imageStore on the same image
    float3 scene = color_image[pixel].rgb;
    float4 irr_data = irradiance_input.Load(int3(pixel, 0));
    float3 irradiance = irr_data.rgb;
    float validity = irr_data.a;

    // debug view mode — bypass normal compositing
    if (frame.debug_view != DEBUG_NONE)
    {
        float3 debug_color = render_debug_view(pixel, scene, irradiance);
        color_image[pixel] = float4(debug_color, 1.0);
        return;
    }

    // normal compositing mode
    // skip pixels with no valid irradiance (sky, etc.)
    if (validity < 0.5)
    {
        // scene already in color_image, no write needed — it stays unchanged
        return;
    }

    // estimate surface albedo from scene color
    float3 albedo = estimate_albedo(scene);

    // compute indirect lighting contribution.
    // irradiance is incident energy (E). for a Lambertian surface the
    // reflected outgoing radiance is (albedo / π) × E, not albedo × E.
    // missing the 1/π factor makes bounce light look too hot and cloud-like.
    float gi_intensity = frame.gi_intensity;
    float3 indirect = (albedo * irradiance * gi_intensity) / PI;

    // additive blend: scene already has direct lighting, we add indirect
    float3 final_color = scene + indirect;

    // output (no tone mapping here — let godot's post-processing handle that)
    color_image[pixel] = float4(final_color, 1.0);
}
