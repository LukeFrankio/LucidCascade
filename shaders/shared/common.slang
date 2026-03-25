//============================================================================
// file: common.slang
// brief: shared types, constants, and utility functions for all RC passes
//
// this module is imported by every compute pass shader in the radiance
// cascades pipeline. it defines the push constant layout, cascade
// parameters, and pure math utility functions that are shared across
// all passes (trace, merge, gather, composite, etc.)
//
// by centralizing these definitions we avoid copy-paste drift between
// passes and ensure all shaders agree on data layout. the CMake build
// system automatically adds shaders/shared/ to the include path via
// -I flag, so passes just do `import common;` uwu ✨
//
// Design decisions:
// - struct-based layout for GPU data (Slang enforces alignment properly)
// - all utility functions are pure (no side effects, no state)
// - constants are compile-time (constexpr in spirit)
// - Slang generics used where type-parameterized math helps
//
// author: LukeFrankio
// date: 2025-07-02
// slang version: 1.3+ (latest preferred, nightly accepted!)
// target: Vulkan SPIR-V (via Slang cross-compiler)
//============================================================================

//──────────────────────────────────────────────────────────────────────────────
// Constants
//──────────────────────────────────────────────────────────────────────────────

/// pi constants (because Slang doesn't have built-in π)
static const float PI         = 3.14159265358979323846;
static const float TWO_PI     = 6.28318530717958647692;
static const float HALF_PI    = 1.57079632679489661923;
static const float INV_PI     = 0.31830988618379067154;
static const float INV_TWO_PI = 0.15915494309189533577;

/// golden ratio — useful for low-discrepancy sampling
static const float PHI = 1.61803398874989484820;

/// small epsilon for floating point comparisons
static const float EPSILON = 1e-6;

/// maximum number of radiance cascades supported
static const int MAX_CASCADE_COUNT = 8;

/// workgroup size — all passes use 8×8×1
/// this is a shared constant to ensure merge/gather/composite all agree
static const int WORKGROUP_SIZE_X = 8;
static const int WORKGROUP_SIZE_Y = 8;

//──────────────────────────────────────────────────────────────────────────────
// Shared Data Structures
//──────────────────────────────────────────────────────────────────────────────

/// push constants shared by all passes
/// must match the C++ side push constant layout in rc_effect.cpp
struct PassPushConstants
{
    float2 raster_size;          ///< framebuffer resolution (after 3D scaling)
    float2 inv_raster_size;      ///< 1.0 / raster_size (precomputed to avoid division)
};

/// per-cascade parameters (passed via uniform buffer)
/// each cascade level has its own interval range and angular resolution
struct CascadeParams
{
    float interval_start;        ///< near distance for this cascade's intervals
    float interval_end;          ///< far distance for this cascade's intervals
    int angular_resolution;      ///< number of directional bins (rays per probe)
    int probe_spacing;           ///< texel spacing between probes at this level
    float2 cascade_size;         ///< texture dimensions for this cascade level
    float2 inv_cascade_size;     ///< 1.0 / cascade_size
};

/// global RC configuration (passed via uniform buffer)
struct RCConfig
{
    int cascade_count;           ///< active number of cascades [3, 8]
    int branching_factor;        ///< directional splitting factor (typically 4)
    float gi_intensity;          ///< global irradiance multiplier [0, 3]
    float depth_bias;            ///< bias to prevent self-occlusion
    float normal_bias;           ///< offset along normal to prevent shadow acne
    float max_trace_distance;    ///< maximum ray distance in world units
    float2 _padding;             ///< alignment padding to 16 bytes
};

//──────────────────────────────────────────────────────────────────────────────
// Pure Utility Functions
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief converts a linear direction angle to a 2D unit vector
 *
 * ✨ PURE FUNCTION ✨
 *
 * @param angle the angle in radians [0, 2π)
 * @return unit vector pointing in that direction
 */
float2 angle_to_direction(float angle)
{
    return float2(cos(angle), sin(angle));
}

/**
 * @brief converts screen-space UV [0,1]² to pixel coordinates
 *
 * ✨ PURE FUNCTION ✨
 *
 * @param uv normalized texture coordinates
 * @param resolution texture dimensions in pixels
 * @return integer pixel coordinates
 */
int2 uv_to_pixel(float2 uv, float2 resolution)
{
    return int2(uv * resolution);
}

/**
 * @brief converts pixel coordinates to screen-space UV [0,1]²
 *
 * ✨ PURE FUNCTION ✨
 *
 * @param pixel integer pixel coordinates
 * @param inv_resolution 1.0 / texture dimensions (precomputed)
 * @return normalized texture coordinates
 */
float2 pixel_to_uv(int2 pixel, float2 inv_resolution)
{
    return (float2(pixel) + 0.5) * inv_resolution;
}

/**
 * @brief linearizes a depth buffer value using near/far planes
 *
 * ✨ PURE FUNCTION ✨
 *
 * godot's depth buffer stores hyperbolic depth (1/z mapped to [0,1]).
 * this function converts it back to linear eye-space depth for
 * accurate distance calculations in ray tracing.
 *
 * @param depth raw depth buffer value [0, 1]
 * @param near near plane distance
 * @param far far plane distance
 * @return linear depth in world units
 */
float linearize_depth(float depth, float near, float far)
{
    return near * far / (far - depth * (far - near));
}

/**
 * @brief computes the cascade interval range for a given level
 *
 * ✨ PURE FUNCTION ✨
 *
 * radiance cascades use geometric doubling: cascade N covers the
 * interval [base * 2^N, base * 2^(N+1)]. this gives us logarithmic
 * coverage of the distance field — close intervals are short (high
 * detail) and far intervals are long (coarse but cheap).
 *
 * @param cascade_level the cascade index (0 = finest/nearest)
 * @param base_interval the finest cascade's interval length
 * @return float2 (interval_start, interval_end)
 *
 * @note the geometric doubling is what makes RC O(n log n) instead of O(n²)
 */
float2 cascade_interval_range(int cascade_level, float base_interval)
{
    float scale = float(1 << cascade_level);  ///< 2^level
    float start = base_interval * scale;
    float end   = base_interval * scale * 2.0;
    return float2(start, end);
}

/**
 * @brief computes the angular resolution for a given cascade level
 *
 * ✨ PURE FUNCTION ✨
 *
 * finer cascades (lower index) trace more directions because they cover
 * shorter intervals where angular precision matters. the branching factor
 * determines how many directions are added per level (typically 4×).
 *
 * @param cascade_level the cascade index (0 = finest)
 * @param base_directions number of directions at the coarsest level
 * @param branching_factor directional splitting per level (typically 4)
 * @param total_cascades total number of cascades
 * @return number of directional bins at this cascade level
 */
int cascade_angular_resolution(int cascade_level, int base_directions,
                                int branching_factor, int total_cascades)
{
    /// directions multiply by branching_factor for each level closer to camera
    /// coarsest cascade (highest index) has base_directions
    /// finest cascade (index 0) has base_directions * branching_factor^(N-1)
    int levels_from_coarsest = total_cascades - 1 - cascade_level;
    int directions = base_directions;
    for (int i = 0; i < levels_from_coarsest; i++)
    {
        directions *= branching_factor;
    }
    return directions;
}

/**
 * @brief low-discrepancy rotation using golden angle
 *
 * ✨ PURE FUNCTION ✨
 *
 * applies temporal jitter to ray directions using the golden angle
 * (2π / φ²) which produces maximally-spaced samples. this reduces
 * banding artifacts in the cascade trace by ensuring consecutive
 * frames sample different directions.
 *
 * @param base_angle the nominal ray direction angle
 * @param frame_index the current frame number (for temporal offset)
 * @return jittered angle in [0, 2π)
 */
float golden_angle_jitter(float base_angle, int frame_index)
{
    /// golden angle ≈ 2.39996... radians
    float golden_angle = TWO_PI / (PHI * PHI);
    float jitter = fmod(float(frame_index) * golden_angle, TWO_PI);
    return fmod(base_angle + jitter, TWO_PI);
}
