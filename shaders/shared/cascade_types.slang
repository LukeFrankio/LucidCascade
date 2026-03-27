//============================================================================
// file: cascade_types.slang
// brief: core radiance cascade data types — the fundamental building blocks
//
// the RadianceInterval is the atomic unit of radiance cascade computation.
// every trace, merge, and gather operation operates on intervals. this
// module defines the interval struct with its compose() operation and
// the cascade/frame configuration structs shared across all passes.
//
// interval composition is ASSOCIATIVE but NOT COMMUTATIVE — order matters!
// near.compose(far) ≠ far.compose(near). this is front-to-back alpha
// compositing, same as Porter-Duff "over" operation. the associativity
// enables arbitrary grouping for parallel reduction in shared memory.
//
// all interval storage uses fp16 (half precision) from the start because
// Alexander's measurements show fp16 halves bandwidth cost (1000ms→500ms)
// and radiance doesn't need >3 significant digits for perceptually correct
// GI. the pack/unpack functions handle the conversion. uwu ✨
//
// author: LukeFrankio
// date: 2025-07-03
// slang version: 1.3+ (latest preferred)
// target: Vulkan SPIR-V
//============================================================================

import common;

//──────────────────────────────────────────────────────────────────────────────
// Radiance Interval — the fundamental RC data type
//──────────────────────────────────────────────────────────────────────────────

/// a radiance interval captures accumulated light and transparency along
/// a ray segment. this is the atomic unit of all RC computation.
///
/// radiance: light accumulated in this interval (emitted + transmitted from behind)
/// transparency: fraction of light that passes through (1.0 = fully transparent)
///
/// the compose() operation implements front-to-back alpha compositing:
///   composed.radiance = near.radiance + near.transparency * far.radiance
///   composed.transparency = near.transparency * far.transparency
///
/// this operation forms a MONOID with identity() as the identity element:
///   compose(identity, x) = x
///   compose(x, identity) = x
///   compose(compose(a, b), c) = compose(a, compose(b, c))  [associative]
///
/// but NOT commutative: compose(a, b) ≠ compose(b, a) in general
struct RadianceInterval
{
    float3 radiance;      ///< accumulated radiance (RGB, linear)
    float transparency;   ///< remaining transparency [0, 1]

    /// compose this (near) interval over a far interval.
    /// front-to-back alpha compositing — the core RC operation.
    ///
    /// ✨ PURE FUNCTION ✨ — no side effects, deterministic
    ///
    /// @param far the interval further from the camera
    /// @return the composed interval representing the full ray segment
    RadianceInterval compose(RadianceInterval far)
    {
        RadianceInterval result;
        result.radiance = this.radiance + this.transparency * far.radiance;
        result.transparency = this.transparency * far.transparency;
        return result;
    }

    /// identity interval: fully transparent, zero radiance.
    /// compose(identity, x) = x, compose(x, identity) = x
    ///
    /// ✨ PURE FUNCTION ✨
    static RadianceInterval identity()
    {
        RadianceInterval result;
        result.radiance = float3(0.0);
        result.transparency = 1.0;
        return result;
    }

    /// create an interval representing an opaque hit (no light passes through)
    ///
    /// ✨ PURE FUNCTION ✨
    ///
    /// @param color the albedo × lighting at the hit point
    static RadianceInterval opaque_hit(float3 color)
    {
        RadianceInterval result;
        result.radiance = color;
        result.transparency = 0.0;
        return result;
    }

    /// create a semi-transparent interval (e.g. foliage, water)
    ///
    /// ✨ PURE FUNCTION ✨
    ///
    /// @param color the filtered color contribution
    /// @param alpha opacity [0, 1] where 1 = fully opaque
    static RadianceInterval translucent_hit(float3 color, float alpha)
    {
        RadianceInterval result;
        result.radiance = color * alpha;
        result.transparency = 1.0 - alpha;
        return result;
    }

    /// pack this interval into a half4 for fp16 texture storage.
    /// saves 50% bandwidth versus float4 — the single biggest optimization
    /// in Alexander's pipeline (1000ms → 500ms).
    ///
    /// ✨ PURE FUNCTION ✨
    half4 pack()
    {
        return half4(
            half(radiance.x),
            half(radiance.y),
            half(radiance.z),
            half(transparency)
        );
    }

    /// unpack from fp16 storage.
    ///
    /// ✨ PURE FUNCTION ✨
    static RadianceInterval unpack(half4 packed)
    {
        RadianceInterval result;
        result.radiance = float3(packed.x, packed.y, packed.z);
        result.transparency = float(packed.w);
        return result;
    }

    /// unpack from a float4 (for when reading from RGBA16F textures
    /// that Godot's RD API returns as float4)
    ///
    /// ✨ PURE FUNCTION ✨
    static RadianceInterval from_float4(float4 v)
    {
        RadianceInterval result;
        result.radiance = v.xyz;
        result.transparency = v.w;
        return result;
    }

    /// pack into float4 for writing to RGBA16F textures
    ///
    /// ✨ PURE FUNCTION ✨
    float4 to_float4()
    {
        return float4(radiance, transparency);
    }
};

//──────────────────────────────────────────────────────────────────────────────
// Cascade Configuration — per-level parameters
//──────────────────────────────────────────────────────────────────────────────

/// configuration for a single cascade level.
/// interval range doubles with each level: [2^k - 1, 2^(k+1) - 1]
/// spatial resolution halves (or stays same depending on branching).
/// angular resolution quadruples (2× per axis) at each level.
struct CascadeConfig
{
    int level;                 ///< cascade index (0 = finest, highest detail)
    float interval_start;      ///< near distance in world units
    float interval_end;        ///< far distance in world units
    int spatial_res_x;         ///< probe grid width
    int spatial_res_y;         ///< probe grid height
    int angular_res;           ///< directions per probe (angular_base * 4^level)
    float texel_size_x;        ///< 1.0 / spatial_res_x
    float texel_size_y;        ///< 1.0 / spatial_res_y
};

/// wrapper struct for passing cascade config array via ConstantBuffer
/// needed because ConstantBuffer wraps a single struct, not an array.
/// ssrc_trace and cascade_merge index into this by cascade level.
struct CascadeConfigArray
{
    CascadeConfig configs[8];  // MAX_CASCADE_COUNT
};

//──────────────────────────────────────────────────────────────────────────────
// Frame Constants — per-frame camera and viewport data
//──────────────────────────────────────────────────────────────────────────────

/// per-frame constants shared across ALL passes.
/// updated once per frame by the C++ side before dispatching any shaders.
/// contains everything the shaders need to reconstruct world positions,
/// project points to screen, and know the current rendering state.
struct FrameConstants
{
    float4x4 view_matrix;               ///< world → camera
    float4x4 projection_matrix;         ///< camera → clip
    float4x4 inv_view_matrix;           ///< camera → world
    float4x4 inv_projection_matrix;     ///< clip → camera
    float4x4 view_projection_matrix;    ///< world → clip (combined)
    float4x4 inv_view_projection_matrix;///< clip → world (combined)

    float2 viewport_size;               ///< full viewport resolution
    float2 inv_viewport_size;           ///< 1.0 / viewport_size

    float2 rc_size;                     ///< RC internal resolution
    float2 inv_rc_size;                 ///< 1.0 / rc_size

    float near_plane;                   ///< camera near clip
    float far_plane;                    ///< camera far clip
    float time;                         ///< elapsed time in seconds
    float delta_time;                   ///< frame delta in seconds

    int cascade_count;                  ///< active cascade levels [3, 8]
    int angular_base;                   ///< c0 angular resolution per axis (4/8/16)
    float gi_intensity;                 ///< irradiance multiplier [0, 3]
    int debug_view;                     ///< debug visualization mode (0 = none)

    int temporal_frame;                 ///< current frame index (mod temporal_frames)
    int temporal_frames;                ///< total frames in temporal cycle [1, 16]
    int sector_casting;                 ///< enable sector-based direction culling
    int bitmask_acceleration;           ///< enable bitmask depth intersection

    float rc_scale;                     ///< RC internal scale factor (0.25-1.0)
    float depth_bias;                   ///< self-occlusion prevention bias
    float normal_bias;                  ///< shadow acne prevention bias
    float _padding;                     ///< alignment to 16-byte boundary
};

//──────────────────────────────────────────────────────────────────────────────
// SSRC Dispatch Configuration — push constants for per-pass dispatch
//──────────────────────────────────────────────────────────────────────────────

/// push constants for depth mip generation pass
struct DepthMipPushConstants
{
    int2 src_size;       ///< source mip level resolution
    int2 dst_size;       ///< destination mip level resolution
    int src_mip;         ///< source mip level index
    int dst_mip;         ///< destination mip level index
    float2 _padding;
};

/// push constants for per-cascade trace dispatch
struct TracePushConstants
{
    int cascade_level;     ///< which cascade we're tracing
    int _pad0;
    float2 _padding;
};

/// push constants for cascade merge dispatch
struct MergePushConstants
{
    int target_level;      ///< cascade being merged INTO (receives far data)
    int source_level;      ///< cascade being merged FROM (provides far data)
    float2 _padding;
};

/// push constants for composite/debug dispatch
struct CompositePushConstants
{
    int debug_mode;        ///< 0=none, 1=cascades, 2=probes, etc.
    float gi_intensity;    ///< final intensity multiplier
    int upscale_mode;      ///< 0=none (same res), 1=bilinear, 2=depth-aware bilateral
    float _padding;
};
