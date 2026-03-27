//============================================================================
// file: depth_utils.slang
// brief: depth buffer reconstruction utilities for screen-space RC
//
// Godot 4.6 uses REVERSE-Z depth (near=1.0, far=0.0) with an infinite
// far plane by default. this module handles all the depth format
// peculiarities so other shaders can just call reconstruct_position()
// and get_linear_depth() without worrying about the projection math.
//
// normal reconstruction uses the cross-product-of-derivatives method:
// for each pixel, compute screen-space partial derivatives of the
// reconstructed 3D position, then cross product gives the face normal.
// this is cheaper than storing a G-buffer normal texture and good
// enough for irradiance gathering (we don't need sub-pixel normals).
//
// author: LukeFrankio
// date: 2025-07-03
// target: Vulkan SPIR-V
//============================================================================

import common;
import cascade_types;

//──────────────────────────────────────────────────────────────────────────────
// Depth Linearization — Godot's reverse-Z to linear depth
//──────────────────────────────────────────────────────────────────────────────

/// convert Godot's reverse-Z depth [1=near, 0=far] to linear eye-space depth.
///
/// Godot 4.6 uses reverse-Z with infinite far plane:
///   clip.z = near / eye_z  (after perspective divide)
/// so:
///   eye_z = near / ndc_depth
///
/// ✨ PURE FUNCTION ✨
///
/// @param depth raw depth buffer value [0, 1] (reverse-Z)
/// @param near_plane camera near clip distance
/// @return linear depth in eye space (positive, increasing away from camera)
float linearize_depth(float depth, float near_plane)
{
    // guard against division by zero at the far plane (depth ≈ 0)
    return near_plane / max(depth, EPSILON);
}

/// convert linear eye-space depth back to reverse-Z NDC depth.
///
/// ✨ PURE FUNCTION ✨
///
/// @param linear_depth positive eye-space depth
/// @param near_plane camera near clip distance
/// @return reverse-Z depth [0, 1]
float depth_to_ndc(float linear_depth, float near_plane)
{
    return near_plane / max(linear_depth, EPSILON);
}

//──────────────────────────────────────────────────────────────────────────────
// World Position Reconstruction
//──────────────────────────────────────────────────────────────────────────────

/// reconstruct world-space position from screen UV + depth.
///
/// pipeline: UV + depth → NDC → clip → eye → world
///
/// ✨ PURE FUNCTION ✨
///
/// @param uv screen-space UV coordinates [0, 1]²
/// @param depth raw depth buffer value (reverse-Z)
/// @param inv_vp inverse view-projection matrix
/// @return world-space 3D position
float3 reconstruct_world_position(float2 uv, float depth, float4x4 inv_vp)
{
    // UV [0,1] → NDC [-1,1]
    // Godot's Vulkan projection already includes the Y negate
    // (P[1][1] is negative), so we do NOT flip Y here — the
    // projection matrix handles the Vulkan coordinate convention.
    float2 ndc_xy = uv * 2.0 - 1.0;

    // NDC + depth → clip space (depth is already in [0,1] for Vulkan)
    float4 clip = float4(ndc_xy, depth, 1.0);

    // clip → world via inverse view-projection
    float4 world_h = mul(inv_vp, clip);
    return world_h.xyz / world_h.w;
}

/// reconstruct view-space (eye-space) position from screen UV + depth.
///
/// ✨ PURE FUNCTION ✨
///
/// @param uv screen-space UV [0, 1]²
/// @param depth raw depth buffer value (reverse-Z)
/// @param inv_proj inverse projection matrix
/// @return view-space 3D position (z is negative, pointing into screen)
float3 reconstruct_view_position(float2 uv, float depth, float4x4 inv_proj)
{
    // UV [0,1] → NDC [-1,1] — no Y flip needed, Godot's projection
    // already includes the Vulkan Y negate (P[1][1] is negative)
    float2 ndc_xy = uv * 2.0 - 1.0;

    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 view_h = mul(inv_proj, clip);
    return view_h.xyz / view_h.w;
}

//──────────────────────────────────────────────────────────────────────────────
// Normal Reconstruction from Depth
//──────────────────────────────────────────────────────────────────────────────

/// reconstruct surface normal from depth buffer using screen-space derivatives.
///
/// uses the "improved cross-product" method: for each pixel, we reconstruct
/// positions at (x±1, y) and (x, y±1), then compute the cross product of
/// the tangent vectors. we pick the shortest pair of tangents to minimize
/// artifacts at depth discontinuities (edges).
///
/// this avoids needing a G-buffer normal texture, saving one full-res
/// texture read per pixel. for GI purposes (cosine-weighted hemispheric
/// integration) this quality is more than sufficient.
///
/// ✨ PURE FUNCTION ✨ (reads from provided positions, no texture access)
///
/// @param pos_c center pixel world position
/// @param pos_l left pixel world position
/// @param pos_r right pixel world position
/// @param pos_d down pixel world position
/// @param pos_u up pixel world position
/// @return normalized world-space surface normal
float3 reconstruct_normal_from_positions(
    float3 pos_c,
    float3 pos_l,
    float3 pos_r,
    float3 pos_d,
    float3 pos_u)
{
    // compute tangent vectors in both directions
    float3 ddx_pos = pos_r - pos_c;
    float3 ddx_neg = pos_c - pos_l;
    float3 ddy_pos = pos_u - pos_c;
    float3 ddy_neg = pos_c - pos_d;

    // pick the shortest tangent in each axis to minimize edge artifacts
    float3 dx = (dot(ddx_pos, ddx_pos) < dot(ddx_neg, ddx_neg)) ? ddx_pos : ddx_neg;
    float3 dy = (dot(ddy_pos, ddy_pos) < dot(ddy_neg, ddy_neg)) ? ddy_pos : ddy_neg;

    // cross product gives the surface normal
    float3 normal = cross(dy, dx);

    return normalize(normal);
}

/// project a world-space position to screen UV coordinates.
///
/// ✨ PURE FUNCTION ✨
///
/// @param world_pos 3D world position
/// @param vp view-projection matrix
/// @return screen UV [0, 1]² (may be outside viewport)
float2 project_to_screen(float3 world_pos, float4x4 vp)
{
    float4 clip = mul(vp, float4(world_pos, 1.0));
    float2 ndc = clip.xy / clip.w;
    // No Y flip — Godot's Vulkan projection already includes the
    // Y negate (P[1][1] is negative), so NDC directly maps to
    // Vulkan texture UV convention: y=0 at top, y=1 at bottom.
    return ndc * 0.5 + 0.5;
}

/// check if a UV coordinate is within [0, 1]² (on screen)
///
/// ✨ PURE FUNCTION ✨
bool is_on_screen(float2 uv)
{
    return all(uv >= float2(0.0)) && all(uv <= float2(1.0));
}
