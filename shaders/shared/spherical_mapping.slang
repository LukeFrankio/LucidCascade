//============================================================================
// file: spherical_mapping.slang
// brief: equal-area spherical direction encoding and decoding
//
// maps between direction vectors and integer indices for the angular
// dimension of radiance cascade probes. uses an equal-area mapping
// (uniform cos(θ) × φ) to avoid the polar singularity problem that
// plagues naive lat/long parameterizations.
//
// the mapping divides the sphere into N×N equal-area cells where N is
// the angular resolution per axis. for screen-space RC, we typically
// only need the hemisphere visible from the camera, but for completeness
// the full sphere is supported.
//
// for 2D screen-space RC, directions are on the unit circle (not sphere).
// the 3D direction functions are included for future hybrid/sparse tiers.
//
// author: LukeFrankio
// date: 2025-07-03
// target: Vulkan SPIR-V
//============================================================================

import common;

//──────────────────────────────────────────────────────────────────────────────
// 2D Direction Mapping (Screen-Space RC)
//──────────────────────────────────────────────────────────────────────────────

/// convert a direction index to a 2D unit direction vector.
/// distributes N directions uniformly around the unit circle.
///
/// ✨ PURE FUNCTION ✨
///
/// @param index direction index [0, num_directions)
/// @param num_directions total number of angular bins
/// @return unit direction vector on the 2D unit circle
float2 direction_from_index_2d(int index, int num_directions)
{
    float angle = (float(index) + 0.5) * TWO_PI / float(num_directions);
    return float2(cos(angle), sin(angle));
}

/// convert a 2D unit direction to the nearest direction index.
///
/// ✨ PURE FUNCTION ✨
///
/// @param dir 2D unit direction vector
/// @param num_directions total angular bins
/// @return index [0, num_directions)
int index_from_direction_2d(float2 dir, int num_directions)
{
    float angle = atan2(dir.y, dir.x);
    if (angle < 0.0) angle += TWO_PI;
    return int(angle * float(num_directions) / TWO_PI) % num_directions;
}

//──────────────────────────────────────────────────────────────────────────────
// 3D Direction Mapping (World-Space RC)
//──────────────────────────────────────────────────────────────────────────────

/// convert a direction index to a 3D unit direction vector.
///
/// uses equal-area mapping: cos(θ) is uniformly distributed in [-1, 1]
/// and φ is uniformly distributed in [0, 2π). this ensures each direction
/// subtends the same solid angle — critical for unbiased irradiance
/// integration.
///
/// the grid is N×N where N = angular_res_per_axis:
///   row = index / N  → maps to cos(θ)
///   col = index % N  → maps to φ
///
/// ✨ PURE FUNCTION ✨
///
/// @param index linear direction index [0, N*N)
/// @param n angular resolution per axis
/// @return unit direction vector on the 3D unit sphere
float3 direction_from_index_3d(int index, int n)
{
    int row = index / n;
    int col = index % n;

    // uniform cos(θ) in [-1, 1]
    float cos_theta = 1.0 - (float(row) + 0.5) * 2.0 / float(n);
    float sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));

    // uniform φ in [0, 2π)
    float phi = (float(col) + 0.5) * TWO_PI / float(n);

    return float3(
        sin_theta * cos(phi),
        sin_theta * sin(phi),
        cos_theta
    );
}

/// convert a 3D direction to the nearest direction index (inverse mapping).
///
/// ✨ PURE FUNCTION ✨
///
/// @param dir unit direction vector (normalized)
/// @param n angular resolution per axis
/// @return linear direction index [0, N*N)
int index_from_direction_3d(float3 dir, int n)
{
    float cos_theta = clamp(dir.z, -1.0, 1.0);
    int row = clamp(int((1.0 - cos_theta) * 0.5 * float(n)), 0, n - 1);

    float phi = atan2(dir.y, dir.x);
    if (phi < 0.0) phi += TWO_PI;
    int col = clamp(int(phi * float(n) / TWO_PI), 0, n - 1);

    return row * n + col;
}

/// compute the solid angle subtended by one direction cell.
/// for equal-area mapping, all cells subtend the same solid angle.
///
/// ✨ PURE FUNCTION ✨
///
/// @param n angular resolution per axis
/// @return solid angle per direction cell (steradians for 3D, radians for 2D)
float solid_angle_per_direction(int n)
{
    // full sphere = 4π steradians, divided into N² cells
    return 4.0 * PI / float(n * n);
}

/// compute the solid angle for a 2D direction cell.
///
/// ✨ PURE FUNCTION ✨
///
/// @param num_directions total angular bins around the circle
/// @return angle per direction (radians)
float arc_per_direction_2d(int num_directions)
{
    return TWO_PI / float(num_directions);
}

//──────────────────────────────────────────────────────────────────────────────
// Sector Casting Helpers
//──────────────────────────────────────────────────────────────────────────────

/// determine if a direction should be traced given the surface normal.
///
/// sector casting skips directions that face >90° away from the surface
/// normal, since those directions can't contribute to outgoing irradiance
/// (they'd be tracing INTO the surface). saves ~75% of traces for typical
/// geometry (only hemisphere facing outward contributes).
///
/// ✨ PURE FUNCTION ✨
///
/// @param dir the trace direction (unit vector)
/// @param normal surface normal at the probe (unit vector)
/// @return true if this direction should be traced
bool should_trace_direction(float3 dir, float3 normal)
{
    return dot(dir, normal) > 0.0;
}

/// 2D version of sector casting for screen-space RC.
///
/// ✨ PURE FUNCTION ✨
///
/// @param dir 2D trace direction (unit vector)
/// @param normal 2D surface normal (unit vector, xy components)
/// @return true if this direction should be traced
bool should_trace_direction_2d(float2 dir, float2 normal)
{
    return dot(dir, normal) > 0.0;
}

/// compute the sector mask: a bitmask indicating which directions
/// are in the outward hemisphere of the given normal.
///
/// ✨ PURE FUNCTION ✨
///
/// @param normal surface normal (3D unit vector)
/// @param n angular resolution per axis
/// @return bitmask where bit i is set if direction i is in outward hemisphere
uint sector_mask_3d(float3 normal, int n)
{
    uint mask = 0u;
    int total = n * n;
    for (int i = 0; i < min(total, 32); i++)
    {
        float3 dir = direction_from_index_3d(i, n);
        if (dot(dir, normal) > 0.0)
            mask |= (1u << uint(i));
    }
    return mask;
}
