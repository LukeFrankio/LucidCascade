//============================================================================
// file: interval_math.slang
// brief: bitmask acceleration and interval utility functions
//
// bitmask acceleration encodes depth occupancy as 64-bit bitmasks, enabling
// instant interval-depth intersection via bitwise operations instead of
// per-step sampling. this takes the optimization from sectors (20ms) down
// to bitmasks (10ms) in Alexander's pipeline measurements.
//
// the idea: divide each ray's interval range into 64 equal segments.
// for each segment, check if there's geometry at that depth. encode this
// as a 64-bit mask. then interval intersection is just a bitwise AND
// between the ray's interval mask and the depth occupancy mask +
// findFirstSet() to get the nearest hit.
//
// combined with sector casting (~75% direction skip) and fp16 storage
// (~50% bandwidth reduction), bitmask acceleration completes the
// optimization path: naive(1000ms) → fp16(500ms) → sectors(20ms)
// → bitmasks(10ms). missing ANY step prevents real-time. uwu ✨
//
// author: LukeFrankio
// date: 2025-07-03
// target: Vulkan SPIR-V (requires VK_KHR_shader_atomic_int64 for sparse tiers)
//============================================================================

import common;
import cascade_types;

//──────────────────────────────────────────────────────────────────────────────
// Bitmask Depth Encoding
//──────────────────────────────────────────────────────────────────────────────

/// encode a linear depth value into a 64-bit occupancy bitmask.
///
/// divides the [near, far] range into 64 equal bins. the bit at position
/// floor((depth - near) / (far - near) * 64) is set if there's geometry
/// at that depth.
///
/// ✨ PURE FUNCTION ✨
///
/// @param depth linear depth value
/// @param near near bound of the interval
/// @param far far bound of the interval
/// @return single-bit mask at the depth's position
uint64_t depth_to_bitmask(float depth, float near, float far)
{
    float t = clamp((depth - near) / (far - near), 0.0, 1.0);
    int bit = clamp(int(t * 64.0), 0, 63);
    return uint64_t(1) << uint64_t(bit);
}

/// encode a depth range (min/max from hierarchical mip) into a bitmask.
/// all bits between min and max positions are set.
///
/// ✨ PURE FUNCTION ✨
///
/// @param depth_min minimum depth in the tile
/// @param depth_max maximum depth in the tile
/// @param near interval near bound
/// @param far interval far bound
/// @return contiguous bitmask covering the depth range
uint64_t depth_range_to_bitmask(float depth_min, float depth_max, float near, float far)
{
    float range = far - near;
    if (range < EPSILON) return uint64_t(0);

    float t_min = clamp((depth_min - near) / range, 0.0, 1.0);
    float t_max = clamp((depth_max - near) / range, 0.0, 1.0);

    int bit_min = clamp(int(t_min * 64.0), 0, 63);
    int bit_max = clamp(int(t_max * 64.0), 0, 63);

    // create mask with bits [bit_min, bit_max] set
    // formula: ((1 << (max - min + 1)) - 1) << min
    if (bit_min > bit_max) return uint64_t(0);

    int span = bit_max - bit_min + 1;
    uint64_t mask;
    if (span >= 64)
    {
        mask = ~uint64_t(0);  // all bits set
    }
    else
    {
        mask = (uint64_t(1) << uint64_t(span)) - uint64_t(1);
        mask <<= uint64_t(bit_min);
    }
    return mask;
}

//──────────────────────────────────────────────────────────────────────────────
// Bitmask Intersection Operations
//──────────────────────────────────────────────────────────────────────────────

/// find the nearest hit position in a bitmask.
///
/// returns the bit position of the first set bit (nearest geometry),
/// or -1 if the mask is empty (no geometry in this interval).
///
/// uses findFirstSet intrinsic which maps to GLSL findLSB / SPIR-V
/// OpBitFieldUExtract — single hardware instruction on most GPUs.
///
/// ✨ PURE FUNCTION ✨
///
/// @param mask occupancy bitmask
/// @return bit position of first hit [0, 63], or -1 if no hit
int find_nearest_hit(uint64_t mask)
{
    if (mask == uint64_t(0)) return -1;

    // split into low and high 32-bit words
    uint lo = uint(mask & uint64_t(0xFFFFFFFF));
    uint hi = uint(mask >> uint64_t(32));

    if (lo != 0u)
        return int(firstbithigh(lo & (~lo + 1u)));  // find LSB position
    else
        return 32 + int(firstbithigh(hi & (~hi + 1u)));
}

/// find nearest hit using the simpler approach: count trailing zeros.
///
/// ✨ PURE FUNCTION ✨
///
/// @param mask occupancy bitmask
/// @return bit position [0, 63] of first set bit, or 64 if empty
int count_trailing_zeros_64(uint64_t mask)
{
    if (mask == uint64_t(0)) return 64;

    uint lo = uint(mask & uint64_t(0xFFFFFFFF));
    uint hi = uint(mask >> uint64_t(32));

    if (lo != 0u)
    {
        // count trailing zeros in low word
        return int(firstbitlow(lo));
    }
    else
    {
        return 32 + int(firstbitlow(hi));
    }
}

/// intersect a ray's active interval with the depth occupancy mask.
///
/// the ray interval mask has bits set where the ray IS active (wants to sample).
/// the depth occupancy mask has bits set where geometry EXISTS.
/// AND them together → bits set where both ray is looking AND geometry exists.
/// find first set bit → nearest hit distance.
///
/// ✨ PURE FUNCTION ✨
///
/// @param ray_mask bits where ray is active (within interval range)
/// @param depth_mask bits where geometry exists (from depth buffer)
/// @return intersection mask (bits where potential hits exist)
uint64_t intersect_masks(uint64_t ray_mask, uint64_t depth_mask)
{
    return ray_mask & depth_mask;
}

//──────────────────────────────────────────────────────────────────────────────
// Ray Interval to Bitmask
//──────────────────────────────────────────────────────────────────────────────

/// create a bitmask representing a ray's active interval.
///
/// bits are set for the range [interval_start, interval_end] of the
/// cascade, mapped to [0, 63] bit positions.
///
/// ✨ PURE FUNCTION ✨
///
/// @param t_start start of ray interval (normalized [0, 1] within depth range)
/// @param t_end end of ray interval (normalized [0, 1] within depth range)
/// @return bitmask with bits set in [t_start*64, t_end*64]
uint64_t interval_to_bitmask(float t_start, float t_end)
{
    int bit_start = clamp(int(t_start * 64.0), 0, 63);
    int bit_end = clamp(int(t_end * 64.0), 0, 63);

    if (bit_start > bit_end) return uint64_t(0);

    int span = bit_end - bit_start + 1;
    uint64_t mask;
    if (span >= 64)
    {
        mask = ~uint64_t(0);
    }
    else
    {
        mask = (uint64_t(1) << uint64_t(span)) - uint64_t(1);
        mask <<= uint64_t(bit_start);
    }
    return mask;
}

//──────────────────────────────────────────────────────────────────────────────
// Hit Distance Reconstruction
//──────────────────────────────────────────────────────────────────────────────

/// convert a bitmask bit position back to a parametric distance within
/// the interval.
///
/// ✨ PURE FUNCTION ✨
///
/// @param bit_position position of the hit bit [0, 63]
/// @param interval_start cascade interval start distance
/// @param interval_end cascade interval end distance
/// @return reconstructed world-space hit distance
float bit_to_distance(int bit_position, float interval_start, float interval_end)
{
    float t = (float(bit_position) + 0.5) / 64.0;
    return lerp(interval_start, interval_end, t);
}

//──────────────────────────────────────────────────────────────────────────────
// Interval Bilinear Interpolation
//──────────────────────────────────────────────────────────────────────────────

/// bilinearly interpolate 4 radiance intervals.
///
/// ✨ PURE FUNCTION ✨
///
/// @param i00 bottom-left interval
/// @param i10 bottom-right interval
/// @param i01 top-left interval
/// @param i11 top-right interval
/// @param frac fractional position within the cell [0, 1]²
/// @return interpolated interval
RadianceInterval bilinear_interval(
    RadianceInterval i00,
    RadianceInterval i10,
    RadianceInterval i01,
    RadianceInterval i11,
    float2 frac)
{
    RadianceInterval result;
    result.radiance = lerp(
        lerp(i00.radiance, i10.radiance, frac.x),
        lerp(i01.radiance, i11.radiance, frac.x),
        frac.y
    );
    result.transparency = lerp(
        lerp(i00.transparency, i10.transparency, frac.x),
        lerp(i01.transparency, i11.transparency, frac.x),
        frac.y
    );
    return result;
}
