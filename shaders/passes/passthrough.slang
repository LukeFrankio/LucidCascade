//============================================================================
// file: passthrough.slang
// brief: Phase 1 passthrough compute shader — validates the pipeline works
//
// this is the absolute minimum compute shader needed to prove the
// CompositorEffect → compute pipeline → framebuffer write path works.
// it reads the color buffer, applies a subtle tint (configurable via
// push constant), and writes back. when the tint is visible on screen,
// we know the full pipeline from GDExtension to GPU and back is working.
//
// in Phase 2 this gets replaced by the real RC cascade merge/composite
// shaders. but for Phase 1, seeing a green-ish tint on the screen means
// "the mod's compute pipeline is alive and writing to the framebuffer."
//
// Design decisions:
// - Slang because it compiles to SPIR-V with better type safety, generics,
//   and cross-platform support (GLSL is legacy cope uwu)
// - [numthreads(8, 8, 1)] matches post_process_shader.gd workgroup size
// - push constant for raster_size matches the existing PostProcessShader
// - RWTexture2D<float4> for the HDR color buffer (rgba16f backing)
//
// compile to SPIR-V with:
//   slangc passthrough.slang -target spirv -o passthrough.spv -emit-spirv-directly -O2
//
// @note this shader intentionally does almost nothing — it's a pipeline test
// @note CMakeLists.txt auto-compiles all shaders/passes/*.slang → SPIR-V
//
// author: LukeFrankio
// date: 2025-07-02
// slang version: 1.3+ (latest preferred, nightly accepted!)
// target: Vulkan SPIR-V (via Slang cross-compiler)
//============================================================================

/// push constants — sent from the CompositorEffect each frame
/// raster_size is the framebuffer resolution (after 3D scaling)
/// the reserved float2 maintains 16-byte alignment for the block
struct PushConstants
{
    float2 raster_size;   ///< framebuffer width/height in pixels
    float2 reserved;      ///< padding for 16-byte alignment
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

/// set 0, binding 0: depth buffer sampler (read-only)
/// bound to the depth layer from render_scene_buffers.get_depth_layer()
[[vk::binding(0, 0)]]
Texture2D<float> depth_buffer;

/// sampler for depth buffer reads
[[vk::binding(0, 0)]]
SamplerState depth_sampler;

/// set 1, binding 0: color buffer (read-write)
/// the framebuffer color attachment that we read from and write back to
/// format is rgba16f because godot uses HDR internally
[[vk::binding(0, 1)]]
RWTexture2D<float4> color_buffer;

/**
 * @brief Main compute shader entry point — passthrough with tint
 *
 * ✨ PURE FUNCTION (within GPU execution model) ✨
 *
 * reads the current pixel color, applies a very subtle green tint
 * (multiplies G channel by 1.02), and writes back. the tint is
 * intentionally tiny so it doesn't ruin the visuals but is still
 * detectable when comparing screenshots with/without the mod.
 *
 * removing the tint (setting factor to 1.0) makes this a true
 * passthrough that proves the pipeline works without visual change.
 *
 * @param dispatch_id thread ID from compute dispatch (pixel coordinate)
 *
 * @note SV_DispatchThreadID.xy gives the pixel coordinate
 * @note early-out for pixels outside the framebuffer prevents OOB writes
 */
[numthreads(8, 8, 1)]
void computeMain(uint3 dispatch_id : SV_DispatchThreadID)
{
    /// the pixel coordinate we're processing
    int2 pixel = int2(dispatch_id.xy);

    /// early-out: don't process pixels outside the framebuffer
    /// this handles the case where dispatch size rounds up past raster_size
    if (pixel.x >= int(pc.raster_size.x) || pixel.y >= int(pc.raster_size.y))
    {
        return;
    }

    /// read the current pixel color from the HDR color buffer
    float4 color = color_buffer[pixel];

    /// Phase 1 tint — a subtle green shift to prove the pipeline works
    /// change this to 1.0 (no tint) once pipeline is verified
    /// change this to something dramatic (e.g. 2.0) for debugging
    float gi_tint_factor = 1.02;
    color.g *= gi_tint_factor;

    /// write the (barely) modified pixel back
    color_buffer[pixel] = color;
}
