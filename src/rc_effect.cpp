/**
 * @file rc_effect.cpp
 * @brief RadianceCascadeEffect implementation — full Phase 2 SSRC GPU dispatch
 *
 * implements the 5-pass Screen-Space Radiance Cascades compute pipeline:
 *   Pass 1: Depth mip generation (hierarchical min/max depth)
 *   Pass 2: Screen-space interval tracing per cascade level
 *   Pass 3: Top-down cascade merging (far → near composition)
 *   Pass 4: Per-pixel irradiance gathering from merged cascade 0
 *   Pass 5: Scene color compositing with debug visualization
 *
 * all GPU resources (shaders, pipelines, textures, buffers, samplers) are
 * lazily created on first render callback and reallocated when the viewport
 * resizes. the destructor frees everything via RenderingDevice::free_rid().
 *
 * shader SPIR-V bytecode is loaded from pre-compiled .spv files in shaders/compiled/.
 * this avoids runtime GLSL compilation and ensures consistent optimization.
 *
 * the implementation uses Godot's RenderingDevice API exclusively:
 * - RDShaderSPIRV for loading compute shaders
 * - compute_pipeline_create for pipeline objects
 * - compute_list_* for dispatch command recording
 * - uniform_buffer_create + buffer_update for constant data upload
 * - texture_create for intermediate render targets
 * - uniform_set_create for descriptor set binding
 *
 * performance targets (50% render scale on AMD Vega 8):
 *   depth mips:     ~0.4ms
 *   interval trace: ~2.5ms (largest cost — N cascades × probes × directions)
 *   cascade merge:  ~0.8ms
 *   irradiance:     ~1.5ms
 *   composite:      ~0.3ms
 *   total:          ~5.5ms (well within 16ms budget)
 *
 * @author LukeFrankio
 * @date 2025-07-03
 * @version 0.2.0
 *
 * @note uses Godot 4.6 CompositorEffect + RenderingDevice API
 * @note requires Vulkan 1.3+ compute shader support
 * @note all GPU resources owned by this class — freed in destructor
 */

#include "rc_effect.h"

#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/render_scene_data.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/rd_shader_spirv.hpp>
#include <godot_cpp/classes/rd_texture_format.hpp>
#include <godot_cpp/classes/rd_texture_view.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/rd_sampler_state.hpp>
#include <godot_cpp/variant/projection.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <cmath>
#include <cstring>

using namespace godot;

//──────────────────────────────────────────────────────────────────────────────
// Helper: convert Projection (column-major Vector4[4]) to float[16]
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Copy a Godot Projection matrix into a float[16] array (column-major)
 *
 * Projection stores data as columns[4] of Vector4. each Vector4 has x,y,z,w.
 * we write them sequentially: col0.x, col0.y, col0.z, col0.w, col1.x, ...
 *
 * ✨ PURE FUNCTION ✨ — no side effects, just memory copy
 *
 * @param[in] p_proj the Godot Projection matrix
 * @param[out] p_out float[16] destination array
 */
static void projection_to_float16(const Projection &p_proj, float *p_out) {
    for (int col = 0; col < 4; col++) {
        p_out[col * 4 + 0] = static_cast<float>(p_proj.columns[col].x);
        p_out[col * 4 + 1] = static_cast<float>(p_proj.columns[col].y);
        p_out[col * 4 + 2] = static_cast<float>(p_proj.columns[col].z);
        p_out[col * 4 + 3] = static_cast<float>(p_proj.columns[col].w);
    }
}

/**
 * @brief Convert a Transform3D to a float[16] column-major matrix
 *
 * Transform3D has basis (3×3 rotation, stored as rows[3] of Vector3) and
 * origin (translation Vector3). we construct a 4×4 column-major matrix:
 *
 *   col0 = (basis.rows[0].x, basis.rows[1].x, basis.rows[2].x, 0)
 *   col1 = (basis.rows[0].y, basis.rows[1].y, basis.rows[2].y, 0)
 *   col2 = (basis.rows[0].z, basis.rows[1].z, basis.rows[2].z, 0)
 *   col3 = (origin.x,        origin.y,        origin.z,        1)
 *
 * note: Basis.rows[i] is ROW i; for column-major output we transpose.
 *
 * ✨ PURE FUNCTION ✨
 *
 * @param[in] p_xform the Transform3D
 * @param[out] p_out float[16] destination array (column-major)
 */
static void transform_to_float16(const Transform3D &p_xform, float *p_out) {
    const Basis &b = p_xform.basis;
    const Vector3 &o = p_xform.origin;

    // column 0
    p_out[0]  = static_cast<float>(b.rows[0].x);
    p_out[1]  = static_cast<float>(b.rows[1].x);
    p_out[2]  = static_cast<float>(b.rows[2].x);
    p_out[3]  = 0.0f;

    // column 1
    p_out[4]  = static_cast<float>(b.rows[0].y);
    p_out[5]  = static_cast<float>(b.rows[1].y);
    p_out[6]  = static_cast<float>(b.rows[2].y);
    p_out[7]  = 0.0f;

    // column 2
    p_out[8]  = static_cast<float>(b.rows[0].z);
    p_out[9]  = static_cast<float>(b.rows[1].z);
    p_out[10] = static_cast<float>(b.rows[2].z);
    p_out[11] = 0.0f;

    // column 3 (translation)
    p_out[12] = static_cast<float>(o.x);
    p_out[13] = static_cast<float>(o.y);
    p_out[14] = static_cast<float>(o.z);
    p_out[15] = 1.0f;
}

/**
 * @brief Create a PackedByteArray from a raw struct pointer + size
 *
 * ✨ PURE FUNCTION ✨
 *
 * @param[in] p_data pointer to struct data
 * @param[in] p_size size in bytes
 * @return PackedByteArray containing the struct bytes
 */
static PackedByteArray struct_to_bytes(const void *p_data, size_t p_size) {
    PackedByteArray bytes;
    bytes.resize(static_cast<int64_t>(p_size));
    std::memcpy(bytes.ptrw(), p_data, p_size);
    return bytes;
}

//──────────────────────────────────────────────────────────────────────────────
// Constructor / Destructor
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Construct a new RadianceCascadeEffect
 *
 * ⚠️ IMPURE FUNCTION (sets CompositorEffect callback type)
 *
 * configures the effect to receive POST_TRANSPARENT callbacks, which
 * gives us access to the completed depth buffer and scene color.
 * effect is enabled by default — the tier setting controls whether
 * actual compute work happens.
 */
RadianceCascadeEffect::RadianceCascadeEffect() {
    set_effect_callback_type(EFFECT_CALLBACK_TYPE_POST_TRANSPARENT);
    set_enabled(true);

    // declare what render state we need access to
    // without these, Godot may skip our callback or provide no textures
    set_access_resolved_color(true);
    set_access_resolved_depth(true);
    set_needs_normal_roughness(true);

    UtilityFunctions::print("[LucidCascade] RadianceCascadeEffect created (POST_TRANSPARENT, color+depth+normals)");
}

/**
 * @brief Destroy the RadianceCascadeEffect — frees all GPU resources
 *
 * ⚠️ IMPURE FUNCTION (frees GPU resources via RenderingDevice)
 *
 * releases all pipeline RIDs, texture RIDs, uniform set RIDs, buffer RIDs,
 * sampler RIDs, and shader RIDs. the RenderingDevice pointer itself is NOT
 * owned by us — it persists as a singleton.
 */
RadianceCascadeEffect::~RadianceCascadeEffect() {
    free_resources();
}

//──────────────────────────────────────────────────────────────────────────────
// GDScript Binding
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Bind methods and properties for GDScript access
 *
 * ⚠️ IMPURE FUNCTION (registers with ClassDB)
 *
 * exposes all configurable properties: tier, debug_view, cascade_count,
 * gi_intensity, render_scale, angular_base, sector_casting,
 * bitmask_acceleration, temporal_frames.
 */
void RadianceCascadeEffect::_bind_methods() {
    // --- Tier ---
    ClassDB::bind_method(D_METHOD("set_tier", "tier"), &RadianceCascadeEffect::set_tier);
    ClassDB::bind_method(D_METHOD("get_tier"), &RadianceCascadeEffect::get_tier);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "tier", PROPERTY_HINT_ENUM,
        "Off,SSRC,Hybrid,Sparse,HRC"),
        "set_tier", "get_tier");

    // --- Debug view ---
    ClassDB::bind_method(D_METHOD("set_debug_view", "view"), &RadianceCascadeEffect::set_debug_view);
    ClassDB::bind_method(D_METHOD("get_debug_view"), &RadianceCascadeEffect::get_debug_view);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "debug_view", PROPERTY_HINT_ENUM,
        "None,Cascades,Probes,Intervals,HashMap,Irradiance,VoxelGrid"),
        "set_debug_view", "get_debug_view");

    // --- Cascade count ---
    ClassDB::bind_method(D_METHOD("set_cascade_count", "count"), &RadianceCascadeEffect::set_cascade_count);
    ClassDB::bind_method(D_METHOD("get_cascade_count"), &RadianceCascadeEffect::get_cascade_count);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "cascade_count", PROPERTY_HINT_RANGE, "3,8,1"),
        "set_cascade_count", "get_cascade_count");

    // --- GI intensity ---
    ClassDB::bind_method(D_METHOD("set_gi_intensity", "intensity"), &RadianceCascadeEffect::set_gi_intensity);
    ClassDB::bind_method(D_METHOD("get_gi_intensity"), &RadianceCascadeEffect::get_gi_intensity);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "gi_intensity", PROPERTY_HINT_RANGE, "0.0,3.0,0.05"),
        "set_gi_intensity", "get_gi_intensity");

    // --- Render scale ---
    ClassDB::bind_method(D_METHOD("set_render_scale", "scale"), &RadianceCascadeEffect::set_render_scale);
    ClassDB::bind_method(D_METHOD("get_render_scale"), &RadianceCascadeEffect::get_render_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "render_scale", PROPERTY_HINT_RANGE, "0.25,1.0,0.05"),
        "set_render_scale", "get_render_scale");

    // --- Angular base ---
    ClassDB::bind_method(D_METHOD("set_angular_base", "base"), &RadianceCascadeEffect::set_angular_base);
    ClassDB::bind_method(D_METHOD("get_angular_base"), &RadianceCascadeEffect::get_angular_base);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "angular_base", PROPERTY_HINT_ENUM, "4,8,16"),
        "set_angular_base", "get_angular_base");

    // --- Sector casting ---
    ClassDB::bind_method(D_METHOD("set_sector_casting", "enable"), &RadianceCascadeEffect::set_sector_casting);
    ClassDB::bind_method(D_METHOD("get_sector_casting"), &RadianceCascadeEffect::get_sector_casting);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "sector_casting"),
        "set_sector_casting", "get_sector_casting");

    // --- Bitmask acceleration ---
    ClassDB::bind_method(D_METHOD("set_bitmask_acceleration", "enable"), &RadianceCascadeEffect::set_bitmask_acceleration);
    ClassDB::bind_method(D_METHOD("get_bitmask_acceleration"), &RadianceCascadeEffect::get_bitmask_acceleration);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "bitmask_acceleration"),
        "set_bitmask_acceleration", "get_bitmask_acceleration");

    // --- Temporal frames ---
    ClassDB::bind_method(D_METHOD("set_temporal_frames", "frames"), &RadianceCascadeEffect::set_temporal_frames);
    ClassDB::bind_method(D_METHOD("get_temporal_frames"), &RadianceCascadeEffect::get_temporal_frames);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "temporal_frames", PROPERTY_HINT_RANGE, "1,16,1"),
        "set_temporal_frames", "get_temporal_frames");

    // --- Enum constants ---
    BIND_ENUM_CONSTANT(TIER_OFF);
    BIND_ENUM_CONSTANT(TIER_SSRC);
    BIND_ENUM_CONSTANT(TIER_HYBRID);
    BIND_ENUM_CONSTANT(TIER_SPARSE);
    BIND_ENUM_CONSTANT(TIER_HRC);

    BIND_ENUM_CONSTANT(DEBUG_NONE);
    BIND_ENUM_CONSTANT(DEBUG_IRRADIANCE_ONLY);
    BIND_ENUM_CONSTANT(DEBUG_CASCADE_OVERLAY);
    BIND_ENUM_CONSTANT(DEBUG_INTERVAL_LENGTH);
    BIND_ENUM_CONSTANT(DEBUG_DIRECTION_HEATMAP);
    BIND_ENUM_CONSTANT(DEBUG_MERGE_BOUNDARY);
    BIND_ENUM_CONSTANT(DEBUG_DEPTH_BUFFER);
}

//──────────────────────────────────────────────────────────────────────────────
// Property Setters/Getters
//──────────────────────────────────────────────────────────────────────────────

void RadianceCascadeEffect::set_tier(int p_tier) {
    current_tier = static_cast<Tier>(
        p_tier < TIER_OFF ? TIER_OFF :
        p_tier > TIER_HRC ? TIER_HRC :
        p_tier);
}

int RadianceCascadeEffect::get_tier() const {
    return static_cast<int>(current_tier);
}

void RadianceCascadeEffect::set_debug_view(int p_view) {
    debug_view = static_cast<DebugView>(
        p_view < DEBUG_NONE ? DEBUG_NONE :
        p_view > DEBUG_DEPTH_BUFFER ? DEBUG_DEPTH_BUFFER :
        p_view);
}

int RadianceCascadeEffect::get_debug_view() const {
    return static_cast<int>(debug_view);
}

void RadianceCascadeEffect::set_cascade_count(int p_count) {
    cascade_count = p_count < 3 ? 3 : (p_count > MAX_CASCADE_COUNT ? MAX_CASCADE_COUNT : p_count);
}

int RadianceCascadeEffect::get_cascade_count() const {
    return cascade_count;
}

void RadianceCascadeEffect::set_gi_intensity(float p_intensity) {
    gi_intensity = p_intensity < 0.0f ? 0.0f : (p_intensity > 3.0f ? 3.0f : p_intensity);
}

float RadianceCascadeEffect::get_gi_intensity() const {
    return gi_intensity;
}

void RadianceCascadeEffect::set_render_scale(float p_scale) {
    render_scale = p_scale < 0.25f ? 0.25f : (p_scale > 1.0f ? 1.0f : p_scale);
}

float RadianceCascadeEffect::get_render_scale() const {
    return render_scale;
}

void RadianceCascadeEffect::set_angular_base(int p_base) {
    // clamp to valid values: 4, 8, or 16
    if (p_base <= 4) angular_base = 4;
    else if (p_base <= 8) angular_base = 8;
    else angular_base = 16;
}

int RadianceCascadeEffect::get_angular_base() const {
    return angular_base;
}

void RadianceCascadeEffect::set_sector_casting(bool p_enable) {
    sector_casting_enabled = p_enable;
}

bool RadianceCascadeEffect::get_sector_casting() const {
    return sector_casting_enabled;
}

void RadianceCascadeEffect::set_bitmask_acceleration(bool p_enable) {
    bitmask_acceleration_enabled = p_enable;
}

bool RadianceCascadeEffect::get_bitmask_acceleration() const {
    return bitmask_acceleration_enabled;
}

void RadianceCascadeEffect::set_temporal_frames(int p_frames) {
    temporal_frames = p_frames < 1 ? 1 : (p_frames > 16 ? 16 : p_frames);
}

int RadianceCascadeEffect::get_temporal_frames() const {
    return temporal_frames;
}

//──────────────────────────────────────────────────────────────────────────────
// RenderingDevice Access
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Lazily obtain and cache the RenderingDevice
 *
 * ⚠️ IMPURE FUNCTION (caches pointer on first call)
 *
 * @return RenderingDevice* the cached rendering device pointer (may be null)
 */
RenderingDevice *RadianceCascadeEffect::get_rd() {
    if (!rd) {
        rd = RenderingServer::get_singleton()->get_rendering_device();
    }
    return rd;
}

//──────────────────────────────────────────────────────────────────────────────
// Shader Loading
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Load a SPIR-V file and create a RenderingDevice compute shader
 *
 * ⚠️ IMPURE FUNCTION (reads file, creates GPU resource)
 *
 * reads pre-compiled SPIR-V bytecode from the given path, wraps it in an
 * RDShaderSPIRV resource, and registers it with the RenderingDevice.
 *
 * @param[in] p_path absolute or res:// path to the .spv file
 * @return RID the shader RID, or invalid RID on failure
 */
RID RadianceCascadeEffect::load_spirv_shader(const String &p_path) {
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) {
        UtilityFunctions::printerr("[LucidCascade] load_spirv_shader: no RenderingDevice");
        return RID();
    }

    // read the SPIR-V file into memory
    Ref<FileAccess> file = FileAccess::open(p_path, FileAccess::READ);
    if (file.is_null()) {
        UtilityFunctions::printerr("[LucidCascade] load_spirv_shader: failed to open ", p_path);
        return RID();
    }

    uint64_t file_length = file->get_length();
    PackedByteArray spirv_bytes = file->get_buffer(file_length);
    file.unref();

    if (spirv_bytes.size() == 0) {
        UtilityFunctions::printerr("[LucidCascade] load_spirv_shader: empty file ", p_path);
        return RID();
    }

    // wrap SPIR-V bytes in an RDShaderSPIRV resource
    Ref<RDShaderSPIRV> spirv_res;
    spirv_res.instantiate();
    spirv_res->set_stage_bytecode(RenderingDevice::SHADER_STAGE_COMPUTE, spirv_bytes);

    // create the shader on the GPU
    RID shader = rendering_device->shader_create_from_spirv(spirv_res, p_path);
    if (!shader.is_valid()) {
        String err = spirv_res->get_stage_compile_error(RenderingDevice::SHADER_STAGE_COMPUTE);
        UtilityFunctions::printerr("[LucidCascade] shader creation failed for ", p_path, ": ", err);
        return RID();
    }

    UtilityFunctions::print("[LucidCascade] shader loaded: ", p_path, " (", spirv_bytes.size(), " bytes)");
    return shader;
}

//──────────────────────────────────────────────────────────────────────────────
// Pipeline Creation
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Create all 5 GPU compute pipelines from compiled SPIR-V
 *
 * ⚠️ IMPURE FUNCTION (creates GPU resources)
 *
 * loads each .spv file from res://shaders/compiled/ (packed in PCK) or
 * falls back to shaders/compiled/ relative to working directory.
 *
 * @return true if all 5 pipelines created successfully
 */
bool RadianceCascadeEffect::create_pipelines() {
    UtilityFunctions::print("[LucidCascade] create_pipelines: ENTERED");
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) {
        UtilityFunctions::printerr("[LucidCascade] create_pipelines: no RD");
        return false;
    }

    struct ShaderInfo {
        const char *name;
        RID *shader_rid;
        RID *pipeline_rid;
    };

    ShaderInfo shaders[] = {
        { "depth_mips",          &shader_depth_mips,          &pipeline_depth_mips },
        { "ssrc_trace",          &shader_ssrc_trace,          &pipeline_ssrc_trace },
        { "cascade_merge",       &shader_cascade_merge,       &pipeline_cascade_merge },
        { "irradiance_gather",   &shader_irradiance_gather,   &pipeline_irradiance_gather },
        { "composite",           &shader_composite,           &pipeline_composite },
    };

    for (auto &info : shaders) {
        String spv_name = String(info.name) + ".spv";
        UtilityFunctions::print("[LucidCascade] create_pipelines: loading ", spv_name);

        String path = String("res://shaders/compiled/") + spv_name;

        if (!FileAccess::file_exists(path)) {
            path = String("shaders/compiled/") + spv_name;
            if (!FileAccess::file_exists(path)) {
                UtilityFunctions::printerr("[LucidCascade] shader not found: ", spv_name);
                return false;
            }
        }

        *info.shader_rid = load_spirv_shader(path);
        if (!info.shader_rid->is_valid()) {
            UtilityFunctions::printerr("[LucidCascade] failed to load shader: ", info.name);
            return false;
        }

        *info.pipeline_rid = rendering_device->compute_pipeline_create(*info.shader_rid);
        if (!info.pipeline_rid->is_valid()) {
            UtilityFunctions::printerr("[LucidCascade] failed to create pipeline: ", info.name);
            return false;
        }

        UtilityFunctions::print("[LucidCascade] OK: ", info.name);
    }

    UtilityFunctions::print("[LucidCascade] all 5 compute pipelines created successfully!");
    return true;
}

//──────────────────────────────────────────────────────────────────────────────
// Sampler Creation
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Create linear and point samplers for texture reads
 *
 * ⚠️ IMPURE FUNCTION (creates GPU resources)
 */
void RadianceCascadeEffect::create_samplers() {
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) return;

    // linear sampler: bilinear filtering, clamp to edge
    {
        Ref<RDSamplerState> state;
        state.instantiate();
        state->set_mag_filter(RenderingDevice::SAMPLER_FILTER_LINEAR);
        state->set_min_filter(RenderingDevice::SAMPLER_FILTER_LINEAR);
        state->set_mip_filter(RenderingDevice::SAMPLER_FILTER_LINEAR);
        state->set_repeat_u(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
        state->set_repeat_v(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
        state->set_repeat_w(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
        linear_sampler = rendering_device->sampler_create(state);
    }

    // point sampler: nearest filtering, clamp to edge
    {
        Ref<RDSamplerState> state;
        state.instantiate();
        state->set_mag_filter(RenderingDevice::SAMPLER_FILTER_NEAREST);
        state->set_min_filter(RenderingDevice::SAMPLER_FILTER_NEAREST);
        state->set_mip_filter(RenderingDevice::SAMPLER_FILTER_NEAREST);
        state->set_repeat_u(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
        state->set_repeat_v(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
        state->set_repeat_w(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
        point_sampler = rendering_device->sampler_create(state);
    }
}

//──────────────────────────────────────────────────────────────────────────────
// Cascade Layout Computation
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Compute cascade layout parameters for all levels
 *
 * ✨ PURE-ISH FUNCTION ✨ (updates internal layout cache)
 *
 * the key radiance cascade scaling relationships:
 * - interval range: [2^k - 1, 2^(k+1) - 1] (doubles each level)
 * - spatial resolution: halves each level (from RC internal res)
 * - angular resolution: quadruples each level (2× per axis)
 *
 * @param[in] p_rc_size internal RC resolution (viewport × render_scale)
 */
void RadianceCascadeEffect::compute_cascade_layouts(Vector2i p_rc_size) {
    for (int i = 0; i < cascade_count; i++) {
        CascadeLayout &layout = cascade_layouts[i];

        // spatial resolution halves with each level
        int divisor = 1 << i;
        layout.spatial_res.x = (p_rc_size.x + divisor - 1) / divisor;
        layout.spatial_res.y = (p_rc_size.y + divisor - 1) / divisor;

        // minimum spatial resolution — don't go below 4×4 probes
        layout.spatial_res.x = layout.spatial_res.x < 4 ? 4 : layout.spatial_res.x;
        layout.spatial_res.y = layout.spatial_res.y < 4 ? 4 : layout.spatial_res.y;

        // angular resolution quadruples with each level (2× per axis)
        // c0 = angular_base, c1 = angular_base*2, c2 = angular_base*4, ...
        layout.angular_res = angular_base * (1 << i);

        // texture size: spatial × angular packed into 2D
        // each probe's directions are tiled across the texture
        layout.texture_size.x = layout.spatial_res.x * layout.angular_res;
        layout.texture_size.y = layout.spatial_res.y * layout.angular_res;

        // interval range: [2^k - 1, 2^(k+1) - 1] in pixel units
        layout.interval_start = static_cast<float>((1 << i) - 1);
        layout.interval_end = static_cast<float>((1 << (i + 1)) - 1);
    }
}

//──────────────────────────────────────────────────────────────────────────────
// GPU Texture Creation
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Create hierarchical depth mip chain textures
 *
 * ⚠️ IMPURE FUNCTION (creates GPU resources)
 *
 * creates RG16F textures for the min/max depth mip chain.
 * mip 0 = full viewport resolution, each subsequent mip halves.
 *
 * @param[in] p_viewport_size full viewport resolution for mip 0
 */
void RadianceCascadeEffect::create_depth_mips(Vector2i p_viewport_size) {
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) return;

    // free old depth mip views and parent texture
    for (int i = 0; i < depth_mip_count; i++) {
        free_rid(depth_mip_views[i]);
    }
    free_rid(depth_mip_texture);

    // calculate mip count
    int max_dim = p_viewport_size.x > p_viewport_size.y ? p_viewport_size.x : p_viewport_size.y;
    depth_mip_count = 1;
    while ((max_dim >> depth_mip_count) > 1 && depth_mip_count < MAX_DEPTH_MIPS) {
        depth_mip_count++;
    }

    // create one texture with all mip levels — this is what the trace shader
    // samples via SampleLevel(linear_sampler, uv, mip_level)
    Ref<RDTextureFormat> fmt;
    fmt.instantiate();
    fmt->set_format(RenderingDevice::DATA_FORMAT_R16G16_SFLOAT);
    fmt->set_width(p_viewport_size.x);
    fmt->set_height(p_viewport_size.y);
    fmt->set_depth(1);
    fmt->set_array_layers(1);
    fmt->set_mipmaps(depth_mip_count);
    fmt->set_texture_type(RenderingDevice::TEXTURE_TYPE_2D);
    fmt->set_samples(RenderingDevice::TEXTURE_SAMPLES_1);
    fmt->set_usage_bits(
        RenderingDevice::TEXTURE_USAGE_SAMPLING_BIT |
        RenderingDevice::TEXTURE_USAGE_STORAGE_BIT |
        RenderingDevice::TEXTURE_USAGE_CAN_UPDATE_BIT);

    Ref<RDTextureView> view;
    view.instantiate();

    depth_mip_texture = rendering_device->texture_create(fmt, view);

    // create per-mip views for writing via RWTexture2D in the depth_mips pass
    for (int i = 0; i < depth_mip_count; i++) {
        Ref<RDTextureView> mip_view;
        mip_view.instantiate();
        depth_mip_views[i] = rendering_device->texture_create_shared_from_slice(
            mip_view, depth_mip_texture,
            /*layer=*/0, /*mipmap=*/i, /*mipmaps=*/1);
    }
}

/**
 * @brief Create per-cascade interval textures
 *
 * ⚠️ IMPURE FUNCTION (creates GPU resources)
 *
 * each cascade gets an RGBA16F texture sized (spatial × angular).
 * the radiance interval (rgb=radiance, a=transparency) is stored per texel.
 */
void RadianceCascadeEffect::create_cascade_textures() {
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) return;

    // free old cascade textures
    for (int i = 0; i < MAX_CASCADE_COUNT; i++) {
        free_rid(cascade_textures[i]);
    }

    Ref<RDTextureView> view;
    view.instantiate();

    for (int i = 0; i < cascade_count; i++) {
        const CascadeLayout &layout = cascade_layouts[i];

        Ref<RDTextureFormat> fmt;
        fmt.instantiate();
        fmt->set_format(RenderingDevice::DATA_FORMAT_R16G16B16A16_SFLOAT);
        fmt->set_width(layout.texture_size.x);
        fmt->set_height(layout.texture_size.y);
        fmt->set_depth(1);
        fmt->set_array_layers(1);
        fmt->set_mipmaps(1);
        fmt->set_texture_type(RenderingDevice::TEXTURE_TYPE_2D);
        fmt->set_samples(RenderingDevice::TEXTURE_SAMPLES_1);
        fmt->set_usage_bits(
            RenderingDevice::TEXTURE_USAGE_SAMPLING_BIT |
            RenderingDevice::TEXTURE_USAGE_STORAGE_BIT);

        cascade_textures[i] = rendering_device->texture_create(fmt, view);
    }
}

/**
 * @brief Create the per-pixel irradiance output texture
 *
 * ⚠️ IMPURE FUNCTION (creates GPU resources)
 *
 * RGBA16F at full viewport resolution. rgb=irradiance, a=confidence.
 *
 * @param[in] p_viewport_size full viewport resolution
 */
void RadianceCascadeEffect::create_irradiance_texture(Vector2i p_viewport_size) {
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) return;

    free_rid(irradiance_texture);

    Ref<RDTextureFormat> fmt;
    fmt.instantiate();
    fmt->set_format(RenderingDevice::DATA_FORMAT_R16G16B16A16_SFLOAT);
    fmt->set_width(p_viewport_size.x);
    fmt->set_height(p_viewport_size.y);
    fmt->set_depth(1);
    fmt->set_array_layers(1);
    fmt->set_mipmaps(1);
    fmt->set_texture_type(RenderingDevice::TEXTURE_TYPE_2D);
    fmt->set_samples(RenderingDevice::TEXTURE_SAMPLES_1);
    fmt->set_usage_bits(
        RenderingDevice::TEXTURE_USAGE_SAMPLING_BIT |
        RenderingDevice::TEXTURE_USAGE_STORAGE_BIT);

    Ref<RDTextureView> view;
    view.instantiate();

    irradiance_texture = rendering_device->texture_create(fmt, view);
}

//──────────────────────────────────────────────────────────────────────────────
// Uniform Buffer Creation
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Create GPU uniform buffers for frame constants and cascade configs
 *
 * ⚠️ IMPURE FUNCTION (creates GPU resources)
 *
 * frame_constants_buffer: single GPUFrameConstants struct
 * cascade_configs_buffer: array of MAX_CASCADE_COUNT × GPUCascadeConfig
 */
void RadianceCascadeEffect::create_uniform_buffers() {
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) return;

    free_rid(frame_constants_buffer);
    free_rid(cascade_configs_buffer);

    frame_constants_buffer = rendering_device->uniform_buffer_create(
        sizeof(GPUFrameConstants));

    cascade_configs_buffer = rendering_device->uniform_buffer_create(
        sizeof(GPUCascadeConfig) * MAX_CASCADE_COUNT);
}

//──────────────────────────────────────────────────────────────────────────────
// Resource Lifecycle
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Ensure all GPU resources exist and match current viewport
 *
 * ⚠️ IMPURE FUNCTION (creates/destroys GPU resources)
 *
 * called every frame. creates resources on first use, reallocates when
 * viewport size changes or settings change.
 *
 * @param[in] p_viewport_size current viewport dimensions
 * @return true if all resources are valid and ready for dispatch
 */
bool RadianceCascadeEffect::ensure_resources(Vector2i p_viewport_size) {
    // create pipelines on first use
    if (!pipeline_depth_mips.is_valid()) {
        if (!create_pipelines()) {
            UtilityFunctions::printerr("[LucidCascade] pipeline creation failed — disabling effect");
            resources_valid = false;
            return false;
        }
    }

    // create samplers on first use
    if (!linear_sampler.is_valid()) {
        create_samplers();
    }

    // check if viewport changed
    bool viewport_changed = (p_viewport_size != last_viewport_size);

    // check if settings that affect resource layout changed
    bool settings_changed = (cascade_count != last_cascade_count)
                         || (render_scale != last_render_scale)
                         || (angular_base != last_angular_base);

    // check if we need to rebuild resources
    if (!resources_valid || viewport_changed || settings_changed) {
        UtilityFunctions::print("[LucidCascade] (re)creating GPU resources for ",
            p_viewport_size.x, "x", p_viewport_size.y);

        if (settings_changed) {
            UtilityFunctions::print("[LucidCascade] settings changed — cascades: ",
                last_cascade_count, "→", cascade_count,
                " scale: ", last_render_scale, "→", render_scale,
                " angular: ", last_angular_base, "→", angular_base);
        }

        // compute RC internal resolution
        Vector2i rc_size;
        rc_size.x = static_cast<int>(static_cast<float>(p_viewport_size.x) * render_scale);
        rc_size.y = static_cast<int>(static_cast<float>(p_viewport_size.y) * render_scale);
        rc_size.x = rc_size.x < 1 ? 1 : rc_size.x;
        rc_size.y = rc_size.y < 1 ? 1 : rc_size.y;

        // compute cascade layout parameters
        compute_cascade_layouts(rc_size);

        // log cascade layouts for debugging
        for (int i = 0; i < cascade_count; i++) {
            const CascadeLayout &layout = cascade_layouts[i];
            UtilityFunctions::print("[LucidCascade] cascade[", i, "]: ",
                "spatial=", layout.spatial_res.x, "x", layout.spatial_res.y,
                " angular=", layout.angular_res,
                " tex=", layout.texture_size.x, "x", layout.texture_size.y,
                " interval=[", layout.interval_start, ",", layout.interval_end, "]",
                " texel_size=", 1.0f / layout.spatial_res.x, "x", 1.0f / layout.spatial_res.y);
        }

        // create all intermediate textures
        create_depth_mips(p_viewport_size);
        create_cascade_textures();
        create_irradiance_texture(p_viewport_size);

        // create uniform buffers
        if (!frame_constants_buffer.is_valid()) {
            create_uniform_buffers();
        }

        // invalidate cached uniform sets — they'll be rebuilt in render_ssrc
        // once we have the actual scene depth/color RIDs from Godot
        uniform_sets_valid = false;

        last_viewport_size = p_viewport_size;
        last_cascade_count = cascade_count;
        last_render_scale = render_scale;
        last_angular_base = angular_base;
        resources_valid = true;

        UtilityFunctions::print("[LucidCascade] GPU resources ready. RC size: ",
            rc_size.x, "x", rc_size.y,
            " | Cascades: ", cascade_count,
            " | Depth mips: ", depth_mip_count);
    }

    return true;
}

//──────────────────────────────────────────────────────────────────────────────
// Frame Constants Upload
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Upload per-frame constants including camera matrices to GPU
 *
 * ⚠️ IMPURE FUNCTION (writes to GPU buffer)
 *
 * extracts camera matrices from Godot's RenderSceneData, computes derived
 * matrices (inverse, combined VP), and uploads everything to the GPU.
 *
 * @param[in] p_buffers render scene buffers (unused — camera comes from scene data)
 * @param[in] p_viewport_size current viewport dimensions
 */
void RadianceCascadeEffect::update_frame_constants(
    RenderSceneBuffersRD *p_buffers, Vector2i p_viewport_size) {
    // this is now a stub — the actual upload happens in _render_callback
    // where we have access to the RenderSceneData with camera matrices.
    // kept for interface compatibility.
}

/**
 * @brief Upload cascade configuration data to GPU
 *
 * ⚠️ IMPURE FUNCTION (writes to GPU buffer)
 */
void RadianceCascadeEffect::update_cascade_configs() {
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device || !cascade_configs_buffer.is_valid()) return;

    GPUCascadeConfig configs[MAX_CASCADE_COUNT]{};
    for (int i = 0; i < cascade_count; i++) {
        const CascadeLayout &layout = cascade_layouts[i];
        configs[i].level = i;
        configs[i].interval_start = layout.interval_start;
        configs[i].interval_end = layout.interval_end;
        configs[i].spatial_res_x = layout.spatial_res.x;
        configs[i].spatial_res_y = layout.spatial_res.y;
        configs[i].angular_res = layout.angular_res;
        configs[i].texel_size_x = 1.0f / static_cast<float>(layout.spatial_res.x);
        configs[i].texel_size_y = 1.0f / static_cast<float>(layout.spatial_res.y);
    }

    PackedByteArray bytes = struct_to_bytes(configs, sizeof(GPUCascadeConfig) * MAX_CASCADE_COUNT);
    rendering_device->buffer_update(cascade_configs_buffer, 0,
        sizeof(GPUCascadeConfig) * MAX_CASCADE_COUNT, bytes);
}

/**
 * @brief Upload actual frame constants with full matrix data
 *
 * ⚠️ IMPURE FUNCTION (writes to GPU buffer)
 *
 * called from _render_callback which has access to camera data via
 * RenderSceneData. fills the GPUFrameConstants struct with all 6
 * matrices, viewport info, and all settings.
 *
 * @param[in] p_rd rendering device
 * @param[in] p_buffer frame constants UBO
 * @param[in] p_cam_transform camera world transform (view inverse)
 * @param[in] p_cam_projection camera projection matrix
 * @param[in] p_viewport_size viewport dimensions
 * @param[in] p_render_scale RC internal resolution scale
 * @param[in] p_cascade_count number of cascade levels
 * @param[in] p_angular_base c0 angular resolution
 * @param[in] p_gi_intensity GI strength multiplier
 * @param[in] p_debug_view current debug view mode
 * @param[in] p_temporal_frame current frame in temporal cycle
 * @param[in] p_temporal_frames total frames in temporal cycle
 * @param[in] p_sector_casting sector casting enabled
 * @param[in] p_bitmask_acceleration bitmask accel enabled
 */
static void upload_frame_constants(
    RenderingDevice *p_rd,
    RID p_buffer,
    const Transform3D &p_cam_transform,
    const Projection &p_cam_projection,
    Vector2i p_viewport_size,
    float p_render_scale,
    int p_cascade_count,
    int p_angular_base,
    float p_gi_intensity,
    int p_debug_view,
    int p_temporal_frame,
    int p_temporal_frames,
    bool p_sector_casting,
    bool p_bitmask_acceleration) {

    GPUFrameConstants fc{};

    // view matrix = inverse of camera transform
    // cam_transform is the camera's world transform; view = its inverse
    Transform3D view = p_cam_transform.affine_inverse();
    transform_to_float16(view, fc.view_matrix);
    transform_to_float16(p_cam_transform, fc.inv_view_matrix);

    // projection and inverse projection
    projection_to_float16(p_cam_projection, fc.projection_matrix);
    Projection inv_proj = p_cam_projection.inverse();
    projection_to_float16(inv_proj, fc.inv_projection_matrix);

    // compute VP = P × V and IVP = IV × IP in column-major
    {
        float *P = fc.projection_matrix;
        float *V = fc.view_matrix;
        float *VP = fc.view_projection_matrix;

        for (int col = 0; col < 4; col++) {
            for (int row = 0; row < 4; row++) {
                float sum = 0.0f;
                for (int k = 0; k < 4; k++) {
                    sum += P[k * 4 + row] * V[col * 4 + k];
                }
                VP[col * 4 + row] = sum;
            }
        }

        float *IV = fc.inv_view_matrix;
        float *IP = fc.inv_projection_matrix;
        float *IVP = fc.inv_view_projection_matrix;

        for (int col = 0; col < 4; col++) {
            for (int row = 0; row < 4; row++) {
                float sum = 0.0f;
                for (int k = 0; k < 4; k++) {
                    sum += IV[k * 4 + row] * IP[col * 4 + k];
                }
                IVP[col * 4 + row] = sum;
            }
        }
    }

    // viewport info — DOUBLED for quartering bug test
    fc.viewport_size[0] = static_cast<float>(p_viewport_size.x);
    fc.viewport_size[1] = static_cast<float>(p_viewport_size.y);
    fc.inv_viewport_size[0] = 1.0f / static_cast<float>(p_viewport_size.x);
    fc.inv_viewport_size[1] = 1.0f / static_cast<float>(p_viewport_size.y);

    // RC internal resolution
    float rc_w = static_cast<float>(p_viewport_size.x) * p_render_scale;
    float rc_h = static_cast<float>(p_viewport_size.y) * p_render_scale;
    fc.rc_size[0] = rc_w;
    fc.rc_size[1] = rc_h;
    fc.inv_rc_size[0] = 1.0f / rc_w;
    fc.inv_rc_size[1] = 1.0f / rc_h;

    // camera clip planes — Godot's get_z_near()/get_z_far() return negative
    // values (clip-space convention), but our shaders need positive distances
    // for linearize_depth() and mip_for_distance() calculations.
    fc.near_plane = static_cast<float>(Math::abs(p_cam_projection.get_z_near()));
    fc.far_plane = static_cast<float>(Math::abs(p_cam_projection.get_z_far()));
    fc.time = 0.0f;
    fc.delta_time = 0.0f;

    // cascade settings
    fc.cascade_count = p_cascade_count;
    fc.angular_base = p_angular_base;
    fc.gi_intensity = p_gi_intensity;
    fc.debug_view = p_debug_view;

    // temporal amortization
    fc.temporal_frame = p_temporal_frame;
    fc.temporal_frames = p_temporal_frames;
    fc.sector_casting = p_sector_casting ? 1 : 0;
    fc.bitmask_acceleration = p_bitmask_acceleration ? 1 : 0;

    // misc
    fc.rc_scale = p_render_scale;
    fc.depth_bias = 0.01f;
    fc.normal_bias = 0.02f;
    fc._padding = 0.0f;

    // upload to GPU
    PackedByteArray bytes = struct_to_bytes(&fc, sizeof(fc));
    p_rd->buffer_update(p_buffer, 0, sizeof(fc), bytes);
}

//──────────────────────────────────────────────────────────────────────────────
// Uniform Set Creation Helpers
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Create a storage image uniform (RWTexture2D in shader)
 * ✨ PURE-ISH FUNCTION ✨
 */
static Ref<RDUniform> make_image_uniform(int p_binding, RID p_texture) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(RenderingDevice::UNIFORM_TYPE_IMAGE);
    u->set_binding(p_binding);
    u->add_id(p_texture);
    return u;
}

/**
 * @brief Create a standalone texture uniform (separate from sampler)
 * ✨ PURE-ISH FUNCTION ✨
 */
static Ref<RDUniform> make_texture_uniform(int p_binding, RID p_texture) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(RenderingDevice::UNIFORM_TYPE_TEXTURE);
    u->set_binding(p_binding);
    u->add_id(p_texture);
    return u;
}

/**
 * @brief Create a sampler+texture combined uniform
 * ✨ PURE-ISH FUNCTION ✨
 */
static Ref<RDUniform> make_sampler_texture_uniform(int p_binding, RID p_sampler, RID p_texture) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(RenderingDevice::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE);
    u->set_binding(p_binding);
    u->add_id(p_sampler);
    u->add_id(p_texture);
    return u;
}

/**
 * @brief Create a uniform buffer uniform
 * ✨ PURE-ISH FUNCTION ✨
 */
static Ref<RDUniform> make_buffer_uniform(int p_binding, RID p_buffer) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(RenderingDevice::UNIFORM_TYPE_UNIFORM_BUFFER);
    u->set_binding(p_binding);
    u->add_id(p_buffer);
    return u;
}

/**
 * @brief Create a sampler uniform
 * ✨ PURE-ISH FUNCTION ✨
 */
static Ref<RDUniform> make_sampler_uniform(int p_binding, RID p_sampler) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(RenderingDevice::UNIFORM_TYPE_SAMPLER);
    u->set_binding(p_binding);
    u->add_id(p_sampler);
    return u;
}

//──────────────────────────────────────────────────────────────────────────────
// Cached Uniform Set Management
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Free all cached uniform sets
 *
 * ⚠️ IMPURE FUNCTION (frees GPU resources)
 */
void RadianceCascadeEffect::free_cached_uniform_sets() {
    for (int i = 0; i < MAX_DEPTH_MIPS; i++) {
        free_rid(cached_depth_mip_sets[i]);
    }
    for (int i = 0; i < MAX_CASCADE_COUNT; i++) {
        free_rid(cached_trace_set0[i]);
        free_rid(cached_merge_set0[i]);
    }
    free_rid(cached_trace_set1);
    free_rid(cached_merge_set1);
    free_rid(cached_gather_set0);
    free_rid(cached_gather_set1);
    free_rid(cached_composite_set0);
    free_rid(cached_composite_set1);
    uniform_sets_valid = false;
}

/**
 * @brief Build ALL cached uniform sets for the 5 passes
 *
 * ⚠️ IMPURE FUNCTION (creates GPU resources)
 *
 * builds ALL per-dispatch uniform sets including those referencing Godot
 * scene textures (scene_depth, scene_color, color_layer). when Godot's
 * scene buffer RIDs change, the caller invalidates uniform_sets_valid
 * and this function rebuilds everything.
 *
 * this eliminates the 25+ per-frame uniform_set_create calls that were
 * leaking GPU memory and causing 1fps performance. now uniform sets are
 * created once and reused until viewport resize or scene buffer change.
 *
 * @param[in] p_viewport_size current viewport dimensions
 */
void RadianceCascadeEffect::build_cached_uniform_sets(Vector2i p_viewport_size) {
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) return;

    // free any old sets first
    free_cached_uniform_sets();

    // also free any pending per-frame sets from before
    for (RID &rid : pending_free_uniform_sets) {
        if (rid.is_valid()) rendering_device->free_rid(rid);
    }
    pending_free_uniform_sets.clear();

    // ─── Pass 1: Depth Mips (one set0 per mip level) ────────────────────
    // mip 1 source = scene_depth LAYER (Godot RID, single-channel, proper 2D view)
    // mip 2+ source = previous mip level view (our RG16F chain)
    if (last_depth_layer.is_valid()) {
        TypedArray<Ref<RDUniform>> uniforms;
        uniforms.push_back(make_texture_uniform(0, last_depth_layer));
        uniforms.push_back(make_image_uniform(1, depth_mip_views[1]));
        uniforms.push_back(make_sampler_uniform(2, point_sampler));
        cached_depth_mip_sets[1] = rendering_device->uniform_set_create(
            uniforms, shader_depth_mips, 0);
    }

    for (int mip = 2; mip < depth_mip_count; mip++) {
        TypedArray<Ref<RDUniform>> uniforms;
        uniforms.push_back(make_texture_uniform(0, depth_mip_views[mip - 1]));
        uniforms.push_back(make_image_uniform(1, depth_mip_views[mip]));
        uniforms.push_back(make_sampler_uniform(2, point_sampler));
        cached_depth_mip_sets[mip] = rendering_device->uniform_set_create(
            uniforms, shader_depth_mips, 0);
    }

    // ─── Pass 2: Trace (one set0 per cascade, shared set1) ──────────────
    // set0 refs scene color/depth LAYER VIEWS (proper 2D, not texture arrays)
    for (int i = 0; i < cascade_count; i++) {
        RID prev_cas = (i > 0) ? cascade_textures[i - 1] : cascade_textures[0];

        TypedArray<Ref<RDUniform>> set0_uniforms;
        set0_uniforms.push_back(make_texture_uniform(0, depth_mip_texture));
        set0_uniforms.push_back(make_texture_uniform(1, last_color_layer));
        set0_uniforms.push_back(make_texture_uniform(2, prev_cas));
        set0_uniforms.push_back(make_image_uniform(3, cascade_textures[i]));
        set0_uniforms.push_back(make_texture_uniform(4, last_depth_layer));
        set0_uniforms.push_back(make_sampler_uniform(5, linear_sampler));
        set0_uniforms.push_back(make_sampler_uniform(6, point_sampler));
        cached_trace_set0[i] = rendering_device->uniform_set_create(
            set0_uniforms, shader_ssrc_trace, 0);
    }
    {
        TypedArray<Ref<RDUniform>> set1_uniforms;
        set1_uniforms.push_back(make_buffer_uniform(0, frame_constants_buffer));
        set1_uniforms.push_back(make_buffer_uniform(1, cascade_configs_buffer));
        cached_trace_set1 = rendering_device->uniform_set_create(
            set1_uniforms, shader_ssrc_trace, 1);
    }

    // ─── Pass 3: Merge (one set0 per merge pair, shared set1) ───────────
    for (int i = cascade_count - 2; i >= 0; i--) {
        TypedArray<Ref<RDUniform>> set0_uniforms;
        set0_uniforms.push_back(make_image_uniform(0, cascade_textures[i]));
        set0_uniforms.push_back(make_texture_uniform(1, cascade_textures[i + 1]));
        set0_uniforms.push_back(make_sampler_uniform(2, linear_sampler));
        cached_merge_set0[i] = rendering_device->uniform_set_create(
            set0_uniforms, shader_cascade_merge, 0);
    }
    {
        TypedArray<Ref<RDUniform>> set1_uniforms;
        set1_uniforms.push_back(make_buffer_uniform(0, frame_constants_buffer));
        set1_uniforms.push_back(make_buffer_uniform(1, cascade_configs_buffer));
        cached_merge_set1 = rendering_device->uniform_set_create(
            set1_uniforms, shader_cascade_merge, 1);
    }

    // ─── Pass 4: Gather (set0 refs depth LAYER VIEW — cached now) ────────────
    {
        TypedArray<Ref<RDUniform>> set0_uniforms;
        set0_uniforms.push_back(make_texture_uniform(0, cascade_textures[0]));
        set0_uniforms.push_back(make_texture_uniform(1, last_depth_layer));
        set0_uniforms.push_back(make_image_uniform(2, irradiance_texture));
        set0_uniforms.push_back(make_sampler_uniform(3, linear_sampler));
        set0_uniforms.push_back(make_sampler_uniform(4, point_sampler));
        cached_gather_set0 = rendering_device->uniform_set_create(
            set0_uniforms, shader_irradiance_gather, 0);
    }
    {
        TypedArray<Ref<RDUniform>> set1_uniforms;
        set1_uniforms.push_back(make_buffer_uniform(0, frame_constants_buffer));
        set1_uniforms.push_back(make_buffer_uniform(1, cascade_configs_buffer));
        cached_gather_set1 = rendering_device->uniform_set_create(
            set1_uniforms, shader_irradiance_gather, 1);
    }

    // ─── Pass 5: Composite (set0 refs color_layer — cached now) ─────────
    {
        TypedArray<Ref<RDUniform>> set0_uniforms;
        set0_uniforms.push_back(make_image_uniform(0, last_color_layer));
        set0_uniforms.push_back(make_texture_uniform(1, irradiance_texture));
        set0_uniforms.push_back(make_texture_uniform(2, last_depth_layer));
        set0_uniforms.push_back(make_texture_uniform(3, cascade_textures[0]));
        set0_uniforms.push_back(make_sampler_uniform(4, point_sampler));
        cached_composite_set0 = rendering_device->uniform_set_create(
            set0_uniforms, shader_composite, 0);
    }
    {
        TypedArray<Ref<RDUniform>> set1_uniforms;
        set1_uniforms.push_back(make_buffer_uniform(0, frame_constants_buffer));
        set1_uniforms.push_back(make_buffer_uniform(1, cascade_configs_buffer));
        cached_composite_set1 = rendering_device->uniform_set_create(
            set1_uniforms, shader_composite, 1);
    }

    uniform_sets_valid = true;
    UtilityFunctions::print("[LucidCascade] cached uniform sets built — ",
        "depth: ", depth_mip_count, " | trace: ", cascade_count,
        " | merge: ", cascade_count - 1,
        " | gather: 2 | composite: 2");
}

//──────────────────────────────────────────────────────────────────────────────
// Resource Cleanup
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Free a single RID if valid, then invalidate it
 *
 * ⚠️ IMPURE FUNCTION (frees GPU resource)
 *
 * @param[in,out] p_rid the RID to free (set to default after freeing)
 */
void RadianceCascadeEffect::free_rid(RID &p_rid) {
    if (p_rid.is_valid() && rd) {
        rd->free_rid(p_rid);
        p_rid = RID();
    }
}

/**
 * @brief Free all GPU resources owned by this effect
 *
 * ⚠️ IMPURE FUNCTION (frees many GPU resources)
 */
void RadianceCascadeEffect::free_resources() {
    if (!rd) {
        rd = RenderingServer::get_singleton()
            ? RenderingServer::get_singleton()->get_rendering_device()
            : nullptr;
    }
    if (!rd) return;

    // pipelines
    free_rid(pipeline_depth_mips);
    free_rid(pipeline_ssrc_trace);
    free_rid(pipeline_cascade_merge);
    free_rid(pipeline_irradiance_gather);
    free_rid(pipeline_composite);

    // shaders
    free_rid(shader_depth_mips);
    free_rid(shader_ssrc_trace);
    free_rid(shader_cascade_merge);
    free_rid(shader_irradiance_gather);
    free_rid(shader_composite);

    // depth mips
    for (int i = 0; i < depth_mip_count; i++) {
        free_rid(depth_mip_views[i]);
    }
    free_rid(depth_mip_texture);
    depth_mip_count = 0;

    // cascade textures
    for (int i = 0; i < MAX_CASCADE_COUNT; i++) {
        free_rid(cascade_textures[i]);
    }

    // irradiance
    free_rid(irradiance_texture);

    // samplers
    free_rid(linear_sampler);
    free_rid(point_sampler);

    // buffers
    free_rid(frame_constants_buffer);
    free_rid(cascade_configs_buffer);

    // uniform sets
    free_cached_uniform_sets();

    resources_valid = false;
    uniform_sets_valid = false;
}

//──────────────────────────────────────────────────────────────────────────────
// Dispatch Helpers
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Compute dispatch group count from thread count and workgroup size
 *
 * ✨ PURE FUNCTION ✨
 *
 * @param[in] p_threads total thread count needed
 * @param[in] p_workgroup workgroup size
 * @return ceil(p_threads / p_workgroup)
 */
int RadianceCascadeEffect::dispatch_groups(int p_threads, int p_workgroup) {
    return (p_threads + p_workgroup - 1) / p_workgroup;
}

//──────────────────────────────────────────────────────────────────────────────
// SSRC Render Pipeline
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Execute the full 5-pass SSRC dispatch chain
 *
 * ⚠️ IMPURE FUNCTION (dispatches 5 compute passes on the GPU)
 *
 * Pass 1: Depth mip generation — build hierarchical min/max depth
 * Pass 2: Interval tracing — per-cascade screen-space ray marching
 * Pass 3: Cascade merge — top-down far-to-near interval composition
 * Pass 4: Irradiance gather — per-pixel cosine-weighted integration
 * Pass 5: Composite — blend irradiance with scene color (+ debug views)
 *
 * each pass records commands into a compute list, with barriers between
 * passes to ensure correct read-after-write ordering.
 *
 * @param[in] p_rd rendering device for dispatch
 * @param[in] p_buffers render scene buffers (depth + color access)
 * @param[in] p_viewport_size current viewport dimensions
 */
void RadianceCascadeEffect::render_ssrc(
    RenderingDevice *p_rd,
    RenderSceneBuffersRD *p_buffers,
    Vector2i p_viewport_size) {

    // get scene depth and color LAYER VIEWS from Godot — NOT the full texture!
    // get_color_texture() / get_depth_texture() return texture arrays
    // (TEXTURE_TYPE_2D_ARRAY with array_layers >= 1) which cannot be correctly
    // sampled as Texture2D in compute shaders. using get_color_layer(0) /
    // get_depth_layer(0) returns a proper 2D view of layer 0. sampling a 2D
    // array as Texture2D causes the entire scene to appear squished into the
    // upper-left quarter — the quartering bug uwu
    RID depth_layer = p_buffers->get_depth_layer(0);
    RID color_layer = p_buffers->get_color_layer(0);

    if (!depth_layer.is_valid() || !color_layer.is_valid()) {
        UtilityFunctions::printerr("[LucidCascade] scene depth/color layer views not available");
        return;
    }

    // check if Godot's scene buffer RIDs changed (rare — viewport resize etc.)
    if (depth_layer != last_depth_layer || color_layer != last_color_layer) {
        last_depth_layer = depth_layer;
        last_color_layer = color_layer;
        uniform_sets_valid = false;
    }

    // rebuild cached uniform sets if needed (all sets, zero per-frame creates)
    if (!uniform_sets_valid) {
        build_cached_uniform_sets(p_viewport_size);
    }

    // upload cascade configs every frame (cheap — small buffer)
    update_cascade_configs();

    // ═══════════════════════════════════════════════════════════════════════
    // PASS 1: Depth Mip Generation
    // ═══════════════════════════════════════════════════════════════════════
    {
        int64_t compute_list = p_rd->compute_list_begin();
        p_rd->compute_list_bind_compute_pipeline(compute_list, pipeline_depth_mips);

        for (int mip = 1; mip < depth_mip_count; mip++) {
            p_rd->compute_list_bind_uniform_set(compute_list, cached_depth_mip_sets[mip], 0);

            int dst_w = (p_viewport_size.x + (1 << mip) - 1) >> mip;
            int dst_h = (p_viewport_size.y + (1 << mip) - 1) >> mip;
            int src_w = (p_viewport_size.x + (1 << (mip - 1)) - 1) >> (mip - 1);
            int src_h = (p_viewport_size.y + (1 << (mip - 1)) - 1) >> (mip - 1);

            GPUDepthMipPush push{};
            push.src_size[0] = src_w;
            push.src_size[1] = src_h;
            push.dst_size[0] = dst_w;
            push.dst_size[1] = dst_h;
            push.src_mip = mip - 1;
            push.dst_mip = mip;

            PackedByteArray push_bytes = struct_to_bytes(&push, sizeof(push));
            p_rd->compute_list_set_push_constant(compute_list, push_bytes, sizeof(push));

            p_rd->compute_list_dispatch(compute_list,
                dispatch_groups(dst_w, WORKGROUP_X),
                dispatch_groups(dst_h, WORKGROUP_Y),
                1);

            if (mip < depth_mip_count - 1) {
                p_rd->compute_list_add_barrier(compute_list);
            }
        }

        p_rd->compute_list_end();
    }

    // ═══════════════════════════════════════════════════════════════════════
    // PASS 2: Screen-Space Interval Tracing (per cascade)
    // ═══════════════════════════════════════════════════════════════════════
    {
        int64_t compute_list = p_rd->compute_list_begin();
        p_rd->compute_list_bind_compute_pipeline(compute_list, pipeline_ssrc_trace);

        for (int i = 0; i < cascade_count; i++) {
            const CascadeLayout &layout = cascade_layouts[i];

            p_rd->compute_list_bind_uniform_set(compute_list, cached_trace_set0[i], 0);
            p_rd->compute_list_bind_uniform_set(compute_list, cached_trace_set1, 1);

            GPUTracePush push{};
            push.cascade_level = i;
            PackedByteArray push_bytes = struct_to_bytes(&push, sizeof(push));
            p_rd->compute_list_set_push_constant(compute_list, push_bytes, sizeof(push));

            // dispatch one thread per PROBE, not per texel — each thread
            // loops over all angular directions for its probe internally.
            // previously dispatching at texture_size caused 64x oversubscription
            // for cascade 0 (spatial_res=227x128 vs texture_size=1816x1024)
            p_rd->compute_list_dispatch(compute_list,
                dispatch_groups(layout.spatial_res.x, WORKGROUP_X),
                dispatch_groups(layout.spatial_res.y, WORKGROUP_Y),
                1);

            if (i < cascade_count - 1) {
                p_rd->compute_list_add_barrier(compute_list);
            }
        }

        p_rd->compute_list_end();
    }

    // ═══════════════════════════════════════════════════════════════════════
    // PASS 3: Cascade Merge (top-down) — fully cached
    // ═══════════════════════════════════════════════════════════════════════
    {
        int64_t compute_list = p_rd->compute_list_begin();
        p_rd->compute_list_bind_compute_pipeline(compute_list, pipeline_cascade_merge);

        for (int i = cascade_count - 2; i >= 0; i--) {
            const CascadeLayout &layout = cascade_layouts[i];

            p_rd->compute_list_bind_uniform_set(compute_list, cached_merge_set0[i], 0);
            p_rd->compute_list_bind_uniform_set(compute_list, cached_merge_set1, 1);

            GPUMergePush push{};
            push.target_level = i;
            push.source_level = i + 1;
            PackedByteArray push_bytes = struct_to_bytes(&push, sizeof(push));
            p_rd->compute_list_set_push_constant(compute_list, push_bytes, sizeof(push));

            // dispatch one thread per PROBE for merge too (same logic as trace)
            p_rd->compute_list_dispatch(compute_list,
                dispatch_groups(layout.spatial_res.x, WORKGROUP_X),
                dispatch_groups(layout.spatial_res.y, WORKGROUP_Y),
                1);

            if (i > 0) {
                p_rd->compute_list_add_barrier(compute_list);
            }
        }

        p_rd->compute_list_end();
    }

    // ═══════════════════════════════════════════════════════════════════════
    // PASS 4: Irradiance Gathering — fully cached
    // ═══════════════════════════════════════════════════════════════════════
    {
        int64_t compute_list = p_rd->compute_list_begin();
        p_rd->compute_list_bind_compute_pipeline(compute_list, pipeline_irradiance_gather);

        p_rd->compute_list_bind_uniform_set(compute_list, cached_gather_set0, 0);
        p_rd->compute_list_bind_uniform_set(compute_list, cached_gather_set1, 1);

        p_rd->compute_list_dispatch(compute_list,
            dispatch_groups(p_viewport_size.x, WORKGROUP_X),
            dispatch_groups(p_viewport_size.y, WORKGROUP_Y),
            1);

        p_rd->compute_list_end();
    }

    // ═══════════════════════════════════════════════════════════════════════
    // PASS 5: Composite — fully cached
    // ═══════════════════════════════════════════════════════════════════════
    {
        int64_t compute_list = p_rd->compute_list_begin();
        p_rd->compute_list_bind_compute_pipeline(compute_list, pipeline_composite);

        p_rd->compute_list_bind_uniform_set(compute_list, cached_composite_set0, 0);
        p_rd->compute_list_bind_uniform_set(compute_list, cached_composite_set1, 1);

        GPUCompositePush push{};
        push.debug_mode = static_cast<int32_t>(debug_view);
        push.gi_intensity = gi_intensity;
        push.upscale_mode = (render_scale < 0.99f) ? 2 : 0;
        PackedByteArray push_bytes = struct_to_bytes(&push, sizeof(push));
        p_rd->compute_list_set_push_constant(compute_list, push_bytes, sizeof(push));

        p_rd->compute_list_dispatch(compute_list,
            dispatch_groups(p_viewport_size.x, WORKGROUP_X),
            dispatch_groups(p_viewport_size.y, WORKGROUP_Y),
            1);

        p_rd->compute_list_end();
    }

    // advance temporal frame counter
    temporal_frame_counter = (temporal_frame_counter + 1) % temporal_frames;
}

//──────────────────────────────────────────────────────────────────────────────
// Main Render Callback
//──────────────────────────────────────────────────────────────────────────────

/**
 * @brief Render callback — the main per-frame entry point
 *
 * ⚠️ IMPURE FUNCTION (dispatches GPU compute passes)
 *
 * called by Godot's renderer once per frame per view at the
 * POST_TRANSPARENT stage. routes to the appropriate render path
 * based on the current tier setting.
 *
 * @param[in] p_effect_callback_type the callback stage
 * @param[in] p_render_data access to scene buffers and camera data
 *
 * @note runs on the render thread — scene tree access is forbidden
 */
void RadianceCascadeEffect::_render_callback(
    int32_t p_effect_callback_type,
    RenderData *p_render_data) {

    if (p_effect_callback_type != EFFECT_CALLBACK_TYPE_POST_TRANSPARENT) {
        return;
    }

    if (current_tier == TIER_OFF) {
        return;
    }

    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) {
        return;
    }

    if (!p_render_data) {
        return;
    }

    Ref<RenderSceneBuffers> scene_buffers_ref = p_render_data->get_render_scene_buffers();
    if (scene_buffers_ref.is_null()) {
        return;
    }

    RenderSceneBuffersRD *buffers = Object::cast_to<RenderSceneBuffersRD>(
        scene_buffers_ref.ptr());
    if (!buffers) {
        return;
    }

    Vector2i viewport_size = buffers->get_internal_size();
    if (viewport_size.x == 0 || viewport_size.y == 0) {
        return;
    }

    // create pipelines on first valid frame
    if (!pipeline_depth_mips.is_valid()) {
        if (!create_pipelines()) {
            UtilityFunctions::printerr("[LucidCascade] pipeline creation failed — disabling");
            current_tier = TIER_OFF;
            return;
        }
    }

    // one-time logging on first valid frame
    if (first_frame) {
        Vector2i target_size = buffers->get_target_size();
        auto scaling_mode = buffers->get_scaling_3d_mode();

        UtilityFunctions::print(
            "[LucidCascade] Phase 2 SSRC: first render callback. "
            "Viewport(internal): ", viewport_size.x, "x", viewport_size.y,
            " | Target: ", target_size.x, "x", target_size.y,
            " | Scaling3D: ", static_cast<int>(scaling_mode),
            " | Tier: ", static_cast<int>(current_tier),
            " | Cascades: ", cascade_count,
            " | Scale: ", render_scale,
            " | Angular: ", angular_base);

        // log actual texture dimensions from Godot scene buffers
        RID color_tex = buffers->get_color_texture();
        RID color_lay = buffers->get_color_layer(0);
        RID depth_tex = buffers->get_depth_texture();

        // use RenderingDevice to query texture formats for actual sizes
        if (color_tex.is_valid()) {
            Ref<RDTextureFormat> ct_fmt = rendering_device->texture_get_format(color_tex);
            if (ct_fmt.is_valid()) {
                UtilityFunctions::print(
                    "[LucidCascade] diag: color_texture size=",
                    ct_fmt->get_width(), "x", ct_fmt->get_height(),
                    " fmt=", static_cast<int>(ct_fmt->get_format()),
                    " layers=", ct_fmt->get_array_layers(),
                    " mips=", ct_fmt->get_mipmaps());
            }
        }
        if (color_lay.is_valid()) {
            Ref<RDTextureFormat> cl_fmt = rendering_device->texture_get_format(color_lay);
            if (cl_fmt.is_valid()) {
                UtilityFunctions::print(
                    "[LucidCascade] diag: color_layer(0) size=",
                    cl_fmt->get_width(), "x", cl_fmt->get_height(),
                    " fmt=", static_cast<int>(cl_fmt->get_format()),
                    " layers=", cl_fmt->get_array_layers(),
                    " mips=", cl_fmt->get_mipmaps());
            }
        }
        if (depth_tex.is_valid()) {
            Ref<RDTextureFormat> dt_fmt = rendering_device->texture_get_format(depth_tex);
            if (dt_fmt.is_valid()) {
                UtilityFunctions::print(
                    "[LucidCascade] diag: depth_texture size=",
                    dt_fmt->get_width(), "x", dt_fmt->get_height(),
                    " fmt=", static_cast<int>(dt_fmt->get_format()),
                    " layers=", dt_fmt->get_array_layers(),
                    " mips=", dt_fmt->get_mipmaps());
            }
        }

        first_frame = false;
    }

    // ensure all GPU resources exist and match viewport
    if (!ensure_resources(viewport_size)) {
        return;
    }

    // get camera data from the render scene data
    RenderSceneData *scene_data = p_render_data->get_render_scene_data();
    if (!scene_data) {
        UtilityFunctions::printerr("[LucidCascade] no RenderSceneData available");
        return;
    }

    Transform3D cam_transform = scene_data->get_cam_transform();
    Projection cam_projection = scene_data->get_cam_projection();

    // periodic diagnostics: log every ~300 frames to catch post-load size changes
    static int diag_frame_counter = 0;
    diag_frame_counter++;
    if (diag_frame_counter == 1 || diag_frame_counter % 300 == 0) {
        UtilityFunctions::print(
            "[LucidCascade] diag[f", diag_frame_counter,
            "]: viewport=", viewport_size.x, "x", viewport_size.y,
            " | proj P[0][0]=", cam_projection.columns[0].x,
            " P[1][1]=", cam_projection.columns[1].y,
            " | near=", Math::abs(cam_projection.get_z_near()),
            " | cam=(",
            cam_transform.origin.x, ",",
            cam_transform.origin.y, ",",
            cam_transform.origin.z, ")");

        // also log scene texture sizes to catch resolution changes
        RID diag_color = buffers->get_color_texture();
        RID diag_depth = buffers->get_depth_texture();
        if (diag_color.is_valid()) {
            Ref<RDTextureFormat> ct = rendering_device->texture_get_format(diag_color);
            if (ct.is_valid()) {
                UtilityFunctions::print(
                    "[LucidCascade] diag[f", diag_frame_counter,
                    "]: color_tex=", ct->get_width(), "x", ct->get_height(),
                    " depth_tex=",
                    diag_depth.is_valid() ?
                        String::num_int64(rendering_device->texture_get_format(diag_depth)->get_width()) + "x" +
                        String::num_int64(rendering_device->texture_get_format(diag_depth)->get_height()) : "invalid");
            }
        }

        // test: project center-forward point (should map to UV ~0.5,0.5)
        // NO Y flip — Godot Vulkan projection already negates Y
        Transform3D view = cam_transform.affine_inverse();
        float V[16], P[16], VP[16];
        transform_to_float16(view, V);
        projection_to_float16(cam_projection, P);
        for (int col = 0; col < 4; col++) {
            for (int row = 0; row < 4; row++) {
                float sum = 0.0f;
                for (int k = 0; k < 4; k++) {
                    sum += P[k * 4 + row] * V[col * 4 + k];
                }
                VP[col * 4 + row] = sum;
            }
        }
        Vector3 test_world = cam_transform.origin + cam_transform.basis.xform(Vector3(0, 0, -10));
        float tw_x = static_cast<float>(test_world.x);
        float tw_y = static_cast<float>(test_world.y);
        float tw_z = static_cast<float>(test_world.z);
        float clip_x = VP[0]*tw_x + VP[4]*tw_y + VP[8]*tw_z + VP[12];
        float clip_y = VP[1]*tw_x + VP[5]*tw_y + VP[9]*tw_z + VP[13];
        float clip_w = VP[3]*tw_x + VP[7]*tw_y + VP[11]*tw_z + VP[15];
        float ndc_x = clip_x / clip_w;
        float ndc_y = clip_y / clip_w;
        // no Y flip here — matching the shader's corrected coordinate system
        float uv_x = ndc_x * 0.5f + 0.5f;
        float uv_y = ndc_y * 0.5f + 0.5f;
        UtilityFunctions::print(
            "[LucidCascade] diag[f", diag_frame_counter,
            "]: test_point UV=(", uv_x, ", ", uv_y,
            ") clip.w=", clip_w,
            " ndc=(", ndc_x, ", ", ndc_y, ")");
    }

    // upload frame constants to GPU
    upload_frame_constants(
        rendering_device,
        frame_constants_buffer,
        cam_transform,
        cam_projection,
        viewport_size,
        render_scale,
        cascade_count,
        angular_base,
        gi_intensity,
        static_cast<int>(debug_view),
        temporal_frame_counter,
        temporal_frames,
        sector_casting_enabled,
        bitmask_acceleration_enabled);

    // dispatch based on tier
    switch (current_tier) {
        case TIER_SSRC:
            render_ssrc(rendering_device, buffers, viewport_size);
            break;
        case TIER_HYBRID:
        case TIER_SPARSE:
        case TIER_HRC:
            // phases 3-6: fallback to SSRC pipeline for now
            render_ssrc(rendering_device, buffers, viewport_size);
            break;
        default:
            break;
    }
}
