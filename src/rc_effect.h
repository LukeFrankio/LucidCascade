/**
 * @file rc_effect.h
 * @brief RadianceCascadeEffect CompositorEffect — GPU compute dispatch
 *
 * this is the rendering heart of Lucid Cascade. RadianceCascadeEffect extends
 * Godot's CompositorEffect to inject compute shader passes into the rendering
 * pipeline. it runs after transparent rendering, reads the depth buffer, and
 * writes irradiance data that gets composited into the final image.
 *
 * Phase 2 implementation: full Screen-Space Radiance Cascades (SSRC) pipeline
 * with 5-pass GPU dispatch chain: depth mips → interval tracing → cascade
 * merging → irradiance gathering → scene compositing.
 *
 * the effect is created and configured by RadianceCascadeManager, which
 * owns the lifecycle and pushes settings changes down to this class. this
 * separation keeps the GPU dispatch code clean and focused on rendering,
 * while the manager handles scene tree discovery and chunk management.
 *
 * Design decisions:
 * - CompositorEffect (not a custom RenderingServer extension) because it's
 *   the officially supported way to inject compute in Godot 4.3+
 * - POST_TRANSPARENT callback type because we need the completed depth
 *   buffer and scene color for compositing
 * - Pre-compiled SPIR-V loading (not runtime GLSL compilation) because
 *   Slang → SPIR-V gives us better optimization and cross-platform support
 * - Separate pipeline RIDs per pass for independent shader hot-reload
 * - Lazy resource creation: GPU textures and pipelines are created on
 *   first use and reallocated when the viewport size changes
 * - RGBA16F for all cascade and irradiance textures (half-precision is
 *   sufficient for radiance data and saves 50% bandwidth)
 *
 * @invariant current_tier determines which render path executes in _render_callback
 * @invariant GPU resources are lazily created on first use and freed in destructor
 * @invariant all RIDs are either default-constructed (invalid) or owned by this class
 *
 * @see RadianceCascadeManager for the owner that creates and configures this effect
 * @see VoxelScene for the voxel data provider used by hybrid/sparse tiers
 *
 * @author LukeFrankio
 * @date 2025-07-03
 * @version 0.2.0
 *
 * @note uses Godot 4.6 CompositorEffect API (stable since 4.3)
 * @note requires Vulkan 1.3+ for compute shader dispatch
 */

#ifndef LUCID_CASCADE_RC_EFFECT_H
#define LUCID_CASCADE_RC_EFFECT_H

#include <godot_cpp/classes/compositor_effect.hpp>
#include <godot_cpp/classes/render_data.hpp>
#include <godot_cpp/classes/render_scene_buffers_rd.hpp>
#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/rd_shader_spirv.hpp>
#include <godot_cpp/classes/rd_texture_format.hpp>
#include <godot_cpp/classes/rd_texture_view.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/rd_sampler_state.hpp>
#include <godot_cpp/classes/rd_pipeline_color_blend_state.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/vector2i.hpp>

#include <array>
#include <cstdint>
#include <vector>

using namespace godot;

/// maximum number of supported radiance cascade levels
static constexpr int MAX_CASCADE_COUNT = 8;

/// maximum depth mip levels for hierarchical depth buffer
static constexpr int MAX_DEPTH_MIPS = 8;

/// workgroup dimensions — must match WORKGROUP_SIZE_X/Y in common.slang
static constexpr int WORKGROUP_X = 8;
static constexpr int WORKGROUP_Y = 8;

//──────────────────────────────────────────────────────────────────────────────
// GPU-side struct mirrors (must match cascade_types.slang EXACTLY)
//──────────────────────────────────────────────────────────────────────────────

/// mirrors CascadeConfig in cascade_types.slang (32 bytes, std430)
struct alignas(16) GPUCascadeConfig {
    int32_t level;
    float interval_start;
    float interval_end;
    int32_t spatial_res_x;
    int32_t spatial_res_y;
    int32_t angular_res;
    float texel_size_x;
    float texel_size_y;
};

/// mirrors FrameConstants in cascade_types.slang (must be 16-byte aligned)
struct alignas(16) GPUFrameConstants {
    float view_matrix[16];               ///< world → camera (column-major)
    float projection_matrix[16];         ///< camera → clip
    float inv_view_matrix[16];           ///< camera → world
    float inv_projection_matrix[16];     ///< clip → camera
    float view_projection_matrix[16];    ///< world → clip
    float inv_view_projection_matrix[16];///< clip → world

    float viewport_size[2];
    float inv_viewport_size[2];

    float rc_size[2];
    float inv_rc_size[2];

    float near_plane;
    float far_plane;
    float time;
    float delta_time;

    int32_t cascade_count;
    int32_t angular_base;
    float gi_intensity;
    int32_t debug_view;

    int32_t temporal_frame;
    int32_t temporal_frames;
    int32_t sector_casting;
    int32_t bitmask_acceleration;

    float rc_scale;
    float depth_bias;
    float normal_bias;
    float _padding;
};

/// push constants for depth mip pass (matches DepthMipPushConstants in slang)
struct GPUDepthMipPush {
    int32_t src_size[2];
    int32_t dst_size[2];
    int32_t src_mip;
    int32_t dst_mip;
    float _padding[2];
};

/// push constants for trace pass (matches TracePushConstants in slang)
struct GPUTracePush {
    int32_t cascade_level;
    int32_t _pad0;
    float _padding[2];
};

/// push constants for merge pass (matches MergePushConstants in slang)
struct GPUMergePush {
    int32_t target_level;
    int32_t source_level;
    float _padding[2];
};

/// push constants for composite pass (matches CompositePushConstants in slang)
struct GPUCompositePush {
    int32_t debug_mode;
    float gi_intensity;
    int32_t upscale_mode;
    float _padding;
};

/**
 * @class RadianceCascadeEffect
 * @brief CompositorEffect that dispatches radiance cascade compute passes
 *
 * the GPU-side workhorse of the radiance cascades system. receives render
 * callbacks from Godot's rendering pipeline, reads depth/color buffers, and
 * dispatches compute shaders for interval tracing, cascade merging, and
 * irradiance composition.
 *
 * Phase 2: full SSRC pipeline with 5-pass dispatch chain
 * Phase 3: hybrid passes (SSRC near + voxel DDA far)
 * Phase 4: sparse 3D RC (world-space probes in GPU hash map)
 *
 * @invariant effect_callback_type is always EFFECT_CALLBACK_TYPE_POST_TRANSPARENT
 * @invariant RenderingDevice pointer is cached on first use and never changes
 * @invariant all GPU resource RIDs are freed in the destructor
 *
 * @warning GPU resource management is critical — all RIDs must be freed on cleanup
 *
 * @see RadianceCascadeManager for the class that creates and owns this effect
 */
class RadianceCascadeEffect : public CompositorEffect {
    GDCLASS(RadianceCascadeEffect, CompositorEffect);

public:
    /**
     * @enum Tier
     * @brief Quality tier selector — determines which render path executes
     */
    enum Tier {
        TIER_OFF = 0,     ///< no RC computation — vanilla Godot GI
        TIER_SSRC = 1,    ///< screen-space radiance cascades (cheapest)
        TIER_HYBRID = 2,  ///< SSRC near-field + voxel DDA far-field
        TIER_SPARSE = 3,  ///< sparse 3D world-space probes (GPU hash map)
        TIER_HRC = 4,     ///< holographic radiance cascades (most expensive)
    };

    /**
     * @enum DebugView
     * @brief Debug visualization mode — overlays diagnostic data on screen
     */
    enum DebugView {
        DEBUG_NONE = 0,              ///< normal rendering — no debug overlay
        DEBUG_IRRADIANCE_ONLY = 1,   ///< raw irradiance output (before compositing)
        DEBUG_CASCADE_OVERLAY = 2,   ///< cascade level color overlay (by depth)
        DEBUG_INTERVAL_LENGTH = 3,   ///< irradiance magnitude heatmap
        DEBUG_DIRECTION_HEATMAP = 4, ///< directional radiance distribution per probe
        DEBUG_MERGE_BOUNDARY = 5,    ///< probe grid boundary lines
        DEBUG_DEPTH_BUFFER = 6,      ///< linearized depth visualization
    };

    RadianceCascadeEffect();
    ~RadianceCascadeEffect();

    // --- Property setters/getters ---

    void set_tier(int p_tier);
    int get_tier() const;

    void set_debug_view(int p_view);
    int get_debug_view() const;

    void set_cascade_count(int p_count);
    int get_cascade_count() const;

    void set_gi_intensity(float p_intensity);
    float get_gi_intensity() const;

    void set_render_scale(float p_scale);
    float get_render_scale() const;

    void set_angular_base(int p_base);
    int get_angular_base() const;

    void set_sector_casting(bool p_enable);
    bool get_sector_casting() const;

    void set_bitmask_acceleration(bool p_enable);
    bool get_bitmask_acceleration() const;

    void set_temporal_frames(int p_frames);
    int get_temporal_frames() const;

protected:
    static void _bind_methods();

public:
    /**
     * @brief Render callback — dispatches GPU compute passes
     *
     * ⚠️ IMPURE FUNCTION (dispatches GPU compute, reads/writes GPU resources)
     *
     * called by Godot's renderer once per frame per view at the
     * POST_TRANSPARENT stage. this is where all the magic happens:
     *
     * 1. Get viewport size from render_scene_buffers
     * 2. Ensure GPU resources exist and are correctly sized
     * 3. Based on current_tier, call the appropriate render path
     * 4. Dispatch composite pass to blend irradiance with scene color
     *
     * @param[in] p_effect_callback_type should be EFFECT_CALLBACK_TYPE_POST_TRANSPARENT
     * @param[in] p_render_data provides access to scene buffers and camera data
     *
     * @note called on the render thread — must not access scene tree directly
     * @warning all RIDs used here must be created on the same RenderingDevice
     */
    void _render_callback(int32_t p_effect_callback_type, RenderData *p_render_data) override;

private:
    // ─── Settings ────────────────────────────────────────────────────────

    Tier current_tier = TIER_OFF;
    DebugView debug_view = DEBUG_NONE;
    int cascade_count = 5;
    float gi_intensity = 1.0f;
    float render_scale = 0.5f;       ///< RC internal resolution scale (0.25-1.0)
    int angular_base = 4;            ///< c0 angular resolution per axis
    bool sector_casting_enabled = true;
    bool bitmask_acceleration_enabled = true;
    int temporal_frames = 2;         ///< temporal amortization (1 = off, >1 = spread over N frames)
    int temporal_frame_counter = 0;  ///< current frame within temporal cycle

    // ─── Cached state ────────────────────────────────────────────────────

    RenderingDevice *rd = nullptr;
    Vector2i last_viewport_size;
    int last_cascade_count = 0;      ///< cascade count used for last resource creation
    float last_render_scale = 0.0f;  ///< render scale used for last resource creation
    int last_angular_base = 0;       ///< angular base used for last resource creation
    bool first_frame = true;
    bool resources_valid = false;

    // ─── GPU Pipelines (one per pass) ────────────────────────────────────

    RID shader_depth_mips;
    RID shader_ssrc_trace;
    RID shader_cascade_merge;
    RID shader_irradiance_gather;
    RID shader_composite;

    RID pipeline_depth_mips;
    RID pipeline_ssrc_trace;
    RID pipeline_cascade_merge;
    RID pipeline_irradiance_gather;
    RID pipeline_composite;

    // ─── GPU Textures ────────────────────────────────────────────────────

    /// hierarchical min/max depth buffer (RG16F with N mip levels)
    /// single texture with full mip chain, sampled by SampleLevel in trace
    RID depth_mip_texture;
    /// per-mip views for writing individual mip levels via RWTexture2D
    std::array<RID, MAX_DEPTH_MIPS> depth_mip_views{};
    int depth_mip_count = 0;

    /// per-cascade radiance interval textures (RGBA16F)
    /// layout: spatial_res × angular_tiles packed into a 2D texture
    std::array<RID, MAX_CASCADE_COUNT> cascade_textures{};

    /// per-pixel irradiance output (RGBA16F, full viewport resolution)
    RID irradiance_texture;

    /// linear sampler for bilinear texture reads
    RID linear_sampler;

    /// point sampler for exact texel fetches
    RID point_sampler;

    // ─── GPU Uniform Buffers ─────────────────────────────────────────────

    /// per-frame constants (matrices, viewport, settings)
    RID frame_constants_buffer;

    /// per-cascade configuration (structured buffer of CascadeConfig)
    RID cascade_configs_buffer;

    // ─── GPU Uniform Sets (cached — rebuilt only on resource change) ─────
    // per-dispatch uniform sets cached to avoid per-frame uniform_set_create
    // which leaks GPU memory and kills performance (~25 sets/frame leaked)

    /// depth mip: one set0 per mip level (src/dst textures differ per mip)
    std::array<RID, MAX_DEPTH_MIPS> cached_depth_mip_sets{};

    /// trace: one set0 per cascade level (different cascade textures)
    std::array<RID, MAX_CASCADE_COUNT> cached_trace_set0{};
    RID cached_trace_set1;            ///< shared across all cascade levels

    /// merge: one set0 per merge pair (cascade_count - 1 merges)
    std::array<RID, MAX_CASCADE_COUNT> cached_merge_set0{};
    RID cached_merge_set1;            ///< shared across all merge levels

    /// gather: single set0 and set1
    RID cached_gather_set0;
    RID cached_gather_set1;

    /// composite: single set0 and set1 (uses color_layer which may change)
    RID cached_composite_set0;
    RID cached_composite_set1;

    /// flag indicating cached uniform sets need rebuilding
    bool uniform_sets_valid = false;

    /// cached scene buffer RIDs for detecting when Godot changes them
    /// IMPORTANT: always use get_color_layer(0) / get_depth_layer(0) instead of
    /// get_color_texture() / get_depth_texture() because the latter return
    /// texture arrays (TEXTURE_TYPE_2D_ARRAY) that cannot be sampled as Texture2D
    /// in compute shaders — doing so causes the scene to be squished (quartering bug)
    RID last_depth_layer;
    RID last_color_layer;

    /// per-frame uniform sets pending free (freed at start of next frame)
    std::vector<RID> pending_free_uniform_sets;

    // ─── Cascade layout cache ────────────────────────────────────────────

    struct CascadeLayout {
        Vector2i spatial_res;     ///< probe grid dimensions
        int angular_res;          ///< directions per probe (per axis)
        Vector2i texture_size;    ///< full texture dimensions (spatial × angular)
        float interval_start;
        float interval_end;
    };
    std::array<CascadeLayout, MAX_CASCADE_COUNT> cascade_layouts{};

    // ─── Internal methods ────────────────────────────────────────────────

    RenderingDevice *get_rd();

    /**
     * @brief Load a SPIR-V file and create a RenderingDevice shader
     *
     * ⚠️ IMPURE FUNCTION (reads file, creates GPU resource)
     *
     * loads pre-compiled SPIR-V bytecode from the given path and registers
     * it with the RenderingDevice as a compute shader.
     *
     * @param[in] p_path path to the .spv file
     * @return RID the shader RID, or invalid RID on failure
     */
    RID load_spirv_shader(const String &p_path);

    /**
     * @brief Create all GPU pipelines from compiled SPIR-V shaders
     *
     * ⚠️ IMPURE FUNCTION (creates GPU resources)
     *
     * loads all 5 pass shaders, creates compute pipelines. called once
     * on first render callback or after hot-reload.
     *
     * @return true if all pipelines created successfully
     */
    bool create_pipelines();

    /**
     * @brief Create samplers (linear + point) for texture reads
     *
     * ⚠️ IMPURE FUNCTION (creates GPU resources)
     */
    void create_samplers();

    /**
     * @brief Ensure all GPU textures and buffers exist and match viewport
     *
     * ⚠️ IMPURE FUNCTION (creates/destroys GPU resources)
     *
     * called every frame to validate resource state. creates resources on
     * first use and reallocates when viewport size changes.
     *
     * @param[in] p_viewport_size current viewport dimensions
     * @return true if all resources are valid and ready for dispatch
     */
    bool ensure_resources(Vector2i p_viewport_size);

    /**
     * @brief Compute cascade layout parameters for all levels
     *
     * ✨ PURE-ISH FUNCTION ✨ (updates internal layout cache)
     *
     * calculates spatial_res, angular_res, texture_size, and interval
     * range for each cascade level based on current settings.
     *
     * @param[in] p_rc_size internal RC resolution (viewport × render_scale)
     */
    void compute_cascade_layouts(Vector2i p_rc_size);

    /**
     * @brief Create depth mip chain textures
     * @param[in] p_viewport_size full viewport size for mip 0
     */
    void create_depth_mips(Vector2i p_viewport_size);

    /**
     * @brief Create cascade interval textures based on layouts
     */
    void create_cascade_textures();

    /**
     * @brief Create the irradiance output texture
     * @param[in] p_viewport_size full viewport size
     */
    void create_irradiance_texture(Vector2i p_viewport_size);

    /**
     * @brief Create uniform buffers for frame constants and cascade configs
     */
    void create_uniform_buffers();

    /**
     * @brief Build cached uniform sets for all 5 passes
     *
     * ⚠️ IMPURE FUNCTION (creates GPU resources)
     *
     * builds and caches all uniform sets that don't change between frames.
     * called once after resources are (re)created. eliminates the massive
     * per-frame uniform_set_create leak that was killing performance
     * (~25 sets/frame × 60fps = 1500 leaked sets/sec).
     *
     * @param[in] p_viewport_size current viewport dimensions
     */
    void build_cached_uniform_sets(Vector2i p_viewport_size);

    /**
     * @brief Free all cached uniform sets
     */
    void free_cached_uniform_sets();

    /**
     * @brief Upload per-frame constants to the GPU uniform buffer
     *
     * ⚠️ IMPURE FUNCTION (writes to GPU buffer)
     *
     * @param[in] p_buffers render scene buffers (for camera matrices)
     * @param[in] p_viewport_size current viewport dimensions
     */
    void update_frame_constants(RenderSceneBuffersRD *p_buffers, Vector2i p_viewport_size);

    /**
     * @brief Upload cascade configuration data to GPU
     */
    void update_cascade_configs();

    /**
     * @brief Free all owned GPU resources
     *
     * ⚠️ IMPURE FUNCTION (destroys GPU resources)
     *
     * releases all textures, pipelines, shaders, samplers, and buffers
     * created by this effect. called from destructor and on resource
     * reallocation.
     */
    void free_resources();

    /**
     * @brief Free a single RID if valid, then invalidate it
     *
     * ⚠️ IMPURE FUNCTION (destroys GPU resource)
     *
     * @param[in,out] p_rid the RID to free (set to default after freeing)
     */
    void free_rid(RID &p_rid);

    /**
     * @brief Execute the full SSRC dispatch chain
     *
     * ⚠️ IMPURE FUNCTION (dispatches 5 compute passes)
     *
     * the complete Phase 2 render pipeline:
     * 1. Generate hierarchical depth mips
     * 2. Trace screen-space radiance intervals per cascade
     * 3. Merge cascades top-down
     * 4. Gather per-pixel irradiance from cascade 0
     * 5. Composite irradiance with scene color
     *
     * @param[in] p_rd rendering device for dispatch
     * @param[in] p_buffers render scene buffers for depth/color access
     * @param[in] p_viewport_size current viewport dimensions
     *
     * @complexity O(cascades × probes × directions) for trace pass
     * @performance target: ≤16ms total at 50% scale on Vega 8
     */
    void render_ssrc(RenderingDevice *p_rd, RenderSceneBuffersRD *p_buffers, Vector2i p_viewport_size);

    /**
     * @brief Compute dispatch group count from thread count and workgroup size
     *
     * ✨ PURE FUNCTION ✨
     *
     * @param[in] p_threads total thread count needed
     * @param[in] p_workgroup workgroup size
     * @return ceil(p_threads / p_workgroup) — number of workgroups to dispatch
     */
    static int dispatch_groups(int p_threads, int p_workgroup);
};

VARIANT_ENUM_CAST(RadianceCascadeEffect::Tier);
VARIANT_ENUM_CAST(RadianceCascadeEffect::DebugView);

#endif // LUCID_CASCADE_RC_EFFECT_H
