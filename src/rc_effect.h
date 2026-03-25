/**
 * @file rc_effect.h
 * @brief RadianceCascadeEffect CompositorEffect — GPU compute dispatch
 *
 * this is the rendering heart of Lucid Cascade. RadianceCascadeEffect extends
 * Godot's CompositorEffect to inject compute shader passes into the rendering
 * pipeline. it runs after transparent rendering, reads the depth buffer, and
 * writes irradiance data that gets composited into the final image.
 *
 * in Phase 1 this is an empty passthrough — no shaders are dispatched yet.
 * the infrastructure for shader loading, resource management, and per-tier
 * render paths is laid out here for Phase 2 to fill in. think of this as
 * the skeleton that will grow muscles when we add SSRC tracing uwu ✨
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
 *
 * @invariant current_tier determines which render path executes in _render_callback
 * @invariant GPU resources are lazily created on first use and freed in destructor
 *
 * @see RadianceCascadeManager for the owner that creates and configures this effect
 * @see VoxelScene for the voxel data provider used by hybrid/sparse tiers
 *
 * @author LukeFrankio
 * @date 2025-07-02
 * @version 0.1.0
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
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/vector2i.hpp>

#include <vector>

using namespace godot;

/**
 * @class RadianceCascadeEffect
 * @brief CompositorEffect that dispatches radiance cascade compute passes
 *
 * the GPU-side workhorse of the radiance cascades system. receives render
 * callbacks from Godot's rendering pipeline, reads depth/color buffers, and
 * dispatches compute shaders for interval tracing, cascade merging, and
 * irradiance composition.
 *
 * Phase 1: empty passthrough (no dispatches, validates callback reception)
 * Phase 2: SSRC passes (depth mips → trace → merge → gather → composite)
 * Phase 3: hybrid passes (SSRC near + voxel DDA far)
 * Phase 4: sparse 3D RC (world-space probes in GPU hash map)
 *
 * @invariant effect_callback_type is always EFFECT_CALLBACK_TYPE_POST_TRANSPARENT
 * @invariant RenderingDevice pointer is cached on first use and never changes
 *
 * @note Phase 1 does NOT dispatch any compute work — it only logs callback reception
 * @warning GPU resource management is critical — all RIDs must be freed on cleanup
 *
 * @see RadianceCascadeManager for the class that creates and owns this effect
 *
 * @code
 * // Created by RadianceCascadeManager in GDScript:
 * var effect = RadianceCascadeEffect.new()
 * effect.set_tier(RadianceCascadeManager.TIER_SSRC)
 * // Effect is added to WorldEnvironment's Compositor resource
 * @endcode
 */
class RadianceCascadeEffect : public CompositorEffect {
    GDCLASS(RadianceCascadeEffect, CompositorEffect);

public:
    /**
     * @enum Tier
     * @brief Quality tier selector — determines which render path executes
     *
     * each tier uses progressively more complex (and expensive) rendering
     * techniques. TIER_OFF disables all RC computation, falling back to
     * vanilla Godot GI.
     *
     * @note must be kept in sync with RadianceCascadeManager::Tier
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
     *
     * when set to anything other than DEBUG_NONE, the composite pass renders
     * debug data instead of (or blended with) the final irradiance.
     */
    enum DebugView {
        DEBUG_NONE = 0,       ///< normal rendering — no debug overlay
        DEBUG_CASCADES = 1,   ///< visualize cascade boundaries (color per level)
        DEBUG_PROBES = 2,     ///< show probe positions and radiance values
        DEBUG_INTERVALS = 3,  ///< show interval start/end as color gradient
        DEBUG_HASH_MAP = 4,   ///< sparse tier: hash map occupancy heatmap
        DEBUG_IRRADIANCE = 5, ///< raw irradiance output (before compositing)
        DEBUG_VOXEL_GRID = 6, ///< voxel grid slices / raycast visualization
    };

    RadianceCascadeEffect();
    ~RadianceCascadeEffect();

    /**
     * @brief Set the active quality tier
     *
     * ⚠️ IMPURE FUNCTION (modifies internal render path selection)
     *
     * changes which compute passes execute in _render_callback. switching
     * tiers may trigger GPU resource reallocation on the next frame.
     *
     * @param[in] p_tier the quality tier to activate
     *
     * @post current_tier == p_tier
     * @post resources may be reallocated on next _render_callback
     */
    void set_tier(int p_tier);

    /**
     * @brief Get the current quality tier
     *
     * ✨ PURE FUNCTION ✨ (reads internal state only)
     *
     * @return int the current tier value (matches Tier enum)
     */
    int get_tier() const;

    /**
     * @brief Set the debug visualization mode
     *
     * ⚠️ IMPURE FUNCTION (modifies render output)
     *
     * @param[in] p_view the debug visualization to enable
     */
    void set_debug_view(int p_view);

    /**
     * @brief Get the current debug visualization mode
     *
     * ✨ PURE FUNCTION ✨
     *
     * @return int current debug view (matches DebugView enum)
     */
    int get_debug_view() const;

    /**
     * @brief Set the number of radiance cascades to compute
     *
     * ⚠️ IMPURE FUNCTION (changes cascade texture allocation)
     *
     * more cascades = longer light transport distance but higher cost.
     * each cascade covers 2× the interval range of the previous one
     * (geometric doubling — the core RC branching factor).
     *
     * @param[in] p_count cascade count, clamped to [3, 8]
     *
     * @pre p_count >= 3 && p_count <= 8
     * @post cascade_count == clamp(p_count, 3, 8)
     */
    void set_cascade_count(int p_count);

    /**
     * @brief Get the current cascade count
     * ✨ PURE FUNCTION ✨
     * @return int cascade count in [3, 8]
     */
    int get_cascade_count() const;

    /**
     * @brief Set the GI intensity multiplier
     *
     * ⚠️ IMPURE FUNCTION (modifies composite shader uniform)
     *
     * scales the final irradiance contribution before compositing with
     * the scene color. 0.0 = no GI, 1.0 = physically correct, >1.0 = boosted.
     *
     * @param[in] p_intensity intensity multiplier (unclamped, but 0-2 is sane)
     */
    void set_gi_intensity(float p_intensity);

    /**
     * @brief Get the GI intensity multiplier
     * ✨ PURE FUNCTION ✨
     * @return float current intensity
     */
    float get_gi_intensity() const;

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
     * 3. Based on current_tier, call the appropriate render path:
     *    - TIER_OFF: no-op (return immediately)
     *    - TIER_SSRC: render_ssrc() (Phase 2)
     *    - TIER_HYBRID: render_hybrid() (Phase 3)
     *    - TIER_SPARSE: render_sparse() (Phase 4)
     *    - TIER_HRC: render_hrc() (Phase 5)
     * 4. Dispatch composite pass to blend irradiance with scene color
     *
     * Phase 1: logs callback reception, validates buffer access, no dispatches
     *
     * @param[in] p_effect_callback_type should be EFFECT_CALLBACK_TYPE_POST_TRANSPARENT
     * @param[in] p_render_data provides access to scene buffers and camera data
     *
     * @pre p_effect_callback_type == EFFECT_CALLBACK_TYPE_POST_TRANSPARENT
     * @pre p_render_data is valid and contains render_scene_buffers
     *
     * @note called on the render thread — must not access scene tree directly
     * @warning all RIDs used here must be created on the same RenderingDevice
     */
    void _render_callback(
        int p_effect_callback_type,
        RenderData *p_render_data);

private:
    /// current quality tier — determines which render path executes
    Tier current_tier = TIER_OFF;

    /// current debug visualization mode
    DebugView debug_view = DEBUG_NONE;

    /// number of radiance cascades to compute (3-8)
    int cascade_count = 5;

    /// GI intensity multiplier for final compositing
    float gi_intensity = 1.0f;

    /// cached reference to the RenderingDevice (obtained lazily)
    RenderingDevice *rd = nullptr;

    /// tracks the last known viewport size for resource reallocation
    Vector2i last_viewport_size;

    /// whether this is the first frame (for one-time init logging)
    bool first_frame = true;

    /**
     * @brief Lazily obtain and cache the RenderingDevice pointer
     *
     * ⚠️ IMPURE FUNCTION (caches pointer on first call)
     *
     * gets the RenderingDevice from RenderingServer on first call,
     * caches it for subsequent calls. the RD pointer is stable for
     * the lifetime of the engine — it never changes after creation.
     *
     * @return RenderingDevice* cached rendering device, or nullptr if unavailable
     *
     * @note the RD is shared across the entire engine — we do NOT own it
     */
    RenderingDevice *get_rd();
};

VARIANT_ENUM_CAST(RadianceCascadeEffect::Tier);
VARIANT_ENUM_CAST(RadianceCascadeEffect::DebugView);

#endif // LUCID_CASCADE_RC_EFFECT_H
