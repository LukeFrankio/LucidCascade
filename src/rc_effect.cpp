/**
 * @file rc_effect.cpp
 * @brief RadianceCascadeEffect implementation — GPU compute dispatch
 *
 * Phase 1 implementation: validates CompositorEffect callback reception,
 * logs viewport size and buffer access, but dispatches no compute work.
 * this proves the GDExtension → CompositorEffect → render callback
 * pipeline is working before we add actual shaders in Phase 2.
 *
 * the _render_callback method is the most performance-critical function
 * in the entire project — it runs every frame on the render thread. in
 * Phase 1 it's deliberately cheap (just a few conditionals), but Phase 2
 * will add the full compute dispatch chain here.
 *
 * @author LukeFrankio
 * @date 2025-07-02
 * @version 0.1.0
 */

#include "rc_effect.h"

#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

using namespace godot;

/**
 * @brief Construct a new RadianceCascadeEffect
 *
 * ⚠️ IMPURE FUNCTION (sets CompositorEffect callback type)
 *
 * configures the effect to receive POST_TRANSPARENT callbacks, which
 * gives us access to the completed depth buffer and scene color.
 * we also enable the effect by default — the tier setting controls
 * whether actual compute work happens.
 */
RadianceCascadeEffect::RadianceCascadeEffect() {
    set_effect_callback_type(EFFECT_CALLBACK_TYPE_POST_TRANSPARENT);
    set_enabled(true);
}

/**
 * @brief Destroy the RadianceCascadeEffect
 *
 * ⚠️ IMPURE FUNCTION (frees GPU resources via RenderingDevice)
 *
 * in Phase 1 there are no GPU resources to free. Phase 2+ will need
 * to release all pipeline RIDs, texture RIDs, uniform set RIDs, etc.
 * the RenderingDevice pointer is NOT owned by us — we just read it.
 *
 * @note called when the Compositor resource is freed or the game exits
 */
RadianceCascadeEffect::~RadianceCascadeEffect() {
    // Phase 2+: free GPU resources here
    // Pipeline RIDs, cascade textures, irradiance output, etc.
}

/**
 * @brief Bind methods and properties for GDScript access
 *
 * ⚠️ IMPURE FUNCTION (registers with ClassDB)
 *
 * exposes tier, debug_view, cascade_count, and gi_intensity as
 * properties visible in the Godot inspector and accessible from
 * GDScript. also registers the enum constants.
 */
void RadianceCascadeEffect::_bind_methods() {
    // --- Tier property ---
    ClassDB::bind_method(D_METHOD("set_tier", "tier"), &RadianceCascadeEffect::set_tier);
    ClassDB::bind_method(D_METHOD("get_tier"), &RadianceCascadeEffect::get_tier);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "tier", PROPERTY_HINT_ENUM,
        "Off,SSRC,Hybrid,Sparse,HRC"),
        "set_tier", "get_tier");

    // --- Debug view property ---
    ClassDB::bind_method(D_METHOD("set_debug_view", "view"), &RadianceCascadeEffect::set_debug_view);
    ClassDB::bind_method(D_METHOD("get_debug_view"), &RadianceCascadeEffect::get_debug_view);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "debug_view", PROPERTY_HINT_ENUM,
        "None,Cascades,Probes,Intervals,HashMap,Irradiance,VoxelGrid"),
        "set_debug_view", "get_debug_view");

    // --- Cascade count property ---
    ClassDB::bind_method(D_METHOD("set_cascade_count", "count"), &RadianceCascadeEffect::set_cascade_count);
    ClassDB::bind_method(D_METHOD("get_cascade_count"), &RadianceCascadeEffect::get_cascade_count);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "cascade_count", PROPERTY_HINT_RANGE, "3,8,1"),
        "set_cascade_count", "get_cascade_count");

    // --- GI intensity property ---
    ClassDB::bind_method(D_METHOD("set_gi_intensity", "intensity"), &RadianceCascadeEffect::set_gi_intensity);
    ClassDB::bind_method(D_METHOD("get_gi_intensity"), &RadianceCascadeEffect::get_gi_intensity);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "gi_intensity", PROPERTY_HINT_RANGE, "0.0,3.0,0.05"),
        "set_gi_intensity", "get_gi_intensity");

    // --- Enum constants ---
    BIND_ENUM_CONSTANT(TIER_OFF);
    BIND_ENUM_CONSTANT(TIER_SSRC);
    BIND_ENUM_CONSTANT(TIER_HYBRID);
    BIND_ENUM_CONSTANT(TIER_SPARSE);
    BIND_ENUM_CONSTANT(TIER_HRC);

    BIND_ENUM_CONSTANT(DEBUG_NONE);
    BIND_ENUM_CONSTANT(DEBUG_CASCADES);
    BIND_ENUM_CONSTANT(DEBUG_PROBES);
    BIND_ENUM_CONSTANT(DEBUG_INTERVALS);
    BIND_ENUM_CONSTANT(DEBUG_HASH_MAP);
    BIND_ENUM_CONSTANT(DEBUG_IRRADIANCE);
    BIND_ENUM_CONSTANT(DEBUG_VOXEL_GRID);
}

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
        p_view > DEBUG_VOXEL_GRID ? DEBUG_VOXEL_GRID :
        p_view);
}

int RadianceCascadeEffect::get_debug_view() const {
    return static_cast<int>(debug_view);
}

void RadianceCascadeEffect::set_cascade_count(int p_count) {
    cascade_count = p_count < 3 ? 3 : (p_count > 8 ? 8 : p_count);
}

int RadianceCascadeEffect::get_cascade_count() const {
    return cascade_count;
}

void RadianceCascadeEffect::set_gi_intensity(float p_intensity) {
    gi_intensity = p_intensity;
}

float RadianceCascadeEffect::get_gi_intensity() const {
    return gi_intensity;
}

/**
 * @brief Lazily obtain and cache the RenderingDevice
 *
 * ⚠️ IMPURE FUNCTION (caches pointer on first call)
 *
 * the RenderingDevice is a singleton owned by RenderingServer.
 * we cache the pointer because get_rendering_device() involves
 * a virtual call chain that's unnecessary to repeat every frame.
 *
 * @return RenderingDevice* the cached rendering device pointer
 */
RenderingDevice *RadianceCascadeEffect::get_rd() {
    if (!rd) {
        rd = RenderingServer::get_singleton()->get_rendering_device();
    }
    return rd;
}

/**
 * @brief Render callback — the main per-frame entry point
 *
 * ⚠️ IMPURE FUNCTION (reads GPU buffers, will dispatch compute in Phase 2)
 *
 * Phase 1 behavior:
 * - Validates callback type is POST_TRANSPARENT
 * - Gets viewport size from RenderSceneBuffersRD
 * - Logs first frame info for debugging
 * - Returns immediately (no compute dispatch)
 *
 * Phase 2+ behavior (planned):
 * - Depth mip generation
 * - Per-cascade interval tracing
 * - Top-down cascade merging
 * - Irradiance gathering
 * - Scene color compositing
 *
 * @param[in] p_effect_callback_type the callback stage (should be POST_TRANSPARENT)
 * @param[in] p_render_data access to scene buffers, camera, and render state
 *
 * @complexity O(1) in Phase 1 — just a few conditionals and a one-time log
 * @performance Phase 1: ~0µs per frame (no GPU work dispatched)
 *
 * @note runs on the render thread — scene tree access is forbidden here
 */
void RadianceCascadeEffect::_render_callback(
    int p_effect_callback_type,
    RenderData *p_render_data) {

    // only process our target callback type
    if (p_effect_callback_type != EFFECT_CALLBACK_TYPE_POST_TRANSPARENT) {
        return;
    }

    // if tier is off, skip all processing
    if (current_tier == TIER_OFF) {
        return;
    }

    // get the rendering device (cached after first call)
    RenderingDevice *rendering_device = get_rd();
    if (!rendering_device) {
        return;
    }

    // get render scene buffers for viewport info
    RenderSceneBuffersRD *buffers = Object::cast_to<RenderSceneBuffersRD>(
        p_render_data->get_render_scene_buffers().ptr());
    if (!buffers) {
        return;
    }

    Vector2i viewport_size = buffers->get_internal_size();
    if (viewport_size.x == 0 || viewport_size.y == 0) {
        return;
    }

    // one-time logging on first valid frame — proves the callback pipeline works
    if (first_frame) {
        UtilityFunctions::print(
            "[LucidCascade] RadianceCascadeEffect: first render callback received. "
            "Viewport: ", viewport_size.x, "x", viewport_size.y,
            " | Tier: ", static_cast<int>(current_tier),
            " | Cascades: ", cascade_count);
        first_frame = false;
        last_viewport_size = viewport_size;
    }

    // detect viewport resize
    if (viewport_size != last_viewport_size) {
        UtilityFunctions::print(
            "[LucidCascade] Viewport resized: ",
            last_viewport_size.x, "x", last_viewport_size.y,
            " -> ", viewport_size.x, "x", viewport_size.y);
        last_viewport_size = viewport_size;
        // Phase 2+: reallocate GPU resources for new size
    }

    // Phase 2+: dispatch compute passes based on current_tier
    // switch (current_tier) {
    //     case TIER_SSRC:   render_ssrc(rendering_device, buffers);   break;
    //     case TIER_HYBRID: render_hybrid(rendering_device, buffers); break;
    //     case TIER_SPARSE: render_sparse(rendering_device, buffers); break;
    //     case TIER_HRC:    render_hrc(rendering_device, buffers);    break;
    //     default: break;
    // }
}
