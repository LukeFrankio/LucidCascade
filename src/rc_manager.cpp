/**
 * @file rc_manager.cpp
 * @brief RadianceCascadeManager implementation — scene tree orchestration
 *
 * implements the full manager lifecycle: world discovery via scene tree
 * traversal, chunk signal connection, dirty chunk queue processing, and
 * settings propagation to the CompositorEffect.
 *
 * Phase 1 focuses on proving the pipeline works end-to-end:
 * - manager node loads into scene tree ✓
 * - discovers gdblocks World node by class name ✓
 * - connects to chunk_loaded/chunk_unloaded signals ✓
 * - logs chunk events (no voxelization yet) ✓
 * - creates RadianceCascadeEffect and syncs settings ✓
 * - all exported properties work from GDScript ✓
 *
 * Phase 2 adds actual voxelization in process_dirty_chunks() and
 * Compositor injection for the effect.
 *
 * @author LukeFrankio
 * @date 2025-07-02
 * @version 0.1.0
 */

#include "rc_manager.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/window.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

using namespace godot;

// ─── Construction / Destruction ─────────────────────────────────────────────

RadianceCascadeManager::RadianceCascadeManager() {
}

RadianceCascadeManager::~RadianceCascadeManager() {
}

// ─── Property Setters / Getters ─────────────────────────────────────────────

void RadianceCascadeManager::set_tier(int p_tier) {
    tier = static_cast<Tier>(
        p_tier < TIER_OFF ? TIER_OFF :
        p_tier > TIER_HRC ? TIER_HRC :
        p_tier);
    apply_settings_to_effect();
}

int RadianceCascadeManager::get_tier() const {
    return static_cast<int>(tier);
}

void RadianceCascadeManager::set_cascade_count(int p_count) {
    cascade_count = p_count < 3 ? 3 : (p_count > 8 ? 8 : p_count);
    apply_settings_to_effect();
}

int RadianceCascadeManager::get_cascade_count() const {
    return cascade_count;
}

void RadianceCascadeManager::set_c0_angular_resolution(int p_res) {
    // valid values: 4, 8, 16 (angular directions per cascade-0 probe)
    if (p_res <= 4) { c0_angular_resolution = 4; }
    else if (p_res <= 8) { c0_angular_resolution = 8; }
    else { c0_angular_resolution = 16; }
    apply_settings_to_effect();
}

int RadianceCascadeManager::get_c0_angular_resolution() const {
    return c0_angular_resolution;
}

void RadianceCascadeManager::set_probe_density(float p_density) {
    probe_density = p_density < 0.25f ? 0.25f : (p_density > 4.0f ? 4.0f : p_density);
    apply_settings_to_effect();
}

float RadianceCascadeManager::get_probe_density() const {
    return probe_density;
}

void RadianceCascadeManager::set_temporal_frames(int p_frames) {
    temporal_frames = p_frames < 1 ? 1 : (p_frames > 8 ? 8 : p_frames);
    apply_settings_to_effect();
}

int RadianceCascadeManager::get_temporal_frames() const {
    return temporal_frames;
}

void RadianceCascadeManager::set_interpolation(int p_interp) {
    interpolation = static_cast<Interpolation>(
        p_interp < INTERP_NEAREST ? INTERP_NEAREST :
        p_interp > INTERP_STOCHASTIC ? INTERP_STOCHASTIC :
        p_interp);
    apply_settings_to_effect();
}

int RadianceCascadeManager::get_interpolation() const {
    return static_cast<int>(interpolation);
}

void RadianceCascadeManager::set_gi_intensity(float p_intensity) {
    gi_intensity = p_intensity < 0.0f ? 0.0f : p_intensity;
    apply_settings_to_effect();
}

float RadianceCascadeManager::get_gi_intensity() const {
    return gi_intensity;
}

void RadianceCascadeManager::set_debug_view(int p_view) {
    debug_view = static_cast<DebugView>(
        p_view < DEBUG_NONE ? DEBUG_NONE :
        p_view > DEBUG_VOXEL_GRID ? DEBUG_VOXEL_GRID :
        p_view);
    apply_settings_to_effect();
}

int RadianceCascadeManager::get_debug_view() const {
    return static_cast<int>(debug_view);
}

void RadianceCascadeManager::set_replace_ssao(bool p_replace) {
    replace_ssao = p_replace;
}

bool RadianceCascadeManager::get_replace_ssao() const {
    return replace_ssao;
}

void RadianceCascadeManager::set_replace_ssil(bool p_replace) {
    replace_ssil = p_replace;
}

bool RadianceCascadeManager::get_replace_ssil() const {
    return replace_ssil;
}

void RadianceCascadeManager::set_replace_sdfgi(bool p_replace) {
    replace_sdfgi = p_replace;
}

bool RadianceCascadeManager::get_replace_sdfgi() const {
    return replace_sdfgi;
}

void RadianceCascadeManager::set_show_performance_overlay(bool p_show) {
    show_performance_overlay = p_show;
}

bool RadianceCascadeManager::get_show_performance_overlay() const {
    return show_performance_overlay;
}

void RadianceCascadeManager::set_voxel_grid_resolution(int p_res) {
    // valid: 64, 128, 256
    if (p_res <= 64) { voxel_grid_resolution = 64; }
    else if (p_res <= 128) { voxel_grid_resolution = 128; }
    else { voxel_grid_resolution = 256; }
}

int RadianceCascadeManager::get_voxel_grid_resolution() const {
    return voxel_grid_resolution;
}

void RadianceCascadeManager::set_chunks_per_frame(int p_count) {
    chunks_per_frame = p_count < 1 ? 1 : (p_count > 16 ? 16 : p_count);
}

int RadianceCascadeManager::get_chunks_per_frame() const {
    return chunks_per_frame;
}

void RadianceCascadeManager::set_hash_map_capacity(int p_capacity) {
    // must be power-of-two friendly — clamp to reasonable range
    hash_map_capacity = p_capacity < 65536 ? 65536 :
                        (p_capacity > 1048576 ? 1048576 : p_capacity);
}

int RadianceCascadeManager::get_hash_map_capacity() const {
    return hash_map_capacity;
}

void RadianceCascadeManager::set_sector_casting(bool p_enable) {
    sector_casting = p_enable;
    apply_settings_to_effect();
}

bool RadianceCascadeManager::get_sector_casting() const {
    return sector_casting;
}

void RadianceCascadeManager::set_bitmask_acceleration(bool p_enable) {
    bitmask_acceleration = p_enable;
    apply_settings_to_effect();
}

bool RadianceCascadeManager::get_bitmask_acceleration() const {
    return bitmask_acceleration;
}

Ref<RadianceCascadeEffect> RadianceCascadeManager::get_effect() const {
    return effect;
}

// ─── ClassDB Binding ────────────────────────────────────────────────────────

/**
 * @brief Register all properties and methods with Godot's ClassDB
 *
 * ⚠️ IMPURE FUNCTION (mutates global ClassDB state)
 *
 * this is a BIG _bind_methods — every exported property needs a setter,
 * getter, PropertyInfo, and ADD_PROPERTY call. we group them by category
 * (core settings, optimization, debug, replace toggles) for readability.
 *
 * the discover_world() method is also bound so GDScript can call it
 * during the game_playable lifecycle hook.
 */
void RadianceCascadeManager::_bind_methods() {
    // --- discover_world callable from GDScript ---
    ClassDB::bind_method(D_METHOD("discover_world"), &RadianceCascadeManager::discover_world);

    // --- get_effect exposes the CompositorEffect for GDScript-side injection ---
    ClassDB::bind_method(D_METHOD("get_effect"), &RadianceCascadeManager::get_effect);

    // === Core Settings ===

    ClassDB::bind_method(D_METHOD("set_tier", "tier"), &RadianceCascadeManager::set_tier);
    ClassDB::bind_method(D_METHOD("get_tier"), &RadianceCascadeManager::get_tier);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "tier", PROPERTY_HINT_ENUM,
        "Off,SSRC,Hybrid,Sparse,HRC"), "set_tier", "get_tier");

    ClassDB::bind_method(D_METHOD("set_cascade_count", "count"), &RadianceCascadeManager::set_cascade_count);
    ClassDB::bind_method(D_METHOD("get_cascade_count"), &RadianceCascadeManager::get_cascade_count);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "cascade_count", PROPERTY_HINT_RANGE, "3,8,1"),
        "set_cascade_count", "get_cascade_count");

    ClassDB::bind_method(D_METHOD("set_c0_angular_resolution", "res"), &RadianceCascadeManager::set_c0_angular_resolution);
    ClassDB::bind_method(D_METHOD("get_c0_angular_resolution"), &RadianceCascadeManager::get_c0_angular_resolution);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "c0_angular_resolution", PROPERTY_HINT_ENUM, "4,8,16"),
        "set_c0_angular_resolution", "get_c0_angular_resolution");

    ClassDB::bind_method(D_METHOD("set_probe_density", "density"), &RadianceCascadeManager::set_probe_density);
    ClassDB::bind_method(D_METHOD("get_probe_density"), &RadianceCascadeManager::get_probe_density);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "probe_density", PROPERTY_HINT_RANGE, "0.25,4.0,0.05"),
        "set_probe_density", "get_probe_density");

    ClassDB::bind_method(D_METHOD("set_temporal_frames", "frames"), &RadianceCascadeManager::set_temporal_frames);
    ClassDB::bind_method(D_METHOD("get_temporal_frames"), &RadianceCascadeManager::get_temporal_frames);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "temporal_frames", PROPERTY_HINT_RANGE, "1,8,1"),
        "set_temporal_frames", "get_temporal_frames");

    ClassDB::bind_method(D_METHOD("set_interpolation", "interp"), &RadianceCascadeManager::set_interpolation);
    ClassDB::bind_method(D_METHOD("get_interpolation"), &RadianceCascadeManager::get_interpolation);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "interpolation", PROPERTY_HINT_ENUM,
        "Nearest,Bilinear,Stochastic"), "set_interpolation", "get_interpolation");

    ClassDB::bind_method(D_METHOD("set_gi_intensity", "intensity"), &RadianceCascadeManager::set_gi_intensity);
    ClassDB::bind_method(D_METHOD("get_gi_intensity"), &RadianceCascadeManager::get_gi_intensity);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "gi_intensity", PROPERTY_HINT_RANGE, "0.0,3.0,0.05"),
        "set_gi_intensity", "get_gi_intensity");

    // === Replace Toggles ===

    ClassDB::bind_method(D_METHOD("set_replace_ssao", "replace"), &RadianceCascadeManager::set_replace_ssao);
    ClassDB::bind_method(D_METHOD("get_replace_ssao"), &RadianceCascadeManager::get_replace_ssao);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "replace_ssao"), "set_replace_ssao", "get_replace_ssao");

    ClassDB::bind_method(D_METHOD("set_replace_ssil", "replace"), &RadianceCascadeManager::set_replace_ssil);
    ClassDB::bind_method(D_METHOD("get_replace_ssil"), &RadianceCascadeManager::get_replace_ssil);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "replace_ssil"), "set_replace_ssil", "get_replace_ssil");

    ClassDB::bind_method(D_METHOD("set_replace_sdfgi", "replace"), &RadianceCascadeManager::set_replace_sdfgi);
    ClassDB::bind_method(D_METHOD("get_replace_sdfgi"), &RadianceCascadeManager::get_replace_sdfgi);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "replace_sdfgi"), "set_replace_sdfgi", "get_replace_sdfgi");

    // === Debug ===

    ClassDB::bind_method(D_METHOD("set_debug_view", "view"), &RadianceCascadeManager::set_debug_view);
    ClassDB::bind_method(D_METHOD("get_debug_view"), &RadianceCascadeManager::get_debug_view);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "debug_view", PROPERTY_HINT_ENUM,
        "None,Cascades,Probes,Intervals,HashMap,Irradiance,VoxelGrid"),
        "set_debug_view", "get_debug_view");

    ClassDB::bind_method(D_METHOD("set_show_performance_overlay", "show"), &RadianceCascadeManager::set_show_performance_overlay);
    ClassDB::bind_method(D_METHOD("get_show_performance_overlay"), &RadianceCascadeManager::get_show_performance_overlay);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "show_performance_overlay"),
        "set_show_performance_overlay", "get_show_performance_overlay");

    // === Advanced / Tier-Specific ===

    ClassDB::bind_method(D_METHOD("set_voxel_grid_resolution", "res"), &RadianceCascadeManager::set_voxel_grid_resolution);
    ClassDB::bind_method(D_METHOD("get_voxel_grid_resolution"), &RadianceCascadeManager::get_voxel_grid_resolution);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "voxel_grid_resolution", PROPERTY_HINT_ENUM, "64,128,256"),
        "set_voxel_grid_resolution", "get_voxel_grid_resolution");

    ClassDB::bind_method(D_METHOD("set_chunks_per_frame", "count"), &RadianceCascadeManager::set_chunks_per_frame);
    ClassDB::bind_method(D_METHOD("get_chunks_per_frame"), &RadianceCascadeManager::get_chunks_per_frame);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "chunks_per_frame", PROPERTY_HINT_RANGE, "1,16,1"),
        "set_chunks_per_frame", "get_chunks_per_frame");

    ClassDB::bind_method(D_METHOD("set_hash_map_capacity", "capacity"), &RadianceCascadeManager::set_hash_map_capacity);
    ClassDB::bind_method(D_METHOD("get_hash_map_capacity"), &RadianceCascadeManager::get_hash_map_capacity);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "hash_map_capacity", PROPERTY_HINT_RANGE, "65536,1048576,65536"),
        "set_hash_map_capacity", "get_hash_map_capacity");

    ClassDB::bind_method(D_METHOD("set_sector_casting", "enable"), &RadianceCascadeManager::set_sector_casting);
    ClassDB::bind_method(D_METHOD("get_sector_casting"), &RadianceCascadeManager::get_sector_casting);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "sector_casting"), "set_sector_casting", "get_sector_casting");

    ClassDB::bind_method(D_METHOD("set_bitmask_acceleration", "enable"), &RadianceCascadeManager::set_bitmask_acceleration);
    ClassDB::bind_method(D_METHOD("get_bitmask_acceleration"), &RadianceCascadeManager::get_bitmask_acceleration);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "bitmask_acceleration"), "set_bitmask_acceleration", "get_bitmask_acceleration");

    // === Enum Constants ===

    BIND_ENUM_CONSTANT(TIER_OFF);
    BIND_ENUM_CONSTANT(TIER_SSRC);
    BIND_ENUM_CONSTANT(TIER_HYBRID);
    BIND_ENUM_CONSTANT(TIER_SPARSE);
    BIND_ENUM_CONSTANT(TIER_HRC);

    BIND_ENUM_CONSTANT(INTERP_NEAREST);
    BIND_ENUM_CONSTANT(INTERP_BILINEAR);
    BIND_ENUM_CONSTANT(INTERP_STOCHASTIC);

    BIND_ENUM_CONSTANT(DEBUG_NONE);
    BIND_ENUM_CONSTANT(DEBUG_CASCADES);
    BIND_ENUM_CONSTANT(DEBUG_PROBES);
    BIND_ENUM_CONSTANT(DEBUG_INTERVALS);
    BIND_ENUM_CONSTANT(DEBUG_HASH_MAP);
    BIND_ENUM_CONSTANT(DEBUG_IRRADIANCE);
    BIND_ENUM_CONSTANT(DEBUG_VOXEL_GRID);
}

// ─── Lifecycle ──────────────────────────────────────────────────────────────

/**
 * @brief Initialize the manager when it enters the scene tree
 *
 * ⚠️ IMPURE FUNCTION (creates objects, sets process mode)
 *
 * creates the RadianceCascadeEffect and VoxelScene instances,
 * applies current settings, and enables _process for chunk queue
 * handling. does NOT discover the world yet — that's done explicitly
 * by GDScript during the game_playable hook.
 *
 * @post effect is a valid RadianceCascadeEffect with current settings
 * @post voxel_scene is a valid VoxelScene
 * @post set_process(true)
 */
void RadianceCascadeManager::_ready() {
    // skip processing in the editor
    if (Engine::get_singleton()->is_editor_hint()) {
        set_process(false);
        return;
    }

    // create the sub-components
    effect.instantiate();
    voxel_scene.instantiate();
    voxel_scene->initialize(voxel_grid_resolution);

    // sync current settings to the effect
    apply_settings_to_effect();

    // enable per-frame processing for chunk queue
    set_process(true);

    UtilityFunctions::print(
        "[LucidCascade] RadianceCascadeManager ready. "
        "Tier: ", static_cast<int>(tier),
        " | Cascades: ", cascade_count,
        " | VoxelGrid: ", voxel_grid_resolution, "³");
}

/**
 * @brief Per-frame update — process dirty chunks
 *
 * ⚠️ IMPURE FUNCTION (queries world, updates voxel data)
 *
 * called every frame by the engine. processes up to chunks_per_frame
 * dirty chunks from the queue, amortizing voxelization cost.
 *
 * Phase 1: only logs queue activity (no actual voxelization)
 *
 * @param[in] p_delta time since last frame (unused)
 */
void RadianceCascadeManager::_process(double p_delta) {
    if (!world_node || dirty_chunks.empty()) {
        return;
    }
    process_dirty_chunks();
}

// ─── World Discovery ────────────────────────────────────────────────────────

/**
 * @brief Find the gdblocks World node in the scene tree
 *
 * ⚠️ IMPURE FUNCTION (traverses tree, connects signals)
 *
 * searches the scene tree for a node whose class inherits "World"
 * (the native gdblocks class registered via their GDExtension).
 * uses ClassDB::is_parent_class to match inherited classes like
 * "LucidBlocksWorld extends World".
 *
 * on success:
 * - stores the world_node pointer
 * - connects chunk_loaded(Vector3i) and chunk_unloaded(Vector3i) signals
 * - logs discovery info
 *
 * on failure:
 * - logs a warning (world might not be loaded yet)
 * - sets world_node to nullptr
 *
 * @post world_node is either a valid World or nullptr
 */
void RadianceCascadeManager::discover_world() {
    // disconnect from old world if rediscovering
    if (world_node) {
        if (world_node->is_connected("chunk_loaded",
                callable_mp(this, &RadianceCascadeManager::_on_chunk_loaded))) {
            world_node->disconnect("chunk_loaded",
                callable_mp(this, &RadianceCascadeManager::_on_chunk_loaded));
        }
        if (world_node->is_connected("chunk_unloaded",
                callable_mp(this, &RadianceCascadeManager::_on_chunk_unloaded))) {
            world_node->disconnect("chunk_unloaded",
                callable_mp(this, &RadianceCascadeManager::_on_chunk_unloaded));
        }
        world_node = nullptr;
        dirty_chunks.clear();
    }

    // search scene tree for a node whose class inherits "World"
    Node *root = Object::cast_to<Node>(get_tree()->get_root());
    world_node = find_node_by_class(root, "World");

    if (!world_node) {
        UtilityFunctions::print(
            "[LucidCascade] World node not found in scene tree. "
            "Will retry on next discover_world() call.");
        return;
    }

    // connect to chunk lifecycle signals
    world_node->connect("chunk_loaded",
        callable_mp(this, &RadianceCascadeManager::_on_chunk_loaded));
    world_node->connect("chunk_unloaded",
        callable_mp(this, &RadianceCascadeManager::_on_chunk_unloaded));

    world_discovered = true;

    UtilityFunctions::print(
        "[LucidCascade] World discovered: ", world_node->get_class(),
        " (", world_node->get_name(), ")",
        " — chunk signals connected.");

    // NOTE: Compositor injection is now handled by GDScript (mod_main.gd)
    // for more reliable integration with Godot's rendering pipeline.
    // The C++ inject_effect_into_compositor() is kept for reference but
    // not called automatically.
    UtilityFunctions::print(
        "[LucidCascade] World discovery complete. "
        "GDScript should now call inject_into_compositor().");
}

// ─── Chunk Signal Handlers ──────────────────────────────────────────────────

void RadianceCascadeManager::_on_chunk_loaded(Vector3i p_chunk_pos) {
    dirty_chunks.push_back(p_chunk_pos);
}

void RadianceCascadeManager::_on_chunk_unloaded(Vector3i p_chunk_pos) {
    // remove from dirty queue if still pending
    std::erase(dirty_chunks, p_chunk_pos);

    // remove from voxel scene immediately
    if (voxel_scene.is_valid()) {
        voxel_scene->remove_chunk(p_chunk_pos);
    }
}

/**
 * @brief Process pending dirty chunks from the queue
 *
 * ⚠️ IMPURE FUNCTION (queries gdblocks, updates VoxelScene)
 *
 * dequeues up to chunks_per_frame chunks and voxelizes them.
 * Phase 1: only logs the chunk positions (no actual voxelization).
 * Phase 2+: calls voxel_scene->voxelize_chunk() with the world node.
 */
void RadianceCascadeManager::process_dirty_chunks() {
    int processed = 0;
    while (!dirty_chunks.empty() && processed < chunks_per_frame) {
        Vector3i chunk_pos = dirty_chunks.front();
        dirty_chunks.pop_front();

        // Phase 2+: actual voxelization
        // voxel_scene->voxelize_chunk(world_node, chunk_pos);

        processed++;
    }
}

// ─── Settings Propagation ───────────────────────────────────────────────────

/**
 * @brief Sync manager settings down to RadianceCascadeEffect
 *
 * ⚠️ IMPURE FUNCTION (modifies effect properties)
 *
 * called whenever a setting changes. pushes tier, cascade count,
 * GI intensity, and debug view down to the CompositorEffect.
 */
void RadianceCascadeManager::apply_settings_to_effect() {
    if (!effect.is_valid()) {
        return;
    }
    effect->set_tier(static_cast<int>(tier));
    effect->set_cascade_count(cascade_count);
    effect->set_gi_intensity(gi_intensity);
    effect->set_debug_view(static_cast<int>(debug_view));
    effect->set_render_scale(probe_density);  // reuse probe_density as render scale
    effect->set_angular_base(c0_angular_resolution);
    effect->set_sector_casting(sector_casting);
    effect->set_bitmask_acceleration(bitmask_acceleration);
    effect->set_temporal_frames(temporal_frames);
}

// ─── Effect Injection ───────────────────────────────────────────────────────

/**
 * @brief Inject the CompositorEffect into the scene's Compositor
 *
 * ⚠️ IMPURE FUNCTION (modifies scene graph, creates resources)
 *
 * finds the WorldEnvironment node in the scene tree. if it has a Compositor,
 * adds our effect to it. if it doesn't have one, creates a new Compositor and
 * sets it. this is the critical step that makes Godot call _render_callback().
 *
 * @return true if injection succeeded
 */
bool RadianceCascadeManager::inject_effect_into_compositor() {
    if (!effect.is_valid()) {
        UtilityFunctions::printerr("[LucidCascade] inject: no effect to inject");
        return false;
    }

    // find the WorldEnvironment node
    Node *root = Object::cast_to<Node>(get_tree()->get_root());
    Node *we_node = find_node_by_class(root, "WorldEnvironment");

    if (!we_node) {
        UtilityFunctions::printerr("[LucidCascade] inject: WorldEnvironment not found in scene tree");
        return false;
    }

    world_env_node = Object::cast_to<WorldEnvironment>(we_node);
    if (!world_env_node) {
        UtilityFunctions::printerr("[LucidCascade] inject: node is not a WorldEnvironment");
        return false;
    }

    UtilityFunctions::print(
        "[LucidCascade] inject: found WorldEnvironment: ", world_env_node->get_name(),
        " path: ", world_env_node->get_path(),
        " in tree: ", world_env_node->is_inside_tree(),
        " env valid: ", world_env_node->get_environment().is_valid());

    // get or create the Compositor on the WorldEnvironment
    compositor = world_env_node->get_compositor();
    if (compositor.is_null()) {
        compositor.instantiate();
        UtilityFunctions::print("[LucidCascade] inject: created new Compositor on WorldEnvironment");
    }

    // check if effect is already in the compositor
    TypedArray<CompositorEffect> effects = compositor->get_compositor_effects();
    for (int i = 0; i < effects.size(); i++) {
        Ref<CompositorEffect> existing = effects[i];
        if (existing == effect) {
            UtilityFunctions::print("[LucidCascade] inject: effect already in compositor");
            world_env_node->set_compositor(compositor);
            return true;
        }
    }

    // add effect to the array
    effects.push_back(effect);
    compositor->set_compositor_effects(effects);

    // assign compositor to WorldEnvironment
    world_env_node->set_compositor(compositor);

    UtilityFunctions::print(
        "[LucidCascade] inject: CompositorEffect injected into WorldEnvironment. "
        "Total effects: ", effects.size(),
        " | effect enabled: ", effect->get_enabled(),
        " | callback type: ", static_cast<int>(effect->get_effect_callback_type()),
        " | color access: ", effect->get_access_resolved_color(),
        " | depth access: ", effect->get_access_resolved_depth());

    return true;
}

// ─── Scene Tree Search ──────────────────────────────────────────────────────

/**
 * @brief Recursively search for a node of a given class name
 *
 * ✨ PURE-ISH FUNCTION ✨ (reads scene tree, no mutations)
 *
 * depth-first traversal of the scene tree looking for a node whose
 * class matches or inherits from p_class_name. returns the first match.
 *
 * @param[in] p_root starting node for the search
 * @param[in] p_class_name class name to match (e.g., "World")
 *
 * @return Node* first matching node, or nullptr if not found
 *
 * @complexity O(n) where n is the number of nodes in the subtree
 */
Node *RadianceCascadeManager::find_node_by_class(Node *p_root, const StringName &p_class_name) {
    if (!p_root) {
        return nullptr;
    }

    // check if this node's class matches or inherits
    if (p_root->is_class(p_class_name)) {
        return p_root;
    }

    // recurse into children
    for (int i = 0; i < p_root->get_child_count(); i++) {
        Node *result = find_node_by_class(p_root->get_child(i), p_class_name);
        if (result) {
            return result;
        }
    }

    return nullptr;
}
