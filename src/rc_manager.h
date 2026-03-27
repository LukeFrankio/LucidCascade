/**
 * @file rc_manager.h
 * @brief RadianceCascadeManager — orchestration node for the RC system
 *
 * the brain of Lucid Cascade. this Node sits in the scene tree (added by
 * the BubbleLoader mod_runtime.gd) and orchestrates the entire radiance
 * cascades lifecycle:
 *
 * 1. discovers the gdblocks World node via scene tree traversal
 * 2. connects to chunk_loaded/chunk_unloaded signals for incremental updates
 * 3. builds a block palette from gdblocks' get_block_types() registry
 * 4. creates and configures a RadianceCascadeEffect CompositorEffect
 * 5. injects the effect into the WorldEnvironment's Compositor
 * 6. amortizes chunk voxelization across frames (N chunks per frame)
 * 7. exposes all quality settings as exported properties for the settings UI
 *
 * this class bridges the scene tree (GDScript) world with the GPU rendering
 * (CompositorEffect) world. it's the only class that touches both — the
 * CompositorEffect only sees GPU resources, and VoxelScene only manages
 * voxel data. separation of concerns goes brrr uwu ✨
 *
 * Design decisions:
 * - extends Node (not Node3D) because we don't need a transform — we're
 *   a logical controller, not a spatial entity
 * - discovers World by type name via ClassDB rather than by node path,
 *   because the path might change between game versions
 * - uses exported properties with PROPERTY_HINT metadata so they appear
 *   correctly in both the Godot inspector and QualiaMods settings UI
 * - chunks_per_frame limits voxelization cost per frame to maintain FPS
 *
 * @invariant world_node is either nullptr or a valid gdblocks World instance
 * @invariant if the effect exists, it's registered with the Compositor
 *
 * @see RadianceCascadeEffect for the GPU compute dispatch
 * @see VoxelScene for the voxel data management
 *
 * @author LukeFrankio
 * @date 2025-07-02
 * @version 0.1.0
 */

#ifndef LUCID_CASCADE_RC_MANAGER_H
#define LUCID_CASCADE_RC_MANAGER_H

#include "rc_effect.h"
#include "voxel_scene.h"

#include <godot_cpp/classes/compositor.hpp>
#include <godot_cpp/classes/node.hpp>
#include <godot_cpp/classes/world_environment.hpp>
#include <godot_cpp/variant/vector3i.hpp>

#include <deque>

using namespace godot;

/**
 * @class RadianceCascadeManager
 * @brief Main control node for the radiance cascades GI system
 *
 * orchestrates world discovery, chunk tracking, voxelization, and settings
 * management. created by the GDScript mod layer (via BubbleLoader) and
 * added to the scene tree root.
 *
 * lifecycle:
 * - _ready(): initial setup (effect creation, process mode)
 * - discover_world(): called by GDScript when game is playable
 * - _process(): per-frame chunk queue processing
 * - cleanup: queue_free'd by GDScript on game_quit
 *
 * @invariant world_node is null until discover_world() succeeds
 * @invariant effect is created in _ready() and persists until destruction
 *
 * @note all exported properties are accessible from GDScript and QualiaMods
 * @note chunk voxelization is amortized: max chunks_per_frame per _process
 *
 * @code
 * // GDScript usage (from mod_runtime.gd):
 * var mgr = ClassDB.instantiate("RadianceCascadeManager")
 * get_tree().root.add_child(mgr)
 * mgr.discover_world()  // called when game is playable
 * mgr.tier = 1  // SSRC
 * @endcode
 */
class RadianceCascadeManager : public Node {
    GDCLASS(RadianceCascadeManager, Node);

public:
    /**
     * @enum Tier
     * @brief Quality tier for the radiance cascades system
     *
     * controls which rendering path the CompositorEffect uses.
     * higher tiers produce better GI but cost more GPU time.
     * must match RadianceCascadeEffect::Tier values exactly.
     */
    enum Tier {
        TIER_OFF = 0,     ///< disabled — vanilla Godot GI only
        TIER_SSRC = 1,    ///< screen-space RC (cheapest, no voxels needed)
        TIER_HYBRID = 2,  ///< SSRC near + voxel DDA far
        TIER_SPARSE = 3,  ///< sparse 3D world-space probes
        TIER_HRC = 4,     ///< holographic radiance cascades
    };

    /**
     * @enum Interpolation
     * @brief Probe interpolation mode for sparse/HRC tiers
     *
     * controls how irradiance values from nearby probes are combined
     * when querying a point that doesn't fall exactly on a probe.
     */
    enum Interpolation {
        INTERP_NEAREST = 0,    ///< snap to nearest probe (cheapest, blocky)
        INTERP_BILINEAR = 1,   ///< bilinear interpolation (good quality/perf tradeoff)
        INTERP_STOCHASTIC = 2, ///< stochastic sampling (smoothest, slight noise)
    };

    /**
     * @enum DebugView
     * @brief Debug visualization overlay mode
     */
    enum DebugView {
        DEBUG_NONE = 0,
        DEBUG_CASCADES = 1,
        DEBUG_PROBES = 2,
        DEBUG_INTERVALS = 3,
        DEBUG_HASH_MAP = 4,
        DEBUG_IRRADIANCE = 5,
        DEBUG_VOXEL_GRID = 6,
    };

    RadianceCascadeManager();
    ~RadianceCascadeManager();

    // --- Property setters/getters ---

    void set_tier(int p_tier);
    int get_tier() const;

    void set_cascade_count(int p_count);
    int get_cascade_count() const;

    void set_c0_angular_resolution(int p_res);
    int get_c0_angular_resolution() const;

    void set_probe_density(float p_density);
    float get_probe_density() const;

    void set_temporal_frames(int p_frames);
    int get_temporal_frames() const;

    void set_interpolation(int p_interp);
    int get_interpolation() const;

    void set_gi_intensity(float p_intensity);
    float get_gi_intensity() const;

    void set_debug_view(int p_view);
    int get_debug_view() const;

    void set_replace_ssao(bool p_replace);
    bool get_replace_ssao() const;

    void set_replace_ssil(bool p_replace);
    bool get_replace_ssil() const;

    void set_replace_sdfgi(bool p_replace);
    bool get_replace_sdfgi() const;

    void set_show_performance_overlay(bool p_show);
    bool get_show_performance_overlay() const;

    void set_voxel_grid_resolution(int p_res);
    int get_voxel_grid_resolution() const;

    void set_chunks_per_frame(int p_count);
    int get_chunks_per_frame() const;

    void set_hash_map_capacity(int p_capacity);
    int get_hash_map_capacity() const;

    void set_sector_casting(bool p_enable);
    bool get_sector_casting() const;

    void set_bitmask_acceleration(bool p_enable);
    bool get_bitmask_acceleration() const;

    /**
     * @brief Get the RadianceCascadeEffect resource for external injection
     *
     * ✨ PURE FUNCTION ✨ — returns reference to existing effect
     *
     * exposes the internal CompositorEffect so GDScript can inject it into
     * a Compositor resource directly. this is the preferred injection path
     * because GDScript-side Compositor manipulation integrates more reliably
     * with Godot's scene tree and rendering pipeline than C++ side injection.
     *
     * @return Ref<RadianceCascadeEffect> the compositor effect (may be null if not yet created)
     */
    Ref<RadianceCascadeEffect> get_effect() const;

    /**
     * @brief Discover the gdblocks World node in the scene tree
     *
     * ⚠️ IMPURE FUNCTION (traverses scene tree, connects signals)
     *
     * searches the scene tree for a node whose class inherits from "World"
     * (the gdblocks native class). when found, connects to chunk_loaded
     * and chunk_unloaded signals for incremental voxelization.
     *
     * called by GDScript when the game becomes playable (all nodes loaded).
     * can be called multiple times (e.g., on new_game_loaded) — it
     * disconnects from the old world first.
     *
     * @post world_node points to the discovered World, or nullptr if not found
     * @post chunk signals are connected if world was found
     */
    void discover_world();

protected:
    static void _bind_methods();

public:
    /**
     * @brief Called when the node enters the scene tree
     *
     * ⚠️ IMPURE FUNCTION (creates effect, sets process mode)
     *
     * creates the RadianceCascadeEffect instance and configures it with
     * current settings. does NOT inject into the Compositor yet — that
     * happens in discover_world() when we find the WorldEnvironment.
     */
    void _ready() override;

    /**
     * @brief Per-frame processing — handles dirty chunk queue
     *
     * ⚠️ IMPURE FUNCTION (processes voxelization queue)
     *
     * dequeues up to chunks_per_frame dirty chunks and voxelizes them,
     * amortizing the CPU cost across frames. this is the main per-frame
     * cost on the CPU side.
     *
     * @param[in] p_delta time since last frame (unused — we process by count, not time)
     *
     * @complexity O(chunks_per_frame * 16³) per frame for voxelization
     */
    void _process(double p_delta) override;

private:
    // --- Exported properties ---

    Tier tier = TIER_SSRC;
    int cascade_count = 5;
    int c0_angular_resolution = 4;
    float probe_density = 1.0f;
    int temporal_frames = 2;
    Interpolation interpolation = INTERP_BILINEAR;
    float gi_intensity = 1.0f;
    DebugView debug_view = DEBUG_NONE;
    bool replace_ssao = false;
    bool replace_ssil = false;
    bool replace_sdfgi = false;
    bool show_performance_overlay = false;
    int voxel_grid_resolution = 128;
    int chunks_per_frame = 4;
    int hash_map_capacity = 262144;
    bool sector_casting = true;
    bool bitmask_acceleration = true;

    // --- Internal state ---

    /// pointer to the discovered gdblocks World node (not owned by us)
    Node *world_node = nullptr;

    /// the CompositorEffect that dispatches GPU compute
    Ref<RadianceCascadeEffect> effect;

    /// the Compositor resource holding our effect
    Ref<Compositor> compositor;

    /// the WorldEnvironment node we injected into
    WorldEnvironment *world_env_node = nullptr;

    /// CPU/GPU voxel data manager
    Ref<VoxelScene> voxel_scene;

    /// queue of chunk positions waiting to be voxelized
    std::deque<Vector3i> dirty_chunks;

    /// whether world discovery has been attempted
    bool world_discovered = false;

    // --- Internal methods ---

    /**
     * @brief Signal handler for gdblocks chunk_loaded
     *
     * ⚠️ IMPURE FUNCTION (modifies dirty_chunks queue)
     *
     * called when a new chunk finishes loading in gdblocks. adds the
     * chunk position to the dirty queue for voxelization on subsequent
     * _process frames.
     *
     * @param[in] p_chunk_pos world-space position of the loaded chunk
     */
    void _on_chunk_loaded(Vector3i p_chunk_pos);

    /**
     * @brief Signal handler for gdblocks chunk_unloaded
     *
     * ⚠️ IMPURE FUNCTION (modifies voxel_scene data)
     *
     * called when a chunk is unloaded from gdblocks. removes the chunk's
     * voxel data from VoxelScene immediately (no queuing).
     *
     * @param[in] p_chunk_pos world-space position of the unloaded chunk
     */
    void _on_chunk_unloaded(Vector3i p_chunk_pos);

    /**
     * @brief Process the dirty chunks queue
     *
     * ⚠️ IMPURE FUNCTION (queries gdblocks, updates VoxelScene)
     *
     * dequeues up to chunks_per_frame chunks and calls
     * voxel_scene->voxelize_chunk() for each one, passing the
     * world_node for block type queries.
     */
    void process_dirty_chunks();

    /**
     * @brief Push current settings down to the CompositorEffect
     *
     * ⚠️ IMPURE FUNCTION (modifies effect properties)
     *
     * called whenever a setting changes to sync the manager's
     * exported properties with the effect's internal state.
     */
    void apply_settings_to_effect();

    /**
     * @brief Inject the CompositorEffect into the scene's Compositor
     *
     * ⚠️ IMPURE FUNCTION (creates Compositor, modifies WorldEnvironment)
     *
     * finds the WorldEnvironment node, gets or creates a Compositor on it,
     * and adds the effect to the compositor's effects array.
     *
     * @return true if the effect was successfully injected
     */
    bool inject_effect_into_compositor();

    /**
     * @brief Recursively search for a node of a given class name
     *
     * ✨ PURE-ISH FUNCTION ✨ (reads scene tree, no mutations)
     *
     * traverses the scene tree starting from p_root, looking for a node
     * whose class name matches p_class_name (exact or inherited).
     *
     * @param[in] p_root the node to start searching from
     * @param[in] p_class_name the class name to search for
     *
     * @return Node* the first matching node, or nullptr if not found
     */
    Node *find_node_by_class(Node *p_root, const StringName &p_class_name);
};

VARIANT_ENUM_CAST(RadianceCascadeManager::Tier);
VARIANT_ENUM_CAST(RadianceCascadeManager::Interpolation);
VARIANT_ENUM_CAST(RadianceCascadeManager::DebugView);

#endif // LUCID_CASCADE_RC_MANAGER_H
