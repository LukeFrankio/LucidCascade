/**
 * @file voxel_scene.h
 * @brief VoxelScene — CPU/GPU voxel data manager for radiance cascades
 *
 * manages the voxel representation of the game world that the radiance
 * cascade compute shaders need for tracing. this class bridges the gap
 * between gdblocks' block data (queried via ClassDB reflection) and the
 * GPU-side 3D textures used by the tracing passes.
 *
 * the data flow is:
 * 1. RadianceCascadeManager calls voxelize_chunk(world, pos) per dirty chunk
 * 2. VoxelScene queries block types via world->call("get_block_type_at", ...)
 * 3. block type IDs are stored in a CPU-side chunked HashMap
 * 4. dirty regions are uploaded to a GPU 3D texture (R16_UINT)
 * 5. the tracing shader reads from this 3D texture for DDA traversal
 *
 * Phase 1: CPU-side storage only, no GPU upload. proves that block data
 * extraction from gdblocks works correctly before we involve the GPU.
 *
 * Design decisions:
 * - RefCounted (not Node) because VoxelScene has no transform and doesn't
 *   need scene tree presence — it's a data container owned by the manager
 * - chunked storage (16³ per chunk) matches gdblocks' chunk granularity
 * - uint16_t per voxel stores the block type index (up to 65535 types)
 * - HashMap<Vector3i, ChunkData> for O(1) chunk lookup by position
 * - grid_origin tracks the center of the 3D texture in world space,
 *   updated as the player moves to keep data centered on the camera
 *
 * @invariant resolution is always a power of two (64, 128, or 256)
 * @invariant each chunk in the HashMap stores exactly 16³ voxels
 *
 * @see RadianceCascadeManager for the owner that feeds chunk data
 * @see RadianceCascadeEffect for the consumer that reads the GPU texture
 *
 * @author LukeFrankio
 * @date 2025-07-02
 * @version 0.1.0
 */

#ifndef LUCID_CASCADE_VOXEL_SCENE_H
#define LUCID_CASCADE_VOXEL_SCENE_H

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/classes/node.hpp>
#include <godot_cpp/variant/vector3.hpp>
#include <godot_cpp/variant/vector3i.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/templates/hash_map.hpp>

#include <array>
#include <cstdint>

using namespace godot;

/**
 * @class VoxelScene
 * @brief Manages CPU and GPU voxel data for the radiance cascade system
 *
 * stores block type indices in a chunked format (16³ per chunk) on the CPU,
 * and uploads dirty regions to a GPU 3D texture for shader access. the 3D
 * texture is a fixed-size grid centered on the player, covering the nearby
 * world for voxel-based tracing in the hybrid/sparse RC tiers.
 *
 * Phase 1: CPU storage only, GPU upload is a no-op.
 * Phase 2+: actual GPU 3D texture creation and upload.
 *
 * @invariant get_grid_resolution() returns the initialized resolution
 * @invariant chunks are keyed by their world-space origin (always multiples of 16)
 *
 * @code
 * // Usage from RadianceCascadeManager:
 * Ref<VoxelScene> voxels;
 * voxels.instantiate();
 * voxels->initialize(128);  // 128³ grid
 * voxels->voxelize_chunk(world_node, Vector3i(0, 0, 0));
 * @endcode
 */
class VoxelScene : public RefCounted {
    GDCLASS(VoxelScene, RefCounted);

public:
    /// chunk dimensions — matches gdblocks' 16³ chunk size
    static constexpr int CHUNK_SIZE = 16;

    VoxelScene();
    ~VoxelScene();

    /**
     * @brief Initialize the voxel scene with a given grid resolution
     *
     * ⚠️ IMPURE FUNCTION (allocates internal storage)
     *
     * sets the resolution of the 3D grid that will be uploaded to the GPU.
     * must be called before any voxelize_chunk() calls.
     *
     * @param[in] p_resolution grid resolution per axis (64, 128, or 256)
     *
     * @pre p_resolution is 64, 128, or 256
     * @post get_grid_resolution() == p_resolution
     * @post internal chunk map is cleared
     */
    void initialize(int p_resolution);

    /**
     * @brief Voxelize a single chunk by querying block data from gdblocks
     *
     * ⚠️ IMPURE FUNCTION (queries game world, stores voxel data)
     *
     * iterates over all 16³ positions in the chunk, calling
     * get_block_type_at() on the world node for each position, and
     * stores the resulting block type index in CPU-side storage.
     *
     * in Phase 1 this only logs the chunk position (the actual query
     * loop will be implemented when we verify the API works).
     *
     * @param[in] p_world pointer to the gdblocks World node (used for queries)
     * @param[in] p_chunk_origin world-space origin of the chunk (multiple of 16)
     *
     * @pre p_world is a valid gdblocks World instance
     * @pre p_chunk_origin components are multiples of CHUNK_SIZE
     * @post chunks[p_chunk_origin] contains valid voxel data
     *
     * @complexity O(CHUNK_SIZE³) = O(4096) block queries per call
     */
    void voxelize_chunk(Node *p_world, Vector3i p_chunk_origin);

    /**
     * @brief Remove a chunk's voxel data
     *
     * ⚠️ IMPURE FUNCTION (modifies internal storage)
     *
     * called when gdblocks unloads a chunk. removes the chunk data
     * from CPU storage and marks the GPU texture region as dirty.
     *
     * @param[in] p_chunk_origin world-space origin of the chunk to remove
     *
     * @post chunks no longer contains p_chunk_origin
     */
    void remove_chunk(Vector3i p_chunk_origin);

    /**
     * @brief Upload dirty voxel data to the GPU 3D texture
     *
     * ⚠️ IMPURE FUNCTION (writes to GPU resources via RenderingDevice)
     *
     * Phase 1: no-op (GPU upload not yet implemented)
     * Phase 2+: updates the R16_UINT 3D texture with dirty chunk data
     *
     * @param[in] p_rd the RenderingDevice to upload to
     *
     * @pre p_rd is a valid RenderingDevice
     */
    void upload_to_gpu(Object *p_rd);

    /**
     * @brief Get the GPU 3D texture RID
     *
     * ✨ PURE FUNCTION ✨
     *
     * @return RID the GPU texture resource ID (invalid in Phase 1)
     */
    RID get_grid_texture() const;

    /**
     * @brief Get the world-space origin of the 3D grid
     *
     * ✨ PURE FUNCTION ✨
     *
     * the origin is the minimum corner of the 3D texture in world space.
     * the grid covers [origin, origin + resolution) in each axis.
     *
     * @return Vector3i world-space origin
     */
    Vector3i get_grid_origin() const;

    /**
     * @brief Get the grid resolution
     *
     * ✨ PURE FUNCTION ✨
     *
     * @return int resolution per axis (64, 128, or 256)
     */
    int get_grid_resolution() const;

    /**
     * @brief Get the number of loaded chunks
     *
     * ✨ PURE FUNCTION ✨
     *
     * @return int number of chunks currently in CPU storage
     */
    int get_chunk_count() const;

protected:
    static void _bind_methods();

private:
    /**
     * @struct ChunkData
     * @brief CPU-side storage for a single 16³ chunk of voxel data
     *
     * stores block type indices as uint16_t values. 0 means air/empty,
     * non-zero values are block type indices from gdblocks' registry.
     *
     * @invariant voxels array is always exactly CHUNK_SIZE³ elements
     */
    struct ChunkData {
        /// block type indices for each position in the chunk
        /// indexed as [y * CHUNK_SIZE * CHUNK_SIZE + z * CHUNK_SIZE + x]
        std::array<uint16_t, CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE> voxels = {};

        /// whether this chunk has been modified since last GPU upload
        bool dirty = true;
    };

    /// grid resolution per axis (64, 128, or 256)
    int resolution = 128;

    /// world-space origin of the 3D grid (minimum corner)
    Vector3i grid_origin;

    /// CPU-side chunked voxel storage, keyed by chunk world-space position
    HashMap<Vector3i, ChunkData> chunks;

    /// GPU 3D texture handle (R16_UINT, resolution³)
    RID grid_texture;

    /// whether any chunk data has changed since last GPU upload
    bool gpu_dirty = true;
};

#endif // LUCID_CASCADE_VOXEL_SCENE_H
