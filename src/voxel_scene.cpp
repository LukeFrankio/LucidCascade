/**
 * @file voxel_scene.cpp
 * @brief VoxelScene implementation — CPU voxel extraction from gdblocks
 *
 * Phase 1 implementation that proves block data extraction from the gdblocks
 * world works correctly. CPU-side only — the GPU 3D texture upload is
 * implemented in Phase 2 once we've verified the data extraction pipeline.
 *
 * the key insight here is that gdblocks exposes get_block_type_at(Vector3)
 * which returns a Block resource containing .id, .color, .foliage, etc.
 * we extract the block type index via Block.get_index() and store it as
 * a uint16_t in our chunked HashMap. this is O(4096) calls per chunk,
 * which at ~15 chunks/frame = ~61k calls/frame. the bottleneck will be
 * godot's Variant marshalling, but it's acceptable for Phase 1.
 *
 * future optimization: batch queries via a custom gdblocks method that
 * returns all 4096 block types for a chunk in one call (requires gdblocks
 * modification, which is out of scope for our mod approach).
 *
 * @author LukeFrankio
 * @date 2025-07-02
 * @version 0.1.0
 */

#include "voxel_scene.h"

#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/utility_functions.hpp>
#include <godot_cpp/variant/variant.hpp>

/**
 * @brief Default constructor — empty scene, 128³ default resolution
 *
 * ⚠️ IMPURE (initialises internal state, but only trivial defaults)
 */
VoxelScene::VoxelScene() = default;

/**
 * @brief Destructor — frees GPU texture if it was allocated
 *
 * ⚠️ IMPURE (frees GPU resources)
 *
 * in Phase 1 the grid_texture RID is always invalid, so this is a no-op.
 * Phase 2+ will need to call RenderingServer::free_rid(grid_texture).
 */
VoxelScene::~VoxelScene() {
    // Phase 2+: free the GPU 3D texture via RenderingDevice
    // if (grid_texture.is_valid()) { ... }
}

/**
 * @brief Initialize the voxel scene with a given grid resolution
 *
 * ⚠️ IMPURE FUNCTION
 *
 * clears any existing chunk data, sets the resolution, and logs the
 * initialization. in Phase 2+ this also creates the GPU 3D texture.
 *
 * @param[in] p_resolution grid resolution per axis (64, 128, or 256)
 *
 * @pre p_resolution is 64, 128, or 256
 * @post get_grid_resolution() == p_resolution
 * @post chunk map is empty
 */
void VoxelScene::initialize(int p_resolution) {
    resolution = p_resolution;
    chunks.clear();
    grid_origin = Vector3i(0, 0, 0);
    gpu_dirty = true;

    UtilityFunctions::print(
        "[LucidCascade] VoxelScene initialized: resolution=",
        resolution, "³ (", resolution * resolution * resolution, " voxels)"
    );
}

/**
 * @brief Voxelize a single chunk by querying block data from gdblocks
 *
 * ⚠️ IMPURE FUNCTION (queries game world via reflection, stores data)
 *
 * iterates over all 16³ positions in the chunk and queries the gdblocks
 * world for the block type at each position. the block type index is
 * extracted and stored in the ChunkData.
 *
 * Phase 1: performs the actual queries to validate API correctness,
 * stores results in CPU-side storage, and logs chunk statistics.
 *
 * the query uses world->call("get_block_type_at", world_pos) which
 * returns a Block resource. we then call block.call("get_index") to
 * get the palette index. air/null blocks are stored as 0.
 *
 * @param[in] p_world pointer to the gdblocks World node
 * @param[in] p_chunk_origin world-space origin of the chunk (multiple of 16)
 *
 * @pre p_world is a valid gdblocks World instance
 * @pre p_chunk_origin components are multiples of CHUNK_SIZE
 * @post chunks[p_chunk_origin] contains valid voxel data
 *
 * @complexity O(CHUNK_SIZE³) = O(4096) block queries per call
 *
 * @code
 * // called from RadianceCascadeManager::process_dirty_chunks()
 * voxel_scene->voxelize_chunk(world_node, Vector3i(32, 0, 48));
 * @endcode
 */
void VoxelScene::voxelize_chunk(Node *p_world, Vector3i p_chunk_origin) {
    if (!p_world) {
        UtilityFunctions::printerr(
            "[LucidCascade] VoxelScene::voxelize_chunk: null world pointer"
        );
        return;
    }

    ChunkData &chunk = chunks[p_chunk_origin];

    int solid_count = 0;

    for (int y = 0; y < CHUNK_SIZE; ++y) {
        for (int z = 0; z < CHUNK_SIZE; ++z) {
            for (int x = 0; x < CHUNK_SIZE; ++x) {
                Vector3 world_pos(
                    static_cast<double>(p_chunk_origin.x + x),
                    static_cast<double>(p_chunk_origin.y + y),
                    static_cast<double>(p_chunk_origin.z + z)
                );

                /// query gdblocks for the block at this position
                /// returns a Block resource or null/Nil for air
                Variant block_variant = p_world->call(
                    "get_block_type_at", world_pos
                );

                uint16_t block_index = 0;  // 0 = air

                if (block_variant.get_type() == Variant::OBJECT) {
                    Object *block_obj = Object::cast_to<Object>(
                        block_variant
                    );
                    if (block_obj) {
                        Variant idx = block_obj->call("get_index");
                        block_index = static_cast<uint16_t>(
                            static_cast<int>(idx)
                        );
                        if (block_index > 0) {
                            ++solid_count;
                        }
                    }
                }

                int flat_idx = y * CHUNK_SIZE * CHUNK_SIZE
                             + z * CHUNK_SIZE
                             + x;
                chunk.voxels[flat_idx] = block_index;
            }
        }
    }

    chunk.dirty = true;
    gpu_dirty = true;

    UtilityFunctions::print(
        "[LucidCascade] Voxelized chunk (", p_chunk_origin.x, ", ",
        p_chunk_origin.y, ", ", p_chunk_origin.z, "): ",
        solid_count, "/4096 solid"
    );
}

/**
 * @brief Remove a chunk's voxel data from CPU storage
 *
 * ⚠️ IMPURE FUNCTION
 *
 * @param[in] p_chunk_origin world-space origin of the chunk to remove
 * @post chunks no longer contains p_chunk_origin
 */
void VoxelScene::remove_chunk(Vector3i p_chunk_origin) {
    if (chunks.has(p_chunk_origin)) {
        chunks.erase(p_chunk_origin);
        gpu_dirty = true;

        UtilityFunctions::print(
            "[LucidCascade] Removed chunk (", p_chunk_origin.x, ", ",
            p_chunk_origin.y, ", ", p_chunk_origin.z, ") — ",
            chunks.size(), " chunks remaining"
        );
    }
}

/**
 * @brief Upload dirty voxel data to the GPU 3D texture
 *
 * ⚠️ IMPURE FUNCTION (GPU write operations)
 *
 * Phase 1: no-op — logs that upload was requested.
 * Phase 2+: creates/updates R16_UINT 3D texture via RenderingDevice.
 *
 * @param[in] p_rd the RenderingDevice (unused in Phase 1)
 */
void VoxelScene::upload_to_gpu(Object *p_rd) {
    if (!gpu_dirty) {
        return;
    }

    // Phase 2+: actual GPU upload via RenderingDevice
    // - create texture if grid_texture is invalid
    // - iterate dirty chunks
    // - calculate sub-region offset within the 3D texture
    // - convert uint16_t array to PackedByteArray
    // - call rd->texture_update(grid_texture, layer, data)
    // - mark chunks as clean

    UtilityFunctions::print(
        "[LucidCascade] VoxelScene::upload_to_gpu called — ",
        chunks.size(), " chunks loaded, Phase 1 GPU upload is no-op"
    );

    gpu_dirty = false;
}

/**
 * @brief Get the GPU 3D texture RID
 *
 * ✨ PURE FUNCTION ✨
 *
 * @return RID the GPU texture resource ID (invalid in Phase 1)
 */
RID VoxelScene::get_grid_texture() const {
    return grid_texture;
}

/**
 * @brief Get the world-space origin of the 3D grid
 *
 * ✨ PURE FUNCTION ✨
 *
 * @return Vector3i minimum corner of the grid in world space
 */
Vector3i VoxelScene::get_grid_origin() const {
    return grid_origin;
}

/**
 * @brief Get the grid resolution per axis
 *
 * ✨ PURE FUNCTION ✨
 *
 * @return int resolution (64, 128, or 256)
 */
int VoxelScene::get_grid_resolution() const {
    return resolution;
}

/**
 * @brief Get the number of loaded chunks in CPU storage
 *
 * ✨ PURE FUNCTION ✨
 *
 * @return int chunk count
 */
int VoxelScene::get_chunk_count() const {
    return static_cast<int>(chunks.size());
}

/**
 * @brief Bind methods for GDScript exposure
 *
 * exposes the public API so GDScript mod code can interact with the
 * voxel scene if needed (though normally only the C++ manager calls
 * these methods directly).
 */
void VoxelScene::_bind_methods() {
    ClassDB::bind_method(D_METHOD("initialize", "resolution"), &VoxelScene::initialize);
    ClassDB::bind_method(D_METHOD("voxelize_chunk", "world", "chunk_origin"), &VoxelScene::voxelize_chunk);
    ClassDB::bind_method(D_METHOD("remove_chunk", "chunk_origin"), &VoxelScene::remove_chunk);
    ClassDB::bind_method(D_METHOD("upload_to_gpu", "rd"), &VoxelScene::upload_to_gpu);
    ClassDB::bind_method(D_METHOD("get_grid_texture"), &VoxelScene::get_grid_texture);
    ClassDB::bind_method(D_METHOD("get_grid_origin"), &VoxelScene::get_grid_origin);
    ClassDB::bind_method(D_METHOD("get_grid_resolution"), &VoxelScene::get_grid_resolution);
    ClassDB::bind_method(D_METHOD("get_chunk_count"), &VoxelScene::get_chunk_count);

    ADD_PROPERTY(PropertyInfo(Variant::INT, "grid_resolution"), "", "get_grid_resolution");
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3I, "grid_origin"), "", "get_grid_origin");
    ADD_PROPERTY(PropertyInfo(Variant::INT, "chunk_count"), "", "get_chunk_count");
}
