/**
 * @file register_types.h
 * @brief GDExtension registration header for Lucid Cascade
 *
 * declares the initialization and uninitialization functions that Godot calls
 * when loading/unloading this GDExtension. these are the entry points that
 * make our C++ classes visible to GDScript and the engine uwu ✨
 *
 * @author LukeFrankio
 * @date 2025-07-02
 * @version 0.1.0
 */

#ifndef LUCID_CASCADE_REGISTER_TYPES_H
#define LUCID_CASCADE_REGISTER_TYPES_H

#include <gdextension_interface.h>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/defs.hpp>
#include <godot_cpp/godot.hpp>

/**
 * @brief Initialize the Lucid Cascade GDExtension
 *
 * ⚠️ IMPURE FUNCTION (registers classes with Godot's ClassDB)
 *
 * Called by Godot at each initialization level. We register our classes
 * at MODULE_INITIALIZATION_LEVEL_SCENE since they're scene-tree objects
 * (Node, CompositorEffect, RefCounted).
 *
 * Classes registered:
 * - RadianceCascadeManager (Node) — orchestration and lifecycle
 * - RadianceCascadeEffect (CompositorEffect) — GPU compute dispatch
 * - VoxelScene (RefCounted) — CPU/GPU voxel data management
 *
 * @param[in] p_level The initialization level being processed
 */
void initialize_lucid_cascade(godot::ModuleInitializationLevel p_level);

/**
 * @brief Uninitialize the Lucid Cascade GDExtension
 *
 * ⚠️ IMPURE FUNCTION (unregisters classes from Godot's ClassDB)
 *
 * Called by Godot when unloading the extension. Cleanup happens here.
 *
 * @param[in] p_level The initialization level being torn down
 */
void uninitialize_lucid_cascade(godot::ModuleInitializationLevel p_level);

#endif // LUCID_CASCADE_REGISTER_TYPES_H
