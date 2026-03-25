/**
 * @file register_types.cpp
 * @brief GDExtension entry point for Lucid Cascade
 *
 * this is where Godot first touches our code. the GDExtensionBool export
 * function (lucid_cascade_init) gets called by the engine when it loads
 * our .gdextension manifest, and it wires up the init/uninit callbacks
 * for each initialization level.
 *
 * we register three classes at the SCENE level:
 * - RadianceCascadeManager — the brain that discovers the world and
 *   orchestrates chunk voxelization
 * - RadianceCascadeEffect — the CompositorEffect that dispatches GPU
 *   compute passes for radiance cascade rendering
 * - VoxelScene — the RefCounted that manages CPU-side and GPU-side
 *   voxel data
 *
 * the entry point naming convention follows godot-cpp: the function name
 * in the .gdextension manifest's entry_symbol field must match exactly.
 * we use "lucid_cascade_init" because it's clean and descriptive uwu ✨
 *
 * @author LukeFrankio
 * @date 2025-07-02
 * @version 0.1.0
 */

#include "register_types.h"

#include "rc_effect.h"
#include "rc_manager.h"
#include "voxel_scene.h"

#include <gdextension_interface.h>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/defs.hpp>
#include <godot_cpp/godot.hpp>

using namespace godot;

/**
 * @brief Register all Lucid Cascade classes with Godot's ClassDB
 *
 * ⚠️ IMPURE FUNCTION (mutates global ClassDB state)
 *
 * only registers at MODULE_INITIALIZATION_LEVEL_SCENE because all our
 * classes are scene objects (Node, CompositorEffect, RefCounted). we
 * don't need SERVER or EDITOR level registration.
 *
 * @param[in] p_level current initialization level being processed
 *
 * @note Godot calls this multiple times with different levels during startup
 * @note our classes only register at SCENE level — other levels are no-ops
 */
void initialize_lucid_cascade(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }

    GDREGISTER_CLASS(RadianceCascadeManager);
    GDREGISTER_CLASS(RadianceCascadeEffect);
    GDREGISTER_CLASS(VoxelScene);
}

/**
 * @brief Unregister Lucid Cascade classes from Godot
 *
 * ⚠️ IMPURE FUNCTION (mutates global ClassDB state)
 *
 * cleanup callback — godot-cpp handles class unregistration automatically,
 * so this is mostly a no-op. kept as a stub for future resource cleanup
 * if we ever need to release global GPU resources on shutdown.
 *
 * @param[in] p_level current initialization level being torn down
 */
void uninitialize_lucid_cascade(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }
}

/**
 * @brief GDExtension entry point — called by Godot when loading the DLL
 *
 * ⚠️ IMPURE FUNCTION (registers callbacks with the engine)
 *
 * this is the C-linkage export function that Godot calls first. it uses
 * the godot-cpp GDExtensionBinding helper to wire up our init/uninit
 * functions as callbacks for the engine's initialization pipeline.
 *
 * the function name ("lucid_cascade_init") must match the entry_symbol
 * field in the .gdextension manifest file exactly. if these don't match,
 * Godot will fail to load the extension with a cryptic error.
 *
 * @param[in] p_get_proc_address function pointer resolver from Godot
 * @param[in] p_library opaque handle to this library
 * @param[out] r_initialization output struct filled with our callbacks
 *
 * @return GDExtensionBool true (1) on success, false (0) on failure
 *
 * @note the extern "C" ensures C linkage for the DLL export
 * @note GDExtensionBinding::InitObject handles all the boilerplate
 */
extern "C" {

GDExtensionBool GDE_EXPORT lucid_cascade_init(
    GDExtensionInterfaceGetProcAddress p_get_proc_address,
    GDExtensionClassLibraryPtr p_library,
    GDExtensionInitialization *r_initialization) {

    GDExtensionBinding::InitObject init_obj(
        p_get_proc_address, p_library, r_initialization);

    init_obj.register_initializer(initialize_lucid_cascade);
    init_obj.register_terminator(uninitialize_lucid_cascade);
    init_obj.set_minimum_library_initialization_level(
        MODULE_INITIALIZATION_LEVEL_SCENE);

    return init_obj.init();
}

} // extern "C"
