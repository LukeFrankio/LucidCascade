extends Node

## LucidCascade — Holographic Radiance Cascades GI system.
## QualiaMods entry point: provides settings tab and GDExtension lifecycle.
## Uses ModLoader.add_hook() for game events and ModLoader.add_settings_tab()
## for in-game quality controls.

const MOD_ID := "LucidCascade"

## Tier names matching RadianceCascadeManager.Tier enum order
const TIER_NAMES: Array[String] = [
	"Off", "Screen-Space RC", "Hybrid", "Sparse 3D", "Holographic RC"
]

## Interpolation names matching RadianceCascadeManager.Interpolation enum order
const INTERP_NAMES: Array[String] = [
	"Nearest", "Bilinear", "Stochastic"
]

## Debug view names matching RadianceCascadeManager.DebugView enum order
const DEBUG_NAMES: Array[String] = [
	"None", "Cascades", "Probes", "Intervals",
	"Hash Map", "Irradiance", "Voxel Grid"
]

## Path to the .gdextension manifest (relative to res://)
const GDEXT_PATH := "res://lucid_cascade.gdextension"

var _manager: Node = null
var _tab = null
var _extension_loaded := false


# ── QualiaMods lifecycle ──────────────────────────────────────────────

func _init_mod(_cfg: Dictionary) -> void:
	ModLoader.add_hook(ModLoader.Hooks.GAME_PLAYABLE, _on_game_playable)
	ModLoader.add_hook(ModLoader.Hooks.WORLD_LOADED, _on_world_loaded)
	ModLoader.add_hook(ModLoader.Hooks.NEW_GAME_LOADED, _on_new_game_loaded)
	ModLoader.add_hook(ModLoader.Hooks.GAME_QUIT, _on_game_quit)
	ModLoader.log_mod(MOD_ID, "Radiance Cascades mod loaded")


func _game_ready() -> void:
	_load_extension()
	_create_manager()
	if _manager:
		_build_settings_tab()
		ModLoader.log_mod(MOD_ID, "GI active (tier: %s)" % TIER_NAMES[_manager.tier])


# ── Game hooks ────────────────────────────────────────────────────────

func _on_game_playable() -> void:
	if _manager and is_instance_valid(_manager):
		_manager.discover_world()
		ModLoader.log_mod(MOD_ID, "Game playable — world discovered")


func _on_world_loaded() -> void:
	if _manager and is_instance_valid(_manager):
		_manager.discover_world()
		ModLoader.log_mod(MOD_ID, "World loaded — rediscovering chunks")


func _on_new_game_loaded() -> void:
	if _manager and is_instance_valid(_manager):
		_manager.discover_world()
		ModLoader.log_mod(MOD_ID, "New game — rediscovering world")


func _on_game_quit() -> void:
	if _tab:
		_tab = null
	if _manager and is_instance_valid(_manager):
		_manager.queue_free()
		_manager = null
	ModLoader.log_mod(MOD_ID, "Cleaned up")


# ── GDExtension loading ──────────────────────────────────────────────

func _load_extension() -> void:
	if ClassDB.class_exists("RadianceCascadeManager"):
		_extension_loaded = true
		ModLoader.log_mod(MOD_ID, "GDExtension already loaded")
		return

	if not FileAccess.file_exists(GDEXT_PATH):
		ModLoader.log_mod(MOD_ID, "ERROR: .gdextension not found at %s" % GDEXT_PATH)
		return

	var status := GDExtensionManager.load_extension(GDEXT_PATH)
	if status == GDExtensionManager.LOAD_STATUS_OK:
		_extension_loaded = true
		ModLoader.log_mod(MOD_ID, "GDExtension loaded from %s" % GDEXT_PATH)
	elif status == GDExtensionManager.LOAD_STATUS_ALREADY_LOADED:
		_extension_loaded = true
		ModLoader.log_mod(MOD_ID, "GDExtension was already loaded")
	else:
		ModLoader.log_mod(MOD_ID, "ERROR: GDExtension load failed (status=%d)" % status)


# ── Manager creation ─────────────────────────────────────────────────

func _create_manager() -> void:
	if _manager and is_instance_valid(_manager):
		return
	if not _extension_loaded:
		ModLoader.log_mod(MOD_ID, "ERROR: Cannot create manager — extension not loaded")
		return

	_manager = ClassDB.instantiate("RadianceCascadeManager")
	if not _manager:
		ModLoader.log_mod(MOD_ID, "ERROR: Failed to instantiate RadianceCascadeManager")
		return

	_manager.name = "RadianceCascadeManager"
	get_tree().root.add_child(_manager)
	_manager.discover_world()


# ── Settings tab (QualiaMods API) ────────────────────────────────────

func _build_settings_tab() -> void:
	if not _manager or not is_instance_valid(_manager):
		return

	_tab = ModLoader.add_settings_tab("Radiance Cascades")
	if not _tab:
		ModLoader.log_mod(MOD_ID, "WARN: Failed to create settings tab")
		return

	_tab.set_save_prefix("lucid_cascade_")

	# Quality
	_tab.add_header("quality")
	_tab.add_option("tier", "tier", TIER_NAMES, _manager.tier)
	_tab.add_slider("cascade count", "cascade_count", 2.0, 8.0, 1.0, float(_manager.cascade_count))
	_tab.add_slider("angular resolution", "c0_angular_resolution", 2.0, 16.0, 1.0, float(_manager.c0_angular_resolution))
	_tab.add_slider("gi intensity", "gi_intensity", 0.0, 3.0, 0.05, _manager.gi_intensity)

	# Probes
	_tab.add_separator()
	_tab.add_header("probes")
	_tab.add_slider("probe density", "probe_density", 0.25, 4.0, 0.25, _manager.probe_density)
	_tab.add_option("interpolation", "interpolation", INTERP_NAMES, _manager.interpolation)
	_tab.add_slider("temporal frames", "temporal_frames", 1.0, 8.0, 1.0, float(_manager.temporal_frames))

	# Voxelization
	_tab.add_separator()
	_tab.add_header("voxelization")
	_tab.add_slider("grid resolution", "voxel_grid_resolution", 32.0, 512.0, 32.0, float(_manager.voxel_grid_resolution))
	_tab.add_slider("chunks per frame", "chunks_per_frame", 1.0, 16.0, 1.0, float(_manager.chunks_per_frame))

	# Replace vanilla effects
	_tab.add_separator()
	_tab.add_header("replace vanilla effects")
	_tab.add_toggle("replace SSAO", "replace_ssao", _manager.replace_ssao)
	_tab.add_toggle("replace SSIL", "replace_ssil", _manager.replace_ssil)
	_tab.add_toggle("replace SDFGI", "replace_sdfgi", _manager.replace_sdfgi)

	# Advanced
	_tab.add_separator()
	_tab.add_header("advanced")
	_tab.add_toggle("sector casting", "sector_casting", _manager.sector_casting)
	_tab.add_toggle("bitmask acceleration", "bitmask_acceleration", _manager.bitmask_acceleration)
	_tab.add_toggle("perf overlay", "show_performance_overlay", _manager.show_performance_overlay)

	# Debug
	_tab.add_separator()
	_tab.add_header("debug")
	_tab.add_option("debug view", "debug_view", DEBUG_NAMES, _manager.debug_view)

	# Load saved values and connect
	_tab.load_values()
	_apply_settings(_tab.get_all_values())
	_tab.saved.connect(_on_tab_saved)

	ModLoader.log_mod(MOD_ID, "Settings tab created (%d controls)" % _tab.get_all_values().size())


func _on_tab_saved(values: Dictionary) -> void:
	_apply_settings(values)
	ModLoader.log_mod(MOD_ID, "Settings applied (tier: %s)" % TIER_NAMES[int(values.get("tier", 0))])


func _apply_settings(values: Dictionary) -> void:
	if not _manager or not is_instance_valid(_manager):
		return

	if "tier" in values:
		_manager.tier = int(values["tier"])
	if "cascade_count" in values:
		_manager.cascade_count = int(values["cascade_count"])
	if "c0_angular_resolution" in values:
		_manager.c0_angular_resolution = int(values["c0_angular_resolution"])
	if "gi_intensity" in values:
		_manager.gi_intensity = float(values["gi_intensity"])
	if "probe_density" in values:
		_manager.probe_density = float(values["probe_density"])
	if "interpolation" in values:
		_manager.interpolation = int(values["interpolation"])
	if "temporal_frames" in values:
		_manager.temporal_frames = int(values["temporal_frames"])
	if "voxel_grid_resolution" in values:
		_manager.voxel_grid_resolution = int(values["voxel_grid_resolution"])
	if "chunks_per_frame" in values:
		_manager.chunks_per_frame = int(values["chunks_per_frame"])
	if "replace_ssao" in values:
		_manager.replace_ssao = bool(values["replace_ssao"])
	if "replace_ssil" in values:
		_manager.replace_ssil = bool(values["replace_ssil"])
	if "replace_sdfgi" in values:
		_manager.replace_sdfgi = bool(values["replace_sdfgi"])
	if "sector_casting" in values:
		_manager.sector_casting = bool(values["sector_casting"])
	if "bitmask_acceleration" in values:
		_manager.bitmask_acceleration = bool(values["bitmask_acceleration"])
	if "show_performance_overlay" in values:
		_manager.show_performance_overlay = bool(values["show_performance_overlay"])
	if "debug_view" in values:
		_manager.debug_view = int(values["debug_view"])
