extends Node

## LucidCascade — Holographic Radiance Cascades GI system.
## QualiaMods entry point: provides settings tab and GDExtension lifecycle.
## Uses ModLoader.add_hook() for game events and ModLoader.add_settings_tab()
## for in-game quality controls.

const MOD_ID := "LucidCascade"

## Tier names matching RadianceCascadeManager.Tier enum order
const TIER_NAMES: Array[String] = [
	"Off", "Screen-Space RC", "Hybrid (SSRC fallback)", "Sparse 3D (SSRC fallback)", "Holographic RC (SSRC fallback)"
]

## Interpolation names matching RadianceCascadeManager.Interpolation enum order
const INTERP_NAMES: Array[String] = [
	"Nearest", "Bilinear", "Stochastic"
]

## Debug view names matching RadianceCascadeManager.DebugView enum order
const DEBUG_NAMES: Array[String] = [
	"None", "Irradiance Only", "Cascade Overlay", "Interval Length",
	"Direction Heatmap", "Merge Boundary", "Depth Buffer"
]

## Path to the .gdextension manifest (relative to res://)
const GDEXT_PATH := "res://lucid_cascade.gdextension"

var _manager: Node = null
var _tab = null
var _extension_loaded := false
var _compositor: Compositor = null
var _injection_done := false
var _diag_frames := 0  ## frame counter after injection for diagnostics
var _diag_done := false  ## one-shot diagnostic flag


# ── QualiaMods lifecycle ──────────────────────────────────────────────

func _init_mod(_cfg: Dictionary) -> void:
	ModLoader.add_hook(ModLoader.Hooks.GAME_PLAYABLE, _on_game_playable)
	ModLoader.add_hook(ModLoader.Hooks.WORLD_LOADED, _on_world_loaded)
	ModLoader.add_hook(ModLoader.Hooks.NEW_GAME_LOADED, _on_new_game_loaded)
	ModLoader.add_hook(ModLoader.Hooks.GAME_QUIT, _on_game_quit)
	set_process(true)  # enable _process for post-injection diagnostics
	ModLoader.log_mod(MOD_ID, "Radiance Cascades mod loaded")


## Per-frame diagnostic (runs for a few frames after injection to report status)
func _process(_delta: float) -> void:
	if not _injection_done or _diag_done:
		return
	_diag_frames += 1
	# Wait 60 frames (roughly 1 second) then dump full diagnostic
	if _diag_frames >= 60:
		_diag_done = true
		_run_render_diagnostic()


func _game_ready() -> void:
	ModLoader.log_mod(MOD_ID, "DBG: _game_ready START")
	_load_extension()
	ModLoader.log_mod(MOD_ID, "DBG: extension loaded, creating manager...")
	_create_manager()
	ModLoader.log_mod(MOD_ID, "DBG: manager created=%s" % str(_manager != null))
	if _manager:
		_build_settings_tab()
		ModLoader.log_mod(MOD_ID, "DBG: settings tab built, deferring injection...")
		# Try initial injection (might not find WorldEnvironment yet)
		call_deferred("_inject_into_compositor")
		ModLoader.log_mod(MOD_ID, "GI active (tier: %s)" % TIER_NAMES[_manager.tier])


# ── Game hooks ────────────────────────────────────────────────────────

func _on_game_playable() -> void:
	if _manager and is_instance_valid(_manager):
		_manager.discover_world()
		# Inject effect into compositor from GDScript side
		call_deferred("_inject_into_compositor")
		ModLoader.log_mod(MOD_ID, "Game playable — world discovered, injection deferred")


func _on_world_loaded() -> void:
	if _manager and is_instance_valid(_manager):
		_injection_done = false  # re-inject on new world
		_manager.discover_world()
		call_deferred("_inject_into_compositor")
		ModLoader.log_mod(MOD_ID, "World loaded — rediscovering + re-injecting")


func _on_new_game_loaded() -> void:
	if _manager and is_instance_valid(_manager):
		_injection_done = false  # re-inject on new game
		_manager.discover_world()
		call_deferred("_inject_into_compositor")
		ModLoader.log_mod(MOD_ID, "New game — rediscovering + re-injecting")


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
	ModLoader.log_mod(MOD_ID, "DBG: _create_manager START")
	if _manager and is_instance_valid(_manager):
		ModLoader.log_mod(MOD_ID, "DBG: manager already exists")
		return
	if not _extension_loaded:
		ModLoader.log_mod(MOD_ID, "ERROR: Cannot create manager — extension not loaded")
		return

	ModLoader.log_mod(MOD_ID, "DBG: instantiating RadianceCascadeManager...")
	_manager = ClassDB.instantiate("RadianceCascadeManager")
	if not _manager:
		ModLoader.log_mod(MOD_ID, "ERROR: Failed to instantiate RadianceCascadeManager")
		return

	ModLoader.log_mod(MOD_ID, "DBG: manager instantiated, adding to tree...")
	_manager.name = "RadianceCascadeManager"
	get_tree().root.add_child(_manager)
	ModLoader.log_mod(MOD_ID, "DBG: manager in tree, discovering world...")
	_manager.discover_world()


# ── Compositor injection (GDScript-side for reliability) ──────────────

## Inject the RadianceCascadeEffect into the active Camera3D's Compositor ONLY.
## Godot checks Camera3D.compositor FIRST — if the active camera has its
## own Compositor, WorldEnvironment's compositor is IGNORED.
## We inject into camera ONLY to avoid double-rendering.
func _inject_into_compositor() -> void:
	if _injection_done:
		return
	if not _manager or not is_instance_valid(_manager):
		ModLoader.log_mod(MOD_ID, "inject: no manager")
		return

	var effect = _manager.get_effect()
	if not effect:
		ModLoader.log_mod(MOD_ID, "inject: no effect on manager")
		return

	ModLoader.log_mod(MOD_ID, "inject: effect class=%s enabled=%s callback=%d" % [
		effect.get_class(), str(effect.enabled), effect.effect_callback_type
	])

	# --- Diagnostic: dump ALL Camera3D nodes and their compositors ---
	var cameras := _find_all_nodes_of_type(get_tree().root, "Camera3D")
	ModLoader.log_mod(MOD_ID, "inject: found %d Camera3D nodes" % cameras.size())
	var active_camera: Camera3D = get_viewport().get_camera_3d() if get_viewport() else null
	if active_camera:
		ModLoader.log_mod(MOD_ID, "inject: active camera='%s' path=%s compositor=%s" % [
			active_camera.name, active_camera.get_path(),
			"YES" if active_camera.compositor else "null"
		])
	else:
		ModLoader.log_mod(MOD_ID, "inject: NO active camera found")

	for cam in cameras:
		var c: Camera3D = cam as Camera3D
		var has_comp := "YES (%d effects)" % c.compositor.compositor_effects.size() if c.compositor else "null"
		var is_active := " [ACTIVE]" if c == active_camera else ""
		ModLoader.log_mod(MOD_ID, "inject:   cam '%s' current=%s compositor=%s%s" % [
			c.name, str(c.current), has_comp, is_active
		])

	# --- Strategy: inject into active Camera3D ONLY ---
	var injected_somewhere := false

	# 1) Inject into active camera's compositor
	if active_camera:
		injected_somewhere = _inject_into_node_compositor(effect, active_camera) or injected_somewhere
	else:
		# Fallback: inject into WorldEnvironment if no active camera
		var world_env := _find_first_node_of_type(get_tree().root, "WorldEnvironment")
		if world_env:
			ModLoader.log_mod(MOD_ID, "inject: no active camera, falling back to WorldEnvironment '%s' at %s" % [
				world_env.name, world_env.get_path()
			])
			injected_somewhere = _inject_into_world_env_compositor(effect, world_env as WorldEnvironment) or injected_somewhere
		else:
			ModLoader.log_mod(MOD_ID, "inject: no WorldEnvironment found either")

	if injected_somewhere:
		_injection_done = true
		ModLoader.log_mod(MOD_ID, "inject: DONE — effect injected successfully")
	else:
		ModLoader.log_mod(MOD_ID, "inject: FAILED — could not inject anywhere")


## Inject effect into a Camera3D's compositor (creates one if needed).
func _inject_into_node_compositor(effect: CompositorEffect, camera: Camera3D) -> bool:
	var comp := camera.compositor
	if comp == null:
		comp = Compositor.new()
		ModLoader.log_mod(MOD_ID, "inject: created new Compositor for Camera3D '%s'" % camera.name)

	# Check for duplicates
	for existing in comp.compositor_effects:
		if existing == effect:
			ModLoader.log_mod(MOD_ID, "inject: effect already in Camera3D '%s' compositor" % camera.name)
			camera.compositor = comp
			return true

	var new_effects: Array[CompositorEffect] = []
	for existing in comp.compositor_effects:
		new_effects.append(existing)
	new_effects.append(effect)
	comp.compositor_effects = new_effects
	camera.compositor = comp

	ModLoader.log_mod(MOD_ID, "inject: effect added to Camera3D '%s' compositor (total=%d)" % [
		camera.name, new_effects.size()
	])
	return true


## Inject effect into WorldEnvironment's compositor.
func _inject_into_world_env_compositor(effect: CompositorEffect, world_env: WorldEnvironment) -> bool:
	_compositor = world_env.compositor
	if _compositor == null:
		_compositor = Compositor.new()
		ModLoader.log_mod(MOD_ID, "inject: created new Compositor for WorldEnvironment")

	for existing in _compositor.compositor_effects:
		if existing == effect:
			ModLoader.log_mod(MOD_ID, "inject: effect already in WorldEnvironment compositor")
			world_env.compositor = _compositor
			return true

	var new_effects: Array[CompositorEffect] = []
	for existing in _compositor.compositor_effects:
		new_effects.append(existing)
	new_effects.append(effect)
	_compositor.compositor_effects = new_effects
	world_env.compositor = _compositor

	ModLoader.log_mod(MOD_ID, "inject: effect added to WorldEnvironment compositor (total=%d)" % [
		new_effects.size()
	])
	return true


## Find ALL nodes of a given class type in the scene tree.
func _find_all_nodes_of_type(node: Node, type_name: String) -> Array[Node]:
	var results: Array[Node] = []
	if node.is_class(type_name):
		results.append(node)
	for child in node.get_children():
		results.append_array(_find_all_nodes_of_type(child, type_name))
	return results


## Find the first node of a given class type in the scene tree.
func _find_first_node_of_type(node: Node, type_name: String) -> Node:
	if node.is_class(type_name):
		return node
	for child in node.get_children():
		var result := _find_first_node_of_type(child, type_name)
		if result:
			return result
	return null


# ── Post-injection render diagnostic ─────────────────────────────────

## Run comprehensive diagnostic 1 second after injection to verify
## that the rendering pipeline is actually calling the effect.
func _run_render_diagnostic() -> void:
	ModLoader.log_mod(MOD_ID, "=== RENDER DIAGNOSTIC (60 frames post-injection) ===")

	# 1. Check the effect object is still valid
	var effect = _manager.get_effect() if _manager else null
	if effect:
		ModLoader.log_mod(MOD_ID, "diag: effect valid, class=%s" % effect.get_class())
		ModLoader.log_mod(MOD_ID, "diag: effect.enabled=%s effect.effect_callback_type=%d" % [
			str(effect.enabled), effect.effect_callback_type
		])
		ModLoader.log_mod(MOD_ID, "diag: access_resolved_color=%s access_resolved_depth=%s needs_normal_roughness=%s" % [
			str(effect.access_resolved_color),
			str(effect.access_resolved_depth),
			str(effect.needs_normal_roughness)
		])
		ModLoader.log_mod(MOD_ID, "diag: effect RID=%s" % str(effect.get_rid()))
	else:
		ModLoader.log_mod(MOD_ID, "diag: NO EFFECT (this is bad)")

	# 2. Check active camera and its compositor
	var cam := get_viewport().get_camera_3d() if get_viewport() else null
	if cam:
		ModLoader.log_mod(MOD_ID, "diag: active camera='%s' path=%s" % [cam.name, cam.get_path()])
		if cam.compositor:
			var cam_effects := cam.compositor.compositor_effects
			ModLoader.log_mod(MOD_ID, "diag: camera compositor has %d effects" % cam_effects.size())
			for i in range(cam_effects.size()):
				var e = cam_effects[i]
				ModLoader.log_mod(MOD_ID, "diag:   cam effect[%d]: class=%s enabled=%s callback=%d" % [
					i, e.get_class(), str(e.enabled), e.effect_callback_type
				])
		else:
			ModLoader.log_mod(MOD_ID, "diag: camera has NO compositor")
	else:
		ModLoader.log_mod(MOD_ID, "diag: NO active camera")

	# 3. Check WorldEnvironment and its compositor
	var world_env := _find_first_node_of_type(get_tree().root, "WorldEnvironment")
	if world_env:
		var we: WorldEnvironment = world_env as WorldEnvironment
		ModLoader.log_mod(MOD_ID, "diag: WorldEnvironment='%s' path=%s" % [we.name, we.get_path()])
		if we.compositor:
			var we_effects := we.compositor.compositor_effects
			ModLoader.log_mod(MOD_ID, "diag: world_env compositor has %d effects" % we_effects.size())
			for i in range(we_effects.size()):
				var e = we_effects[i]
				ModLoader.log_mod(MOD_ID, "diag:   world_env effect[%d]: class=%s enabled=%s callback=%d" % [
					i, e.get_class(), str(e.enabled), e.effect_callback_type
				])
		else:
			ModLoader.log_mod(MOD_ID, "diag: WorldEnvironment has NO compositor (injection lost!)")
	else:
		ModLoader.log_mod(MOD_ID, "diag: no WorldEnvironment in tree")

	# 4. Check Environment resource
	if world_env and (world_env as WorldEnvironment).environment:
		var env: Environment = (world_env as WorldEnvironment).environment
		ModLoader.log_mod(MOD_ID, "diag: Environment bg_mode=%d" % env.background_mode)
	else:
		ModLoader.log_mod(MOD_ID, "diag: no Environment resource on WorldEnvironment")

	# 5. Check viewport rendering mode
	var vp := get_viewport()
	if vp:
		ModLoader.log_mod(MOD_ID, "diag: viewport=%s size=%s" % [vp.get_class(), str(vp.size)])

	# 6. Check RenderingServer status
	var rs := RenderingServer
	ModLoader.log_mod(MOD_ID, "diag: RenderingServer device=%s" % rs.get_video_adapter_name())

	ModLoader.log_mod(MOD_ID, "=== END RENDER DIAGNOSTIC ===")
	set_process(false)  # stop _process after diagnostic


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
	_tab.add_slider("render scale", "probe_density", 0.25, 4.0, 0.25, _manager.probe_density)
	_tab.add_option("interpolation (not implemented)", "interpolation", INTERP_NAMES, _manager.interpolation)
	_tab.add_slider("temporal frames", "temporal_frames", 1.0, 8.0, 1.0, float(_manager.temporal_frames))

	# Voxelization
	_tab.add_separator()
	_tab.add_header("voxelization")
	_tab.add_slider("grid resolution (not implemented)", "voxel_grid_resolution", 32.0, 512.0, 32.0, float(_manager.voxel_grid_resolution))
	_tab.add_slider("chunks per frame (not implemented)", "chunks_per_frame", 1.0, 16.0, 1.0, float(_manager.chunks_per_frame))

	# Replace vanilla effects
	_tab.add_separator()
	_tab.add_header("replace vanilla effects")
	_tab.add_toggle("replace SSAO (not implemented)", "replace_ssao", _manager.replace_ssao)
	_tab.add_toggle("replace SSIL (not implemented)", "replace_ssil", _manager.replace_ssil)
	_tab.add_toggle("replace SDFGI (not implemented)", "replace_sdfgi", _manager.replace_sdfgi)

	# Advanced
	_tab.add_separator()
	_tab.add_header("advanced")
	_tab.add_toggle("sector casting", "sector_casting", _manager.sector_casting)
	_tab.add_toggle("bitmask acceleration", "bitmask_acceleration", _manager.bitmask_acceleration)
	_tab.add_toggle("perf overlay (not implemented)", "show_performance_overlay", _manager.show_performance_overlay)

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
