extends Node

## LucidCascade — BubbleLoader runtime shim.
## All real logic lives in mod_main.gd (QualiaMods entry point).
## This file exists so BubbleLoader registers the mod in its lifecycle.
## BubbleLoader relays _on_game_playable / _on_world_loaded / etc.

const TAG := "LucidCascade"


func _ready() -> void:
	set_process(false)
	if Engine.has_singleton("ModLoaderEnhanced") or has_node("/root/ModLoaderEnhanced"):
		_log("BubbleLoader runtime registered")


func _on_game_playable() -> void:
	_log("BubbleLoader: game_playable relay")


func _on_world_loaded() -> void:
	_log("BubbleLoader: world_loaded relay")


func _on_new_game_loaded() -> void:
	_log("BubbleLoader: new_game_loaded relay")


func _on_game_quit() -> void:
	_log("BubbleLoader: game_quit relay")


func _log(msg: String) -> void:
	var loader = get_node_or_null("/root/ModLoaderEnhanced")
	if loader and loader.has_method("log_info"):
		loader.log_info(msg, TAG)
	else:
		print("[%s] %s" % [TAG, msg])
