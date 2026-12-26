## Godot 4 GDScript bridge interface for psyche-pop-engine (C99 ABI v1.0).
## Pair with a GDExtension plugin wrapping runtime_core/include/psyche.h
## (exposing the native singleton `PsycheNative`).
##
## Author: Tanveer (GitHub: TanveerD1) | License: MIT
class_name PsycheBridge
extends Node

enum Archetype {
	CIVILIAN = 0,
	GUARD = 1,
	MERCHANT = 2,
	OUTLAW = 3,
}

enum BehaviorState {
	ROUTINE_IDLE = 0,
	ALERT_SUSPICIOUS = 1,
	FLEE_DEFENSIVE = 2,
	HOSTILE_CONFRONT = 3,
	SOCIAL_ALTRUISTIC = 4,
}

enum EventType {
	THEFT = 0,
	VIOLENCE = 1,
	GIFT = 2,
	EXPLOSION = 3,
	RUMOR = 4,
	GREETING = 5,
	WEAPON_DRAWN = 6,
}

@export var max_npcs: int = 5000
@export var pack_path: String = "res://artifacts/default_human_prior.bin"
@export var world_seed: int = 42
@export var time_of_day_hours: float = 12.0

var _native: Object = null
var _initialized: bool = false


func _ready() -> void:
	if Engine.has_singleton("PsycheNative"):
		_native = Engine.get_singleton("PsycheNative")
		initialize(ProjectSettings.globalize_path(pack_path), max_npcs, world_seed)
	else:
		push_warning("PsycheNative GDExtension singleton not loaded. Compile runtime_core first.")


func initialize(abs_pack_path: String, capacity: int, seed_value: int) -> bool:
	if _native == null:
		return false
	_initialized = bool(_native.call("create_world", abs_pack_path, capacity, seed_value))
	return _initialized


func spawn_population(count: int, archetype: int, width: float = 100.0, height: float = 100.0) -> void:
	if not _initialized:
		return
	_native.call("spawn_population", count, archetype, width, height)


func inject_event(event_type: int, x: float, y: float, radius: float = 0.0, intensity: float = 1.0) -> void:
	if not _initialized:
		return
	_native.call("inject_event", event_type, x, y, radius, intensity)


func step(dt_seconds: float) -> void:
	if not _initialized:
		return
	_native.call("step", dt_seconds, time_of_day_hours)


func get_states() -> PackedByteArray:
	if not _initialized:
		return PackedByteArray()
	return _native.call("get_states") as PackedByteArray


func get_pleasure() -> PackedFloat32Array:
	if not _initialized:
		return PackedFloat32Array()
	return _native.call("get_pleasure") as PackedFloat32Array


func get_arousal() -> PackedFloat32Array:
	if not _initialized:
		return PackedFloat32Array()
	return _native.call("get_arousal") as PackedFloat32Array


func get_dominance() -> PackedFloat32Array:
	if not _initialized:
		return PackedFloat32Array()
	return _native.call("get_dominance") as PackedFloat32Array


func get_stats() -> Dictionary:
	if not _initialized:
		return {}
	return _native.call("get_stats") as Dictionary


func set_thompson_sampling(enabled: bool) -> void:
	if not _initialized:
		return
	_native.call("set_thompson_sampling", enabled)


func set_gossip_enabled(enabled: bool) -> void:
	if not _initialized:
		return
	_native.call("set_gossip_enabled", enabled)


func save_state() -> PackedByteArray:
	if not _initialized:
		return PackedByteArray()
	return _native.call("save_state") as PackedByteArray


func load_state(snapshot: PackedByteArray) -> bool:
	if not _initialized:
		return false
	return bool(_native.call("load_state", snapshot))


func save_file(path: String) -> bool:
	if not _initialized:
		return false
	return bool(_native.call("save_file", ProjectSettings.globalize_path(path)))


func load_file(path: String) -> bool:
	if not _initialized:
		return false
	return bool(_native.call("load_file", ProjectSettings.globalize_path(path)))


func _exit_tree() -> void:
	if _initialized and _native != null:
		_native.call("destroy_world")
		_initialized = false
