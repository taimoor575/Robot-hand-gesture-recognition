import os
import json
import shutil
from typing import Optional

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")
CONFIG_FILE = os.path.join(CONFIG_DIR, "gestures.json")

AVAILABLE_COMMANDS = [
    "STOP",
    "MOVE FORWARD",
    "MOVE BACKWARD",
    "TURN LEFT",
    "TURN RIGHT",
    "SPEED UP",
    "SPEED DOWN",
    "TURBO / SPRINT",
    "PATROL MODE",
    "PRECISION MODE",
    "SCAN",
    "EMERGENCY STOP",
]

_DEFAULT_GESTURES = [
    {"name": "open_palm",       "command": "STOP",            "description": "Halt all robot movement immediately"},
    {"name": "fist",            "command": "MOVE FORWARD",    "description": "Robot moves in forward direction"},
    {"name": "pointing",        "command": "MOVE BACKWARD",   "description": "Robot reverses direction"},
    {"name": "peace",           "command": "TURN LEFT",       "description": "Robot rotates counter-clockwise"},
    {"name": "ok_sign",         "command": "TURN RIGHT",      "description": "Robot rotates clockwise"},
    {"name": "thumbs_up",       "command": "SPEED UP",        "description": "Increase robot movement speed"},
    {"name": "thumbs_down",     "command": "SPEED DOWN",      "description": "Decrease robot movement speed"},
    {"name": "three_fingers",   "command": "TURBO / SPRINT",  "description": "Maximum speed burst mode"},
    {"name": "four_fingers",    "command": "PATROL MODE",     "description": "Robot auto-loops a predefined path"},
    {"name": "pinch",           "command": "PRECISION MODE",  "description": "Slow, fine-control movement"},
    {"name": "l_shape",         "command": "SCAN",            "description": "Robot scans/rotates 360 degrees in place"},
    {"name": "crossed_fingers", "command": "EMERGENCY STOP",  "description": "Immediate full system halt"},
]

def _ensure_config():
    os.makedirs(CONFIG_DIR, exist_ok=True)
    if not os.path.exists(CONFIG_FILE):
        save_config(_DEFAULT_GESTURES)

def load_config() -> list[dict]:
    _ensure_config()
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("gestures", [])

def save_config(gestures: list[dict]):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump({"gestures": gestures}, f, indent=2, ensure_ascii=False)

def add_gesture(name: str, command: str, description: str = "") -> bool:
    gestures = load_config()
    if any(g["name"] == name for g in gestures):
        return False
    gestures.append({
        "name": name,
        "command": command,
        "description": description or f"Custom gesture: {name}",
    })
    save_config(gestures)
    return True

def remove_gesture(name: str) -> bool:
    gestures = load_config()
    original_len = len(gestures)
    gestures = [g for g in gestures if g["name"] != name]
    if len(gestures) == original_len:
        return False
    save_config(gestures)
    return True

def rename_gesture(old_name: str, new_name: str) -> bool:
    gestures = load_config()
    if any(g["name"] == new_name for g in gestures):
        return False
    for g in gestures:
        if g["name"] == old_name:
            g["name"] = new_name
            save_config(gestures)
            return True
    return False

def update_command(gesture_name: str, new_command: str) -> bool:
    gestures = load_config()
    for g in gestures:
        if g["name"] == gesture_name:
            g["command"] = new_command
            save_config(gestures)
            return True
    return False

def update_description(gesture_name: str, new_desc: str) -> bool:
    gestures = load_config()
    for g in gestures:
        if g["name"] == gesture_name:
            g["description"] = new_desc
            save_config(gestures)
            return True
    return False

def get_labels() -> list[str]:
    return [g["name"] for g in load_config()]

def get_commands() -> dict[str, str]:
    return {g["name"]: g["command"] for g in load_config()}

def get_descriptions() -> dict[str, str]:
    return {g["command"]: g["description"] for g in load_config()}

def get_num_gestures() -> int:
    return len(load_config())

def get_gesture_index(name: str) -> Optional[int]:
    labels = get_labels()
    if name in labels:
        return labels.index(name)
    return None
