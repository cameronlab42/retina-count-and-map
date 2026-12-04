"""App-wide settings, kept in ~/.retinamap_settings.json (one file per user, shared by every folder):
the eye-measurement tally path, the default folder for Open / New, and saved display defaults."""
from __future__ import annotations

import json
import os

SETTINGS = os.path.join(os.path.expanduser("~"), ".retinamap_settings.json")

# Optional paths for one computer, kept out of git: retinamap/local_paths.json with the keys
# "start_dir" and "tally_dir". Without that file there is no built-in folder.
LOCAL_PATHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_paths.json")


def local_path(key):
    try:
        with open(LOCAL_PATHS) as fh:
            return json.load(fh).get(key)
    except Exception:
        return None


# Used when no default folder has been chosen and this folder exists.
BUILTIN_START_DIR = local_path("start_dir")


def load():
    try:
        with open(SETTINGS) as fh:
            s = json.load(fh)
        return s if isinstance(s, dict) else {}
    except Exception:
        return {}


def update(**kw):
    """Set (or, with None, remove) keys and write the file. Returns True if it was written."""
    s = load()
    for k, v in kw.items():
        if v is None:
            s.pop(k, None)
        else:
            s[k] = v
    try:
        with open(SETTINGS, "w") as fh:
            json.dump(s, fh, indent=1)
        return True
    except Exception:
        return False


def start_dir():
    """Folder the Open / New dialogs start in: the chosen default folder, else the built-in one, if it exists."""
    for p in (load().get("default_folder"), BUILTIN_START_DIR):
        if p and os.path.isdir(p):
            return p
    return None


# The app's own display defaults, shipped inside the package (so every copy made from this folder
# starts with them). The user's saved defaults in ~/.retinamap_settings.json override them.
APP_DEFAULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "display_defaults.json")


def app_display_defaults():
    try:
        with open(APP_DEFAULTS) as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def user_display_defaults():
    d = load().get("display_defaults")
    return d if isinstance(d, dict) else {}


def display_defaults():
    d = app_display_defaults()
    d.update(user_display_defaults())
    return d


def save_app_display_defaults(vals):
    """Write the app's built-in display defaults (inside the package). Returns True if written."""
    try:
        with open(APP_DEFAULTS, "w") as fh:
            json.dump(vals, fh, indent=1, sort_keys=True)
        return True
    except Exception:
        return False


def migrate_display_defaults():
    """First start after this feature: copy the user's saved defaults into the app if it has none yet."""
    if not os.path.exists(APP_DEFAULTS):
        u = user_display_defaults()
        if u:
            save_app_display_defaults(u)
