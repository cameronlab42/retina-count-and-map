"""Small per-user settings file (~/.cellcount_settings.json)."""
import json
import os

PATH = os.path.join(os.path.expanduser("~"), ".cellcount_regions_settings.json")


def _load():
    try:
        with open(PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def get(key, default=None):
    return _load().get(key, default)


def put(key, value):
    d = _load()
    d[key] = value
    try:
        with open(PATH, "w") as f:
            json.dump(d, f, indent=1)
    except Exception:
        pass
