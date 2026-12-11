"""Provenance of a generated dataset (0.9): env_<seed>.json in every output folder with the generator commit, a hash of the uncommitted diff
(the diff itself goes to env_<seed>.diff), the command line, Python / bpy / library versions and the render device. No bpy import needed
(bpy is read from sys.modules if the caller already has it). Training scripts can call write_env(run_dir, tag, argv) the same way."""
import os, sys, json, subprocess, platform, hashlib, datetime
from importlib import metadata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGES = ("bpy", "numpy", "opencv-python", "pillow", "ultralytics", "torch", "torchvision")


def _git(*a):
    try: return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, timeout=20).stdout
    except Exception: return ""


def env_info(argv=None):
    sha = _git("rev-parse", "HEAD").strip() or None
    diff = _git("diff", "HEAD"); untracked = [l for l in _git("status", "--porcelain", "--untracked-files=normal").splitlines() if l.startswith("??")]
    vers = {}
    for p in PACKAGES:
        try: vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError: pass
    d = dict(created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), git_sha=sha, git_branch=_git("rev-parse", "--abbrev-ref", "HEAD").strip() or None,
             git_describe=_git("describe", "--always", "--dirty", "--tags").strip() or None, dirty=bool(diff.strip()),
             diff_sha1=hashlib.sha1(diff.encode()).hexdigest() if diff.strip() else None, untracked_files=len(untracked),
             argv=list(argv or sys.argv), cwd=os.getcwd(), python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(), packages=vers)
    bpy = sys.modules.get("bpy")
    if bpy is not None:
        try:
            d["blender"] = bpy.app.version_string
            prefs = bpy.context.preferences.addons["cycles"].preferences
            d["cycles_device_type"] = prefs.compute_device_type; d["cycles_devices"] = [x.name for x in prefs.devices if x.use]
        except Exception as e: d["blender_info_error"] = str(e)[:200]
    return d, diff


def write_env(out, tag, argv=None):
    """Write <out>/env_<tag>.json (and env_<tag>.diff when the tree is dirty). Returns the dict."""
    os.makedirs(out, exist_ok=True); d, diff = env_info(argv)
    json.dump(d, open(f"{out}/env_{tag}.json", "w"), indent=1)
    if diff.strip(): open(f"{out}/env_{tag}.diff", "w").write(diff)
    return d


if __name__ == "__main__":
    print(json.dumps(env_info()[0], indent=1))
