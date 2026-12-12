"""
Runs a script with torch.hub pointed at a local ReDimNet checkout
(REDIMNET_LOCAL=<dir>), for machines where GitHub is slow or unreachable.

Usage:
    python src/run_offline.py
"""
import os
import runpy
import sys

import torch

REDIMNET_LOCAL = os.environ.get("REDIMNET_LOCAL", "")
_hub_load = torch.hub.load


def _hub_load_local(repo_or_dir, *args, **kwargs):
    if repo_or_dir == "IDRnD/ReDimNet" and os.path.isdir(REDIMNET_LOCAL):
        kwargs.pop("trust_repo", None)
        kwargs["source"] = "local"
        return _hub_load(REDIMNET_LOCAL, *args, **kwargs)
    return _hub_load(repo_or_dir, *args, **kwargs)


torch.hub.load = _hub_load_local

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")
