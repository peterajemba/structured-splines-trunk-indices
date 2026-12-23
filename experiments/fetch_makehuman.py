"""Download the public MakeHuman body data used by run_v2.py (bodies part).

Files: the base mesh, 16 macro shape targets, the default skeleton and
its skin weights, and the assets licence (CC0 1.0), from the MakeHuman
community repository, into data/makehuman/.
"""
import os
import urllib.request

from common import ROOT

BASE = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master"
DEST = os.path.join(ROOT, "data", "makehuman")


def main():
    from ssm.bodies import MACRO
    os.makedirs(DEST, exist_ok=True)
    files = {"LICENSE.ASSETS.md": f"{BASE}/LICENSE.ASSETS.md",
             "base.obj": f"{BASE}/makehuman/data/3dobjs/base.obj",
             "default.mhskel": f"{BASE}/makehuman/data/rigs/default.mhskel",
             "default_weights.mhw": f"{BASE}/makehuman/data/rigs/default_weights.mhw"}
    for t in MACRO:
        files[t + ".target"] = f"{BASE}/makehuman/data/targets/macrodetails/{t}.target"
    for name, url in files.items():
        path = os.path.join(DEST, name)
        urllib.request.urlretrieve(url, path)
        print(f"{name}: {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    main()
