#!/usr/bin/env python3
"""Download the datasets: MNIST + CIFAR-10 (torchvision) and WDBC (UCI).

Writes into ~/datasets/ (MNIST/CIFAR under ~/datasets via torchvision's layout,
WDBC at ~/datasets/uci/wdbc.data, matching src/ucidata.py's UCI_ROOT default).
Idempotent: skips anything already present.
"""
import os
import subprocess
import sys
import urllib.request

HOME = os.path.expanduser("~")
DS = os.path.join(HOME, "datasets")
os.makedirs(DS, exist_ok=True)

# --- MNIST + CIFAR-10 (torchvision) -----------------------------------------
import torchvision.datasets as tvd  # noqa: E402

mnist_tr = os.path.join(DS, "MNIST", "train", "images")
mnist_te = os.path.join(DS, "MNIST", "test", "images")
cifar = os.path.join(DS, "cifar-10-batches-py")
if os.path.isdir(mnist_tr) and os.path.isdir(mnist_te):
    print("MNIST present", flush=True)
else:
    tvd.MNIST(root=DS, train=True, download=True)
    tvd.MNIST(root=DS, train=False, download=True)
    print("MNIST downloaded", flush=True)
if os.path.isdir(cifar):
    print("CIFAR-10 present", flush=True)
else:
    tvd.CIFAR10(root=DS, train=True, download=True)
    print("CIFAR-10 downloaded", flush=True)

# --- WDBC (UCI) ---------------------------------------------------------------
uci = os.path.join(DS, "uci")
os.makedirs(uci, exist_ok=True)
wdbc = os.path.join(uci, "wdbc.data")
if not os.path.isfile(wdbc):
    urls = [
        # classic direct file (UCI canonical wdbc.data, 569 rows x 32 columns)
        ("https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data",
         "plain"),
        # UCI static mirror (tarball containing wdbc.data)
        ("https://archive.ics.uci.edu/static/public/28/wdbc+breast+cancer+wisconsin+diagnostic.tar.gz",
         "tar"),
        # github mirror (raw file)
        ("https://raw.githubusercontent.com/plotly/datasets/master/wdbc.csv",
         "csv"),
    ]
    ok = False
    for url, kind in urls:
        try:
            print(f"trying {url}", flush=True)
            if kind == "tar":
                tarball = os.path.join(uci, "_wdbc.tar.gz")
                urllib.request.urlretrieve(url, tarball)
                subprocess.run(["tar", "-xzf", tarball, "-C", uci], check=True)
                os.remove(tarball)
                # the tarball may nest the file in a folder
                if not os.path.isfile(wdbc):
                    for root, _, files in os.walk(uci):
                        if "wdbc.data" in files:
                            os.replace(os.path.join(root, "wdbc.data"), wdbc)
                            break
            else:
                urllib.request.urlretrieve(url, wdbc if kind == "plain"
                                           else os.path.join(uci, "_wdbc.csv"))
                if kind == "csv":
                    # plotly mirror: id, diagnosis, 30 features -- already the
                    # UCI canonical column order; just strip the header row
                    with open(os.path.join(uci, "_wdbc.csv")) as f:
                        lines = f.read().strip().splitlines()
                    if lines[0].lower().startswith("id"):
                        lines = lines[1:]
                    with open(wdbc, "w") as f:
                        f.write("\n".join(lines) + "\n")
                    os.remove(os.path.join(uci, "_wdbc.csv"))
            ok = True
            break
        except Exception as e:
            print(f"  failed: {e}", flush=True)
    if not ok:
        print("WDBC DOWNLOAD FAILED", flush=True)
        sys.exit(1)

# sanity: 32 columns per row, class column in {M, B} (UCI order: ID, class, features)
bad = 0
classes = set()
with open(wdbc) as f:
    for ln in f:
        p = ln.strip().split(",")
        if len(p) != 32:
            bad += 1
            continue
        classes.add(p[1])
if bad or not classes <= {"M", "B"} or not classes:
    print(f"WDBC SANITY FAILED: bad_rows={bad} classes={classes}", flush=True)
    sys.exit(1)
n = sum(1 for _ in open(wdbc))
print(f"WDBC ready: {wdbc} ({n} lines, classes={sorted(classes)})", flush=True)
print("ALL DATASETS READY", flush=True)
