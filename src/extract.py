"""Download RanSAP runs one by one and turn each into 1-second behavioural windows."""
import hashlib, io, json, os, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

BASE = "https://raw.githubusercontent.com/manabu-hirano/RanSAP/main/"
OUT = os.environ.get("FEAT_DIR", "data/runs"); WIN = 1.0

def list_runs(listing):
    runs = {}
    for p in listing:
        name = p.rsplit("/", 1)[-1]
        if p.startswith("dataset/") and name.split(".")[0] in ("ata_read", "ata_write"):
            runs.setdefault(p.rsplit("/", 1)[0], {})[name.split(".")[0]] = p
    return runs

RAW = os.environ.get("RAW_DIR", "data/raw")

def local(path):
    return os.path.join(RAW, hashlib.md5(path.encode()).hexdigest())

def download(path):
    """Fetch one file to disk (parallel, low memory); parsing happens later, one run at a time."""
    if os.path.exists(local(path)): return
    for attempt in range(4):
        r = subprocess.run(["curl", "-sfL", "--connect-timeout", "10", "--speed-limit", "10000",
                            "--speed-time", "15", "--max-time", "90", "-o", local(path) + ".part", BASE + path])
        if r.returncode == 0:
            os.replace(local(path) + ".part", local(path)); return
        time.sleep(2 * attempt + 1)
    raise RuntimeError("download failed: " + path)

def fetch(path, cols):
    raw = open(local(path), "rb").read()
    if path.endswith(".zip"):
        z = zipfile.ZipFile(io.BytesIO(raw)); raw = z.read(z.namelist()[0])
    md5 = hashlib.md5(raw).hexdigest()
    if not raw.strip():
        return pd.DataFrame(columns=cols, dtype=float), md5
    return pd.read_csv(io.BytesIO(raw), header=None, names=cols), md5

def process(run_dir, files):
    r, r_md5 = fetch(files["ata_read"], ["s", "ns", "lba", "size"])
    w, w_md5 = fetch(files["ata_write"], ["s", "ns", "lba", "size", "ent", "ent2"])
    audit = dict(n_read=len(r), n_write=len(w), read_md5=r_md5, write_md5=w_md5)
    for tag, d in (("read", r), ("write", w)):
        v = d.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        audit[tag + "_nan"] = int(np.isnan(v).sum()); audit[tag + "_inf"] = int(np.isinf(v).sum())
        audit[tag + "_dup_rows"] = int(d.duplicated().sum())
    r = r.apply(pd.to_numeric, errors="coerce").dropna()
    w = w.apply(pd.to_numeric, errors="coerce").dropna()
    for d in (r, w):
        d["t"] = d["s"] + d["ns"] * 1e-9
    t0 = min(r["t"].min() if len(r) else np.inf, w["t"].min() if len(w) else np.inf)
    for d in (r, w):
        d["win"] = ((d["t"] - t0) // WIN).astype("int64")
    w = w.sort_values("t", kind="stable"); r = r.sort_values("t", kind="stable")
    # a write is an overwrite if the same start sector was read earlier in this run (causal)
    first_read = r.groupby("lba")["t"].min()
    w["over"] = (w["lba"].map(first_read) < w["t"]).astype(float)
    w["high"] = (w["ent"] > 0.875).astype(float)
    # sequential = within 8 sectors of the previous write in TIME order, same window
    step = (w["lba"] - w["lba"].shift()).abs()
    w["seq"] = ((step <= 8) & (w["win"] == w["win"].shift())).astype(float)
    wg = w.groupby("win").agg(write_ops=("lba", "size"), write_bytes=("size", "sum"),
        write_size_mean=("size", "mean"), entropy_mean=("ent", "mean"), entropy_max=("ent", "max"),
        entropy_std=("ent", "std"), high_entropy_share=("high", "mean"), entropy2_mean=("ent2", "mean"),
        lba_std=("lba", "std"), lba_mean=("lba", "mean"), lba_seq_share=("seq", "mean"),
        overwrite_share=("over", "mean"), t_first_w=("t", "min"))
    rg = r.groupby("win").agg(read_ops=("lba", "size"), read_bytes=("size", "sum"), t_first_r=("t", "min"))
    f = wg.join(rg, how="outer").sort_index()
    for c in ("write_ops", "read_ops", "write_bytes", "read_bytes"):
        f[c] = f[c].fillna(0)
    one = f["write_ops"] == 1
    f.loc[one, ["entropy_std", "lba_std"]] = 0.0
    f["write_bytes_per_s"] = f.pop("write_bytes") / WIN
    f["read_bytes_per_s"] = f.pop("read_bytes") / WIN
    with np.errstate(divide="ignore", invalid="ignore"):
        f["read_write_ratio"] = f["read_ops"].to_numpy() / f["write_ops"].to_numpy()  # inf when no writes
    f["t_unix"] = f[["t_first_w", "t_first_r"]].min(axis=1)
    f = f.drop(columns=["t_first_w", "t_first_r"]).rename_axis("window_idx").reset_index()
    parts = run_dir.split("/")            # dataset/<part>/<disk>/<folder>/.../<run>
    f["part"], f["disk"], f["folder"], f["run_id"] = parts[1], parts[2], parts[3], "/".join(parts[1:])
    f["family"] = parts[3].split("-")[0]
    f["run_start"] = t0
    key = hashlib.md5(run_dir.encode()).hexdigest()
    f.to_pickle(f"{OUT}/{key}.pkl")
    audit["run_id"] = "/".join(parts[1:])
    json.dump(audit, open(f"{OUT}/{key}.json", "w"))

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    listing = open(sys.argv[1], errors="replace").read().split("\n")
    runs = list_runs(listing)
    todo = [(d, f) for d, f in sorted(runs.items())
            if not os.path.exists(f"{OUT}/{hashlib.md5(d.encode()).hexdigest()}.json")]
    print("runs:", len(runs), "todo:", len(todo), flush=True)
    os.makedirs(RAW, exist_ok=True)
    start, budget = time.time(), float(os.environ.get("BUDGET", 1e9))
    pool = ThreadPoolExecutor(int(os.environ.get("WORKERS", 8)))
    queue, i = [], 0
    while (queue or i < len(todo)) and time.time() - start < budget:
        while i < len(todo) and len(queue) < 16:          # bounded look-ahead keeps disk use small
            d, f = todo[i]; i += 1
            queue.append((d, f, [pool.submit(download, p) for p in f.values()]))
        d, f, futures = queue.pop(0)
        try:
            for x in futures: x.result()
            process(d, f)
            for p in f.values(): os.remove(local(p))
        except Exception as e:
            print("ERR", d, type(e).__name__, e, flush=True)
    pool.shutdown(wait=False, cancel_futures=True)
    print("done files:", len([x for x in os.listdir(OUT) if x.endswith(".json")]), "sec", round(time.time() - start), flush=True)
    os._exit(0)
