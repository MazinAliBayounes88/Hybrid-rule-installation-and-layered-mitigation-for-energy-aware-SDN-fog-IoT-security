"""
p2_ckpt.py -- crash-safe checkpointing for the Paper-2 notebook.

Every artefact is written to a temporary file in the SAME folder and then renamed (os.replace is atomic on POSIX), so a Colab disconnect in the
middle of a write can never leave a half-written file that later looks like a finished one.  A small JSON ledger records which keys are done;
`stage(key, fn)` = "load the result if the key is done, otherwise run fn(), save, mark done".
"""
import json
import os
import time
import traceback

import numpy as np
import pandas as pd


def _atomic_write(path, writer, mode="wb"):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, mode) as f:
        writer(f)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


class _Enc(json.JSONEncoder):
    def default(self, o):                                   # noqa: D401
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set, tuple)):
            return list(o)
        return str(o)


def json_save(obj, path):
    _atomic_write(path, lambda f: f.write(json.dumps(obj, indent=1, cls=_Enc).encode()))
    return path


def json_load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def have_pyarrow():
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:                                       # noqa: BLE001
        return False


def df_save(df, path_noext):
    """Parquet when pyarrow exists, else gzip CSV. Returns the written path."""
    if have_pyarrow():
        p = path_noext + ".parquet"
        _atomic_write(p, lambda f: df.to_parquet(f, index=False))
    else:
        p = path_noext + ".csv.gz"
        _atomic_write(p, lambda f: df.to_csv(f, index=False, compression="gzip"))
    return p


def df_exists(path_noext):
    return os.path.exists(path_noext + ".parquet") or os.path.exists(path_noext + ".csv.gz")


def df_load(path_noext):
    for ext, rd in ((".parquet", pd.read_parquet), (".csv.gz", pd.read_csv)):
        if os.path.exists(path_noext + ext):
            try:
                return rd(path_noext + ext)
            except Exception:                               # noqa: BLE001  (corrupt file -> treat as missing)
                os.remove(path_noext + ext)
    return None


class Ledger:
    """Key -> metadata store on Drive. Cheap to read, atomic to write. Only the main process writes."""

    def __init__(self, root, name="ledger.json", log_name="run_log.txt"):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.path = os.path.join(root, name)
        self.log_path = os.path.join(root, log_name)
        self.d = json_load(self.path, {}) or {}

    # -- bookkeeping
    def done(self, key):
        return key in self.d and self.d[key].get("ok", False)

    def get(self, key, default=None):
        return self.d.get(key, default)

    def mark(self, key, ok=True, **meta):
        self.d[key] = dict(ok=ok, t=time.strftime("%Y-%m-%d %H:%M:%S"), **meta)
        json_save(self.d, self.path)

    def forget(self, prefix):
        for k in [k for k in self.d if k.startswith(prefix)]:
            del self.d[k]
        json_save(self.d, self.path)

    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line)
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    # -- the stage pattern
    def stage(self, key, fn, *, loader=None, saver=None, force=False):
        """Run `fn()` once. If `key` is done and a `loader` is given, return loader(); else just skip (returns None).
        `saver(result)` must persist the result on Drive BEFORE the key is marked done."""
        if self.done(key) and not force:
            self.log(f"[skip] {key} (done {self.d[key].get('t')})")
            return loader() if loader else None
        t0 = time.time()
        self.log(f"[run ] {key}")
        try:
            res = fn()
        except Exception as e:                              # noqa: BLE001
            self.mark(key, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            self.log(f"[FAIL] {key}: {type(e).__name__}: {str(e)[:300]}")
            traceback.print_exc()
            raise
        if saver:
            saver(res)
        self.mark(key, ok=True, seconds=round(time.time() - t0, 1))
        self.log(f"[done] {key} in {time.time() - t0:.1f}s")
        return res

    def status_table(self):
        rows = [dict(key=k, ok=v.get("ok"), when=v.get("t"), seconds=v.get("seconds"), note=v.get("error") or v.get("note", ""))
                for k, v in sorted(self.d.items())]
        return pd.DataFrame(rows)
