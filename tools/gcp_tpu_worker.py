#!/usr/bin/env python3
"""
Standalone GCP Spot TPU v5e (v5litepod-1) Async AlphaStar League Worker Orchestrator.

Uses Google Cloud Storage (`gs://`) over resumable HTTPS for all heavy payloads & checkpoint sync,
reserving SSH strictly for lightweight control commands. Strictly deletes any provisioned TPU VM
BEFORE pulling final artifacts back locally, verifying `matching_nodes=0` on exit.
"""
import argparse
import base64
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
STOP_REQUESTED = False
SSH_PROXY = ""

DEFAULT_ZONES = [
    "us-east1-c",
    "us-east1-d",
    "europe-west4-b",
    "europe-west4-a",
    "europe-west1-b",
    "europe-west1-c",
    "us-central1-a",
    "us-south1-a",
    "us-west4-a",
    "us-west4-b",
    "us-west1-c",
    "us-east5-a",
    "us-east5-b",
]


def _signal_handler(signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"\n[gcp-tpu] Caught signal {signum}; draining checkpoint & deleting TPU VM...", flush=True)


def find_gcloud_bin() -> str:
    found = shutil.which("gcloud.cmd") or shutil.which("gcloud")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    cand = Path(local_app) / "Google" / "Cloud SDK" / "google-cloud-sdk" / "bin" / "gcloud.cmd"
    if cand.exists():
        return str(cand)
    raise FileNotFoundError("Could not locate gcloud.cmd in PATH or %LOCALAPPDATA%\\Google\\Cloud SDK")


def find_ssh_key(raw_path: str) -> Tuple[Path, Path]:
    priv = Path(os.path.expandvars(raw_path)).expanduser()
    pub = Path(str(priv) + ".pub")
    if not priv.exists() or not pub.exists():
        raise FileNotFoundError(f"Missing SSH keypair: priv={priv} ({priv.exists()}), pub={pub} ({pub.exists()})")
    return priv, pub


def run_local(cmd: List[str], timeout: float = 120.0, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=15.0, check=False,
            )
        else:
            proc.kill()
        try:
            proc.communicate(timeout=5.0)
        except Exception:
            pass
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ssh_base_args(ssh_key: Path) -> List[str]:
    args = [
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=NUL",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=25",
        "-o", "TCPKeepAlive=yes",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=4",
        "-i", str(ssh_key),
    ]
    if SSH_PROXY:
        proxy_script = (TOOLS_DIR / "ssh_http_proxy.py").as_posix()
        py_exe = Path(sys.executable).as_posix()
        args += ["-o", f'ProxyCommand="{py_exe}" "{proxy_script}" {SSH_PROXY} %h %p']
    return args


def ssh_run(user: str, ip: str, ssh_key: Path, cmd_str: str, timeout: float = 90.0) -> subprocess.CompletedProcess:
    eff_timeout = max(60.0, timeout)
    last_cp = None
    for attempt in range(3):
        try:
            cp = run_local(["ssh", *ssh_base_args(ssh_key), f"{user}@{ip}", cmd_str], timeout=eff_timeout)
            last_cp = cp
            err_l = ((cp.stderr or "") + " " + (cp.stdout or "")).lower()
            transient = (cp.returncode == 255) and any(k in err_l for k in ("timed out", "connection reset", "closed by", "banner exchange"))
            if cp.returncode == 0 or not transient or attempt == 2:
                return cp
        except subprocess.TimeoutExpired as e:
            last_cp = subprocess.CompletedProcess(["ssh"], 255, "", f"timeout after {eff_timeout:.0f}s: {e}")
            if attempt == 2:
                return last_cp
        time.sleep(2.0 * (attempt + 1))
    return last_cp


def ensure_gcs_bucket(gcloud: str, project: str, bucket: str, location: str):
    chk = run_local([
        gcloud, "storage", "buckets", "list", f"gs://{bucket}",
        f"--project={project}", "--limit=1", "--format=json(name)", "--quiet",
    ], timeout=45.0)
    if chk.returncode == 0:
        try:
            if json.loads(chk.stdout or "[]"):
                print(f"[gcs] Bucket ready: gs://{bucket}", flush=True)
                return
        except Exception:
            pass

    print(f"[gcs] Creating bucket gs://{bucket} (location={location})...", flush=True)
    cr = run_local([
        gcloud, "storage", "buckets", "create", f"gs://{bucket}",
        f"--project={project}", f"--location={location}",
        "--uniform-bucket-level-access", "--public-access-prevention",
        "--soft-delete-duration=0", "--quiet",
    ], timeout=60.0)
    if cr.returncode != 0:
        msg = ((cr.stderr or "") + " " + (cr.stdout or "")).strip()
        if "already exists" not in msg.lower() and "409" not in msg:
            raise RuntimeError(f"Failed creating bucket gs://{bucket}: {msg}")
    print(f"[gcs] Bucket ready: gs://{bucket}", flush=True)


def gcs_exists(gcloud: str, project: str, gs_uri: str) -> bool:
    try:
        cp = run_local([gcloud, "storage", "ls", gs_uri, f"--project={project}", "--quiet"], timeout=30.0)
        return cp.returncode == 0
    except Exception:
        return False


def gcs_list_uris(gcloud: str, project: str, gs_pattern: str) -> List[str]:
    try:
        cp = run_local([gcloud, "storage", "ls", gs_pattern, f"--project={project}", "--quiet"], timeout=30.0)
        if cp.returncode != 0:
            return []
        return [ln.strip() for ln in (cp.stdout or "").splitlines() if ln.strip().startswith("gs://")]
    except Exception:
        return []


def gcs_upload(gcloud: str, project: str, local_file: Path, gs_uri: str, timeout: float = 1200.0):
    t0 = time.monotonic()
    up_env = os.environ.copy()
    up_env.setdefault("CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED", "True")
    up_env.setdefault("CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_THRESHOLD", "4M")
    up_env.setdefault("CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_COMPONENT_SIZE", "8M")
    up_env.setdefault("CLOUDSDK_STORAGE_PROCESS_COUNT", "4")
    up_env.setdefault("CLOUDSDK_STORAGE_THREAD_COUNT", "4")
    cp = run_local([gcloud, "storage", "cp", str(local_file), gs_uri, f"--project={project}", "--quiet"], timeout=timeout, env=up_env)
    if cp.returncode != 0:
        raise RuntimeError(f"gcloud storage cp failed ({local_file.name} -> {gs_uri}): {(cp.stderr or cp.stdout).strip()}")
    mb = local_file.stat().st_size / 1e6
    print(f"  [gcs ->] {local_file.name} ({mb:.2f} MB in {time.monotonic() - t0:.1f}s) -> {gs_uri}", flush=True)


def gcs_download(gcloud: str, project: str, gs_uri: str, local_file: Path, timeout: float = 600.0) -> bool:
    local_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_local = local_file.with_name(local_file.name + ".dl_tmp")
    ok = False
    try:
        tmp_local.unlink(missing_ok=True)
        dl_env = os.environ.copy()
        dl_env.setdefault("CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_THRESHOLD", "1M")
        dl_env.setdefault("CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_MAX_COMPONENTS", "8")
        dl_env.setdefault("CLOUDSDK_STORAGE_PROCESS_COUNT", "4")
        dl_env.setdefault("CLOUDSDK_STORAGE_THREAD_COUNT", "4")
        cp = run_local([gcloud, "storage", "cp", gs_uri, str(tmp_local), f"--project={project}", "--quiet"], timeout=timeout, env=dl_env)
        if cp.returncode == 0 and tmp_local.exists() and tmp_local.stat().st_size > 0:
            for _att in range(5):
                try:
                    os.replace(tmp_local, local_file)
                    ok = True
                    break
                except PermissionError:
                    if _att == 4:
                        print(f"  [gcs <- WARN] PermissionError replacing {local_file} after 5 retries; skipping update", flush=True)
                    else:
                        time.sleep(0.5 * (_att + 1))
    except subprocess.TimeoutExpired:
        print(f"  [gcs <- TIMEOUT] {gs_uri} after {timeout:.0f}s", flush=True)
    finally:
        tmp_local.unlink(missing_ok=True)
    if ok:
        print(f"  [gcs <-] {gs_uri} -> {local_file} ({local_file.stat().st_size / 1024:.1f} KB)", flush=True)
    return ok


def atomic_copy_to_pool(src: Path, pool_dst: Path) -> bool:
    """Atomic copy with retries against concurrent pool readers."""
    if not src.exists() or src.stat().st_size == 0:
        return False
    pool_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = pool_dst.with_name(f"{pool_dst.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp)
        for attempt in range(5):
            try:
                os.replace(tmp, pool_dst)
                return True
            except PermissionError as e:
                if attempt == 4:
                    print(f"  [pool WARN] Could not replace {pool_dst.name} after 5 retries ({e}); will retry next sync", flush=True)
                    return False
                time.sleep(0.5 * (attempt + 1))
    except OSError as e:
        print(f"  [pool WARN] atomic_copy_to_pool({pool_dst.name}) failed: {e}", flush=True)
        return False
    finally:
        tmp.unlink(missing_ok=True)
    return False


def resolve_init_ckpt(repo: Path, raw_ckpt: str, allow_missing: bool = False) -> Optional[Path]:
    val = (raw_ckpt or "").strip()
    if not val or val.lower() == "none":
        return None
    p = Path(val)
    if p.exists() and p.is_file() and p.stat().st_size > 0:
        return p
    cand = repo / "checkpoints" / p.name
    if cand.exists() and cand.is_file() and cand.stat().st_size > 0:
        return cand
    if allow_missing:
        return None
    raise FileNotFoundError(f"Init checkpoint not found: {val} (checked {cand})")


def build_code_tarball(repo: Path, out_tar: Path) -> float:
    """Package lightweight code & metadata (~4-6 MB), excluding heavy static binaries/weights."""
    include_dirs = ["ygoenv", "ygoai", "tools", "scripts", "assets", "tests"]
    skip_dir_names = {
        "__pycache__", ".git", ".xmake",
        "runs_p2", "runs_p3", "runs_p4", "runs_p45", "runs_s2",
        "deck_md_rand_test", "deck_md_rand_train",
        "deck_md_2026_rand_test", "datasets",
        "replay", "checkpoints",
    }
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz", compresslevel=1) as tf:
        for top_file in ("pyproject.toml", "setup.py", "Makefile", "xmake.lua"):
            fp = repo / top_file
            if fp.exists():
                tf.add(fp, arcname=top_file)

        for dname in include_dirs:
            dpath = repo / dname
            if not dpath.exists():
                continue
            for root, dirs, files in os.walk(dpath):
                rpath = Path(root)
                dirs[:] = [dn for dn in dirs if dn not in skip_dir_names and not os.path.islink(rpath / dn)]
                for fn in files:
                    fpath = rpath / fn
                    if os.path.islink(fpath) or fn == "script" or fn.endswith(".bak"):
                        continue
                    rel = fpath.relative_to(repo).as_posix()
                    if rel in (
                        "assets/locale/zh/cards.cdb",
                        "assets/embeddings/md_card_priors_256.npz",
                        "assets/embeddings/md_card_priors_bge_256.npz",
                        "assets/ygopro_scripts.tar.gz",
                    ):
                        continue
                    if fn.endswith((".so", ".o", ".a", ".pyc", ".log", ".jsonl", ".npz")):
                        continue
                    tf.add(fpath, arcname=rel)

    return out_tar.stat().st_size / (1024 * 1024)


def _read_last_jsonl_step(p: Path) -> int:
    if not p.exists() or p.stat().st_size == 0:
        return 0
    last_step = 0
    try:
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
                if "global_step" in rec:
                    last_step = max(last_step, int(rec["global_step"]))
            except Exception:
                continue
    except Exception:
        pass
    return last_step


def _read_jsonl_step_span(p: Path, save_interval: int = 0) -> Tuple[int, int]:
    """Return (inferred_start_step, last_step) for a wave JSONL log.
    When save_interval > 0, last_step snaps to the largest logged update divisible by save_interval
    (matching the last persisted .flax_state on interrupted runs) if any such update exists.
    """
    if not p.exists() or p.stat().st_size == 0:
        return 0, 0
    pts: List[Tuple[int, int]] = []
    last_step = 0
    last_saved_step = 0
    try:
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if "global_step" in rec:
                gs = int(rec["global_step"])
                last_step = max(last_step, gs)
                if "update" in rec:
                    u = int(rec["update"])
                    pts.append((u, gs))
                    if save_interval > 0 and u > 0 and (u % save_interval == 0):
                        last_saved_step = max(last_saved_step, gs)
    except Exception:
        pass
    if len(pts) >= 2 and pts[-1][0] != pts[0][0]:
        u1, s1 = pts[0]
        u2, s2 = pts[-1]
        bs = (s2 - s1) // max(1, u2 - u1)
        inferred_start = max(0, s1 - u1 * bs)
    else:
        inferred_start = 0
    if save_interval > 0:
        eff_last = last_saved_step if last_saved_step > 0 else inferred_start
    else:
        eff_last = last_step
    return inferred_start, eff_last


def preflight_stage_gcs(
    gcloud: str, project: str, bucket: str, repo: Path, pool_dir: Path,
    code_tar: Path, init_ckpt: Optional[Path], run_name: str, push_cache: Dict[str, str],
    init_state: Optional[Path] = None,
    skip_existing_pool: bool = False,
    gcs_pool_subdir: str = "fleet_pool",
    reuse_gcs_code: bool = False,
) -> Dict[str, Optional[str]]:
    """Upload cached static assets, per-run code tarball, and current fleet_pool BEFORE provisioning TPU ($0 cost)."""
    base = f"gs://{bucket}"
    code_uri = f"{base}/code/{run_name}/ygo_code.tar.gz"
    if reuse_gcs_code and gcs_exists(gcloud, project, code_uri):
        print(f"  [gcs cache hit] {code_uri} (--reuse-gcs-code, 0 bytes uploaded)", flush=True)
    else:
        gcs_upload(gcloud, project, code_tar, code_uri, timeout=300.0)

    wsl_so_p = repo / "ygoenv" / "ygoenv" / "ygopro" / "ygopro_ygoenv.so"
    wsl_so_sha = sha256_file(wsl_so_p)[:10] if wsl_so_p.exists() else "none"
    static_map = [
        ("ygopro_scripts", repo / ".colab_so_cache" / "ygopro_scripts.tar.gz", f"{base}/static/ygopro_scripts.tar.gz"),
        ("priors_npz", repo / "assets" / "embeddings" / "md_card_priors_bge_256.npz", f"{base}/static/md_card_priors_bge_256.npz"),
        ("wsl_so", wsl_so_p, f"{base}/static/wsl_ygopro_ygoenv_{wsl_so_sha}.so"),
    ]
    staged: Dict[str, Optional[str]] = {"code": code_uri, "init_ckpt": None, "init_state": None}
    for key, lp, uri in static_map:
        if lp.exists() and lp.stat().st_size > 0:
            if not gcs_exists(gcloud, project, uri):
                gcs_upload(gcloud, project, lp, uri, timeout=600.0)
            else:
                print(f"  [gcs cache hit] {uri}", flush=True)
            staged[key] = uri
        else:
            staged[key] = None

    if init_ckpt is not None and init_ckpt.exists():
        ck_sha = sha256_file(init_ckpt)[:10]
        ck_uri = f"{base}/init/{init_ckpt.stem}_{ck_sha}{init_ckpt.suffix}"
        if not gcs_exists(gcloud, project, ck_uri):
            with tempfile.TemporaryDirectory(prefix="ygo_ckpt_snap_") as td:
                snap = Path(td) / init_ckpt.name
                shutil.copy2(init_ckpt, snap)
                gcs_upload(gcloud, project, snap, ck_uri, timeout=1500.0)
        else:
            print(f"  [gcs cache hit] {ck_uri}", flush=True)
        staged["init_ckpt"] = ck_uri
        meta_local = init_ckpt.parent / f"{init_ckpt.stem}_meta.json"
        if meta_local.exists():
            meta_sha = sha256_file(meta_local)[:10]
            meta_uri = f"{base}/init/{init_ckpt.stem}_meta_{meta_sha}.json"
            if not gcs_exists(gcloud, project, meta_uri):
                gcs_upload(gcloud, project, meta_local, meta_uri, timeout=120.0)
            staged["init_meta"] = meta_uri

    if init_state is not None and init_state.exists():
        st_sha = sha256_file(init_state)[:10]
        st_uri = f"{base}/init/{init_state.stem}_{st_sha}{init_state.suffix}"
        if not gcs_exists(gcloud, project, st_uri):
            with tempfile.TemporaryDirectory(prefix="ygo_state_snap_") as td:
                snap = Path(td) / init_state.name
                shutil.copy2(init_state, snap)
                gcs_upload(gcloud, project, snap, st_uri, timeout=600.0)
        else:
            print(f"  [gcs cache hit] {st_uri}", flush=True)
        staged["init_state"] = st_uri

    gcp_cache = repo / ".gcp_tpu_so_cache"
    if gcp_cache.exists():
        for so_f in sorted(gcp_cache.glob("*.so")):
            so_uri = f"{base}/so_cache/{so_f.name}"
            if not gcs_exists(gcloud, project, so_uri):
                gcs_upload(gcloud, project, so_f, so_uri, timeout=180.0)

    push_pool_to_gcs(gcloud, project, bucket, pool_dir, run_name, push_cache, skip_existing=skip_existing_pool, gcs_pool_subdir=gcs_pool_subdir)
    return staged


def load_push_cache(run_name: str) -> Dict[str, str]:
    p = TOOLS_DIR / f".gcs_push_cache_{run_name}.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_push_cache(run_name: str, push_cache: Dict[str, str]):
    p = TOOLS_DIR / f".gcs_push_cache_{run_name}.json"
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(push_cache, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def push_pool_to_gcs(
    gcloud: str, project: str, bucket: str, pool_dir: Path, run_name: str,
    push_cache: Dict[str, str], skip_existing: bool = False,
    gcs_pool_subdir: str = "fleet_pool", max_uploads: int = 0,
) -> int:
    pushed = 0
    dirty = False
    if not pool_dir.exists():
        return 0
    # Query remote pool sizes once so already-uploaded peers (e.g. from prior wave) are cached without re-uploading 270MB!
    remote_sizes: Dict[str, int] = {}
    try:
        cp_ls = run_local(
            [gcloud, "storage", "ls", "-l", f"gs://{bucket}/{gcs_pool_subdir}/", f"--project={project}", "--quiet"],
            timeout=45.0,
        )
        if cp_ls.returncode == 0:
            for ln in (cp_ls.stdout or "").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 3 and parts[0].isdigit() and parts[-1].startswith("gs://"):
                    remote_sizes[parts[-1].rsplit("/", 1)[-1]] = int(parts[0])
    except Exception:
        pass
    for pf in sorted(pool_dir.glob("*.actor_lite")):
        if not pf.is_file() or pf.stat().st_size <= 0:
            continue
        is_self_snap = (
            pf.stem == run_name
            or pf.stem == f"{run_name}_matured"
            or pf.stem.startswith(f"{run_name}_step")
            or pf.stem.startswith(f"{run_name}_upd")
        )
        if is_self_snap or pf.stem.startswith("smoke_") or pf.stem.startswith("s2_smoke_"):
            continue
        digest = sha256_file(pf)
        cache_key = f"{bucket}/{gcs_pool_subdir}/{pf.name}"
        uri = f"gs://{bucket}/{gcs_pool_subdir}/{pf.name}"
        if skip_existing and (pf.name in remote_sizes or gcs_exists(gcloud, project, uri)):
            print(f"  [gcs pool hit] {uri}", flush=True)
            continue
        if push_cache.get(cache_key) == digest:
            if pf.name in remote_sizes or gcs_exists(gcloud, project, uri):
                print(f"  [gcs cache hit] {uri}", flush=True)
                continue
        # Reuse immutable historical peer already in GCS with matching size unless touched in last 30 min
        age_sec = max(0.0, time.time() - pf.stat().st_mtime)
        is_active_peer = (age_sec < 1800.0) or (pf.stem == f"{run_name}")
        if (cache_key not in push_cache) and (not is_active_peer) and remote_sizes.get(pf.name) == pf.stat().st_size:
            push_cache[cache_key] = digest
            dirty = True
            print(f"  [gcs historical hit] {uri}", flush=True)
            continue
        if max_uploads > 0 and pushed >= max_uploads:
            continue
        try:
            with tempfile.TemporaryDirectory(prefix="ygo_pool_snap_") as td:
                snap = Path(td) / pf.name
                shutil.copy2(pf, snap)
                gcs_upload(gcloud, project, snap, uri, timeout=900.0)
            push_cache[cache_key] = digest
            pushed += 1
            dirty = True
        except Exception as e:
            print(f"  [gcs -> fleet_pool] Warning pushing {pf.name}: {e}", flush=True)
    if dirty:
        save_push_cache(run_name, push_cache)
    return pushed


def push_search_shards_to_gcs(
    gcloud: str, project: str, bucket: str, search_dir: Path, run_name: str,
    push_cache: Dict[str, str], gcs_search_subdir: str, max_uploads: int = 2,
    prefix: str = "", min_quiet_sec: float = 180.0,
) -> int:
    if not gcs_search_subdir.strip() or not search_dir.exists():
        return 0
    subdir = gcs_search_subdir.strip()
    # Query remote shard sizes once so immutable shards already in GCS are NEVER re-uploaded across waves/runs
    remote_sizes: Dict[str, int] = {}
    try:
        ls_cp = run_local([
            gcloud, "storage", "ls", "-l", f"gs://{bucket}/{subdir}/*.npz",
            f"--project={project}", "--quiet",
        ], timeout=45.0)
        if ls_cp.returncode == 0:
            for ln in (ls_cp.stdout or "").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 3 and parts[0].isdigit() and parts[2].startswith("gs://"):
                    remote_sizes[parts[2].rsplit("/", 1)[-1]] = int(parts[0])
    except Exception:
        pass
    pushed = 0
    dirty = False
    now_t = time.time()
    pfxs = [x.strip() for x in prefix.split(",") if x.strip()]
    for sf in sorted(search_dir.glob("*.npz"), key=lambda x: x.stat().st_mtime, reverse=True):
        if ".tmp" in sf.name or sf.name.startswith("_wip_") or not sf.is_file() or sf.stat().st_size <= 0:
            continue
        if pfxs and not any(sf.name.startswith(x) for x in pfxs):
            continue
        st = sf.stat()
        cache_key = f"search/{bucket}/{subdir}/{sf.name}"
        digest = f"{st.st_size}:{int(st.st_mtime)}"
        if push_cache.get(cache_key) == digest:
            continue
        if remote_sizes.get(sf.name) == st.st_size:
            push_cache[cache_key] = digest
            dirty = True
            print(f"  [gcs search hit] gs://{bucket}/{subdir}/{sf.name} ({st.st_size/1e6:.2f} MB, 0 proxy bytes)", flush=True)
            continue
        if min_quiet_sec > 0.0 and (now_t - st.st_mtime) < min_quiet_sec:
            print(f"  [gcs search skip-active] {sf.name} modified {now_t - st.st_mtime:.0f}s ago (<{min_quiet_sec:.0f}s); waiting until complete to save proxy traffic", flush=True)
            continue
        if max_uploads > 0 and pushed >= max_uploads:
            continue
        uri = f"gs://{bucket}/{subdir}/{sf.name}"
        try:
            gcs_upload(gcloud, project, sf, uri, timeout=600.0)
            push_cache[cache_key] = digest
            pushed += 1
            dirty = True
        except Exception as e:
            print(f"  [gcs -> search_shards] Warning pushing {sf.name}: {e}", flush=True)
    if dirty:
        save_push_cache(run_name, push_cache)
    return pushed


def delete_tpu_and_verify(gcloud: str, project: str, zone: str, tpu_name: str) -> bool:
    """Guaranteed Spot TPU VM deletion + list verification. Returns True only if deletion is confirmed."""
    deleted_ok = False
    for attempt in range(3):
        try:
            cp = run_local([
                gcloud, "compute", "tpus", "tpu-vm", "delete", tpu_name,
                f"--zone={zone}", f"--project={project}", "--async", "--quiet",
            ], timeout=60.0)
            msg = ((cp.stdout or "") + " " + (cp.stderr or "")).strip()
            if cp.returncode == 0 or "not found" in msg.lower() or "404" in msg.lower():
                deleted_ok = True
                break
            print(f"[gcp-tpu] Delete attempt {attempt + 1}/3 warning: {msg}", flush=True)
        except Exception as e:
            print(f"[gcp-tpu] Delete attempt {attempt + 1}/3 exception: {e}", flush=True)
        time.sleep(3.0)

    try:
        chk = run_local([
            gcloud, "compute", "tpus", "tpu-vm", "list",
            f"--zone={zone}", f"--project={project}", "--limit=20", "--format=json(name,state)", "--quiet",
        ], timeout=45.0)
        if chk.returncode == 0:
            items = json.loads(chk.stdout or "[]")
            still = [it for it in items if str(it.get("name", "")).endswith(f"/{tpu_name}") or it.get("name") == tpu_name]
            print(f"[gcp-tpu] VERIFIED tpu-vm list ({zone}): matching_nodes={len(still)} deleted_ok={deleted_ok}", flush=True)
            return deleted_ok or (len(still) == 0)
    except Exception as e:
        print(f"[gcp-tpu] Warning verifying tpu-vm list: {e}", flush=True)
    return deleted_ok


def list_zone_tpus(gcloud: str, project: str, zone: str) -> List[Dict]:
    cp = run_local([
        gcloud, "compute", "tpus", "tpu-vm", "list",
        f"--zone={zone}", f"--project={project}", "--limit=20",
        "--format=json(name,state,acceleratorType)", "--quiet",
    ], timeout=45.0)
    if cp.returncode != 0:
        raise RuntimeError(f"tpu-vm list failed: {(cp.stderr or cp.stdout).strip()}")
    return json.loads(cp.stdout or "[]")


def describe_tpu(gcloud: str, project: str, zone: str, tpu_name: str) -> Optional[Dict]:
    try:
        cp = run_local([
            gcloud, "compute", "tpus", "tpu-vm", "describe", tpu_name,
            f"--zone={zone}", f"--project={project}",
            "--format=json(name,state,networkEndpoints)", "--quiet",
        ], timeout=45.0)
    except subprocess.TimeoutExpired:
        return {"state": "DESCRIBE_TIMEOUT"}
    if cp.returncode != 0:
        err_l = ((cp.stderr or "") + " " + (cp.stdout or "")).lower()
        if any(k in err_l for k in ("ssl", "eof", "oauth2", "timed out", "connection", "proxy", "503", "502", "429")):
            return {"state": "DESCRIBE_TIMEOUT"}
        return None
    try:
        return json.loads(cp.stdout or "{}")
    except Exception:
        return None


def provision_spot_tpu(
    gcloud: str, project: str, zones: List[str], accel: str, version: str,
    spot: bool, meta_file: Path, ssh_user: str, ssh_key: Path, prefix: str,
    active_tracker: List[Tuple[str, str]],
) -> Tuple[str, str, str]:
    """Probe zones cleanly until 1 Spot TPU v5e VM reaches READY and accepts SSH."""
    for zone in zones:
        if STOP_REQUESTED:
            break
        ts = int(time.time()) % 100000
        name = f"{prefix}-{zone.replace('-', '')[-4:]}-{ts}"
        print(f"[gcp-tpu] Probing {accel} ({'spot' if spot else 'ondemand'}) in {zone} as {name}...", flush=True)
        cmd = [
            gcloud, "compute", "tpus", "tpu-vm", "create", name,
            f"--zone={zone}", f"--project={project}",
            f"--accelerator-type={accel}", f"--version={version}",
            "--scopes=https://www.googleapis.com/auth/cloud-platform",
            f"--metadata-from-file=ssh-keys={meta_file}",
            "--quiet",
        ]
        if spot:
            cmd.append("--spot")
        active_tracker[:] = [(name, zone)]
        try:
            cp = run_local(cmd, timeout=300.0)
        except subprocess.TimeoutExpired:
            print(f"[gcp-tpu] Create timed out in {zone}; deleting candidate {name}...", flush=True)
            delete_tpu_and_verify(gcloud, project, zone, name)
            active_tracker.clear()
            continue

        if cp.returncode != 0:
            err = ((cp.stderr or "") + " " + (cp.stdout or "")).strip()
            err_lines = [ln.strip() for ln in err.splitlines() if ln.strip() and ln.strip() not in ("{", "}", "[", "]", "},")]
            prio = [ln for ln in err_lines if any(k in ln for k in ("ERROR", "Quota", '"code":', '"message":'))]
            sel = prio[-2:] if prio else err_lines[-2:]
            brief_err = " | ".join(sel) if sel else f"rc={cp.returncode}"
            print(f"[gcp-tpu] Zone {zone} unavailable: {brief_err[:240]}", flush=True)
            if describe_tpu(gcloud, project, zone, name) is not None:
                delete_tpu_and_verify(gcloud, project, zone, name)
            active_tracker.clear()
            continue

        ext_ip = None
        for _ in range(24):
            info = describe_tpu(gcloud, project, zone, name)
            if info and info.get("state") == "READY":
                eps = info.get("networkEndpoints") or []
                if eps:
                    ext_ip = (eps[0].get("accessConfig") or {}).get("externalIp")
                if ext_ip:
                    break
            time.sleep(5.0)

        if not ext_ip:
            print(f"[gcp-tpu] {name} created in {zone} but failed to report READY externalIp; deleting.", flush=True)
            delete_tpu_and_verify(gcloud, project, zone, name)
            active_tracker.clear()
            continue

        print(f"[gcp-tpu] READY in {zone}: {name} @ {ext_ip}. Waiting for SSH...", flush=True)
        ssh_ok = False
        for _ in range(12):
            chk = ssh_run(ssh_user, ext_ip, ssh_key, "echo SSH_OK", timeout=60.0)
            if chk.returncode == 0 and "SSH_OK" in (chk.stdout or ""):
                ssh_ok = True
                break
            st_chk = describe_tpu(gcloud, project, zone, name)
            if st_chk and st_chk.get("state") in ("PREEMPTED", "TERMINATED", "STOPPED", "DELETING"):
                print(f"[gcp-tpu] {name} changed to {st_chk.get('state')} during SSH wait; aborting wait early.", flush=True)
                break
            time.sleep(5.0)

        if not ssh_ok:
            print(f"[gcp-tpu] SSH handshake failed for {name}@{ext_ip}; deleting cleanly.", flush=True)
            delete_tpu_and_verify(gcloud, project, zone, name)
            active_tracker.clear()
            continue

        print(f"[gcp-tpu] SSH handshake verified on {name} ({zone}, {ext_ip})!", flush=True)
        return name, zone, ext_ip

    raise RuntimeError(f"Unable to provision {accel} across zones {zones}")


def build_league_cli_args(
    args,
    run_name: str,
    ckpt_name: Optional[str],
    total_timesteps: Optional[int] = None,
    has_resume_state: bool = False,
) -> List[str]:
    eff_steps = int(total_timesteps if total_timesteps is not None else args.total_timesteps)
    role = args.role
    if role == "main":
        role_cli = [
            "--seed", "1", "--sp-ratio", "0.5", "--pfsp-p", "2.0",
            "--pbrs-coef", "0.15", "--snapshot-interval", "100",
        ]
    elif role == "exp1":
        role_cli = [
            "--seed", "101", "--sp-ratio", "0.25", "--ent-coef", "0.015",
            "--rnad-eta", "0.01", "--mmd-kl-coef", "0.005", "--pbrs-coef", "0.15",
            "--snapshot-interval", "0", "--pool-focus-prefix", "s2_main",
        ]
    elif role == "exp2":
        role_cli = [
            "--seed", "202", "--sp-ratio", "0.35", "--pfsp-p", "3.0",
            "--pbrs-coef", "0.20", "--snapshot-interval", "100",
        ]
    else:
        role_cli = [
            "--seed", "202", "--sp-ratio", "0.375", "--pfsp-p", "3.0",
            "--pbrs-coef", "0.20", "--snapshot-interval", "100",
        ]

    # P0-4 Fix: strip any flag from role_cli that will be explicitly overridden below (zero duplicate CLI flags)
    drop_flags = set()
    if args.snapshot_interval >= 0:
        drop_flags.add("--snapshot-interval")
    if args.ent_coef >= 0:
        drop_flags.add("--ent-coef")
    if args.pbrs_coef >= 0:
        drop_flags.add("--pbrs-coef")
    if args.rnad_eta >= 0:
        drop_flags.add("--rnad-eta")
    if args.mmd_kl_coef >= 0:
        drop_flags.add("--mmd-kl-coef")
    if drop_flags:
        out_role_cli = []
        i = 0
        while i < len(role_cli):
            if role_cli[i] in drop_flags and i + 1 < len(role_cli):
                if role_cli[i] == "--snapshot-interval":
                    out_role_cli.extend(["--snapshot-interval", str(args.snapshot_interval)])
                i += 2
            else:
                out_role_cli.append(role_cli[i])
                i += 1
        role_cli = out_role_cli

    cli = [
        "--exp-name", run_name,
        "--run-name", run_name,
        "--deck", "../assets/deck_md_2026",
        "--use-dyn-feats",
        "--choose-turn-order",
        "--use-obs-value",
        "--threat-bank", str(args.threat_bank),
        "--prior-file", "../assets/embeddings/md_card_priors_bge_256.npz",
        "--checkpoint", f"../checkpoints/{ckpt_name}" if ckpt_name else "None",
        "--m1.num-layers", str(args.num_layers),
        "--m1.num-channels", str(args.num_channels),
        "--m1.rnn-channels", str(args.rnn_channels),
        "--m1.critic-width", str(args.critic_width),
        "--m1.head-dim", str(args.head_dim if args.head_dim > 0 else 64),
        "--m1.history-layers", "2",
        "--m1.adapter-dim", "64",
        "--n-history-actions", str(args.n_history_actions),
        "--local-num-envs", str(args.local_num_envs),
        "--local-env-threads", str(args.local_env_threads),
        "--num-actor-threads", str(args.num_actor_threads),
        "--num-steps", str(args.num_steps),
        "--num-minibatches", str(args.num_minibatches),
        "--update-epochs", str(args.update_epochs),
        "--total-timesteps", str(eff_steps),
        *role_cli,
        "--save-interval", str(args.save_interval),
        "--log-frequency", str(args.log_frequency),
        "--log-dir", "../runs_s2",
        "--ckpt-dir", "../checkpoints",
        "--league-pool-dir", "../runs_s2/fleet_pool",
        "--pool-sync-interval", str(args.pool_sync_interval),
    ]
    if int(args.grad_accum_steps) > 1:
        cli.extend(["--grad-accum-steps", str(int(args.grad_accum_steps))])
    if args.learning_rate > 0:
        cli.extend(["--learning-rate", str(args.learning_rate)])
    if args.all_local_devices:
        cli.append("--all-local-devices")
    cli.extend([
        "--wave-tag", str(args.wave_tag),
        "--lr-schedule", str(args.lr_schedule),
        "--reg-mode", str(args.reg_mode),
        "--rnad-replace-interval", str(args.rnad_replace_interval),
        "--upgo-coef", str(args.upgo_coef),
        "--max-pool-snapshots", str(args.max_pool_snapshots),
    ])
    if args.ent_coef >= 0:
        cli.extend(["--ent-coef", str(args.ent_coef)])
    if args.ent_coef_end >= 0:
        cli.extend(["--ent-coef-end", str(args.ent_coef_end)])
    if args.pbrs_coef >= 0:
        cli.extend(["--pbrs-coef", str(args.pbrs_coef)])
    if args.pbrs_min >= 0:
        cli.extend(["--pbrs-min", str(args.pbrs_min)])
    if args.rnad_eta >= 0:
        cli.extend(["--rnad-eta", str(args.rnad_eta)])
    if args.mmd_kl_coef >= 0:
        cli.extend(["--mmd-kl-coef", str(args.mmd_kl_coef)])
    if args.ema_tau >= 0:
        cli.extend(["--ema-tau", str(args.ema_tau)])
    if args.target_kl > 0:
        cli.extend(["--target-kl", str(args.target_kl)])
    if args.lr_max > 0:
        cli.extend(["--lr-max", str(args.lr_max)])
    if args.critic_lr_max > 0:
        cli.extend(["--critic-lr-max", str(args.critic_lr_max)])
    if args.lr_min_ratio > 0:
        cli.extend(["--lr-min-ratio", str(args.lr_min_ratio)])
    if args.phase_c_lr_mult != 1.0:
        cli.extend(["--phase-c-lr-mult", str(args.phase_c_lr_mult)])
    if args.obs_value_lr_mult != 1.0:
        cli.extend(["--obs-value-lr-mult", str(args.obs_value_lr_mult)])
    if args.lr_cooldown_frac > 0.0:
        cli.extend(["--lr-cooldown-frac", str(args.lr_cooldown_frac), "--lr-cooldown-min", str(args.lr_cooldown_min)])
    if args.logit_z_coef > 0.0:
        cli.extend(["--logit-z-coef", str(args.logit_z_coef)])
    if args.logit_excess_coef > 0.0:
        cli.extend(["--logit-excess-coef", str(args.logit_excess_coef), "--logit-excess-margin", str(args.logit_excess_margin)])
    if args.use_raw_value_head:
        cli.append("--use-raw-value-head")
    if args.use_critic_opp_cond:
        cli.append("--use-critic-opp-cond")
    if args.use_history_actor_emb:
        cli.append("--use-history-actor-emb")
    if args.public_event_history:
        cli.append("--public-event-history")
    if args.double_buffer_envpool:
        cli.append("--double-buffer-envpool")
    if args.split_league_forward:
        cli.append("--split-league-forward")
    if args.adaptive_deck_weights:
        cli.append("--adaptive-deck-weights")
    if args.warmstart:
        cli.append("--warmstart")
    cli.append("--stop-grad-obs-value" if args.stop_grad_obs_value else "--no-stop-grad-obs-value")
    cli.append("--card-tokens-128" if args.card_tokens_128 else "--no-card-tokens-128")
    cli.append("--deck-order-critic" if args.deck_order_critic else "--no-deck-order-critic")
    cli.extend([
        "--deck-order-top-k", str(args.deck_order_top_k),
        "--deck-weight-mode", str(args.deck_weight_mode),
        "--crn-group-size", str(args.crn_group_size),
        "--crn-baseline-coef", str(args.crn_baseline_coef),
        "--plr-prob", str(args.plr_prob),
        "--turn-order-explore-eps", str(args.turn_order_explore_eps),
        "--turn-order-prior-kl-coef", str(args.turn_order_prior_kl_coef),
    ])
    eff_sched_steps = int(args.total_schedule_steps) if int(args.total_schedule_steps) > 0 else int(args.total_timesteps)
    cli.extend(["--total-schedule-steps", str(eff_sched_steps)])
    if args.exploiter_reset_ckpt.strip():
        cli.extend(["--exploiter-reset-ckpt", args.exploiter_reset_ckpt.strip()])
    if args.critic_num_layers > 0:
        cli.extend(["--critic-num-layers", str(args.critic_num_layers)])
    if args.critic_rnn_type.strip():
        cli.extend(["--critic-rnn-type", args.critic_rnn_type.strip()])
    if args.anchor_ckpts.strip():
        cli.extend(["--anchor-ckpts", args.anchor_ckpts.strip()])
    if args.exploiter_reset_wr > 0:
        cli.extend(["--exploiter-reset-wr", str(args.exploiter_reset_wr)])
    if args.exploiter_reset_updates > 0:
        cli.extend(["--exploiter-reset-updates", str(args.exploiter_reset_updates)])
    if args.deck_rand_manifest.strip():
        cli.extend(["--deck-rand-manifest", args.deck_rand_manifest.strip(), "--deck-rand-canon-frac", str(args.deck_rand_canon_frac)])
    if args.use_phase_b_dyn:
        cli.append("--use-phase-b-dyn")
    if args.use_phase_c_obs:
        cli.append("--use-phase-c-obs")
    if args.card_ext_drop_rate > 0:
        cli.extend(["--card-ext-drop-rate", str(args.card_ext_drop_rate)])
    if args.use_action_field_xattn:
        cli.append("--use-action-field-xattn")
    if args.toggle_domain_rand:
        cli.append("--toggle-domain-rand")
    if args.history_actor_classes != 3:
        cli.extend(["--history-actor-classes", str(args.history_actor_classes)])
    if args.use_action_local_rel:
        cli.append("--use-action-local-rel")
    if args.use_state_skip_residual:
        cli.append("--use-state-skip-residual")
    if args.use_belief_policy_feedback:
        cli.append("--use-belief-policy-feedback")
    if args.adapter_drop_rate > 0:
        cli.extend(["--adapter-drop-rate", str(args.adapter_drop_rate)])
    if args.belief_info_weight:
        cli.append("--belief-info-weight")
    if args.use_turn_order_head:
        cli.append("--use-turn-order-head")
    if float(args.turn_order_lr_mult) != 1.0:
        cli.extend(["--turn-order-lr-mult", str(float(args.turn_order_lr_mult))])
    if args.reset_turn_order_out and not has_resume_state:
        cli.append("--reset-turn-order-out")
    if args.gcs_search_subdir.strip() and args.search_aux_coef > 0:
        cli.extend([
            "--search-aux-dir", "../runs_s2/search_shards",
            "--search-aux-coef", str(args.search_aux_coef),
            "--search-aux-batch-size", str(args.search_aux_batch_size),
            "--search-aux-interval", str(args.search_aux_interval),
            "--search-aux-disagree-weight", str(args.search_aux_disagree_weight),
            "--search-aux-temp", str(args.search_aux_temp),
        ])
        if args.search_aux_label_smooth > 0:
            cli.extend(["--search-aux-label-smooth", str(args.search_aux_label_smooth)])
        if args.search_aux_min_buffer > 0:
            cli.extend(["--search-aux-min-buffer", str(args.search_aux_min_buffer)])
        if args.search_aux_lr_max > 0:
            cli.extend(["--search-aux-lr-max", str(args.search_aux_lr_max)])
        if args.search_aux_agree_cap > 0:
            cli.extend(["--search-aux-agree-cap", str(args.search_aux_agree_cap)])
        if args.search_aux_mmd_cap > 0:
            cli.extend(["--search-aux-mmd-cap", str(args.search_aux_mmd_cap)])
        if 0.0 < args.search_aux_stop_frac < 1.0:
            cli.extend(["--search-aux-stop-frac", str(args.search_aux_stop_frac)])
        if float(args.search_aux_min_mult) > 0.0:
            cli.extend(["--search-aux-min-mult", str(float(args.search_aux_min_mult))])
        if args.search_aux_zero_rstate:
            cli.append("--search-aux-zero-rstate")
        if int(args.search_aux_steps) > 1:
            cli.extend(["--search-aux-steps", str(int(args.search_aux_steps))])
        if float(args.search_aux_val_coef) > 0.0:
            cli.extend(["--search-aux-val-coef", str(float(args.search_aux_val_coef))])
        if int(args.search_aux_max_buffer) > 0:
            cli.extend(["--search-aux-max-buffer", str(int(args.search_aux_max_buffer))])
        if float(args.search_aux_under_mc_weight) != 1.0:
            cli.extend(["--search-aux-under-mc-weight", str(float(args.search_aux_under_mc_weight))])
        if args.search_aux_stratified_reweight:
            cli.append("--search-aux-stratified-reweight")
        if float(args.search_aux_val_z_blend) != 0.5:
            cli.extend(["--search-aux-val-z-blend", str(float(args.search_aux_val_z_blend))])
        if args.search_aux_prefix.strip():
            cli.extend(["--search-aux-prefix", args.search_aux_prefix.strip()])
    if args.max_options != 48:
        cli.extend(["--max-options", str(args.max_options)])
    if args.max_cards != 64:
        cli.extend(["--max-cards", str(args.max_cards)])
    if has_resume_state:
        cli.extend(["--resume-state", f"../checkpoints/{run_name}.flax_state"])
    return cli


def launch_remote_tpu_job(
    user: str, ip: str, ssh_key: Path, cli_args: List[str], max_hours: float, log_compiles: bool,
    bucket: str = "", run_name: str = "", tpu_name: str = "", zone: str = "", project: str = "",
):
    repo_home = f"/home/{user}/ygo-agent"
    hbm_json = f"/home/{user}/ygo_tpu_hbm.json"
    wrapper_py = f"""import json, os, runpy, sys, threading, time
import jax

stop_mon = threading.Event()
hbm_state = {{"num_devices": 0, "cur_gib": 0.0, "peak_gib": 0.0, "limit_gib": 0.0, "host_rss_gib": 0.0, "host_avail_gib": 0.0, "samples": 0}}

def _read_host_mem():
    rss = avail = 0.0
    try:
        for ln in open("/proc/self/status", encoding="utf-8", errors="ignore"):
            if ln.startswith("VmRSS:"):
                rss = int(ln.split()[1]) / (1024 ** 2)
                break
        for ln in open("/proc/meminfo", encoding="utf-8", errors="ignore"):
            if ln.startswith("MemAvailable:"):
                avail = int(ln.split()[1]) / (1024 ** 2)
                break
    except Exception:
        pass
    return rss, avail

def monitor():
    last_log = 0.0
    while not stop_mon.is_set():
        try:
            rss, avail = _read_host_mem()
            hbm_state["host_rss_gib"] = round(rss, 3)
            hbm_state["host_avail_gib"] = round(avail, 3)
            devs = jax.local_devices()
            if devs:
                stats_list = [d.memory_stats() or {{}} for d in devs]
                cur = max((ms.get("bytes_in_use", 0) / (1024 ** 3)) for ms in stats_list)
                pk = max((max(ms.get("bytes_in_use", 0), ms.get("peak_bytes_in_use", ms.get("bytes_in_use", 0))) / (1024 ** 3)) for ms in stats_list)
                lim = max((ms.get("bytes_limit", 0) / (1024 ** 3)) for ms in stats_list)
                prev_pk = hbm_state["peak_gib"]
                hbm_state["num_devices"] = len(devs)
                hbm_state["cur_gib"] = round(cur, 3)
                hbm_state["peak_gib"] = round(max(prev_pk, pk), 3)
                hbm_state["limit_gib"] = round(lim, 3)
                hbm_state["samples"] += 1
                tmp = {hbm_json!r} + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(hbm_state, f)
                os.replace(tmp, {hbm_json!r})
                now = time.monotonic()
                if hbm_state["peak_gib"] > prev_pk + 0.05 or now - last_log >= 60.0:
                    last_log = now
                    print(f"[tpu-hbm] devs={{len(devs)}} hbm={{cur:.2f}}/{{hbm_state['peak_gib']:.2f}}/{{lim:.2f}}GiB host_rss={{rss:.2f}}GiB avail={{avail:.2f}}GiB", flush=True)
        except Exception:
            pass
        stop_mon.wait(10.0)

th = threading.Thread(target=monitor, daemon=True)
th.start()
sys.argv = ["cleanba_p3_league.py"] + {cli_args!r}
try:
    runpy.run_path("{repo_home}/scripts/cleanba_p3_league.py", run_name="__main__")
finally:
    stop_mon.set()
    th.join(timeout=2.0)
"""
    max_sec = max(60, int(max_hours * 3600))
    comp_line = "export JAX_LOG_COMPILES=1\n" if log_compiles else ""
    self_guard = ""
    if bucket and run_name and tpu_name and zone and project:
        wbase = f"gs://{bucket}/workers/{run_name}"
        self_guard = f"""
export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False
for f in checkpoints/{run_name}.flax_model checkpoints/{run_name}.flax_state checkpoints/{run_name}.actor_lite checkpoints/{run_name}_meta.json runs_s2/{run_name}.jsonl runs_s2/{run_name}_league_state.json; do
  if [ -s "{repo_home}/$f" ]; then
    bn=$(basename "$f")
    gcloud storage cp "{repo_home}/$f" "{wbase}/$bn" --quiet || true
  fi
done
if [ -s "/home/{user}/ygo_job.log" ]; then
  gcloud storage cp "/home/{user}/ygo_job.log" "{wbase}/ygo_job.log" --quiet || true
fi
# Autonomous self-delete safety net if Windows controller lost proxy/network
(sleep 240 && gcloud compute tpus tpu-vm delete "{tpu_name}" --zone="{zone}" --project="{project}" --quiet) >/dev/null 2>&1 &
"""
    run_sh = f"""#!/usr/bin/env bash
set -uo pipefail
{comp_line}MIM_SO=$(ldconfig -p 2>/dev/null | awk '/libmimalloc\\.so\\.2 / && !f {{print $NF; f=1}}' || true)
if [ -n "$MIM_SO" ]; then
  export LD_PRELOAD="$MIM_SO"
fi
cd {repo_home}/scripts
rc=0
timeout -s INT -k 60 {max_sec} python3 -u /home/{user}/run_tpu_with_hbm.py || rc=$?
echo $rc > /home/{user}/ygo_job.rc
{self_guard}"""
    b64_py = base64.b64encode(wrapper_py.encode("utf-8")).decode("ascii")
    b64_sh = base64.b64encode(run_sh.encode("utf-8")).decode("ascii")
    py_launch = (
        "import base64, os, pathlib, subprocess\n"
        f"home = '/home/{user}'\n"
        "for fn in ('ygo_job.rc', 'ygo_job.log', 'ygo_tpu_hbm.json', 'run_tpu_with_hbm.py', 'run_tpu_job.sh'):\n"
        "    p = pathlib.Path(home) / fn\n"
        "    if p.exists(): p.unlink()\n"
        f"pathlib.Path(home + '/run_tpu_with_hbm.py').write_bytes(base64.b64decode({b64_py!r}))\n"
        f"pathlib.Path(home + '/run_tpu_job.sh').write_bytes(base64.b64decode({b64_sh!r}))\n"
        f"os.chmod(home + '/run_tpu_job.sh', 0o755)\n"
        f"log_f = open(home + '/ygo_job.log', 'wb')\n"
        f"proc = subprocess.Popen(['bash', home + '/run_tpu_job.sh'], stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
        "log_f.close()\n"
        f"pathlib.Path(home + '/ygo_job.pid').write_text(str(proc.pid))\n"
        "print('LAUNCHED_PID', proc.pid)\n"
    )
    cp = ssh_run(user, ip, ssh_key, f"python3 -c {shlex.quote(py_launch)}", timeout=60.0)
    if cp.returncode != 0 or "LAUNCHED_PID" not in (cp.stdout or ""):
        raise RuntimeError(f"Failed launching TPU job: rc={cp.returncode} out={cp.stdout} err={cp.stderr}")
    print(f"[gcp-tpu] Launched remote TPU training: {cp.stdout.strip()}", flush=True)


def poll_remote_tpu(user: str, ip: str, ssh_key: Path) -> Tuple[str, set, List[str]]:
    py_poll = (
        "import pathlib, subprocess\n"
        f"home = pathlib.Path('/home/{user}')\n"
        "rc_p = home / 'ygo_job.rc'\n"
        "pid_p = home / 'ygo_job.pid'\n"
        "if rc_p.exists():\n"
        "    st = 'DONE:' + rc_p.read_text().strip()\n"
        "elif pid_p.exists():\n"
        "    pid = pid_p.read_text().strip()\n"
        "    r = subprocess.run(['ps', '-p', pid], capture_output=True)\n"
        "    st = 'RUNNING' if r.returncode == 0 else 'DEAD'\n"
        "else:\n"
        "    st = 'DEAD'\n"
        "print('__STATUS__', st)\n"
        "files = []\n"
        "for sub in ('checkpoints', 'runs_s2'):\n"
        "    d = home / 'ygo-agent' / sub\n"
        "    if d.exists():\n"
        "        for fp in d.iterdir():\n"
        "            if fp.is_file() and fp.stat().st_size > 0:\n"
        "                files.append(f'{sub}/{fp.name}')\n"
        "print('__FILES__', ','.join(sorted(files)))\n"
        "hbm_p = home / 'ygo_tpu_hbm.json'\n"
        "if hbm_p.exists():\n"
        "    print('__HBM__', hbm_p.read_text().strip())\n"
        "log_p = home / 'ygo_job.log'\n"
        "if log_p.exists():\n"
        "    all_lns = log_p.read_text(errors='ignore').strip().splitlines()\n"
        "    last_upd = next((l for l in reversed(all_lns) if 'upd=' in l), '')\n"
        "    if last_upd:\n"
        "        print('__LAST_UPD__', last_upd)\n"
        "    n_tail = 3 if st == 'RUNNING' else 30\n"
        "    for ln in all_lns[-n_tail:]:\n"
        "        print('__LOG__', ln)\n"
        "if st != 'RUNNING':\n"
        "    dm = subprocess.run(['bash', '-lc', 'dmesg -T 2>/dev/null | grep -iE \"oom|kill|preempt|shutdown|power\" | tail -n 8 || true'], capture_output=True, text=True)\n"
        "    for ln in (dm.stdout or '').splitlines():\n"
        "        print('__LOG__', '[dmesg]', ln)\n"
    )
    cp = ssh_run(user, ip, ssh_key, f"python3 -c {shlex.quote(py_poll)}", timeout=60.0)
    if cp.returncode != 0:
        raise RuntimeError(f"SSH poll rc={cp.returncode}: {(cp.stderr or cp.stdout).strip()}")
    sline = "UNKNOWN"
    existing = set()
    tail = []
    hbm_line = ""
    last_upd_line = ""
    for ln in (cp.stdout or "").splitlines():
        if ln.startswith("__STATUS__ "):
            sline = ln[len("__STATUS__ "):].strip()
        elif ln.startswith("__FILES__ "):
            raw = ln[len("__FILES__ "):].strip()
            if raw:
                existing = set(raw.split(","))
        elif ln.startswith("__HBM__ "):
            hbm_line = ln[len("__HBM__ "):].strip()
        elif ln.startswith("__LAST_UPD__ "):
            last_upd_line = ln[len("__LAST_UPD__ "):]
        elif ln.startswith("__LOG__ "):
            tail.append(ln[len("__LOG__ "):])
    if last_upd_line and not any(last_upd_line == t for t in tail):
        tail.append(last_upd_line)
    if hbm_line:
        tail.append(f"HBM={hbm_line}")
    return sline, existing, tail


def remote_gcs_sync_step(
    user: str, ip: str, ssh_key: Path, bucket: str, run_name: str,
    include_full_ckpt: bool, push_to_fleet_pool: bool = True,
    gcs_pool_subdir: str = "fleet_pool",
    gcs_search_subdir: str = "",
) -> bool:
    """Execute ultra-fast (<1s) internal GCS bidirectional sync from inside the TPU VM."""
    home = f"/home/{user}"
    repo = f"{home}/ygo-agent"
    base = f"gs://{bucket}"
    wbase = f"{base}/workers/{run_name}"
    flax_src = f"{repo}/checkpoints/{run_name}.flax_model"
    state_src = f"{repo}/checkpoints/{run_name}.flax_state"
    meta_src = f"{repo}/checkpoints/{run_name}_meta.json"
    force_full = "1" if include_full_ckpt else "0"
    cmd_lines = [
        "set -uo pipefail",
        "export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False",
        "mkdir -p /tmp/gcs_pool /tmp/.snaps_pushed " + f"{repo}/runs_s2/fleet_pool {repo}/runs_s2/search_shards {repo}/checkpoints/{run_name}_snapshots",
    ]
    if not include_full_ckpt:
        # True incremental GCS pull via metadata-only `gcloud storage ls -l` (eliminates repeated cross-region egress!)
        py_inc = (
            "import json, os, pathlib, subprocess\n"
            f"run_name = {run_name!r}\n"
            f"pool_pat = {f'{base}/{gcs_pool_subdir}/*.actor_lite'!r}\n"
            f"pool_dst = pathlib.Path({f'{repo}/runs_s2/fleet_pool'!r})\n"
            f"search_pat = {f'{base}/{gcs_search_subdir.strip()}/*.npz' if gcs_search_subdir.strip() else ''!r}\n"
            f"search_dst = pathlib.Path({f'{repo}/runs_s2/search_shards'!r})\n"
            "sig_p = pathlib.Path('/tmp/.gcs_pull_sigs.json')\n"
            "try: sigs = json.loads(sig_p.read_text()) if sig_p.exists() else {}\n"
            "except Exception: sigs = {}\n"
            "dirty = False\n"
            "def sync_glob(pat, dst_dir, is_pool):\n"
            "    global dirty\n"
            "    if not pat: return\n"
            "    dst_dir.mkdir(parents=True, exist_ok=True)\n"
            "    cp = subprocess.run(['gcloud', 'storage', 'ls', '-l', pat, '--quiet'], capture_output=True, text=True)\n"
            "    if cp.returncode != 0: return\n"
            "    for ln in (cp.stdout or '').splitlines():\n"
            "        parts = ln.strip().split()\n"
            "        if len(parts) < 3 or (not parts[0].isdigit()) or (not parts[2].startswith('gs://')): continue\n"
            "        sz, ts, uri = int(parts[0]), parts[1], parts[2]\n"
            "        b = uri.rsplit('/', 1)[-1]\n"
            "        if is_pool:\n"
            "            if b == f'{run_name}.actor_lite' or b.startswith(f'{run_name}_') or b.startswith('smoke_') or b.startswith('s2_smoke_'):\n"
            "                continue\n"
            "        dst = dst_dir / b\n"
            "        sig = f'{sz}:{ts}'\n"
            "        if dst.is_file() and dst.stat().st_size == sz:\n"
            "            if (not is_pool) or (sigs.get(uri) == sig):\n"
            "                if sigs.get(uri) != sig:\n"
            "                    sigs[uri] = sig; dirty = True\n"
            "                continue\n"
            "        tmp = dst_dir / f'.{b}.gcs_tmp'\n"
            "        rc = subprocess.run(['gcloud', 'storage', 'cp', uri, str(tmp), '--quiet']).returncode\n"
            "        if rc == 0 and tmp.is_file() and tmp.stat().st_size > 0:\n"
            "            os.replace(tmp, dst)\n"
            "            sigs[uri] = sig; dirty = True\n"
            "        elif tmp.exists():\n"
            "            tmp.unlink()\n"
            "sync_glob(pool_pat, pool_dst, True)\n"
            "sync_glob(search_pat, search_dst, False)\n"
            "if dirty: sig_p.write_text(json.dumps(sigs))\n"
        )
        b64_inc = base64.b64encode(py_inc.encode("utf-8")).decode("ascii")
        cmd_lines.append(f"python3 -c \"import base64; exec(base64.b64decode('{b64_inc}').decode())\"")
    al_src = f"{repo}/checkpoints/{run_name}.actor_lite"
    cmd_lines.append("sync_ok=1")
    al_push_cmds = [f"gcloud storage cp '{al_src}' '{wbase}/{run_name}.actor_lite' --quiet || al_ok=0"]
    if push_to_fleet_pool:
        al_push_cmds.append(f"gcloud storage cp '{al_src}' '{base}/{gcs_pool_subdir}/{run_name}.actor_lite' --quiet || al_ok=0")
    cmd_lines.append(
        f"if [ -s '{al_src}' ] && {{ [ '{force_full}' = '1' ] || [ ! -f /tmp/.al_pushed ] || [ '{al_src}' -nt /tmp/.al_pushed ]; }}; then "
        + "al_ok=1 ; "
        + " ; ".join(al_push_cmds)
        + " ; if [ \"$al_ok\" = \"1\" ]; then touch /tmp/.al_pushed; else sync_ok=0; fi; fi"
    )
    push_paths = [
        (meta_src, f"{wbase}/{run_name}_meta.json"),
        (f"{repo}/runs_s2/{run_name}.jsonl", f"{wbase}/{run_name}.jsonl"),
        (f"{repo}/runs_s2/{run_name}_league_state.json", f"{wbase}/{run_name}_league_state.json"),
        (f"{home}/ygo_tpu_hbm.json", f"{wbase}/ygo_tpu_hbm.json"),
        (f"{home}/ygo_job.log", f"{wbase}/ygo_job.log"),
    ]
    for src_p, dst_u in push_paths:
        cmd_lines.append(f"if [ -s '{src_p}' ]; then gcloud storage cp '{src_p}' '{dst_u}' --quiet || sync_ok=0; fi")
    # M1: Persist self-snapshots to GCS so Spot preemptions restore full snapshot pool!
    cmd_lines.append(
        f"if [ -d '{repo}/checkpoints/{run_name}_snapshots' ]; then "
        f"for sf in '{repo}/checkpoints/{run_name}_snapshots'/*.actor_lite; do "
        f"[ -s \"$sf\" ] || continue; sb=$(basename \"$sf\"); "
        f"if [ ! -f \"/tmp/.snaps_pushed/$sb\" ] || [ \"$sf\" -nt \"/tmp/.snaps_pushed/$sb\" ]; then "
        f"if gcloud storage cp \"$sf\" '{wbase}/snapshots/'\"$sb\" --quiet; then touch \"/tmp/.snaps_pushed/$sb\"; else sync_ok=0; fi; "
        f"fi; done; fi"
    )
    # Protect against Spot preemption: upload .flax_model, .flax_state, and _meta.json independently;
    # P1-3 Fix: only touch /tmp/.flax_pushed after ALL three uploads succeed so partial failures retry!
    cmd_lines.append(
        f"if [ -s '{flax_src}' ] && {{ [ '{force_full}' = '1' ] || [ ! -f /tmp/.flax_pushed ] || [ '{flax_src}' -nt /tmp/.flax_pushed ]; }}; then "
        f"flax_ok=1; "
        f"gcloud storage cp '{flax_src}' '{wbase}/{run_name}.flax_model' --quiet || flax_ok=0; "
        f"if [ -s '{state_src}' ]; then gcloud storage cp '{state_src}' '{wbase}/{run_name}.flax_state' --quiet || flax_ok=0; fi; "
        f"if [ -s '{meta_src}' ]; then gcloud storage cp '{meta_src}' '{wbase}/{run_name}_meta.json' --quiet || flax_ok=0; fi; "
        f"if [ \"$flax_ok\" = \"1\" ]; then touch /tmp/.flax_pushed; else sync_ok=0; fi; fi"
    )
    if include_full_ckpt:
        cmd_lines.append(
            f"for s in {repo}/.gcp_tpu_so_cache/*.so; do "
            f"[ -s \"$s\" ] || continue; "
            f"if [ -f /tmp/.so_pulled ] && [ ! \"$s\" -nt /tmp/.so_pulled ]; then continue; fi; "
            f"gcloud storage cp \"$s\" '{base}/so_cache/'$(basename \"$s\") --quiet || true; done"
        )
    cmd_lines.append("[ \"$sync_ok\" = \"1\" ]")
    cp = ssh_run(user, ip, ssh_key, " ; ".join(cmd_lines), timeout=300.0 if include_full_ckpt else 240.0)
    if cp.returncode != 0:
        print(f"  [tpu -> gcs WARN] rc={cp.returncode}: {(cp.stderr or cp.stdout).strip()[-400:]}", flush=True)
        return False
    return True


def run_remote_bootstrap(
    gcloud: str, project: str, zone: str, tpu_name: str,
    user: str, ip: str, ssh_key: Path, bucket: str, run_name: str,
    staged: Dict[str, Optional[str]], init_ckpt_name: Optional[str],
    timeout_sec: float = 900.0, poll_sec: float = 15.0,
):
    """Run remote GCS pull + bootstrap detached via Popen so transient SSH drops cannot abort setup."""
    base = f"gs://{bucket}"
    wbase = f"{base}/workers/{run_name}"
    repo_r = f"/home/{user}/ygo-agent"
    pull_cmds = [
        f"rm -rf {repo_r}",
        f"mkdir -p {repo_r}/assets/embeddings {repo_r}/.wsl_so_candidate {repo_r}/.gcp_tpu_so_cache {repo_r}/checkpoints {repo_r}/runs_s2/fleet_pool",
        f"gcloud storage cp {staged['code']} /home/{user}/ygo_code.tar.gz --quiet",
        f"tar -xzf /home/{user}/ygo_code.tar.gz -C {repo_r}",
        f"sed -i 's/\\r$//' {repo_r}/tools/gcp_tpu_bootstrap.sh",
    ]
    if staged.get("ygopro_scripts"):
        pull_cmds.append(f"gcloud storage cp {staged['ygopro_scripts']} {repo_r}/assets/ygopro_scripts.tar.gz --quiet")
    if staged.get("priors_npz"):
        pull_cmds.append(f"gcloud storage cp {staged['priors_npz']} {repo_r}/assets/embeddings/md_card_priors_bge_256.npz --quiet")
    if staged.get("wsl_so"):
        pull_cmds.append(f"gcloud storage cp {staged['wsl_so']} {repo_r}/.wsl_so_candidate/ygopro_ygoenv.so --quiet")
    if staged.get("init_ckpt") and init_ckpt_name:
        pull_cmds.append(f"gcloud storage cp {staged['init_ckpt']} {repo_r}/checkpoints/{init_ckpt_name} --quiet")
    for extra_uri in (staged.get("extra_ckpts") or []):
        bn = extra_uri.rstrip("/").rsplit("/", 1)[-1]
        pull_cmds.append(f"gcloud storage cp '{extra_uri}' '{repo_r}/checkpoints/{bn}' --quiet")
    if staged.get("init_state"):
        pull_cmds.append(f"gcloud storage cp {staged['init_state']} {repo_r}/checkpoints/{run_name}.flax_state --quiet")
        # M1: Restore saved self-snapshots & league state JSON on preemption resume
        pull_cmds.append(f"mkdir -p {repo_r}/checkpoints/{run_name}_snapshots {repo_r}/runs_s2")
        pull_cmds.append(f"gcloud storage cp '{wbase}/snapshots/*.actor_lite' {repo_r}/checkpoints/{run_name}_snapshots/ --quiet 2>/dev/null || true")
        pull_cmds.append(f"gcloud storage cp '{wbase}/{run_name}_league_state.json' {repo_r}/runs_s2/{run_name}_league_state.json --quiet 2>/dev/null || true")
    pull_cmds += [
        f"(gcloud storage cp '{base}/so_cache/*.so' {repo_r}/.gcp_tpu_so_cache/ --quiet 2>/dev/null || true); touch /tmp/.so_pulled",
        f"bash {repo_r}/tools/gcp_tpu_bootstrap.sh --repo {repo_r}",
        f"for s in {repo_r}/.gcp_tpu_so_cache/*.so; do [ -s \"$s\" ] || continue; if [ ! \"$s\" -nt /tmp/.so_pulled ]; then continue; fi; gcloud storage cp \"$s\" '{base}/so_cache/'$(basename \"$s\") --quiet || true; done",
    ]

    body_lines = "\n  ".join(pull_cmds)
    boot_sh = f"""#!/usr/bin/env bash
set -uo pipefail
rc=0
set +e
(
  set -euo pipefail
  {body_lines}
)
rc=$?
set -e
gcloud storage cp /home/{user}/ygo_boot.log '{wbase}/ygo_boot.log' --quiet || true
echo $rc > /home/{user}/ygo_boot.rc
exit $rc
"""
    b64_sh = base64.b64encode(boot_sh.encode("utf-8")).decode("ascii")
    py_launch = (
        "import base64, os, pathlib, subprocess\n"
        f"home = pathlib.Path('/home/{user}')\n"
        "for fn in ('ygo_boot.rc', 'ygo_boot.pid', 'ygo_boot.log', 'run_tpu_boot.sh'):\n"
        "    p = home / fn\n"
        "    if p.exists(): p.unlink()\n"
        "sh_p = home / 'run_tpu_boot.sh'\n"
        f"sh_p.write_bytes(base64.b64decode({b64_sh!r}))\n"
        "os.chmod(sh_p, 0o755)\n"
        "log_f = open(home / 'ygo_boot.log', 'wb')\n"
        "proc = subprocess.Popen(['bash', str(sh_p)], stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
        "log_f.close()\n"
        "(home / 'ygo_boot.pid').write_text(str(proc.pid))\n"
        "print('BOOT_PID', proc.pid)\n"
    )
    cp_launch = ssh_run(user, ip, ssh_key, f"python3 -c {shlex.quote(py_launch)}", timeout=60.0)
    if cp_launch.returncode != 0 or "BOOT_PID" not in (cp_launch.stdout or ""):
        raise RuntimeError(f"Failed launching detached bootstrap: rc={cp_launch.returncode} out={cp_launch.stdout} err={cp_launch.stderr}")
    print(f"[gcp-tpu] Detached bootstrap launched: {cp_launch.stdout.strip()}", flush=True)

    py_poll = (
        "import pathlib, subprocess, time\n"
        f"home = pathlib.Path('/home/{user}')\n"
        "rc_p = home / 'ygo_boot.rc'\n"
        "pid_p = home / 'ygo_boot.pid'\n"
        "if rc_p.exists():\n"
        "    st = 'DONE:' + rc_p.read_text().strip()\n"
        "elif pid_p.exists():\n"
        "    pid = pid_p.read_text().strip()\n"
        "    r = subprocess.run(['ps', '-p', pid], capture_output=True)\n"
        "    if r.returncode == 0:\n"
        "        st = 'RUNNING'\n"
        "    else:\n"
        "        time.sleep(0.3)\n"
        "        st = ('DONE:' + rc_p.read_text().strip()) if rc_p.exists() else 'DEAD'\n"
        "else:\n"
        "    st = 'DEAD'\n"
        "print('__BOOT_STATUS__', st)\n"
        "log_p = home / 'ygo_boot.log'\n"
        "if log_p.exists():\n"
        "    lines = log_p.read_text(errors='replace').splitlines()\n"
        "    for ln in lines[-3:]:\n"
        "        print('__BOOT_TAIL__', ln)\n"
    )

    t0 = time.monotonic()
    err_streak = 0
    boot_rc: Optional[int] = None
    while True:
        if STOP_REQUESTED:
            raise RuntimeError("Stop requested during detached bootstrap")
        elapsed = time.monotonic() - t0
        if elapsed >= timeout_sec:
            raise RuntimeError(f"TPU bootstrap timed out after {timeout_sec:.0f}s")

        time.sleep(poll_sec)
        info = describe_tpu(gcloud, project, zone, tpu_name)
        tpu_state = info.get("state", "UNKNOWN") if info else "MISSING"
        if tpu_state in ("PREEMPTED", "TERMINATED", "STOPPED", "DELETING", "MISSING"):
            raise RuntimeError(f"TPU state became '{tpu_state}' during bootstrap")

        try:
            cp = ssh_run(user, ip, ssh_key, f"python3 -c {shlex.quote(py_poll)}", timeout=30.0)
            if cp.returncode != 0:
                raise RuntimeError(f"ssh rc={cp.returncode}: {(cp.stderr or cp.stdout).strip()[:160]}")
            err_streak = 0
        except Exception as e:
            err_streak += 1
            print(f"[gcp-tpu|boot] Transient poll error ({err_streak}/5): {e}", flush=True)
            if err_streak >= 5:
                raise RuntimeError(f"Bootstrap SSH polling failed 5 consecutive times: {e}")
            continue

        st = "UNKNOWN"
        tail: List[str] = []
        for raw in (cp.stdout or "").splitlines():
            if raw.startswith("__BOOT_STATUS__ "):
                st = raw.split(" ", 1)[1].strip()
            elif raw.startswith("__BOOT_TAIL__ "):
                tail.append(raw.split(" ", 1)[1])
        tail_msg = tail[-1] if tail else ""
        print(f"[gcp-tpu|boot|{zone}] t={time.monotonic()-t0:.0f}s | {st} | {tail_msg[:120]}", flush=True)
        if st.startswith("DONE:"):
            try:
                boot_rc = int(st.split(":", 1)[1].strip())
            except ValueError:
                boot_rc = 1
            break
        if st == "DEAD":
            boot_rc = 1
            break

    local_log = TOOLS_DIR / f"gcp_tpu_{run_name}_bootstrap.log"
    got_log = False
    if boot_rc != 0:
        cp_cat = ssh_run(user, ip, ssh_key, f"cat /home/{user}/ygo_boot.log 2>/dev/null || true", timeout=60.0)
        if cp_cat.returncode == 0 and (cp_cat.stdout or "").strip():
            local_log.write_text(cp_cat.stdout, encoding="utf-8")
            got_log = True
    if not got_log:
        got_log = gcs_download(gcloud, project, f"{wbase}/ygo_boot.log", local_log, timeout=180.0)
    if not got_log:
        cp_cat = ssh_run(user, ip, ssh_key, f"cat /home/{user}/ygo_boot.log 2>/dev/null || true", timeout=60.0)
        local_log.write_text(cp_cat.stdout or "", encoding="utf-8")
    boot_log = local_log.read_text(encoding="utf-8", errors="replace") if local_log.exists() else ""
    if boot_rc != 0:
        tail_lines = "\n".join(boot_log.strip().splitlines()[-25:])
        raise RuntimeError(f"TPU bootstrap failed (rc={boot_rc}):\n{tail_lines}")


def main():
    signal.signal(signal.SIGINT, _signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _signal_handler)

    ap = argparse.ArgumentParser(description="GCP Spot TPU v5e Async League Worker (GCS Staging)")
    ap.add_argument("--project", default="YOUR_GCP_PROJECT")
    ap.add_argument("--gcs-bucket", default="YOUR_GCS_BUCKET")
    ap.add_argument("--gcs-pool-subdir", default="fleet_pool", help="GCS subfolder for active fleet_pool peers (e.g. fleet_pool_p4w2)")
    ap.add_argument("--local-pool-dir", default="", help="Optional local fleet_pool dir (default runs_s2/fleet_pool) to isolate d=512 peers & avoid stale proxy uploads")
    ap.add_argument("--gcs-location", default="europe-west4")
    ap.add_argument("--zones", nargs="*", default=DEFAULT_ZONES)
    ap.add_argument("--accelerator-type", default="v5litepod-1")
    ap.add_argument("--runtime-version", default="v2-tpuv5-litepod")
    ap.add_argument("--spot", dest="spot", action="store_true", default=True)
    ap.add_argument("--no-spot", dest="spot", action="store_false")
    ap.add_argument("--ssh-user", default="ubuntu")
    ap.add_argument("--ssh-key", default="~/.ssh/id_rsa")
    ap.add_argument("--ssh-proxy", default="none", help="Optional HTTP CONNECT proxy for OpenSSH ('none' to disable)")
    ap.add_argument("--role", default="exp2", choices=["exp2", "exp1", "main", "smoke"])
    ap.add_argument("--run-name", default="")
    ap.add_argument("--init-ckpt", default="s2_main_2026_wave1_u400.flax_model")
    ap.add_argument("--init-gcs-uri", default="", help="Optional existing gs:// URI to resume directly from GCS without local upload")
    ap.add_argument("--extra-ckpt-gcs-uris", default="", help="Optional comma-separated gs:// URIs of extra anchor/ref ckpts pulled straight into remote checkpoints/ (0 proxy bytes)")
    ap.add_argument("--resume-state", default="", help="Optional local .flax_state path to preserve optimizer/reg_actor state")
    ap.add_argument("--init-state-gcs-uri", default="", help="Optional existing gs:// URI of .flax_state to resume directly")
    ap.add_argument("--lr-schedule", default="constant", choices=["constant", "kl_adaptive", "linear"])
    ap.add_argument("--target-kl", type=float, default=0.0, help="Override target_kl when > 0")
    ap.add_argument("--lr-max", type=float, default=0.0, help="Override lr_max when > 0")
    ap.add_argument("--critic-lr-max", type=float, default=0.0, help="Cap critic_train LR independently of kl_adaptive actor LR when > 0")
    ap.add_argument("--lr-min-ratio", type=float, default=0.0, help="Override lr_min_ratio when > 0")
    ap.add_argument("--phase-c-lr-mult", type=float, default=1.0, help="LR multiplier for Actor Phase C zero-init gates and pc_* layers")
    ap.add_argument("--obs-value-lr-mult", type=float, default=1.0, help="LR multiplier for Actor ObsValueHead/ObsRawValueHead")
    ap.add_argument("--lr-cooldown-frac", type=float, default=0.0, help="Fraction of schedule at tail for linear LR cooldown")
    ap.add_argument("--lr-cooldown-min", type=float, default=1.2e-4, help="Target LR at end of tail cooldown")
    ap.add_argument("--ent-coef", type=float, default=-1.0)
    ap.add_argument("--ent-coef-end", type=float, default=-1.0)
    ap.add_argument("--pbrs-coef", type=float, default=-1.0)
    ap.add_argument("--pbrs-min", type=float, default=-1.0)
    ap.add_argument("--reg-mode", default="hybrid", choices=["hybrid", "rnad_hard", "mmd_only"])
    ap.add_argument("--rnad-eta", type=float, default=-1.0)
    ap.add_argument("--mmd-kl-coef", type=float, default=-1.0)
    ap.add_argument("--ema-tau", type=float, default=-1.0, help="Override R-NaD/MMD EMA tau when >= 0 (allows 0.0 fixed anchor)")
    ap.add_argument("--rnad-replace-interval", type=int, default=200)
    ap.add_argument("--upgo-coef", type=float, default=0.5)
    ap.add_argument("--use-raw-value-head", action="store_true", default=False)
    ap.add_argument("--use-critic-opp-cond", action="store_true", default=False)
    ap.add_argument("--use-history-actor-emb", action="store_true", default=False)
    ap.add_argument("--public-event-history", action="store_true", default=False)
    ap.add_argument("--double-buffer-envpool", action="store_true", default=False)
    ap.add_argument("--split-league-forward", action="store_true", default=False)
    ap.add_argument("--adaptive-deck-weights", action="store_true", default=False)
    ap.add_argument("--deck-weight-mode", default="uniform", choices=["uniform", "learning_progress", "meta_prior", "legacy_inv_wr"])
    ap.add_argument("--stop-grad-obs-value", dest="stop_grad_obs_value", action="store_true", default=True)
    ap.add_argument("--no-stop-grad-obs-value", dest="stop_grad_obs_value", action="store_false")
    ap.add_argument("--card-tokens-128", dest="card_tokens_128", action="store_true", default=True)
    ap.add_argument("--no-card-tokens-128", dest="card_tokens_128", action="store_false")
    ap.add_argument("--deck-order-critic", dest="deck_order_critic", action="store_true", default=False)
    ap.add_argument("--no-deck-order-critic", dest="deck_order_critic", action="store_false")
    ap.add_argument("--deck-order-top-k", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=0, help="Override --m1.head-dim when > 0 (default 64)")
    ap.add_argument("--crn-group-size", type=int, default=1)
    ap.add_argument("--crn-baseline-coef", type=float, default=0.0)
    ap.add_argument("--plr-prob", type=float, default=0.0)
    ap.add_argument("--turn-order-explore-eps", type=float, default=0.0)
    ap.add_argument("--turn-order-prior-kl-coef", type=float, default=0.0)
    ap.add_argument("--total-schedule-steps", type=int, default=0)
    ap.add_argument("--exploiter-reset-ckpt", default="")
    ap.add_argument("--warmstart", action="store_true", default=False)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--num-channels", type=int, default=256)
    ap.add_argument("--rnn-channels", type=int, default=512)
    ap.add_argument("--critic-width", type=int, default=512)
    ap.add_argument("--use-turn-order-head", action="store_true", default=False)
    ap.add_argument("--turn-order-lr-mult", type=float, default=1.0)
    ap.add_argument("--reset-turn-order-out", action="store_true", default=False)
    ap.add_argument("--critic-num-layers", type=int, default=0)
    ap.add_argument("--critic-rnn-type", default="")
    ap.add_argument("--skip-final-ckpt-download", action="store_true", default=False)
    ap.add_argument("--skip-final-state-download", action="store_true", default=False, help="Skip downloading large .flax_state to Windows (keep in GCS; saves ~1.1GB proxy)")
    ap.add_argument("--reuse-gcs-code", action="store_true", default=False, help="Reuse existing gs://<bucket>/code/<run_name>/ygo_code.tar.gz if present (0 proxy upload bytes)")
    ap.add_argument("--anchor-ckpts", default="")
    ap.add_argument("--max-pool-snapshots", type=int, default=12)
    ap.add_argument("--exploiter-reset-wr", type=float, default=0.0)
    ap.add_argument("--exploiter-reset-updates", type=int, default=0)
    ap.add_argument("--local-num-envs", type=int, default=32)
    ap.add_argument("--local-env-threads", type=int, default=10)
    ap.add_argument("--num-actor-threads", type=int, default=2)
    ap.add_argument("--num-steps", type=int, default=128)
    ap.add_argument("--num-minibatches", type=int, default=16)
    ap.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation macro-steps (must divide num-minibatches)")
    ap.add_argument("--update-epochs", type=int, default=2)
    ap.add_argument("--learning-rate", type=float, default=0.0, help="Override cleanba_p3_league learning_rate when > 0")
    ap.add_argument("--snapshot-interval", type=int, default=-1, help="Override role snapshot-interval when >= 0")
    ap.add_argument("--all-local-devices", action="store_true", default=False, help="Enable symmetric pmap across all local TPU chips")
    ap.add_argument("--total-timesteps", type=int, default=16384000)
    ap.add_argument("--save-interval", type=int, default=50)
    ap.add_argument("--log-frequency", type=int, default=10)
    ap.add_argument("--pool-sync-interval", type=int, default=25)
    ap.add_argument("--sync-interval-sec", type=float, default=120.0)
    ap.add_argument("--win-pull-interval-sec", type=float, default=600.0)
    ap.add_argument("--poll-interval-sec", type=float, default=30.0)
    ap.add_argument("--stall-timeout-sec", type=float, default=300.0, help="Abort and dump gdb full-thread backtrace if no new upd= line for this many seconds")
    ap.add_argument("--max-hours", type=float, default=1.5)
    ap.add_argument("--wave-tag", default="w3")
    ap.add_argument("--max-preempt-retries", type=int, default=3)
    ap.add_argument("--attach-tpu", default="", help="Existing READY TPU node name to hot-upgrade without re-creating")
    ap.add_argument("--attach-zone", default="", help="Zone of existing READY TPU node for --attach-tpu")
    ap.add_argument("--deck-rand-manifest", default="", help="Optional open-world deck randomization manifest (relative to scripts/, e.g. ../assets/deck_md_2026_rand_manifest.json)")
    ap.add_argument("--deck-rand-canon-frac", type=float, default=0.50)
    ap.add_argument("--use-phase-b-dyn", action="store_true", default=False, help="Enable zero-init Phase B residual branch for obs:dyn_[21..23] (Imperm cols + Priority Toggle Reading)")
    ap.add_argument("--use-phase-c-obs", action="store_true", default=False, help="Enable zero-init Phase C 16B obs:card_ext_ + 48B obs:dyn_[24..47]")
    ap.add_argument("--card-ext-drop-rate", type=float, default=0.0, help="Modality dropout on Phase C card_ext_ residual for cross-simulator robustness")
    ap.add_argument("--use-action-field-xattn", action="store_true", default=False, help="Enable zero-init f_actions -> on-field f_cards Cross-Attention")
    ap.add_argument("--toggle-domain-rand", action="store_true", default=False, help="Enable opponent Priority Toggle mode domain randomization (65%% AUTO / 20%% ON / 15%% SUPPRESSED)")
    ap.add_argument("--threat-bank", default="v2", choices=["v1", "v2", "v3"])
    ap.add_argument("--n-history-actions", type=int, default=48)
    ap.add_argument("--history-actor-classes", type=int, default=3)
    ap.add_argument("--use-action-local-rel", action="store_true", default=False)
    ap.add_argument("--use-state-skip-residual", action="store_true", default=False)
    ap.add_argument("--use-belief-policy-feedback", action="store_true", default=False)
    ap.add_argument("--adapter-drop-rate", type=float, default=0.0)
    ap.add_argument("--belief-info-weight", action="store_true", default=False)
    ap.add_argument("--gcs-search-subdir", default="", help="Optional GCS subfolder for online search_shards/*.npz sync")
    ap.add_argument("--local-search-dir", default="runs_s2/search_shards", help="Local directory for search_shards/*.npz upload")
    ap.add_argument("--search-aux-coef", type=float, default=0.0)
    ap.add_argument("--search-aux-batch-size", type=int, default=32)
    ap.add_argument("--search-aux-interval", type=int, default=2)
    ap.add_argument("--search-aux-min-buffer", type=int, default=0)
    ap.add_argument("--search-aux-disagree-weight", type=float, default=3.0)
    ap.add_argument("--search-aux-under-mc-weight", type=float, default=1.0, help="Extra weight multiplier for under-Maxx-C/Mulcharmy samples in search_aux")
    ap.add_argument("--search-aux-stratified-reweight", action="store_true", default=False, help="Rebalance T2p snowball vs scarce T1_OppTurn_HT/T2p_OppTurn in search_aux")
    ap.add_argument("--search-aux-val-z-blend", type=float, default=0.5, help="Blend factor for (1-b)*v_search + b*z_outcome when search_aux_val_coef > 0")
    ap.add_argument("--search-aux-temp", type=float, default=0.7)
    ap.add_argument("--search-aux-label-smooth", type=float, default=0.0)
    ap.add_argument("--search-aux-lr-max", type=float, default=0.0)
    ap.add_argument("--search-aux-agree-cap", type=float, default=0.0)
    ap.add_argument("--search-aux-mmd-cap", type=float, default=0.05)
    ap.add_argument("--search-aux-stop-frac", type=float, default=1.0, help="Disable search_aux when frac >= this value for value-head calibration tail (1.0=never)")
    ap.add_argument("--search-aux-min-mult", type=float, default=0.0, help="Cosine/floor multiplier for search_aux schedule")
    ap.add_argument("--search-aux-zero-rstate", action="store_true", default=False, help="Force zero rstate on search_aux forward")
    ap.add_argument("--search-aux-steps", type=int, default=1, help="Number of gradient steps per search_aux invocation")
    ap.add_argument("--search-aux-val-coef", type=float, default=0.0, help="Optional v_search ObsValue distillation weight (0=off, avoids survivor bias)")
    ap.add_argument("--search-aux-max-buffer", type=int, default=0, help="Optional override for search_aux rolling buffer size (0=use default)")
    ap.add_argument("--search-aux-prefix", default="", help="Optional filename prefix filter for search_shards/*.npz both in GCS upload and cleanba_p3_league.py")
    ap.add_argument("--max-options", type=int, default=48, help="Override cleanba_p3_league --max-options (e.g. 96 for Wave 9)")
    ap.add_argument("--max-cards", type=int, default=64, help="Override cleanba_p3_league --max-cards (keep 64 -> 128 TPU MXU slots)")
    ap.add_argument("--logit-z-coef", type=float, default=0.0)
    ap.add_argument("--logit-excess-coef", type=float, default=0.0)
    ap.add_argument("--logit-excess-margin", type=float, default=12.0)
    ap.add_argument("--log-compiles", action="store_true", default=False)
    ap.add_argument("--cleanup-smoke-pool", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if bool(args.attach_tpu.strip()) != bool(args.attach_zone.strip()):
        raise ValueError("--attach-tpu and --attach-zone must both be specified together.")
    global SSH_PROXY
    SSH_PROXY = "" if (args.ssh_proxy or "").strip().lower() in ("", "none", "off") else args.ssh_proxy.strip()

    repo = TOOLS_DIR.parent
    if args.local_pool_dir.strip():
        lp_raw = Path(args.local_pool_dir.strip())
        pool_dir = lp_raw if lp_raw.is_absolute() else (repo / lp_raw)
    else:
        pool_dir = repo / "runs_s2" / "fleet_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    (repo / "checkpoints").mkdir(parents=True, exist_ok=True)

    run_name = args.run_name.strip() or ("s2_tpu_smoke" if args.role == "smoke" else f"s2_{args.role}_2026")
    gcloud = find_gcloud_bin()
    priv_key, pub_key = find_ssh_key(args.ssh_key)
    init_ckpt = resolve_init_ckpt(repo, args.init_ckpt, allow_missing=(args.dry_run or bool(args.init_gcs_uri.strip())))
    init_state_p: Optional[Path] = None
    if args.resume_state.strip():
        rs_raw = Path(args.resume_state.strip())
        init_state_p = rs_raw if rs_raw.is_absolute() else (repo / "checkpoints" / rs_raw)
        if not init_state_p.exists() and not args.dry_run:
            raise FileNotFoundError(f"Resume state not found: {init_state_p}")

    with tempfile.TemporaryDirectory(prefix="ygo_gcp_tpu_") as tmpd:
        tmp_dir = Path(tmpd)
        meta_file = tmp_dir / "ssh_keys_meta.txt"
        meta_file.write_text(f"{args.ssh_user}:{pub_key.read_text(encoding='utf-8').strip()}\n", encoding="utf-8")

        code_tar = tmp_dir / "ygo_code.tar.gz"
        code_mb = build_code_tarball(repo, code_tar)

        if args.dry_run:
            existing_ew4 = list_zone_tpus(gcloud, args.project, args.zones[0])
            init_ckpt_preview = (
                args.init_gcs_uri.strip().rstrip("/").rsplit("/", 1)[-1]
                if args.init_gcs_uri.strip()
                else (init_ckpt.name if init_ckpt else None)
            )
            cli_preview = build_league_cli_args(
                args, run_name, init_ckpt_preview,
                has_resume_state=bool(init_state_p is not None or args.init_state_gcs_uri.strip()),
            )
            print(json.dumps({
                "status": "DRY_RUN_OK",
                "gcloud": gcloud,
                "ssh_key": str(priv_key),
                "ssh_proxy": SSH_PROXY or None,
                "project": args.project,
                "gcs_bucket": args.gcs_bucket,
                "gcs_location": args.gcs_location,
                "zones": args.zones,
                "europe_west4b_active": existing_ew4,
                "accelerator": args.accelerator_type,
                "runtime_version": args.runtime_version,
                "spot": args.spot,
                "role": args.role,
                "run_name": run_name,
                "wave_tag": args.wave_tag,
                "max_preempt_retries": args.max_preempt_retries,
                "init_ckpt": init_ckpt_preview,
                "code_tar_mb": round(code_mb, 2),
                "max_hours": args.max_hours,
                "cli_args_preview": " ".join(cli_preview),
            }, indent=2), flush=True)
            return

        # Pre-flight GCS staging BEFORE creating any billable TPU VM
        ensure_gcs_bucket(gcloud, args.project, args.gcs_bucket, args.gcs_location)
        push_cache = load_push_cache(run_name)
        staged = preflight_stage_gcs(
            gcloud, args.project, args.gcs_bucket, repo, pool_dir,
            code_tar,
            None if args.init_gcs_uri.strip() else init_ckpt,
            run_name, push_cache,
            init_state=None if args.init_state_gcs_uri.strip() else init_state_p,
            skip_existing_pool=bool(args.cleanup_smoke_pool),
            gcs_pool_subdir=args.gcs_pool_subdir,
            reuse_gcs_code=bool(args.reuse_gcs_code),
        )
        local_search_dir = Path(args.local_search_dir) if Path(args.local_search_dir).is_absolute() else (repo / args.local_search_dir)
        if args.gcs_search_subdir.strip():
            push_search_shards_to_gcs(
                gcloud, args.project, args.gcs_bucket, local_search_dir,
                run_name, push_cache, args.gcs_search_subdir, max_uploads=0,
                prefix=args.search_aux_prefix.strip(),
            )
        if args.init_gcs_uri.strip():
            staged["init_ckpt"] = args.init_gcs_uri.strip()
            print(f"[gcp-tpu] Overriding init_ckpt with direct GCS URI: {staged['init_ckpt']}", flush=True)
        if args.init_state_gcs_uri.strip():
            staged["init_state"] = args.init_state_gcs_uri.strip()
            print(f"[gcp-tpu] Overriding init_state with direct GCS URI: {staged['init_state']}", flush=True)
        if args.extra_ckpt_gcs_uris.strip():
            staged["extra_ckpts"] = [u.strip() for u in args.extra_ckpt_gcs_uris.split(",") if u.strip()]
            print(f"[gcp-tpu] Extra remote GCS checkpoints ({len(staged['extra_ckpts'])}): {staged['extra_ckpts']}", flush=True)

        base = f"gs://{args.gcs_bucket}"
        wbase = f"{base}/workers/{run_name}"
        t_campaign_start = time.monotonic()
        total_attempts = 1 + max(0, int(args.max_preempt_retries))
        completed_steps = 0
        initial_resume_step: Optional[int] = 0 if not (args.resume_state.strip() or args.init_state_gcs_uri.strip()) else None
        resume_ckpt_name: Optional[str] = (
            args.init_gcs_uri.strip().rstrip("/").rsplit("/", 1)[-1]
            if args.init_gcs_uri.strip()
            else (init_ckpt.name if init_ckpt else None)
        )
        last_attempt_err: Optional[Exception] = None
        final_status = "UNKNOWN"

        for attempt in range(1, total_attempts + 1):
            if STOP_REQUESTED:
                break
            rem_hours = args.max_hours - (time.monotonic() - t_campaign_start) / 3600.0
            rem_steps = max(0, args.total_timesteps - completed_steps)
            if rem_hours <= 0.25:
                print(f"[gcp-tpu] Remaining campaign budget ({rem_hours:.2f}h <= 0.25h); stopping cleanly.", flush=True)
                break
            if rem_steps < 81920 and attempt > 1:
                print(f"[gcp-tpu] Remaining steps ({rem_steps}) < 81920 after completion; done.", flush=True)
                break

            active_tracker: List[Tuple[str, str]] = []
            tpu_name = zone = ext_ip = None
            final_status = "UNKNOWN"
            delete_unconfirmed = False
            attempt_had_resume_state = bool(staged.get("init_state") or (attempt == 1 and args.attach_tpu.strip()))
            attempt_trained = False
            t_attempt_start = time.monotonic()
            attempt_outer_cap_sec = max(1800.0, rem_hours * 3600.0 + 1200.0)
            wave_jsonl_local = repo / f"runs_s2/{run_name}_{args.wave_tag}_a{attempt}.jsonl"
            print(
                f"[gcp-tpu] === Wave '{args.wave_tag}' Attempt {attempt}/{total_attempts} ({run_name}) | "
                f"rem_hours={rem_hours:.2f}h | rem_steps={rem_steps} | ckpt={resume_ckpt_name} ===",
                flush=True,
            )

            try:
                if attempt == 1 and args.attach_tpu.strip() and args.attach_zone.strip():
                    tpu_name = args.attach_tpu.strip()
                    zone = args.attach_zone.strip()
                    active_tracker[:] = [(tpu_name, zone)]
                    info_att = describe_tpu(gcloud, args.project, zone, tpu_name)
                    if not info_att or info_att.get("state") != "READY":
                        raise RuntimeError(f"Attach target TPU {tpu_name} in {zone} is not READY: {info_att}")
                    eps_att = info_att.get("networkEndpoints") or []
                    ext_ip = (eps_att[0].get("accessConfig") or {}).get("externalIp") if eps_att else None
                    if not ext_ip:
                        raise RuntimeError(f"Attach target TPU {tpu_name} in {zone} missing externalIp")
                    repo_r = f"/home/{args.ssh_user}/ygo-agent"
                    ck_chk_cmd = (
                        f"set -euo pipefail ; "
                        f"gcloud storage cp {staged['code']} /home/{args.ssh_user}/ygo_code.tar.gz --quiet ; "
                        f"tar -xzf /home/{args.ssh_user}/ygo_code.tar.gz -C {repo_r} ; "
                        f"sed -i 's/\\r$//' {repo_r}/tools/gcp_tpu_bootstrap.sh ; "
                        f"if [ -s '{repo_r}/checkpoints/{run_name}.flax_model' ]; then echo HAS_RUN_CKPT; "
                        f"elif [ -n '{staged.get('init_ckpt') or ''}' ] && [ -n '{resume_ckpt_name or ''}' ]; then "
                        f"gcloud storage cp '{staged.get('init_ckpt') or ''}' '{repo_r}/checkpoints/{resume_ckpt_name or ''}' --quiet ; "
                        f"if [ -n '{staged.get('init_meta') or ''}' ]; then "
                        f"gcloud storage cp '{staged.get('init_meta') or ''}' '{repo_r}/checkpoints/{Path(resume_ckpt_name or 'x').stem}_meta.json' --quiet || true ; fi ; fi ; "
                        f"if [ -n '{staged.get('init_state') or ''}' ] && [ ! -s '{repo_r}/checkpoints/{run_name}.flax_state' ]; then "
                        f"gcloud storage cp '{staged.get('init_state') or ''}' '{repo_r}/checkpoints/{run_name}.flax_state' --quiet || true ; fi ; "
                        f"mkdir -p '{repo_r}/checkpoints/{run_name}_snapshots' '{repo_r}/runs_s2' ; "
                        f"gcloud storage cp '{wbase}/snapshots/*.actor_lite' '{repo_r}/checkpoints/{run_name}_snapshots/' --quiet 2>/dev/null || true ; "
                        f"if [ ! -s '{repo_r}/runs_s2/{run_name}_league_state.json' ]; then gcloud storage cp '{wbase}/{run_name}_league_state.json' '{repo_r}/runs_s2/{run_name}_league_state.json' --quiet 2>/dev/null || true ; fi"
                    )
                    cp_att = ssh_run(args.ssh_user, ext_ip, priv_key, ck_chk_cmd, timeout=120.0)
                    if cp_att.returncode != 0:
                        raise RuntimeError(f"Attach hot-patch failed on {tpu_name}: {(cp_att.stderr or cp_att.stdout).strip()[:240]}")
                    if "HAS_RUN_CKPT" in (cp_att.stdout or ""):
                        resume_ckpt_name = f"{run_name}.flax_model"
                    print(f"[gcp-tpu] Attached & hot-patched code on {tpu_name} ({zone}, {ext_ip}), resume_ckpt={resume_ckpt_name}!", flush=True)
                else:
                    run_prefix = f"ygo-{''.join(c if c.isalnum() else '-' for c in run_name.lower()).strip('-')[:16].rstrip('-')}"
                    t_prov0 = time.monotonic()
                    tpu_name, zone, ext_ip = provision_spot_tpu(
                        gcloud, args.project, args.zones, args.accelerator_type, args.runtime_version,
                        args.spot, meta_file, args.ssh_user, priv_key,
                        run_prefix, active_tracker,
                    )
                    prov_dt = max(0.0, time.monotonic() - t_prov0)
                    # Do not charge unbilled zone-probe wait time against --max-hours active TPU budget
                    t_campaign_start += prov_dt
                    t_attempt_start += prov_dt
                    rem_hours = max(0.25, args.max_hours - (time.monotonic() - t_campaign_start) / 3600.0)
                    attempt_outer_cap_sec = max(1800.0, rem_hours * 3600.0 + 1200.0)

                    print("[gcp-tpu] Running detached GCS pull + bootstrap inside TPU VM...", flush=True)
                    run_remote_bootstrap(
                        gcloud, args.project, zone, tpu_name,
                        args.ssh_user, ext_ip, priv_key, args.gcs_bucket, run_name,
                        staged, resume_ckpt_name, timeout_sec=900.0, poll_sec=15.0,
                    )
                    print("[gcp-tpu] Bootstrap READY!", flush=True)

                # M1: Pull fleet_pool peers (and initial search shards) BEFORE launching training!
                remote_gcs_sync_step(
                    args.ssh_user, ext_ip, priv_key, args.gcs_bucket, run_name,
                    include_full_ckpt=False, push_to_fleet_pool=False,
                    gcs_pool_subdir=args.gcs_pool_subdir,
                    gcs_search_subdir=args.gcs_search_subdir,
                )

                attempt_had_resume_state = bool(staged.get("init_state") or (attempt == 1 and args.attach_tpu.strip()))
                cli_args = build_league_cli_args(
                    args, run_name, resume_ckpt_name, total_timesteps=rem_steps,
                    has_resume_state=attempt_had_resume_state,
                )
                launch_remote_tpu_job(
                    args.ssh_user, ext_ip, priv_key, cli_args, rem_hours, args.log_compiles,
                    bucket=args.gcs_bucket, run_name=run_name, tpu_name=tpu_name, zone=zone, project=args.project,
                )
                attempt_trained = True

                t_train_start = time.monotonic()
                last_sync = time.monotonic()
                last_win_pull = time.monotonic()
                last_upd_change = time.monotonic()
                last_upd_line = ""
                saw_upd = False
                stall_poll_streak = 0
                total_sync_sec = 0.0
                poll_err_streak = 0
                while not STOP_REQUESTED:
                    time.sleep(min(args.poll_interval_sec, args.sync_interval_sec))
                    train_elapsed = time.monotonic() - t_train_start
                    attempt_elapsed = time.monotonic() - t_attempt_start
                    campaign_elapsed = time.monotonic() - t_campaign_start

                    info = describe_tpu(gcloud, args.project, zone, tpu_name)
                    tpu_state = info.get("state", "UNKNOWN") if info else "MISSING"
                    if tpu_state == "DESCRIBE_TIMEOUT":
                        poll_err_streak += 1
                        # Local proxy/network outage != Spot preemption: NEVER kill or duplicate a healthy TPU.
                        # In-VM timeout + self_guard protects max-hours billing autonomously.
                        if poll_err_streak <= 5 or poll_err_streak % 5 == 0:
                            print(
                                f"[gcp-tpu] Local proxy/network outage (describe_tpu timeout #{poll_err_streak}); "
                                f"keeping live TPU {tpu_name} ({zone}) intact while waiting for network recovery...",
                                flush=True,
                            )
                        if campaign_elapsed >= (args.max_hours * 3600.0 + 900.0):
                            print("[gcp-tpu] Exceeded max-hours + 15m during network outage; exiting watcher (in-VM self_guard handles cleanup).", flush=True)
                            final_status = "NETWORK_OUTAGE_CAP"
                            break
                        continue
                    if tpu_state in ("PREEMPTED", "TERMINATED", "STOPPED", "DELETING", "MISSING"):
                        print(f"[gcp-tpu] TPU state changed to '{tpu_state}' (possible Spot preemption); cleaning up safely.", flush=True)
                        final_status = f"TPU_{tpu_state}"
                        break

                    try:
                        sline, _existing, tail_lines = poll_remote_tpu(args.ssh_user, ext_ip, priv_key)
                        poll_err_streak = 0
                        final_status = sline
                        tail_str = " | ".join(tail_lines[-2:]) if tail_lines else ""
                        upd_hits = [ln for ln in tail_lines if "upd=" in ln]
                        if upd_hits:
                            saw_upd = True
                            if upd_hits[-1] != last_upd_line:
                                last_upd_line = upd_hits[-1]
                                last_upd_change = time.monotonic()
                                stall_poll_streak = 0
                            else:
                                stall_poll_streak += 1
                        elif saw_upd:
                            stall_poll_streak += 1
                        print(f"[gcp-tpu|{zone}|{tpu_state}] train={train_elapsed/60:.1f}m | {sline} | {tail_str}", flush=True)
                        if sline != "RUNNING":
                            if tail_lines:
                                print("[gcp-tpu] Remote exit/dmesg tail:\n" + "\n".join("  " + ln for ln in tail_lines), flush=True)
                            break
                        stall_sec = max(60.0, float(args.stall_timeout_sec))
                        eff_init_elapsed = max(0.0, train_elapsed - total_sync_sec)
                        is_stalled_upd = saw_upd and stall_poll_streak >= 2 and (time.monotonic() - last_upd_change) >= stall_sec
                        is_stalled_init = (not saw_upd) and eff_init_elapsed >= max(900.0, stall_sec * 2.0)
                        if is_stalled_upd or is_stalled_init:
                            stall_kind = f"no new upd= for >={stall_sec:.0f}s" if is_stalled_upd else f"no initial upd= after {train_elapsed:.0f}s"
                            print(f"[gcp-tpu] STALL WATCHDOG ({stall_kind}); capturing gdb full-thread bt & aborting cleanly!", flush=True)
                            bt_gcs = f"{wbase}/hang_bt_stall_{args.wave_tag}_a{attempt}.txt"
                            gdb_cmd = (
                                "PID=$(ps -eo pid=,comm=,args= | awk '$2 ~ /^python/ && $0 ~ /run_tpu_with_hbm[.]py/ {p=$1} END{print p}'); "
                                "if [ -z \"$PID\" ]; then PID=$(pgrep -f '[r]un_tpu_with_hbm.py' | tail -n 1); fi; "
                                "echo \"[gdb] PID=$PID\"; "
                                "ps -eo pid,ppid,comm,etime,args | grep -E '[r]un_tpu|[c]leanba|[t]imeout' > /tmp/hang_bt.txt 2>&1 || true; "
                                "which gdb >/dev/null 2>&1 || (sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gdb >/dev/null 2>&1); "
                                "if [ -n \"$PID\" ]; then "
                                "sudo gdb -batch -ex 'set pagination off' -ex 'thread apply all bt 25' -p \"$PID\" >> /tmp/hang_bt.txt 2>&1 || true; "
                                "else echo '[gdb] No PID found' >> /tmp/hang_bt.txt; fi; "
                                f"gcloud storage cp /tmp/hang_bt.txt '{bt_gcs}' --quiet || true; "
                                "pkill -KILL -f '/home/.*/[r]un_tpu_with_hbm.py' 2>/dev/null || true; "
                                "tail -n 25 /tmp/hang_bt.txt 2>/dev/null || true"
                            )
                            try:
                                g_res = ssh_run(args.ssh_user, ext_ip, priv_key, gdb_cmd, timeout=120.0)
                                g_out = (g_res.stdout or "").strip()
                                if g_out:
                                    print("[gcp-tpu] gdb stall tail:\n" + "\n".join("  " + ln for ln in g_out.splitlines()[-25:]), flush=True)
                            except Exception as ge:
                                print(f"[gcp-tpu] Warning: gdb capture failed: {ge}", flush=True)
                            final_status = "STALLED"
                            break
                    except Exception as e:
                        poll_err_streak += 1
                        print(f"[gcp-tpu] Transient poll warning ({poll_err_streak}/5): {e}", flush=True)
                        if poll_err_streak >= 5:
                            final_status = "POLL_FAILED"
                            break

                    if campaign_elapsed >= args.max_hours * 3600.0 or attempt_elapsed >= attempt_outer_cap_sec:
                        print(f"[gcp-tpu] Max duration cap reached (campaign={campaign_elapsed/60:.1f}m); stopping gracefully...", flush=True)
                        break

                    if (time.monotonic() - last_sync) >= args.sync_interval_sec:
                        t_sync0 = time.monotonic()
                        print("[gcp-tpu] === Bidirectional .actor_lite GCS Sync ===", flush=True)
                        push_pool_to_gcs(
                            gcloud, args.project, args.gcs_bucket, pool_dir, run_name, push_cache,
                            skip_existing=bool(args.cleanup_smoke_pool),
                            gcs_pool_subdir=args.gcs_pool_subdir,
                            max_uploads=1,
                        )
                        if args.gcs_search_subdir.strip():
                            push_search_shards_to_gcs(
                                gcloud, args.project, args.gcs_bucket, local_search_dir,
                                run_name, push_cache, args.gcs_search_subdir, max_uploads=2,
                                prefix=args.search_aux_prefix.strip(),
                            )
                        remote_gcs_sync_step(
                            args.ssh_user, ext_ip, priv_key, args.gcs_bucket, run_name,
                            include_full_ckpt=False, push_to_fleet_pool=(not args.cleanup_smoke_pool),
                            gcs_pool_subdir=args.gcs_pool_subdir,
                            gcs_search_subdir=args.gcs_search_subdir,
                        )
                        if (not args.cleanup_smoke_pool) and (time.monotonic() - last_win_pull) >= args.win_pull_interval_sec:
                            last_win_pull = time.monotonic()
                            if gcs_download(gcloud, args.project, f"{wbase}/{run_name}.actor_lite", repo / f"checkpoints/{run_name}.actor_lite", timeout=300.0):
                                atomic_copy_to_pool(repo / f"checkpoints/{run_name}.actor_lite", pool_dir / f"{run_name}.actor_lite")
                        for fn, dst_l in (
                            (f"{run_name}.jsonl", wave_jsonl_local),
                            (f"{run_name}_league_state.json", repo / f"runs_s2/{run_name}_league_state.json"),
                            ("ygo_tpu_hbm.json", TOOLS_DIR / f"gcp_tpu_{run_name}_hbm.json"),
                            ("ygo_job.log", TOOLS_DIR / f"gcp_tpu_{run_name}.log"),
                        ):
                            if gcs_exists(gcloud, args.project, f"{wbase}/{fn}"):
                                gcs_download(gcloud, args.project, f"{wbase}/{fn}", dst_l, timeout=120.0)
                        sync_dur = time.monotonic() - t_sync0
                        total_sync_sec += sync_dur
                        last_upd_change += sync_dur
                        last_sync = time.monotonic()

                # Graceful SIGINT + retried TPU -> GCS upload BEFORE deleting TPU VM
                info_end = describe_tpu(gcloud, args.project, zone, tpu_name)
                if info_end and info_end.get("state") == "READY":
                    if final_status == "RUNNING":
                        print("[gcp-tpu] Sending SIGINT for graceful checkpoint save...", flush=True)
                        ssh_run(
                            args.ssh_user,
                            ext_ip,
                            priv_key,
                            f"pkill -INT -f '/home/.*/[r]un_tpu_with_hbm.py' 2>/dev/null || true ; "
                            f"kill -INT -- -$(cat /home/{args.ssh_user}/ygo_job.pid 2>/dev/null || echo 999999) 2>/dev/null || true",
                            timeout=60.0,
                        )
                        for _ in range(15):
                            chk = ssh_run(
                                args.ssh_user, ext_ip, priv_key,
                                f"if [ -f /home/{args.ssh_user}/ygo_job.rc ]; then echo DONE:$(cat /home/{args.ssh_user}/ygo_job.rc); "
                                f"elif ! ps -p $(cat /home/{args.ssh_user}/ygo_job.pid 2>/dev/null || echo 999999) >/dev/null 2>&1; then echo EXITED; else echo WAIT; fi",
                                timeout=60.0,
                            )
                            st0 = (chk.stdout or "").strip().splitlines()[0] if (chk.stdout or "").strip() else "WAIT"
                            if st0 != "WAIT":
                                final_status = st0
                                break
                            time.sleep(3.0)

                    print("[gcp-tpu] Pushing final TPU artifacts to GCS before VM delete (up to 3 attempts)...", flush=True)
                    for push_try in range(1, 4):
                        if remote_gcs_sync_step(
                            args.ssh_user, ext_ip, priv_key, args.gcs_bucket, run_name,
                            include_full_ckpt=True, push_to_fleet_pool=(not args.cleanup_smoke_pool),
                            gcs_pool_subdir=args.gcs_pool_subdir,
                        ):
                            break
                        if push_try < 3:
                            info_retry = describe_tpu(gcloud, args.project, zone, tpu_name)
                            if not info_retry or info_retry.get("state") != "READY":
                                break
                            time.sleep(3.0)
                last_attempt_err = None
            except Exception as e:
                last_attempt_err = e
                final_status = "ATTEMPT_ERROR"
                print(f"[gcp-tpu] Attempt {attempt} failed: {e}", flush=True)
            finally:
                if active_tracker:
                    d_name, d_zone = active_tracker[-1]
                    if not delete_tpu_and_verify(gcloud, args.project, d_zone, d_name):
                        delete_unconfirmed = True
                        print(
                            f"[gcp-tpu] CRITICAL: Could not confirm deletion of {d_name} ({d_zone}); "
                            f"suppressing any further retry attempts to prevent duplicate concurrent TPUs!",
                            flush=True,
                        )
                    active_tracker.clear()

            if tpu_name is not None and attempt_trained:
                # Download tiny metadata/logs first (TPU billing already 0)
                print("[gcp-tpu] Downloading small logs/metadata from GCS to Windows (TPU billing already 0)...", flush=True)
                for fn, dst_l in (
                    (f"{run_name}.jsonl", wave_jsonl_local),
                    (f"{run_name}_league_state.json", repo / f"runs_s2/{run_name}_league_state.json"),
                    (f"{run_name}_meta.json", repo / f"checkpoints/{run_name}_meta.json"),
                    ("ygo_tpu_hbm.json", TOOLS_DIR / f"gcp_tpu_{run_name}_hbm.json"),
                    ("ygo_job.log", TOOLS_DIR / f"gcp_tpu_{run_name}.log"),
                ):
                    if gcs_exists(gcloud, args.project, f"{wbase}/{fn}"):
                        gcs_download(gcloud, args.project, f"{wbase}/{fn}", dst_l, timeout=120.0)

                has_saved_ckpt = (final_status == "DONE:0") or gcs_exists(gcloud, args.project, f"{wbase}/{run_name}.flax_model")
                snap_iv = 0 if final_status == "DONE:0" else int(args.save_interval)
                inferred_start, attempt_last_step = _read_jsonl_step_span(wave_jsonl_local, save_interval=snap_iv)
                if attempt_last_step > 0 and has_saved_ckpt:
                    if initial_resume_step is None:
                        initial_resume_step = inferred_start if attempt_had_resume_state else 0
                    if attempt_had_resume_state:
                        completed_steps = max(completed_steps, max(0, attempt_last_step - initial_resume_step))
                    else:
                        completed_steps += attempt_last_step
                    print(
                        f"[gcp-tpu] Attempt {attempt} checkpointed progress: last_step={attempt_last_step} "
                        f"(wave total={completed_steps}/{args.total_timesteps}, resumed={attempt_had_resume_state}).",
                        flush=True,
                    )
                elif attempt_last_step > 0:
                    print(
                        f"[gcp-tpu] Attempt {attempt} ended at step={attempt_last_step} before first checkpoint; "
                        f"keeping wave total={completed_steps}/{args.total_timesteps} for clean retry.",
                        flush=True,
                    )

            rem_after = args.max_hours - (time.monotonic() - t_campaign_start) / 3600.0
            is_fast_deterministic_crash = (
                attempt_trained
                and final_status.startswith("DONE:")
                and final_status != "DONE:0"
                and completed_steps == 0
                and (time.monotonic() - t_attempt_start) < 600.0
            )
            if is_fast_deterministic_crash:
                print(
                    f"[gcp-tpu] Fast non-zero exit ({final_status}) with 0 completed steps; "
                    f"skipping Spot preemption retries to avoid burning credits on a deterministic error.",
                    flush=True,
                )
            will_retry = (
                (not STOP_REQUESTED)
                and (not delete_unconfirmed)
                and (not is_fast_deterministic_crash)
                and (final_status != "DONE:0")
                and (attempt < total_attempts)
                and (rem_after > 0.25)
                and ((args.total_timesteps - completed_steps) >= 81920)
            )
            if will_retry:
                print("[gcp-tpu] Skipping heavy Windows download on intermediate retry (checkpoints safely stored in GCS).", flush=True)
                flax_gcs_uri = f"{wbase}/{run_name}.flax_model"
                state_gcs_uri = f"{wbase}/{run_name}.flax_state"
                if gcs_exists(gcloud, args.project, flax_gcs_uri):
                    staged["init_ckpt"] = flax_gcs_uri
                    resume_ckpt_name = f"{run_name}.flax_model"
                    print(f"[gcp-tpu] Preemption/interruption recovery prepared from GCS: {flax_gcs_uri}", flush=True)
                if gcs_exists(gcloud, args.project, state_gcs_uri):
                    staged["init_state"] = state_gcs_uri
                    print(f"[gcp-tpu] Optimizer/Reg state recovery prepared from GCS: {state_gcs_uri}", flush=True)
                retry_sleep = 5.0 if attempt_trained else min(300.0, 60.0 * attempt)
                if retry_sleep > 5.0:
                    print(f"[gcp-tpu] All zones out of Spot capacity; backing off {retry_sleep:.0f}s before next probe...", flush=True)
                time.sleep(retry_sleep)
                continue

            if args.skip_final_ckpt_download:
                print("[gcp-tpu] --skip-final-ckpt-download set; keeping heavy checkpoints in GCS.", flush=True)
            else:
                print("[gcp-tpu] Downloading final checkpoints from GCS to Windows...", flush=True)
                dl_list = [
                    (f"{run_name}.actor_lite", repo / f"checkpoints/{run_name}.actor_lite"),
                    (f"{run_name}.flax_model", repo / f"checkpoints/{run_name}.flax_model"),
                ]
                if not args.skip_final_state_download:
                    dl_list.append((f"{run_name}.flax_state", repo / f"checkpoints/{run_name}.flax_state"))
                else:
                    print("[gcp-tpu] --skip-final-state-download set; keeping .flax_state in GCS (-1.1GB proxy).", flush=True)
                for fn, dst_l in dl_list:
                    if gcs_exists(gcloud, args.project, f"{wbase}/{fn}"):
                        gcs_download(gcloud, args.project, f"{wbase}/{fn}", dst_l, timeout=600.0)

                lite_local = repo / f"checkpoints/{run_name}.actor_lite"
                if (not args.cleanup_smoke_pool) and lite_local.exists() and lite_local.stat().st_size > 0:
                    atomic_copy_to_pool(lite_local, pool_dir / f"{run_name}.actor_lite")

                for so_uri in gcs_list_uris(gcloud, args.project, f"{base}/so_cache/*.so"):
                    local_so = repo / ".gcp_tpu_so_cache" / so_uri.rsplit("/", 1)[-1]
                    if not local_so.exists():
                        gcs_download(gcloud, args.project, so_uri, local_so, timeout=300.0)

            if args.cleanup_smoke_pool:
                pool_lite = pool_dir / f"{run_name}.actor_lite"
                pool_lite.unlink(missing_ok=True)

            break

        if last_attempt_err is not None and completed_steps == 0 and final_status == "ATTEMPT_ERROR":
            raise last_attempt_err


if __name__ == "__main__":
    main()
