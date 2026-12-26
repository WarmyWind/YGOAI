#!/usr/bin/env bash
set -euo pipefail

# Bootstrap YGOAI environment on a remote GCP TPU VM (Ubuntu 22.04, Python 3.10, TPU v5e).
# Usage: bash tools/gcp_tpu_bootstrap.sh [--repo ~/YGOAI]

REPO="${HOME}/YGOAI"
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    *) echo "[bootstrap] Unknown arg: $1" >&2; exit 2 ;;
  esac
done

DEPS="${HOME}/ygoai_cpp_deps"
CACHE_DIR="$REPO/.gcp_tpu_so_cache"
mkdir -p "$DEPS" "$CACHE_DIR"

echo "=== [bootstrap] Hardware & OS Inventory ==="
echo "Host: $(hostname) | Kernel: $(uname -r) | NPROC: $(nproc) | User: $(whoami)"
free -h || true
PY_VER=$(python3 - <<'PY'
import sys
print(f"py{sys.version_info.major}{sys.version_info.minor}")
PY
)
GLIBC_VER=$(ldd --version | awk 'NR==1{v=$NF} END{print v}')
ISA_TAG=$(python3 - <<'PY'
flags = open("/proc/cpuinfo").read()
if "avx512" in flags:
    print("avx512")
elif "avx2" in flags:
    print("avx2")
else:
    print("generic")
PY
)
echo "Python=$PY_VER Glibc=$GLIBC_VER CPU_ISA=$ISA_TAG"

# 1. Unpack ygopro-scripts & link scripts/ assets
if [ -f "$REPO/assets/ygopro_scripts.tar.gz" ] && [ ! -d "$REPO/assets/script" ]; then
  echo "[bootstrap] Extracting ygopro_scripts.tar.gz -> assets/script..."
  mkdir -p "$REPO/assets/script"
  tar -xzf "$REPO/assets/ygopro_scripts.tar.gz" -C "$REPO/assets/script"
fi
mkdir -p "$REPO/scripts" "$REPO/runs_s2/fleet_pool" "$REPO/checkpoints"
ln -sfn ../assets/script "$REPO/scripts/script" 2>/dev/null || true
ln -sfn ../assets/locale/en/cards.cdb "$REPO/scripts/cards.cdb" 2>/dev/null || true

# 2. User-site Python dependencies (Ubuntu 22.04 TPU VM has Python 3.10 without python3-venv)
echo "[bootstrap] Checking user-site JAX/Flax + lightweight RL dependencies..."
if ! python3 -c "import numpy, jax, flax, optax; assert numpy.__version__.startswith('1.'); assert jax.__version__ == '0.4.30'" 2>/dev/null; then
  echo "[bootstrap] Installing numpy<2, jax[tpu]==0.4.30, flax==0.8.5, optax==0.2.5..."
  python3 -m pip install --user -q "numpy<2" "jax[tpu]==0.4.30" "flax==0.8.5" "optax==0.2.5" \
    -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
else
  echo "CORE_TPU_STACK_OK"
fi

MISSING_PKGS=$(python3 - <<'PY'
import importlib
mapping = [
    ("tyro", "tyro"),
    ("rich", "rich"),
    ("dm_env", "dm-env"),
    ("gym", "gym>=0.26,<0.27"),
    ("gymnasium", "gymnasium"),
    ("optree", "optree"),
    ("scipy", "scipy"),
]
miss = []
for mod, pkg in mapping:
    try:
        importlib.import_module(mod)
    except Exception:
        miss.append(pkg)
print(" ".join(miss))
PY
)
if [ -n "$MISSING_PKGS" ]; then
  echo "[bootstrap] Installing missing user-site packages: $MISSING_PKGS"
  python3 -m pip install --user -q $MISSING_PKGS
else
  echo "LIGHT_PKGS_OK"
fi

# Register repo & ygoenv in user site-packages so `python3 -u cleanba_p3_league.py` resolves cleanly
REPO="$REPO" python3 - <<'PY'
import os, pathlib, site
r = os.environ["REPO"]
d = pathlib.Path(site.getusersitepackages())
d.mkdir(parents=True, exist_ok=True)
p = d / "ygoai_paths.pth"
p.write_text(f"{r}/ygoenv\n{r}\n")
print("[bootstrap] Registered", p)
PY

# 3. TPU JAX + Flax bfloat16 smoke check
python3 - <<'PY'
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

devs = jax.devices("tpu")
assert len(devs) >= 1, f"No TPU devices found: {jax.devices()}"
x = jnp.ones((64, 64), jnp.bfloat16) @ jnp.ones((64, 64), jnp.bfloat16)
x.block_until_ready()
_ = nn.Dense(4).init(jax.random.PRNGKey(0), jnp.ones((1, 4), jnp.bfloat16))
ms = devs[0].memory_stats() or {}
hbm_gib = round(ms.get("bytes_limit", 0) / (1024 ** 3), 2)
print("JAX_TPU_OK:", devs, "HBM_LIMIT_GIB:", hbm_gib)
PY

# 4. Safe 3-tier ygopro_ygoenv.so resolution (hashed by C++ source so stale binaries are NEVER reused)
YGOPRO_H_SHA=$(sha256sum "$REPO/ygoenv/ygoenv/ygopro/ygopro.h" | awk '{print substr($1,1,12)}')
SRC_HASH=$(cd "$REPO/ygoenv/ygoenv/ygopro" && sha256sum patch_ocgcore.py phase_c_obs.h search_session.h ygopro.cpp ygopro.h ygopro_messages.inl ygopro_types.h | sha256sum | awk '{print substr($1,1,10)}')
echo "[bootstrap] ygopro.h sha256_12=$YGOPRO_H_SHA SRC_HASH=$SRC_HASH"
SO_KEY="ygopro_ygoenv_2026_s3_${PY_VER}_glibc${GLIBC_VER}_${ISA_TAG}_${SRC_HASH}.so"
CACHED_SO="$CACHE_DIR/$SO_KEY"
WSL_SO="$REPO/.wsl_so_candidate/ygopro_ygoenv.so"
OUT_SO="$REPO/ygoenv/ygoenv/ygopro/ygopro_ygoenv.so"

test_ygoenv_so() {
  (
    cd "$REPO/scripts"
    python3 - <<'PY'
import numpy as np
import ygoenv
import ygoenv.ygopro as yg
from ygoai.utils import init_ygopro

assert hasattr(yg, "set_deck_weights"), "ygopro_ygoenv.so missing set_deck_weights"
assert hasattr(yg, "set_plr_seeds"), "ygopro_ygoenv.so missing set_plr_seeds"
assert "env_exceptions" in yg.get_profile_stats(), "ygopro_ygoenv.so missing env_exceptions stats"
assert "lua_errors" in yg.get_profile_stats(), "ygopro_ygoenv.so missing lua_errors stats"
assert "options_truncated" in yg.get_profile_stats(), "ygopro_ygoenv.so missing options_truncated stats"
assert "lua_guard_trips" in yg.get_profile_stats(), "ygopro_ygoenv.so missing lua_guard_trips stats"

_, dnames = init_ygopro("YGOPro-v1", "english", "../assets/deck_md_2026", "code_list.txt", return_deck_names=True)
yg.reset_profile_stats()
# Real-Effects Gate: verify Branded Turn-1 executes real Lua card activations with 0 lua_errors!
from ygoenv.ygopro.ygopro_ygoenv import YGOSearchSession
_sess = YGOSearchSession("Branded", "Branded", max_options=48, max_cards=64, n_history_actions=48,
                         num_threads=2, choose_turn_order=True, public_event_history=True, deck_order_critic=True)
assert hasattr(_sess, "clone_branches") and hasattr(_sess, "active_branches"), "CRITICAL: V5 YGOSearchSession missing clone_branches!"
_obs, _info = _sess.reset("Branded", "Branded", fixed_seed=12345)
_has_activate = False
for _st in range(10):
    _no = int(_info["num_options"])
    if np.any(_obs["actions_"][:_no, 4] == 8):  # ActionAct::Activate == 8
        _has_activate = True
        break
    _obs, _, _dn, _info = _sess.step(0)
    if _dn:
        break
_ps_gate = yg.get_profile_stats()
assert _has_activate, "CRITICAL: Branded Turn-1 had ZERO card Activations (Lua scripts failed to load!)"
assert _ps_gate["lua_errors"] == 0, f"CRITICAL: lua_errors={_ps_gate['lua_errors']}"

envs = ygoenv.make(
    task_id="YGOPro-v1",
    env_type="gymnasium",
    num_envs=2,
    num_threads=1,
    seed=0,
    deck1="random",
    deck2="random",
    max_options=48,
    max_cards=64,
    n_history_actions=48,
    choose_turn_order=True,
    public_event_history=True,
    crn_group_size=2,
    crn_sp_env_count=1,
    deck_order_critic=True,
    deck_order_top_k=8,
    toggle_domain_rand=True,
    enable_toggle_control=False,
)
obs, info = envs.reset()
assert "first_seat" in info and "deal_seed" in info, "ygopro_ygoenv.so missing CRN/turn-order info keys"
for _ in range(3):
    n_opts = np.maximum(1, info["num_options"])
    acts = np.zeros_like(n_opts)
    obs, rew, term, trunc, info = envs.step(acts)
envs.close()
print(f"YGOENV_SO_OK: decks={len(dnames)} d1={info['deck'][0]} d2={info['deck'][1]} dyn={obs['global_'].shape}")
PY
  )
}

SO_READY=0
if [ -f "$CACHED_SO" ]; then
  echo "[bootstrap] Tier 1: Testing cached GCP TPU .so ($CACHED_SO)..."
  cp -f "$CACHED_SO" "$OUT_SO"
  if test_ygoenv_so; then
    SO_READY=1
  else
    echo "[bootstrap] Tier 1 cached .so failed test; discarding."
    rm -f "$CACHED_SO" "$OUT_SO"
  fi
fi

if [ "$SO_READY" -eq 0 ] && [ "$PY_VER" = "py310" ] && [ "$GLIBC_VER" = "2.35" ] && [ -f "$WSL_SO" ] && [ -f "$WSL_SO.hash" ] && [ "$(cat "$WSL_SO.hash" 2>/dev/null)" = "$SRC_HASH" ]; then
  echo "[bootstrap] Tier 2: Testing WSL2 .so candidate ($WSL_SO) on TPU CPU ISA ($ISA_TAG)..."
  cp -f "$WSL_SO" "$OUT_SO"
  if test_ygoenv_so; then
    echo "[bootstrap] Tier 2 WSL2 .so verified! Saving to $CACHED_SO..."
    cp -f "$OUT_SO" "$CACHED_SO"
    SO_READY=1
  else
    echo "[bootstrap] WSL2 .so incompatible on TPU CPU ISA; falling back to native $(nproc)-core compile..."
    rm -f "$OUT_SO"
  fi
fi

if [ "$SO_READY" -eq 0 ]; then
  echo "[bootstrap] Tier 3: Installing build tools & compiling ygopro_ygoenv.so (-O3 -march=native -flto=auto) across $(nproc) vCPU..."
  if ! (ldconfig -p 2>/dev/null | grep -q libmimalloc.so.2) || ! command -v g++ >/dev/null || ! command -v cmake >/dev/null || ! command -v ninja >/dev/null; then
    sudo apt-get update -qq
    DEBIAN_FRONTEND=noninteractive sudo apt-get install -y -qq g++ cmake ninja-build libmimalloc2.0 curl >/dev/null
  fi

  mkdir -p "$DEPS"
  cd "$DEPS"
  CORE_SHA="5b97f8c4fb567c4e71716f5e11ba0e2a172b1981"
  if [ ! -d ygopro-core ] || [ "$(git -C ygopro-core rev-parse HEAD 2>/dev/null || echo none)" != "$CORE_SHA" ]; then
    rm -rf ygopro-core
    git clone --depth 1 https://github.com/Fluorohydride/ygopro-core.git ygopro-core
    ACTUAL_CORE=$(git -C ygopro-core rev-parse HEAD)
    if [ "$ACTUAL_CORE" != "$CORE_SHA" ]; then
      git -C ygopro-core fetch --depth 1 origin "$CORE_SHA"
      git -C ygopro-core checkout "$CORE_SHA"
    fi
  fi
  [ -d lua-5.4.7 ] || (curl -sSL https://www.lua.org/ftp/lua-5.4.7.tar.gz -o lua.tar.gz && tar -xzf lua.tar.gz)
  [ -d fmt-10.2.1 ] || (curl -sSL https://github.com/fmtlib/fmt/archive/refs/tags/10.2.1.tar.gz -o fmt.tar.gz && tar -xzf fmt.tar.gz)
  [ -d concurrentqueue-1.0.4 ] || (curl -sSL https://github.com/cameron314/concurrentqueue/archive/refs/tags/v1.0.4.tar.gz -o cq.tar.gz && tar -xzf cq.tar.gz)
  [ -d unordered_dense-4.4.0 ] || (curl -sSL https://github.com/martinus/unordered_dense/archive/refs/tags/v4.4.0.tar.gz -o ud.tar.gz && tar -xzf ud.tar.gz)
  [ -d SQLiteCpp-3.2.1 ] || (curl -sSL https://github.com/SRombauts/SQLiteCpp/archive/refs/tags/3.2.1.tar.gz -o scpp.tar.gz && tar -xzf scpp.tar.gz)
  [ -d glog-0.6.0 ] || (curl -sSL https://github.com/google/glog/archive/refs/tags/v0.6.0.tar.gz -o glog.tar.gz && tar -xzf glog.tar.gz)

  python3 -c 'import pybind11' 2>/dev/null || python3 -m pip install --user -q "pybind11>=2.13"

  BUILD="$DEPS/build_lto"
  INC="$DEPS/include"
  mkdir -p "$BUILD/obj_lua" "$BUILD/obj_core" "$BUILD/obj_sqlcpp" "$BUILD/obj_fmt" "$BUILD/glog_build" "$INC/concurrentqueue/moodycamel"
  cp -f "$DEPS/concurrentqueue-1.0.4"/*.h "$INC/concurrentqueue/moodycamel/"
  ln -sfn "$DEPS/fmt-10.2.1/include/fmt" "$INC/fmt"
  ln -sfn "$DEPS/unordered_dense-4.4.0/include/ankerl" "$INC/ankerl"
  ln -sfn "$DEPS/SQLiteCpp-3.2.1/include/SQLiteCpp" "$INC/SQLiteCpp"
  cp -f "$DEPS/SQLiteCpp-3.2.1/sqlite3/sqlite3.h" "$INC/sqlite3.h"
  ln -sfn "$DEPS/ygopro-core" "$INC/ygopro-core"

  grep -q '#include <cstring>' "$DEPS/ygopro-core/field.h" || sed -i '1i #include <cstring>' "$DEPS/ygopro-core/field.h"
  if ! grep -q 'YGOAI_LUA_EXTERN_C' "$DEPS/ygopro-core/interpreter.h"; then
    python3 - <<PY
import glob, os, re
core = "$DEPS/ygopro-core"
for pat in ("*.h", "*.cpp"):
    for p in sorted(glob.glob(os.path.join(core, pat))):
        s = open(p).read()
        if "YGOAI_LUA_EXTERN_C" in s:
            continue
        if pat == "*.h" and os.path.basename(p) == "ocgapi.h":
            continue
        lines = s.splitlines(keepends=True)
        out = []
        i = 0
        changed = False
        while i < len(lines):
            if re.match(r'^\s*#\s*include\s*<(lua|lauxlib|lualib)\.h>', lines[i]):
                if i > 0 and 'extern "C"' in lines[i - 1]:
                    out.append(lines[i])
                    i += 1
                    continue
                changed = True
                out.append('// YGOAI_LUA_EXTERN_C\nextern "C" {\n')
                while i < len(lines) and re.match(r'^\s*#\s*include\s*<(lua|lauxlib|lualib)\.h>', lines[i]):
                    out.append(lines[i])
                    i += 1
                out.append('}\n')
            else:
                out.append(lines[i])
                i += 1
        if changed:
            open(p, "w").write("".join(out))
PY
  fi
  python3 "$REPO/ygoenv/ygoenv/ygopro/patch_ocgcore.py" "$DEPS/ygopro-core"

  LTO="-O3 -march=native -flto=auto -fPIC"
  _pids=()
  for f in $(ls "$DEPS/lua-5.4.7/src"/*.c | grep -vE '/(lua|luac)\.c$'); do
    gcc $LTO -DLUA_USE_LINUX -c "$f" -o "$BUILD/obj_lua/$(basename "${f%.c}.o")" & _pids+=($!)
  done
  gcc $LTO -DSQLITE_THREADSAFE=1 -c "$DEPS/SQLiteCpp-3.2.1/sqlite3/sqlite3.c" -o "$BUILD/obj_sqlcpp/sqlite3.o" & _pids+=($!)
  for f in "$DEPS/SQLiteCpp-3.2.1/src"/*.cpp; do
    g++ $LTO -std=c++17 -I"$DEPS/SQLiteCpp-3.2.1/include" -I"$DEPS/SQLiteCpp-3.2.1/sqlite3" -c "$f" -o "$BUILD/obj_sqlcpp/$(basename "${f%.cpp}.o")" & _pids+=($!)
  done
  g++ $LTO -std=c++17 -I"$DEPS/fmt-10.2.1/include" -c "$DEPS/fmt-10.2.1/src/format.cc" -o "$BUILD/obj_fmt/format.o" & _pids+=($!)
  g++ $LTO -std=c++17 -I"$DEPS/fmt-10.2.1/include" -c "$DEPS/fmt-10.2.1/src/os.cc" -o "$BUILD/obj_fmt/os.o" & _pids+=($!)
  for _p in "${_pids[@]}"; do wait "$_p"; done
  gcc-ar rcs "$BUILD/liblua54.a" "$BUILD/obj_lua/"*.o
  gcc-ar rcs "$BUILD/libsqlitecpp_all.a" "$BUILD/obj_sqlcpp/"*.o
  gcc-ar rcs "$BUILD/libfmt.a" "$BUILD/obj_fmt/"*.o

  cmake -S "$DEPS/glog-0.6.0" -B "$BUILD/glog_build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DWITH_GFLAGS=OFF -DWITH_UNWIND=OFF -DBUILD_TESTING=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_INSTALL_PREFIX="$DEPS/install"
  cmake --build "$BUILD/glog_build" -j"$(nproc)"
  cmake --install "$BUILD/glog_build"
  cp -f "$DEPS/install/lib/"libglog*.a "$BUILD/libglog.a"
  cp -rn "$DEPS/install/include/glog" "$INC/"

  _pids=()
  for f in "$DEPS/ygopro-core"/*.cpp; do
    g++ $LTO -std=c++17 -I"$DEPS/lua-5.4.7/src" -I"$DEPS/ygopro-core" -c "$f" -o "$BUILD/obj_core/$(basename "${f%.cpp}.o")" & _pids+=($!)
  done
  for _p in "${_pids[@]}"; do wait "$_p"; done
  gcc-ar rcs "$BUILD/libygopro_core.a" "$BUILD/obj_core/"*.o

  PY_INCS=$(python3 -m pybind11 --includes)
  g++ $LTO -std=c++17 -shared $PY_INCS -I"$REPO/ygoenv" -I"$INC" -I"$DEPS/lua-5.4.7/src" \
    "$REPO/ygoenv/ygoenv/ygopro/ygopro.cpp" \
    "$BUILD/libygopro_core.a" "$BUILD/libsqlitecpp_all.a" "$BUILD/libfmt.a" "$BUILD/libglog.a" "$BUILD/liblua54.a" \
    -lpthread -ldl -o "$OUT_SO"
  test_ygoenv_so
  cp -f "$OUT_SO" "$CACHED_SO"
fi

echo "[bootstrap] READY (CACHED_SO=$CACHED_SO)"
