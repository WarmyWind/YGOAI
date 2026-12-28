#!/usr/bin/env bash
set -euo pipefail

# Bootstrap YGOAI V5 native CUDA/JAX environment on a fresh Linux 1x H100 80GB Lium Pod.
# Usage: bash tools/lium_h100/lium_h100_bootstrap.sh [--repo /root/ygo-agent]

REPO="${HOME}/ygo-agent"
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    *) echo "[lium-boot] Unknown arg: $1" >&2; exit 2 ;;
  esac
done

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

DEPS="${HOME}/ygoai_cpp_deps"
mkdir -p "$DEPS" "$REPO/checkpoints" "$REPO/runs_s2/lium_h100_out" "$REPO/assets/embeddings" "$REPO/assets/script"

echo "=== [lium-boot] 1. Hardware & OS Inventory ==="
echo "Host: $(hostname) | Kernel: $(uname -r) | NPROC: $(nproc) | User: $(whoami)"
free -h || true
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
echo "[lium-boot] Detected GPU: $GPU_NAME"

# Verify engine C++ source hash before doing anything expensive
YH=$(sha256sum "$REPO/ygoenv/ygoenv/ygopro/ygopro.h" | awk '{print substr($1,1,12)}')
SH=$(cd "$REPO/ygoenv/ygoenv/ygopro" && sha256sum patch_ocgcore.py phase_c_obs.h search_session.h ygopro.cpp ygopro.h | sha256sum | awk '{print substr($1,1,10)}')
echo "[lium-boot] ygopro.h=$YH | SRC_HASH=$SH"
[ "$YH" = "dd12ff6321c2" ] || { echo "FATAL: unexpected ygopro.h hash $YH" >&2; exit 1; }
[ "$SH" = "f5b40d35b7" ] || { echo "FATAL: unexpected SRC_HASH $SH" >&2; exit 1; }

echo "=== [lium-boot] 2. Fetch Public Release Assets (10Gbps Direct) & ygopro-scripts ==="
REL_BASE="https://github.com/WarmyWind/YGOAI/releases/download/v0.1-w14-baseline"
if [ ! -f "$REPO/checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model" ]; then
  curl -fsSL "$REL_BASE/s4_d512_8l_w14_phaseC_ws16.flax_model" -o "$REPO/checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model"
  curl -fsSL "$REL_BASE/s4_d512_8l_w14_phaseC_ws16_meta.json" -o "$REPO/checkpoints/s4_d512_8l_w14_phaseC_ws16_meta.json"
fi
if [ ! -f "$REPO/assets/embeddings/md_card_priors_bge_256.npz" ]; then
  curl -fsSL "$REL_BASE/md_card_priors_bge_256.npz" -o "$REPO/assets/embeddings/md_card_priors_bge_256.npz"
fi
echo "8cb65ae55ba5a2ed1cc56443d0c8b20fb5b55e15ed667f3d830e5c325e31dddb  $REPO/checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model" | sha256sum -c -
echo "be0bcbb4b28ca8db6285e636c0abd211a979a36897722e48898c4b010181d1e8  $REPO/assets/embeddings/md_card_priors_bge_256.npz" | sha256sum -c -

if [ ! -f "$REPO/assets/script/c14558127.lua" ]; then
  SCRIPTS_SHA="d9b3e876f8d38cd3793c8e9f2eacf17329fe6470"
  rm -rf /tmp/ygopro_scripts_repo
  git init -q /tmp/ygopro_scripts_repo
  git -C /tmp/ygopro_scripts_repo remote add origin https://github.com/mycard/ygopro-scripts.git
  git -C /tmp/ygopro_scripts_repo fetch --depth 1 -q origin "$SCRIPTS_SHA"
  git -C /tmp/ygopro_scripts_repo checkout -q FETCH_HEAD
  cp -a /tmp/ygopro_scripts_repo/. "$REPO/assets/script/"
  rm -rf /tmp/ygopro_scripts_repo
fi
ln -sfn ../assets/script "$REPO/scripts/script"
ln -sfn ../assets/locale/en/cards.cdb "$REPO/scripts/cards.cdb"
[ -f "$REPO/scripts/script/c14558127.lua" ] || { echo "FATAL: missing scripts/script/c14558127.lua" >&2; exit 1; }
[ -f "$REPO/scripts/cards.cdb" ] || { echo "FATAL: missing scripts/cards.cdb" >&2; exit 1; }

echo "=== [lium-boot] 3. Python CUDA/JAX Stack Verification ==="
PIP_EXTRA=""
if python3 -m pip help install 2>/dev/null | grep -q -- '--break-system-packages'; then
  PIP_EXTRA="--break-system-packages"
fi

if ! python3 -c "import jax, flax, optax, numpy as np; assert np.__version__.startswith('1.'); assert len(jax.devices('gpu')) >= 1" 2>/dev/null; then
  echo "[lium-boot] Installing numpy<2, jax[cuda12]==0.4.30, flax==0.8.5, optax==0.2.5..."
  python3 -m pip install $PIP_EXTRA -q "numpy<2" "jax[cuda12]==0.4.30" "flax==0.8.5" "optax==0.2.5" || \
    python3 -m pip install $PIP_EXTRA -q "numpy<2" "jax[cuda12]" "flax==0.8.5" "optax==0.2.5"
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
    ("pybind11", "pybind11>=2.13"),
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
  echo "[lium-boot] Installing missing packages: $MISSING_PKGS"
  python3 -m pip install $PIP_EXTRA -q $MISSING_PKGS
fi

REPO="$REPO" python3 - <<'PY'
import os, pathlib, site
r = os.environ["REPO"]
sp = site.getsitepackages()[0] if os.geteuid() == 0 else site.getusersitepackages()
d = pathlib.Path(sp)
d.mkdir(parents=True, exist_ok=True)
p = d / "ygoai_paths.pth"
p.write_text(f"{r}/ygoenv\n{r}\n", encoding="utf-8")
print("[lium-boot] Registered", p)
PY

python3 - <<'PY'
import jax, jax.numpy as jnp, flax.linen as nn, optax
devs = jax.devices("gpu")
assert len(devs) >= 1, f"No CUDA GPU devices found: {jax.devices()}"
x = jnp.ones((128, 128), jnp.bfloat16) @ jnp.ones((128, 128), jnp.bfloat16)
x.block_until_ready()
_ = nn.Dense(4).init(jax.random.PRNGKey(0), jnp.ones((1, 4), jnp.bfloat16))
ms = devs[0].memory_stats() or {}
hbm_gib = round(ms.get("bytes_limit", 0) / (1024 ** 3), 2)
print("JAX_CUDA_OK:", jax.__version__, devs, "HBM_LIMIT_GIB:", hbm_gib)
PY

echo "=== [lium-boot] 4. Native Linux -O3 -march=native -flto=auto Build of ygoenv V5 ==="
HAS_PY_H=1
python3 -c "import os, sysconfig; assert os.path.isfile(os.path.join(sysconfig.get_path('include') or '', 'Python.h'))" 2>/dev/null || HAS_PY_H=0
if [ "$HAS_PY_H" -eq 0 ] || ! command -v g++ >/dev/null || ! command -v cmake >/dev/null || ! command -v ninja >/dev/null || ! (ldconfig -p 2>/dev/null | grep -q libmimalloc.so.2); then
  $SUDO apt-get update -qq
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq g++ cmake ninja-build libmimalloc2.0 curl git python3-dev >/dev/null
fi

cd "$DEPS"
CORE_SHA="5b97f8c4fb567c4e71716f5e11ba0e2a172b1981"
if [ ! -d ygopro-core ] || [ "$(git -C ygopro-core rev-parse HEAD 2>/dev/null || echo none)" != "$CORE_SHA" ]; then
  rm -rf ygopro-core
  git clone --depth 1 https://github.com/Fluorohydride/ygopro-core.git ygopro-core
  if [ "$(git -C ygopro-core rev-parse HEAD)" != "$CORE_SHA" ]; then
    git -C ygopro-core fetch --depth 1 origin "$CORE_SHA"
    git -C ygopro-core checkout "$CORE_SHA"
  fi
fi
[ -d lua-5.4.7 ] || (curl -fsSL https://www.lua.org/ftp/lua-5.4.7.tar.gz -o lua.tar.gz && tar -xzf lua.tar.gz)
[ -d fmt-10.2.1 ] || (curl -fsSL https://github.com/fmtlib/fmt/archive/refs/tags/10.2.1.tar.gz -o fmt.tar.gz && tar -xzf fmt.tar.gz)
[ -d concurrentqueue-1.0.4 ] || (curl -fsSL https://github.com/cameron314/concurrentqueue/archive/refs/tags/v1.0.4.tar.gz -o cq.tar.gz && tar -xzf cq.tar.gz)
[ -d unordered_dense-4.4.0 ] || (curl -fsSL https://github.com/martinus/unordered_dense/archive/refs/tags/v4.4.0.tar.gz -o ud.tar.gz && tar -xzf ud.tar.gz)
[ -d SQLiteCpp-3.2.1 ] || (curl -fsSL https://github.com/SRombauts/SQLiteCpp/archive/refs/tags/3.2.1.tar.gz -o scpp.tar.gz && tar -xzf scpp.tar.gz)
[ -d glog-0.6.0 ] || (curl -fsSL https://github.com/google/glog/archive/refs/tags/v0.6.0.tar.gz -o glog.tar.gz && tar -xzf glog.tar.gz)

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
  python3 - "$DEPS/ygopro-core" <<'PY'
import glob, os, re, sys
core = sys.argv[1]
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
OUT_SO="$REPO/ygoenv/ygoenv/ygopro/ygopro_ygoenv.so"
g++ $LTO -std=c++17 -shared $PY_INCS -I"$REPO/ygoenv" -I"$INC" -I"$DEPS/lua-5.4.7/src" \
  "$REPO/ygoenv/ygoenv/ygopro/ygopro.cpp" \
  "$BUILD/libygopro_core.a" "$BUILD/libsqlitecpp_all.a" "$BUILD/libfmt.a" "$BUILD/libglog.a" "$BUILD/liblua54.a" \
  -lpthread -ldl -o "$OUT_SO"

echo "=== [lium-boot] 5. Real-Effects & PTIE V5 Gate ==="
cd "$REPO/scripts"
python3 - <<'PY'
import numpy as np, ygoenv, ygoenv.ygopro as yg
from ygoai.utils import init_ygopro
from ygoenv.ygopro.ygopro_ygoenv import YGOSearchSession

_, dnames = init_ygopro("YGOPro-v1", "english", "../assets/deck_md_2026", "code_list.txt", return_deck_names=True)
yg.reset_profile_stats()
sess = YGOSearchSession("Branded", "Branded", max_options=48, max_cards=64, n_history_actions=48,
                        num_threads=2, choose_turn_order=True, public_event_history=True, deck_order_critic=True)
assert hasattr(sess, "clone_branches") and hasattr(sess, "active_branches")
obs, info = sess.reset("Branded", "Branded", fixed_seed=12345)
has_act = False
for _ in range(10):
    no = int(info["num_options"])
    if np.any(obs["actions_"][:no, 4] == 8):
        has_act = True
        break
    obs, _, dn, info = sess.step(0)
    if dn:
        break
ps = yg.get_profile_stats()
assert has_act, "Branded T1 had ZERO card Activations"
assert ps["lua_errors"] == 0, f"lua_errors={ps['lua_errors']}"
print(f"LIUM_H100_V5_SO_OK: decks={len(dnames)} lua_errors=0 clone_branches=True")
PY
echo "=== LIUM_H100_BOOTSTRAP_READY ==="
