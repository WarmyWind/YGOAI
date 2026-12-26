#!/usr/bin/env bash
set -euo pipefail

# Build ygopro_ygoenv.so with full-chain -O3 -march=native -flto=auto (+ optional 2-pass PGO)
# Usage:
#   bash build_ygopro_so.sh [--rebuild] [--pgo]

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DEPS="${DEPS:-${HOME}/ygoai_cpp_deps}"
BUILD="$DEPS/build_lto"
INC="$DEPS/include"
VENV_PY="${VENV_PY:-python3}"
PGO_DIR="/tmp/ygo_pgo"

REBUILD=0
USE_PGO=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --pgo) USE_PGO=1 ;;
    *) echo "[build] Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

CORE_SRC="$DEPS/ygopro-core-5b97f8c4fb567c4e71716f5e11ba0e2a172b1981"
LUA_SRC="$DEPS/lua-5.4.7/src"
FMT_SRC="$DEPS/fmt-10.2.1"
CQ_SRC="$DEPS/concurrentqueue-1.0.4"
UD_SRC="$DEPS/unordered_dense-4.4.0"
SQLCPP_SRC="$DEPS/SQLiteCpp-3.2.1"
GLOG_SRC="$DEPS/glog-0.6.0"

if [ "$REBUILD" -eq 1 ]; then
  rm -rf "$BUILD"
fi
mkdir -p "$BUILD/obj_lua" "$BUILD/obj_core" "$BUILD/obj_sqlcpp" "$BUILD/obj_fmt" "$BUILD/glog_build" "$INC"

# 1. Prepare header symlinks / copies
mkdir -p "$INC/concurrentqueue/moodycamel"
cp -f "$CQ_SRC"/*.h "$INC/concurrentqueue/moodycamel/"
ln -sfn "$FMT_SRC/include/fmt" "$INC/fmt"
ln -sfn "$UD_SRC/include/ankerl" "$INC/ankerl"
ln -sfn "$SQLCPP_SRC/include/SQLiteCpp" "$INC/SQLiteCpp"
cp -f "$SQLCPP_SRC/sqlite3/sqlite3.h" "$INC/sqlite3.h"
ln -sfn "$CORE_SRC" "$INC/ygopro-core"

# Patch ygopro-core headers + Lua 5.4 generational GC for short-lived duels
if ! grep -q '#include <cstring>' "$CORE_SRC/field.h"; then
  sed -i '1i #include <cstring>' "$CORE_SRC/field.h"
fi
if ! grep -q 'YGOAI_LUA_EXTERN_C' "$CORE_SRC/interpreter.h"; then
  "$VENV_PY" - <<PY
import glob, os, re
core = "$CORE_SRC"
for pat in ("*.h", "*.cpp"):
    for p in sorted(glob.glob(os.path.join(core, pat))):
        s = open(p).read()
        if "YGOAI_LUA_EXTERN_C" in s:
            continue
        if 'extern "C"' in s and pat == "*.h" and os.path.basename(p) == "ocgapi.h":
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
print("[build] Wrapped Lua C includes with extern \"C\" across ygopro-core")
PY
fi
"$VENV_PY" "$REPO_DIR/ygoenv/ygoenv/ygopro/patch_ocgcore.py" "$CORE_SRC"

LTO_FLAGS="-O3 -march=native -flto=auto -fPIC"
NPROC=$(nproc)
PY_INCS=$("$VENV_PY" -m pybind11 --includes)
OUT_SO="$REPO_DIR/ygoenv/ygoenv/ygopro/ygopro_ygoenv.so"

# 2. Build static non-PGO support deps (sqlite3 + SQLiteCpp, fmt, glog) with LTO
if [ ! -f "$BUILD/libsqlitecpp_all.a" ]; then
  echo "[build] Compiling sqlite3 + SQLiteCpp (LTO)..."
  gcc $LTO_FLAGS -DSQLITE_THREADSAFE=1 -c "$SQLCPP_SRC/sqlite3/sqlite3.c" -o "$BUILD/obj_sqlcpp/sqlite3.o"
  _pids=()
  for f in "$SQLCPP_SRC"/src/*.cpp; do
    obj="$BUILD/obj_sqlcpp/$(basename "${f%.cpp}.o")"
    g++ $LTO_FLAGS -std=c++17 -I"$SQLCPP_SRC/include" -I"$SQLCPP_SRC/sqlite3" -c "$f" -o "$obj" & _pids+=($!)
  done
  for _p in "${_pids[@]}"; do wait "$_p"; done
  gcc-ar rcs "$BUILD/libsqlitecpp_all.a" "$BUILD/obj_sqlcpp/"*.o
fi

if [ ! -f "$BUILD/libfmt.a" ]; then
  echo "[build] Compiling fmt 10.2.1 (LTO)..."
  g++ $LTO_FLAGS -std=c++17 -I"$FMT_SRC/include" -c "$FMT_SRC/src/format.cc" -o "$BUILD/obj_fmt/format.o"
  g++ $LTO_FLAGS -std=c++17 -I"$FMT_SRC/include" -c "$FMT_SRC/src/os.cc" -o "$BUILD/obj_fmt/os.o"
  gcc-ar rcs "$BUILD/libfmt.a" "$BUILD/obj_fmt/"*.o
fi

if [ ! -f "$BUILD/libglog.a" ]; then
  echo "[build] Building glog 0.6.0..."
  cmake -S "$GLOG_SRC" -B "$BUILD/glog_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DWITH_GFLAGS=OFF \
    -DWITH_UNWIND=OFF \
    -DBUILD_TESTING=OFF \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_INSTALL_PREFIX="$DEPS/install"
  cmake --build "$BUILD/glog_build" -j"$NPROC"
  cmake --install "$BUILD/glog_build"
  cp -f "$DEPS/install/lib/"libglog*.a "$BUILD/libglog.a"
  cp -rn "$DEPS/install/include/glog" "$INC/"
fi

build_hot_chain() {
  local extra_flags="$1"
  local tag="$2"
  echo "[build:$tag] Compiling Lua 5.4.7 ($extra_flags)..."
  rm -f "$BUILD/obj_lua/"*.o "$BUILD/liblua54.a" "$BUILD/obj_core/"*.o "$BUILD/libygopro_core.a"
  local lua_srcs
  lua_srcs=$(ls "$LUA_SRC"/*.c | grep -vE '/(lua|luac)\.c$')
  local _pids=()
  for f in $lua_srcs; do
    local obj="$BUILD/obj_lua/$(basename "${f%.c}.o")"
    gcc $LTO_FLAGS $extra_flags -DLUA_USE_LINUX -c "$f" -o "$obj" & _pids+=($!)
  done
  for _p in "${_pids[@]}"; do wait "$_p"; done
  gcc-ar rcs "$BUILD/liblua54.a" "$BUILD/obj_lua/"*.o

  echo "[build:$tag] Compiling ygopro-core ($extra_flags)..."
  _pids=()
  for f in "$CORE_SRC"/*.cpp; do
    local obj="$BUILD/obj_core/$(basename "${f%.cpp}.o")"
    g++ $LTO_FLAGS $extra_flags -std=c++17 -I"$LUA_SRC" -I"$CORE_SRC" -c "$f" -o "$obj" & _pids+=($!)
  done
  for _p in "${_pids[@]}"; do wait "$_p"; done
  gcc-ar rcs "$BUILD/libygopro_core.a" "$BUILD/obj_core/"*.o

  echo "[build:$tag] Compiling & linking ygopro_ygoenv.so..."
  g++ $LTO_FLAGS $extra_flags -std=c++17 -shared \
    $PY_INCS \
    -I"$REPO_DIR/ygoenv" \
    -I"$INC" \
    -I"$LUA_SRC" \
    "$REPO_DIR/ygoenv/ygoenv/ygopro/ygopro.cpp" \
    "$BUILD/libygopro_core.a" \
    "$BUILD/libsqlitecpp_all.a" \
    "$BUILD/libfmt.a" \
    "$BUILD/libglog.a" \
    "$BUILD/liblua54.a" \
    -lpthread -ldl \
    -o "$OUT_SO"
}

if [ "$USE_PGO" -eq 1 ]; then
  rm -rf "$PGO_DIR"
  mkdir -p "$PGO_DIR"
  echo "=== [PGO Pass 1/2] Instrumented build ==="
  build_hot_chain "-fprofile-generate=$PGO_DIR -fprofile-update=atomic" "pgo-gen"

  echo "=== [PGO Profile] Collecting multi-deck EnvPool + Search traces ==="
  (
    cd "$REPO_DIR/scripts"
    "$VENV_PY" - <<'PY'
import numpy as np
import ygoenv
from ygoenv.ygopro.ygopro_ygoenv import YGOSearchSession
from ygoai.utils import init_ygopro

init_ygopro("YGOPro-v1", "english", "../assets/deck_md", "code_list.txt")
rng = np.random.default_rng(123)
for oppo in (False, True):
    env = ygoenv.make(
        task_id="YGOPro-v1", env_type="gymnasium",
        num_envs=32, num_threads=12, seed=99 + int(oppo),
        deck1="random", deck2="random", max_options=48, max_cards=64,
        n_history_actions=32, play_mode="self", timeout=0,
        oppo_info=oppo, prune_lossless=True, skip_oppo_hidden_tokens=True,
    )
    obs, info = env.reset()
    for _ in range(300):
        nopts = np.maximum(1, info["num_options"])
        acts = (rng.integers(0, 1000, size=32) % nopts).astype(np.int32)
        obs, rew, term, trunc, info = env.step(acts)
    env.close()

sess = YGOSearchSession("CenturIon", "Voiceless", num_threads=12)
decks = ["CenturIon", "Labrynth", "SkyStrikerAce", "TenyiSword", "Voiceless"]
for i in range(5):
    obs, info = sess.reset(decks[i], decks[(i + 1) % 5], 500 + i)
    for _ in range(40):
        obs, rew, done, info = sess.step(0)
        if done: break
    if not done:
        tp = int(info["to_play"])
        sess.spawn_determinized_branches(tp, [[]]*12, [[]]*12, [[]]*12, list(range(1, 13)), [0]*12)
        for _ in range(4):
            sess.step_branches([0]*12)
        sess.clear_branches()
print("[pgo-profile] Done collecting gcda counts")
PY
  )

  echo "=== [PGO Pass 2/2] Optimized build with gcda ==="
  build_hot_chain "-fprofile-use=$PGO_DIR -fprofile-correction -Wno-missing-profile" "pgo-use"
else
  build_hot_chain "" "lto"
fi

SRC_HASH=$(cd "$REPO_DIR/ygoenv/ygoenv/ygopro" && sha256sum patch_ocgcore.py phase_c_obs.h search_session.h ygopro.cpp ygopro.h ygopro_messages.inl ygopro_types.h | sha256sum | awk '{print substr($1,1,10)}')
printf '%s\n' "$SRC_HASH" > "$OUT_SO.hash"
ls -lh "$OUT_SO"
echo "[build] DONE! (SRC_HASH=$SRC_HASH)"
