#!/usr/bin/env python3
"""Idempotent patches applied to pinned Fluorohydride/ygopro-core (5b97f8c4) before building ygopro_ygoenv.so.

Shared single source of truth across tools/colab_bootstrap.sh, tools/gcp_tpu_bootstrap.sh,
and tools/build_ygopro_so.sh so Colab, GCP TPU, and WSL2 always build identical core guards (V4):
  1. LUA_GCGEN(20, 200) generational GC in interpreter::interpreter.
  2. YGOAI_LUA_BYTECODE_CACHE: switch luaL_loadbufferx(..., "t") -> "bt" so init_module()
     can pre-compile constant/utility/procedure + card scripts into Lua 5.4 bytecode (strip=0),
     eliminating ~205 KB+ of Lua text re-parsing on every duel reset / YGOSearchSession spawn.
  3. YGOAI_LUA_GUARD (V4): thread-local lua_sethook(LUA_MASKCOUNT, 500000) with a single-decision
     100M-instruction budget (200 * 500k, ~5s worst case) per process() call, plus a latched
     per-process() flag g_ygoai_proc_tripped (0=ok, 1=instr, 2=group, 3=proc) that is NOT reset
     on lua_error:
       - On the first trip inside process(), increments the matching atomic counter ONCE, emits
         YGOAI_LUA_INSTR_LIMIT / YGOAI_GROUP_LIMIT with exact file:line, and drops LUA_MASKCOUNT
         from 500,000 -> 1 so every remaining sibling lua_pcall (e.g. g:IsExists in SynMix or
         CheckGroupRecursiveCapture) aborts on bytecode instruction #1 (O(D*N) < 0.1 ms linear
         unwind instead of O(N^D) multi-minute watchdog stalls observed in Wave 9 a1/a2!).
       - Subsequent sibling unwinds emit YGOAI_LUA_INSTR_ABORT (suppressed in ygopro.h so
         lua_errors counts distinct tripped decisions, not sibling cascades).
       - ocgapi.cpp checks ygoai_is_proc_tripped() and returns PROCESSOR_END immediately, and
         restores LUA_MASKCOUNT=500,000 on both lua_state and current_state at the next process().
  4. YGOAI_GROUP_LIMIT (V4): abort catastrophic runaway Lua group allocation in duel::register_group
     when groups.size() >= 4,000,000 inside a protected Lua call/coroutine (lua->call_depth > 0),
     and return PROCESSOR_END in ocgapi.cpp if _ygoai_guard > 25000 or pd->groups.size() >= 4,000,000.
     (Wave 9 peak max_seen_groups across 149.95M steps was 616,931 -> 6.5x headroom at 4M.)
"""
from __future__ import annotations

import pathlib
import re
import sys

MAX_GROUPS = 4000000
MAX_PROC_ITERS = 25000
LUA_HOOK_STEP = 500000
LUA_ABORT_HOOK_STEP = 1
LUA_MAX_TICKS = 200  # 200 * 500,000 = 100,000,000 Lua VM instrs total per process() (~5s cap)

LUA_AUXLIB_INC = '// YGOAI_LUA_AUXLIB_INC\nextern "C" {\n#include <lauxlib.h>\n}\n'

LUA_GUARD_BLOCK = f"""
// YGOAI_LUA_GUARD_V4
#include <atomic>
#include <cstdint>
static thread_local uint64_t g_ygoai_lua_ticks = 0;
static thread_local int g_ygoai_proc_tripped = 0; // 0=ok, 1=instr, 2=group, 3=proc
static constexpr int kYgoaiLuaHookStep = {LUA_HOOK_STEP};
static constexpr int kYgoaiLuaAbortHookStep = {LUA_ABORT_HOOK_STEP};
static constexpr uint64_t kYgoaiLuaMaxTicks = {LUA_MAX_TICKS}; // 100M Lua VM instrs per process()
static std::atomic<uint64_t> g_ygoai_lua_instr_trips{{0}};
static std::atomic<uint64_t> g_ygoai_lua_group_trips{{0}};
static std::atomic<uint64_t> g_ygoai_proc_guard_trips{{0}};
static std::atomic<uint64_t> g_ygoai_max_seen_groups{{0}};
static std::atomic<uint64_t> g_ygoai_max_lua_ticks{{0}};
static inline void ygoai_update_max(std::atomic<uint64_t>& dst, uint64_t val) {{
\tuint64_t cur = dst.load(std::memory_order_relaxed);
\twhile (val > cur && !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {{
\t}}
}}
extern "C" void ygoai_reset_lua_ticks() {{
\tg_ygoai_lua_ticks = 0;
\tg_ygoai_proc_tripped = 0;
}}
extern "C" int ygoai_is_proc_tripped() {{
\treturn g_ygoai_proc_tripped;
}}
extern "C" int ygoai_trip_proc(int reason) {{
\tif (g_ygoai_proc_tripped != 0) {{
\t\treturn 0;
\t}}
\tg_ygoai_proc_tripped = reason;
\tif (reason == 1) {{
\t\tg_ygoai_lua_instr_trips.fetch_add(1, std::memory_order_relaxed);
\t}} else if (reason == 2) {{
\t\tg_ygoai_lua_group_trips.fetch_add(1, std::memory_order_relaxed);
\t}} else if (reason == 3) {{
\t\tg_ygoai_proc_guard_trips.fetch_add(1, std::memory_order_relaxed);
\t}}
\treturn 1;
}}
extern "C" void ygoai_observe_groups(uint64_t n) {{
\tygoai_update_max(g_ygoai_max_seen_groups, n);
}}
extern "C" uint64_t ygoai_get_lua_instr_trips() {{
\treturn g_ygoai_lua_instr_trips.load(std::memory_order_relaxed);
}}
extern "C" uint64_t ygoai_get_lua_group_trips() {{
\treturn g_ygoai_lua_group_trips.load(std::memory_order_relaxed);
}}
extern "C" uint64_t ygoai_get_proc_guard_trips() {{
\treturn g_ygoai_proc_guard_trips.load(std::memory_order_relaxed);
}}
extern "C" uint64_t ygoai_get_lua_guard_trips() {{
\treturn ygoai_get_lua_instr_trips() + ygoai_get_lua_group_trips() + ygoai_get_proc_guard_trips();
}}
extern "C" uint64_t ygoai_get_max_seen_groups() {{
\treturn g_ygoai_max_seen_groups.load(std::memory_order_relaxed);
}}
extern "C" uint64_t ygoai_get_max_lua_ticks() {{
\treturn g_ygoai_max_lua_ticks.load(std::memory_order_relaxed);
}}
extern "C" void ygoai_reset_lua_guard_trips() {{
\tg_ygoai_lua_instr_trips.store(0, std::memory_order_relaxed);
\tg_ygoai_lua_group_trips.store(0, std::memory_order_relaxed);
\tg_ygoai_proc_guard_trips.store(0, std::memory_order_relaxed);
\tg_ygoai_max_seen_groups.store(0, std::memory_order_relaxed);
\tg_ygoai_max_lua_ticks.store(0, std::memory_order_relaxed);
}}
extern "C" void ygoai_lua_count_hook(lua_State* L, lua_Debug* /*ar*/) {{
\tif (__builtin_expect(g_ygoai_proc_tripped != 0, 0)) {{
\t\tif (lua_gethookcount(L) != kYgoaiLuaAbortHookStep) {{
\t\t\tlua_sethook(L, ygoai_lua_count_hook, LUA_MASKCOUNT, kYgoaiLuaAbortHookStep);
\t\t}}
\t\tlua_pushliteral(L, "YGOAI_LUA_INSTR_ABORT");
\t\tlua_error(L);
\t}}
\tuint64_t ticks = ++g_ygoai_lua_ticks;
\tygoai_update_max(g_ygoai_max_lua_ticks, ticks);
\tif (__builtin_expect(ticks > kYgoaiLuaMaxTicks, 0)) {{
\t\t// Latch tripped without resetting g_ygoai_lua_ticks; drop hook step to 1 so remaining
\t\t// sibling lua_pcall frames abort on instruction #1 (O(D*N) unwind, no exponential stall).
\t\tint first = ygoai_trip_proc(1);
\t\tlua_sethook(L, ygoai_lua_count_hook, LUA_MASKCOUNT, kYgoaiLuaAbortHookStep);
\t\tif (first) {{
\t\t\tluaL_where(L, 1);
\t\t\tlua_pushliteral(L, "YGOAI_LUA_INSTR_LIMIT (100M instrs in single process())");
\t\t\tlua_concat(L, 2);
\t\t}} else {{
\t\t\tlua_pushliteral(L, "YGOAI_LUA_INSTR_ABORT");
\t\t}}
\t\tlua_error(L);
\t}}
}}
"""

OCGAPI_H_BLOCK = """
#ifndef YGOAI_CORE_GUARD_DECLS
#define YGOAI_CORE_GUARD_DECLS
#include <stdint.h>
#define YGOAI_CORE_GUARD_V4 1
{bytecode_define}#ifdef __cplusplus
extern "C" {{
#endif
int ygoai_is_proc_tripped(void);
uint64_t ygoai_get_lua_guard_trips(void);
uint64_t ygoai_get_lua_instr_trips(void);
uint64_t ygoai_get_lua_group_trips(void);
uint64_t ygoai_get_proc_guard_trips(void);
uint64_t ygoai_get_max_seen_groups(void);
uint64_t ygoai_get_max_lua_ticks(void);
void ygoai_reset_lua_guard_trips(void);
#ifdef __cplusplus
}}
#endif
#endif // YGOAI_CORE_GUARD_DECLS
"""


def _write_lf(p: pathlib.Path, s: str) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(s)


def _check_not_stale_old_guard(core_dir: pathlib.Path) -> None:
    ocg_h = core_dir / "ocgapi.h"
    if ocg_h.exists():
        txt = ocg_h.read_text(encoding="utf-8", errors="replace")
        if ("YGOAI_CORE_GUARD_V2" in txt or "YGOAI_CORE_GUARD_V3" in txt) and "YGOAI_CORE_GUARD_V4" not in txt:
            raise RuntimeError(
                f"Stale V2/V3-patched ygopro-core detected in {core_dir}. "
                f"Reset the whole directory before rebuilding (e.g. git -C {core_dir} checkout -- .) "
                f"so YGOAI_LUA_EXTERN_C also re-applies cleanly."
            )


def patch_interpreter_cpp(core_dir: pathlib.Path) -> bool:
    p = core_dir / "interpreter.cpp"
    s = p.read_text(encoding="utf-8")
    changed = False

    if "YGOAI_LUA_GUARD_V4" not in s:
        assert "YGOAI_LUA_GUARD" not in s, f"Stale V2/V3 YGOAI_LUA_GUARD in {p}; run git -C {core_dir} checkout -- ."
        anchor = '#include "interpreter.h"'
        assert anchor in s, f"Missing {anchor!r} in {p}"
        s = s.replace(anchor, anchor + "\n" + LUA_AUXLIB_INC + LUA_GUARD_BLOCK, 1)
        changed = True
    elif "YGOAI_LUA_AUXLIB_INC" not in s:
        s = s.replace("// YGOAI_LUA_GUARD_V4", LUA_AUXLIB_INC + "// YGOAI_LUA_GUARD_V4", 1)
        changed = True

    proc_needle = 'load_script("./script/procedure.lua");'
    assert proc_needle in s, f"Missing {proc_needle!r} in {p}"
    if "LUA_GCGEN" not in s:
        s = s.replace(proc_needle, proc_needle + "\n\tlua_gc(lua_state, LUA_GCGEN, 20, 200);", 1)
        changed = True

    if "lua_sethook(lua_state, ygoai_lua_count_hook" not in s:
        gc_needle = "lua_gc(lua_state, LUA_GCGEN, 20, 200);"
        assert gc_needle in s, f"Missing {gc_needle!r} in {p}"
        s = s.replace(
            gc_needle,
            gc_needle
            + "\n\tygoai_reset_lua_ticks();"
            + "\n\tlua_sethook(lua_state, ygoai_lua_count_hook, LUA_MASKCOUNT, kYgoaiLuaHookStep);",
            1,
        )
        changed = True

    # Enable binary+text loading so init_module() pre-compiled Lua bytecode (strip=0) is accepted.
    bytecode_ok = False
    if "YGOAI_LUA_BYTECODE_CACHE" in s:
        bytecode_ok = True
    else:
        s_new, n_sub = re.subn(
            r'(luaL_loadbufferx\s*\([^;]*?,\s*)"t"(\s*\))',
            r'\1"bt" /* YGOAI_LUA_BYTECODE_CACHE */\2',
            s,
        )
        if n_sub > 0:
            s = s_new
            changed = True
            bytecode_ok = True
        elif "luaL_loadbuffer(" in s or '"bt"' in s:
            bytecode_ok = True

    if changed:
        _write_lf(p, s)
    print(f"[patch_ocgcore] interpreter.cpp ok (V4, changed={changed}, bytecode_bt={bytecode_ok})")
    return bytecode_ok


def patch_ocgapi_h(core_dir: pathlib.Path, bytecode_ok: bool) -> None:
    p = core_dir / "ocgapi.h"
    s = p.read_text(encoding="utf-8")
    if "YGOAI_CORE_GUARD_V4" in s:
        print("[patch_ocgcore] ocgapi.h already patched (V4)")
        return
    bc_def = "#define YGOAI_LUA_BYTECODE_CACHE 1\n" if bytecode_ok else ""
    block = OCGAPI_H_BLOCK.format(bytecode_define=bc_def)
    if re.search(r"#endif[^\n]*\s*$", s):
        s = re.sub(r"(#endif[^\n]*\s*)$", block + "\n\\1", s, count=1)
    else:
        s = s.rstrip() + "\n" + block + "\n"
    _write_lf(p, s)
    print(f"[patch_ocgcore] ocgapi.h patched (V4, bytecode_define={bytecode_ok})")


def patch_ocgapi_cpp(core_dir: pathlib.Path) -> None:
    p = core_dir / "ocgapi.cpp"
    s = p.read_text(encoding="utf-8")
    changed = False

    if "YGOAI_PROC_GUARD_V4_DECLS" not in s:
        fwd = (
            '\n// YGOAI_PROC_GUARD_V4_DECLS\n'
            'extern "C" void ygoai_reset_lua_ticks();\n'
            'extern "C" int ygoai_is_proc_tripped();\n'
            'extern "C" int ygoai_trip_proc(int reason);\n'
            'extern "C" void ygoai_lua_count_hook(lua_State* L, lua_Debug* ar);\n'
        )
        # Anchor AFTER interpreter.h so lua_State and lua_Debug are in scope.
        anchor = '#include "interpreter.h"'
        if anchor not in s:
            fwd = '\n#include "interpreter.h"' + fwd
            anchor = '#include "duel.h"'
            if anchor not in s:
                anchor = '#include "ocgapi.h"'
        assert anchor in s, f"Missing {anchor!r} in {p}"
        s = s.replace(anchor, anchor + fwd, 1)
        changed = True

    if "YGOAI_PROC_GUARD_V4_BODY" not in s:
        reset_stmt = (
            "uint32_t _ygoai_guard = 0; /* YGOAI_PROC_GUARD YGOAI_PROC_GUARD_V4_BODY */ "
            "ygoai_reset_lua_ticks(); "
            "if (pd->lua) { "
            f"if (pd->lua->lua_state) lua_sethook(pd->lua->lua_state, ygoai_lua_count_hook, LUA_MASKCOUNT, {LUA_HOOK_STEP}); "
            "if (pd->lua->current_state && pd->lua->current_state != pd->lua->lua_state) "
            f"lua_sethook(pd->lua->current_state, ygoai_lua_count_hook, LUA_MASKCOUNT, {LUA_HOOK_STEP}); "
            "}"
        )
        # Upgrade v1 patch if present, else patch fresh ocgapi.cpp
        if "uint32_t _ygoai_guard = 0; /* YGOAI_PROC_GUARD */" in s:
            s = s.replace("uint32_t _ygoai_guard = 0; /* YGOAI_PROC_GUARD */", reset_stmt, 1)
        else:
            m = re.search(r"\b(uint32_t|uint32)\s+result\s*=\s*0\s*;", s)
            assert m is not None, f"Missing result = 0 in {p}"
            s = s[: m.end()] + " " + reset_stmt + s[m.end() :]

        old_v1_check = "if (++_ygoai_guard > 25000) return PROCESSOR_END;"
        new_v4_check = (
            "if (__builtin_expect(ygoai_is_proc_tripped() != 0, 0)) return PROCESSOR_END; "
            f"if (++_ygoai_guard > {MAX_PROC_ITERS}) {{ ygoai_trip_proc(3); return PROCESSOR_END; }} "
            f"if (pd->groups.size() >= {MAX_GROUPS}) {{ ygoai_trip_proc(2); return PROCESSOR_END; }}"
        )
        if old_v1_check in s:
            s = s.replace(old_v1_check, new_v4_check, 1)
        else:
            proc_call = "result = pd->game_field->process();"
            assert proc_call in s, f"Missing {proc_call!r} in {p}"
            s = s.replace(proc_call, proc_call + " " + new_v4_check, 1)
        changed = True

    if changed:
        _write_lf(p, s)
    print(f"[patch_ocgcore] ocgapi.cpp ok (V4, changed={changed})")


def patch_duel_cpp(core_dir: pathlib.Path) -> None:
    p = core_dir / "duel.cpp"
    s = p.read_text(encoding="utf-8")
    changed = False

    if "YGOAI_GROUP_LIMIT_V4_DECLS" not in s:
        assert "YGOAI_GROUP_LIMIT" not in s, f"Stale V2/V3 YGOAI_GROUP_LIMIT in {p}; run git -C {core_dir} checkout -- ."
        fwd = (
            "\n// YGOAI_GROUP_LIMIT_V4_DECLS\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            + LUA_AUXLIB_INC
            + 'extern "C" int ygoai_trip_proc(int reason);\n'
            + 'extern "C" void ygoai_observe_groups(uint64_t n);\n'
            + 'extern "C" void ygoai_lua_count_hook(lua_State* L, lua_Debug* ar);\n'
        )
        anchor = '#include "interpreter.h"'
        if anchor not in s:
            fwd = '\n#include "interpreter.h"' + fwd
            anchor = '#include "duel.h"'
        assert anchor in s, f"Missing {anchor!r} in {p}"
        s = s.replace(anchor, anchor + fwd, 1)
        changed = True

    if "YGOAI_GROUP_LIMIT_V4_BODY" not in s:
        pat = re.compile(r"(group\s*\*\s*duel::register_group\s*\(\s*group\s*\*\s*(\w+)\s*\)\s*\{)")
        m = pat.search(s)
        assert m is not None, f"Missing duel::register_group in {p}"
        arg = m.group(2)
        guard = (
            "\n\t// YGOAI_GROUP_LIMIT_V4_BODY: track high-water mark and abort only catastrophic runaway (>4M)\n"
            "\tconst size_t _ygoai_gsz = groups.size();\n"
            "\tif (__builtin_expect(_ygoai_gsz > 1024, 0)) {\n"
            "\t\tygoai_observe_groups(static_cast<uint64_t>(_ygoai_gsz));\n"
            f"\t\tif (_ygoai_gsz >= {MAX_GROUPS} && lua && lua->current_state && lua->call_depth > 0) {{\n"
            f"\t\t\tdelete {arg};\n"
            "\t\t\tif (ygoai_trip_proc(2)) {\n"
            f"\t\t\t\tlua_sethook(lua->current_state, ygoai_lua_count_hook, LUA_MASKCOUNT, {LUA_ABORT_HOOK_STEP});\n"
            f'\t\t\t\tluaL_error(lua->current_state, "YGOAI_GROUP_LIMIT (groups=%d sgroups=%d cap={MAX_GROUPS})", '
            "static_cast<int>(_ygoai_gsz), static_cast<int>(sgroups.size()));\n"
            "\t\t\t} else {\n"
            '\t\t\t\tluaL_error(lua->current_state, "YGOAI_LUA_INSTR_ABORT");\n'
            "\t\t\t}\n"
            "\t\t}\n"
            "\t}"
        )
        s = s[: m.end()] + guard + s[m.end() :]
        changed = True

    if changed:
        _write_lf(p, s)
        print(f"[patch_ocgcore] duel.cpp patched (V4, YGOAI_GROUP_LIMIT={MAX_GROUPS})")
    else:
        print("[patch_ocgcore] duel.cpp already patched (V4)")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"Usage: {argv[0]} <ygopro-core-dir>", file=sys.stderr)
        return 2
    core_dir = pathlib.Path(argv[1])
    assert core_dir.is_dir(), f"Not a directory: {core_dir}"
    _check_not_stale_old_guard(core_dir)
    bytecode_ok = patch_interpreter_cpp(core_dir)
    patch_ocgapi_h(core_dir, bytecode_ok)
    patch_ocgapi_cpp(core_dir)
    patch_duel_cpp(core_dir)
    print("[patch_ocgcore] ALL_PATCHES_OK (V4)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
