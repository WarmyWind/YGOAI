#!/usr/bin/env python3
"""Regression tests for the open-source ygoenv / OCGCore V5 engine invariants.

Usage:
  python tests/test_engine_audit_fixes.py --static-only   # Pure-Python checks (no .so / JAX needed)
  python tests/test_engine_audit_fixes.py                 # Full checks (runs .so smoke + PTIE parity + SearchSession)
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
YGOPRO_H = REPO_ROOT / "ygoenv" / "ygoenv" / "ygopro" / "ygopro.h"


def run_static_checks() -> None:
    ygo_dir_init = YGOPRO_H.parent
    ygo = "\n".join(
        (ygo_dir_init / fn).read_text(encoding="utf-8")
        for fn in ("ygopro_types.h", "ygopro.h", "ygopro_messages.inl")
    )

    # 1. No legacy discard_hand_ flag or random EP discard
    assert "discard_hand_" not in ygo, "discard_hand_ should be completely removed"

    # 2. Buffer sizes match ocgcore constants (P2 #12)
    assert "byte data_[SIZE_MESSAGE_BUFFER]" in ygo, "data_ must use SIZE_MESSAGE_BUFFER"
    assert "byte resp_buf_[SIZE_RETURN_VALUE]" in ygo, "resp_buf_ must use SIZE_RETURN_VALUE"
    assert "byte query_buf_[8192]" in ygo, "query_buf_ must be >= 8192"

    # 3. Every remaining dp_ = dl_ must be inside a truncated-buffer `else { dp_ = dl_; }` guard (P0 #2)
    lines = ygo.splitlines()
    for idx, line in enumerate(lines, 1):
        if re.search(r"\bdp_\s*=\s*dl_\s*;", line):
            prev = lines[idx - 2].strip() if idx >= 2 else ""
            assert prev.startswith("} else") or prev.startswith("else"), (
                f"Unguarded dp_ = dl_ at ygopro.h:{idx}: prev={prev!r} line={line!r}"
            )

    # 4. MSG_POS_CHANGE reads 9 bytes (prevpos extracted from loc_pc >> 24, NOT extra read_u8) (P0 #3)
    m_pos = re.search(r"msg_\s*==\s*MSG_POS_CHANGE\)(.*?)if\s*\(!verbose_\)", ygo, re.S)
    assert m_pos is not None
    assert "(loc_pc >> 24)" in m_pos.group(1), "MSG_POS_CHANGE must unpack prevpos from loc_pc >> 24"
    assert m_pos.group(1).count("read_u8()") == 1, "MSG_POS_CHANGE must call read_u8() only once (for newpos)"

    # 5. float_transform clamps [0, 65535] (P2 #13)
    assert "std::clamp(x, 0, 65535)" in ygo, "float_transform must clamp to [0, 65535]"

    # 5b. SELECT_* zero-cost UI-undo Cancel is strictly suppressed when legal actions exist (P0 loop/reward-hack fix)
    assert "if (legal_actions_.empty() && cancelable)" in ygo, (
        "MSG_SELECT_UNSELECT_CARD must only expose Cancel as a last-resort deadlock escape"
    )
    assert ygo.count("const bool expose_cancel = cancelable && specs.empty();") == 2, (
        "MSG_SELECT_CARD and MSG_SELECT_TRIBUTE must suppress Cancel when specs is non-empty"
    )

    # 10. Wave 9 single .so upgrade checks (Lua guard, DFS cap, counters, bytecode cache, hash parity)
    import subprocess
    import tempfile

    ygo_dir = REPO_ROOT / "ygoenv" / "ygoenv" / "ygopro"
    assert "kMaxDfsNodes = 500000" in ygo, "ygopro.h missing combinations_with_weight2 DFS node cap"
    assert "options_truncated" in ygo and "lua_guard_trips" in ygo, "ygopro.h missing Wave 9 counters"
    assert "YGOAI_LUA_BYTECODE_CACHE" in ygo and "YGOAI_CORE_GUARD_V4" in ygo, "ygopro.h missing core-patch guards (V4)"
    assert "YGOAI_LUA_INSTR_ABORT" in ygo and "OcgLogScope" in ygo, "ygopro.h missing V4 abort dedup / deck log context"
    assert "lua_dump(L, lua_dump_writer, &bc, 0)" in ygo, "compile_lua_chunk must keep strip=0 for file:line traces"

    ygo_cpp = (ygo_dir / "ygopro.cpp").read_text(encoding="utf-8")
    assert '"options_truncated"' in ygo_cpp and '"lua_guard_trips"' in ygo_cpp, "ygopro.cpp must export Wave 9 counters"
    for _k in ('"lua_instr_trips"', '"lua_group_trips"', '"proc_guard_trips"', '"max_seen_groups"', '"max_seen_lua_ticks"'):
        assert _k in ygo_cpp, f"ygopro.cpp missing V3 counter {_k}"

    ss_h = (ygo_dir / "search_session.h").read_text(encoding="utf-8")
    assert "void RunParallel(" in ss_h and "std::exception_ptr" in ss_h, "search_session.h missing exception-safe RunParallel"

    # 10b. V5 single .so checks (clone_branches + turn-choice my_extra + LF-only on all hashed C++/patcher files)
    for hashed_fn in ("patch_ocgcore.py", "phase_c_obs.h", "search_session.h", "ygopro.cpp", "ygopro.h", "ygopro_messages.inl", "ygopro_types.h"):
        assert b"\r" not in (ygo_dir / hashed_fn).read_bytes(), f"{hashed_fn} contains CR/CRLF bytes"
    m_tc = re.search(r"void _write_turn_choice_state\(State &state\)\s*\{(.*?)\n  \}", ygo, re.S)
    assert m_tc is not None, "ygopro.h missing _write_turn_choice_state"
    tc_body = m_tc.group(1)
    assert "my_extra.size()" in tc_body and "LOCATION_EXTRA" in tc_body, (
        "_write_turn_choice_state must write my_extra tokens with LOCATION_EXTRA"
    )
    assert "op_extra.size()" in tc_body, (
        "_write_turn_choice_state must write op_extra tokens for critic-only when !skip_oppo_hidden_tokens_"
    )
    assert "py::dict clone_branches(" in ss_h, "search_session.h missing clone_branches"
    assert "struct BranchReplaySpec" in ss_h and "branch_specs_.clear();" in ss_h, (
        "search_session.h missing BranchReplaySpec lifecycle"
    )
    assert "int active_branches() const" in ss_h and '"branch_indices"' in ss_h, (
        "search_session.h missing active_branches() / branch_indices return key"
    )
    assert '.def("clone_branches",' in ygo_cpp and '.def("active_branches",' in ygo_cpp, (
        "ygopro.cpp missing clone_branches / active_branches pybind bindings"
    )

    expected_hash_files = "sha256sum patch_ocgcore.py phase_c_obs.h search_session.h ygopro.cpp ygopro.h ygopro_messages.inl ygopro_types.h"
    sh_hash_lines = {}
    for sh_name in ("gcp_tpu_bootstrap.sh", "build_ygopro_so.sh"):
        sh_path = REPO_ROOT / "tools" / sh_name
        raw_bytes = sh_path.read_bytes()
        assert b"\r" not in raw_bytes, f"{sh_name} contains CRLF bytes"
        sh_txt = raw_bytes.decode("utf-8")
        assert "patch_ocgcore.py" in sh_txt, f"{sh_name} must invoke patch_ocgcore.py"
        assert expected_hash_files in sh_txt, f"{sh_name} missing canonical relative-path SRC_HASH file list"
        assert re.search(r"^\s*wait\s*$", sh_txt, re.M) is None, f"{sh_name} has bare wait that swallows compile exit codes"
        if sh_name == "gcp_tpu_bootstrap.sh":
            assert sh_txt.rindex("test_ygoenv_so") < sh_txt.rindex('cp -f "$OUT_SO" "$CACHED_SO"')
            assert '"clone_branches"' in sh_txt and '"active_branches"' in sh_txt
        m_h = re.search(r"^SRC_HASH=.*$", sh_txt, re.M)
        assert m_h is not None, f"{sh_name} missing SRC_HASH assignment"
        sh_hash_lines[sh_name] = m_h.group(0)
    assert sh_hash_lines["build_ygopro_so.sh"].split("&&", 1)[1] == sh_hash_lines["gcp_tpu_bootstrap.sh"].split("&&", 1)[1], (
        f"SRC_HASH mismatch: build={sh_hash_lines['build_ygopro_so.sh']!r} vs gcp={sh_hash_lines['gcp_tpu_bootstrap.sh']!r}"
    )

    league_py = (REPO_ROOT / "scripts" / "cleanba_p3_league.py").read_text(encoding="utf-8")
    assert "target_nc = int(args.max_cards) * 2" in league_py and "target_mo = int(args.max_options)" in league_py
    assert '"options_truncated":' in league_py and '"lua_guard_trips":' in league_py

    patcher = ygo_dir / "patch_ocgcore.py"
    assert patcher.exists() and b"\r" not in patcher.read_bytes(), "patch_ocgcore.py must exist and be LF-only"
    for mode in ("fresh_5b97f8c4", "upgrade_v1"):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            interp_src = (
                '#include "duel.h"\n#include "interpreter.h"\n'
                'void f() {\n\tload_script("./script/procedure.lua");\n'
                '\tint e = luaL_loadbufferx(current_state, (const char*)buf, len, name, "t");\n}\n'
            )
            ocg_h_src = "#ifndef OCGAPI_H_\n#define OCGAPI_H_\nuint32_t process(intptr_t pduel);\n#endif /* OCGAPI_H_ */\n"
            if mode == "fresh_5b97f8c4":
                ocg_c_src = (
                    '#include "duel.h"\n#include "interpreter.h"\n'
                    "uint32_t process(intptr_t pduel) {\n\tduel* pd = (duel*)pduel;\n"
                    "\tuint32_t result = 0;\n\tdo {\n\t\tresult = pd->game_field->process();\n"
                    "\t} while (0);\n\treturn result;\n}\n"
                )
            else:
                ocg_c_src = (
                    '#include "duel.h"\n#include "interpreter.h"\n'
                    "uint32_t process(intptr_t pduel) {\n\tduel* pd = (duel*)pduel;\n"
                    "\tuint32_t result = 0; uint32_t _ygoai_guard = 0; /* YGOAI_PROC_GUARD */\n"
                    "\tdo {\n\t\tresult = pd->game_field->process(); if (++_ygoai_guard > 25000) return PROCESSOR_END;\n"
                    "\t} while (0);\n\treturn result;\n}\n"
                )
            duel_c_src = '#include "duel.h"\ngroup* duel::register_group(group* pgroup) {\n\tgroups.insert(pgroup);\n\treturn pgroup;\n}\n'
            for fn, content in (
                ("interpreter.cpp", interp_src),
                ("ocgapi.h", ocg_h_src),
                ("ocgapi.cpp", ocg_c_src),
                ("duel.cpp", duel_c_src),
            ):
                with open(tdp / fn, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(content)
            # Run twice to verify strict idempotency
            for _ in range(2):
                subprocess.run([sys.executable, str(patcher), str(tdp)], check=True, stdout=subprocess.DEVNULL)
            i_out = (tdp / "interpreter.cpp").read_text(encoding="utf-8")
            oh_out = (tdp / "ocgapi.h").read_text(encoding="utf-8")
            oc_out = (tdp / "ocgapi.cpp").read_text(encoding="utf-8")
            d_out = (tdp / "duel.cpp").read_text(encoding="utf-8")
            assert '"bt" /* YGOAI_LUA_BYTECODE_CACHE */' in i_out and "lua_sethook(lua_state, ygoai_lua_count_hook" in i_out
            assert "#include <lauxlib.h>" in i_out and i_out.index("#include <lauxlib.h>") < i_out.index("luaL_where")
            assert "#define YGOAI_LUA_BYTECODE_CACHE 1" in oh_out and "#define YGOAI_CORE_GUARD_V4 1" in oh_out
            assert "ygoai_is_proc_tripped" in oh_out
            assert oh_out.index("#endif // YGOAI_CORE_GUARD_DECLS") < oh_out.index("#endif /* OCGAPI_H_ */")
            assert "g_ygoai_proc_tripped" in i_out and "kYgoaiLuaMaxTicks = 200" in i_out
            assert "kYgoaiLuaAbortHookStep = 1" in i_out and "YGOAI_LUA_INSTR_ABORT" in i_out
            assert "YGOAI_PROC_GUARD_V4_BODY" in oc_out and "pd->groups.size() >= 4000000" in oc_out
            assert "ygoai_is_proc_tripped()" in oc_out and "pd->lua->lua_state" in oc_out
            assert oc_out.index('#include "interpreter.h"') < oc_out.index("ygoai_lua_count_hook")
            assert oc_out.count("ygoai_trip_proc(3); return PROCESSOR_END;") == 1
            assert oc_out.count("ygoai_trip_proc(2); return PROCESSOR_END;") == 1
            assert "YGOAI_GROUP_LIMIT_V4_BODY" in d_out and "_ygoai_gsz >= 4000000" in d_out
            assert "lua->call_depth > 0" in d_out and '#include "interpreter.h"' in d_out
            assert "#include <lauxlib.h>" in d_out and d_out.index("#include <lauxlib.h>") < d_out.index("luaL_error")
            assert "%llu" not in d_out and "%zu" not in d_out, "luaL_error does not support %llu/%zu"

    print("STATIC_ENGINE_AUDIT_CHECKS_PASS")


def run_env_checks(n_duels: int = 20, max_steps_per_duel: int = 600) -> None:
    import os
    import numpy as np
    import ygoenv
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from ygoai.utils import init_ygopro

    import ygoenv.ygopro as yg
    ps_init = yg.get_profile_stats()
    assert "options_truncated" in ps_init and "lua_guard_trips" in ps_init, (
        f"Missing Wave 9 profile counters in {sorted(ps_init.keys())}"
    )
    yg.reset_profile_stats()

    deck_dir = REPO_ROOT / "assets" / "deck_md_2026"
    scripts_dir = REPO_ROOT / "scripts"
    os.chdir(scripts_dir)
    _, deck_names = init_ygopro(
        "YGOPro-v1", "english", str(deck_dir), str(scripts_dir / "code_list.txt"),
        return_deck_names=True,
    )
    decks = sorted(deck_names)
    assert len(decks) >= 10, f"Expected decks in {deck_dir}"

    widths = (2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 25)
    mask_idx = np.array([i for i, w in enumerate(widths) for _ in range(w)], dtype=np.int32)

    def mask_cards_np(cards: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.where(mask[..., mask_idx] == 1, cards, 0)

    def mask_ext_np(ext: np.ndarray, mask: np.ndarray) -> np.ndarray:
        is_vis = mask[..., 0:1] == 1
        has_loc = mask[..., 1:2] == 1
        pub = np.zeros((16,), dtype=np.uint8)
        pub[2] = 0xFA
        return np.where(is_vis, ext, np.where(has_loc, ext & pub, 0))

    # Verify PTIE mask parity (oppo_info=True masked vs oppo_info=False) on Pendulum matchup
    d_a = "Lunalight" if "Lunalight" in decks else decks[0]
    d_b = "Artmage" if "Artmage" in decks else decks[1]
    common_kw = dict(
        task_id="YGOPro-v1",
        env_type="gymnasium",
        num_envs=1,
        num_threads=1,
        seed=12345,
        timeout=0,
        deck1=d_a,
        deck2=d_b,
        play_mode="self",
        max_cards=64,
        max_options=48,
        n_history_actions=64,
        prune_lossless=True,
        skip_oppo_hidden_tokens=True,
        deck_order_critic=False,
        toggle_domain_rand=False,
        public_event_history=True,
        choose_turn_order=False,
        fixed_seed=12345,
        max_steps=max_steps_per_duel,
    )
    e_pub = ygoenv.make(oppo_info=False, **common_kw)
    e_ptie = ygoenv.make(oppo_info=True, **common_kw)
    o_pub, _ = e_pub.reset()
    o_ptie, _ = e_ptie.reset()
    assert o_pub["dyn_"].shape[-1] == 48, f"Expected dyn_ dim 48, got {o_pub['dyn_'].shape}"
    assert o_pub["card_ext_"].shape[-1] == 16, f"Expected card_ext_ dim 16, got {o_pub['card_ext_'].shape}"

    rng = np.random.default_rng(7)
    saw_m1_to_ep_with_bp = False
    ptie_steps = 0
    for step_i in range(min(300, max_steps_per_duel)):
        mc = mask_cards_np(o_ptie["cards_"], o_ptie["mask_"])
        me = mask_ext_np(o_ptie["card_ext_"], o_ptie["mask_"])
        assert np.array_equal(mc, o_pub["cards_"]), f"PTIE cards_ mismatch at step {step_i}"
        assert np.array_equal(me, o_pub["card_ext_"]), f"PTIE card_ext_ mismatch at step {step_i}"
        assert np.array_equal(o_ptie["global_"], o_pub["global_"]), f"PTIE global_ mismatch at step {step_i}"
        assert np.array_equal(o_ptie["dyn_"], o_pub["dyn_"]), f"PTIE dyn_ mismatch at step {step_i}"
        assert np.array_equal(o_ptie["actions_"], o_pub["actions_"]), f"PTIE actions_ mismatch at step {step_i}"
        nopt_pub = int((o_pub["actions_"][0, :, 3] != 0).sum())
        if nopt_pub == 0:
            break
        acts = o_pub["actions_"][0, :nopt_pub]
        if int(acts[0, 3]) == 1:  # MSG_SELECT_IDLECMD
            phases = set(int(x) for x in acts[:, 7])
            if 1 in phases and 3 in phases:
                saw_m1_to_ep_with_bp = True
        a = int(rng.integers(0, nopt_pub))
        o_pub, _, term1, trunc1, _ = e_pub.step(np.array([a], dtype=np.int32))
        o_ptie, _, term2, trunc2, _ = e_ptie.step(np.array([a], dtype=np.int32))
        assert bool(term1[0]) == bool(term2[0]) and bool(trunc1[0]) == bool(trunc2[0])
        ptie_steps += 1
        if term1[0] or trunc1[0]:
            break

    # Multi-deck randomized smoke (verifies 0 Unknown message / 0 crash after removing dp_ = dl_)
    total_steps = 0
    saw_opp_extra_faceup = 0
    for d_i in range(n_duels):
        d1 = decks[d_i % len(decks)]
        d2 = decks[(d_i * 7 + 3) % len(decks)]
        kw = dict(common_kw, deck1=d1, deck2=d2, seed=50000 + d_i, fixed_seed=50000 + d_i, choose_turn_order=True)
        env = ygoenv.make(oppo_info=False, **kw)
        obs, _ = env.reset()
        for _ in range(max_steps_per_duel):
            nopt = int((obs["actions_"][0, :, 3] != 0).sum())
            if nopt == 0:
                break
            c0 = obs["cards_"][0]
            saw_opp_extra_faceup += int(((c0[:, 2] == 7) & (c0[:, 4] == 1) & ((c0[:, 0] != 0) | (c0[:, 1] != 0))).sum())
            acts = obs["actions_"][0, :nopt]
            if int(acts[0, 3]) == 1:
                phases = set(int(x) for x in acts[:, 7])
                if 1 in phases and 3 in phases:
                    saw_m1_to_ep_with_bp = True
            if int(acts[0, 3]) in (3, 4, 9) and nopt > 1:
                assert 9 not in set(int(x) for x in acts[:, 4]), (
                    f"Unexpected SELECT_* UI-undo Cancel on msg={int(acts[0, 3])} with nopt={nopt}"
                )
            a = int(rng.integers(0, nopt))
            obs, _, term, trunc, _ = env.step(np.array([a], dtype=np.int32))
            total_steps += 1
            if term[0] or trunc[0]:
                break

    # V5 Check A: Turn-choice my_extra tokens + PTIE zero-leak parity (both skip_oppo_hidden_tokens=True and False)
    for skip_opp in (True, False):
        tc_kw = dict(common_kw, deck1="Branded" if "Branded" in decks else d_a,
                     deck2=d_b, choose_turn_order=True, skip_oppo_hidden_tokens=skip_opp,
                     seed=22222, fixed_seed=22222)
        e_tc_pub = ygoenv.make(oppo_info=False, **tc_kw)
        e_tc_ptie = ygoenv.make(oppo_info=True, **tc_kw)
        o_tc_pub, _ = e_tc_pub.reset()
        o_tc_ptie, _ = e_tc_ptie.reset()
        assert np.array_equal(mask_cards_np(o_tc_ptie["cards_"], o_tc_ptie["mask_"]), o_tc_pub["cards_"]), (
            f"Turn-choice PTIE cards_ mismatch (skip_oppo_hidden_tokens={skip_opp})"
        )
        assert np.array_equal(mask_ext_np(o_tc_ptie["card_ext_"], o_tc_ptie["mask_"]), o_tc_pub["card_ext_"]), (
            f"Turn-choice PTIE card_ext_ mismatch (skip_oppo_hidden_tokens={skip_opp})"
        )
        c_tc = o_tc_pub["cards_"][0]
        my_ex_cnt = int(((c_tc[:, 2] == 7) & (c_tc[:, 4] == 0) & ((c_tc[:, 0] != 0) | (c_tc[:, 1] != 0))).sum())
        opp_tok_cnt = int(((c_tc[:, 4] == 1) & (c_tc[:, 2] != 0)).sum())
        assert my_ex_cnt >= 10, f"Expected my_extra tokens at turn-choice step, got {my_ex_cnt}"
        assert opp_tok_cnt == 0, f"Turn-choice public obs leaked opponent tokens: {opp_tok_cnt}"
        e_tc_pub.close()
        e_tc_ptie.close()

    # V5 Check B: YGOSearchSession.clone_branches bit-exactness (pure clone, dup src, clone+step, nested clone)
    from ygoenv.ygopro.ygopro_ygoenv import YGOSearchSession
    br_deck = "Branded" if "Branded" in decks else decks[0]
    ydk_path = deck_dir / f"{br_deck}.ydk"
    ydk_main, ydk_extra = [], []
    sec = None
    for raw_ln in ydk_path.read_text(encoding="utf-8").splitlines():
        s_ln = raw_ln.strip()
        if s_ln == "#main":
            sec = "main"
        elif s_ln == "#extra":
            sec = "extra"
        elif s_ln.startswith("!"):
            sec = "side"
        elif s_ln.isdigit():
            if sec == "main":
                ydk_main.append(int(s_ln))
            elif sec == "extra":
                ydk_extra.append(int(s_ln))
    sess = YGOSearchSession(
        br_deck, br_deck, max_options=48, max_cards=64, n_history_actions=48,
        num_threads=4, choose_turn_order=True, public_event_history=True, deck_order_critic=True,
    )
    s_obs, s_info = sess.reset(br_deck, br_deck, fixed_seed=12345)
    # Step past turn-order choice (action 0 = Go First)
    s_obs, _, s_done, s_info = sess.step(0)
    assert not s_done, "Branded duel ended immediately after turn-order choice"
    my_side = int(s_info["to_play"])
    nopt_root = int(s_info["num_options"])
    a0, a1 = 0, min(1, max(0, nopt_root - 1))
    opp_h = ydk_main[:5]
    opp_dk = ydk_main[5:]
    sp_out = sess.spawn_determinized_branches(
        my_side, [opp_h, opp_h], [[], []], [opp_dk, opp_dk], [101, 202], [a0, a1],
        opp_set_mzone_list=[[], []], opp_extra_list=[ydk_extra, ydk_extra],
    )
    assert sess.active_branches() == 2 and bool(np.all(sp_out["ok"])), f"spawn failed: ok={sp_out['ok']}"
    # Advance 2 plies (step_branches + step_branches_subset) to exercise post_root_real_actions
    cur_b = sess.step_branches([0, 0])
    sub_b = sess.step_branches_subset([0], [0])
    # Pure clone with duplicate source [0, 1, 0]
    cl_pure = sess.clone_branches([0, 1, 0])
    assert sess.active_branches() == 5
    assert cl_pure["branch_indices"].tolist() == [2, 3, 4], f"Unexpected branch_indices: {cl_pure['branch_indices']}"
    assert bool(np.all(cl_pure["ok"])), f"clone_branches ok failed: {cl_pure['ok']}"
    obs_keys = ("cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_")
    for k in obs_keys:
        assert np.array_equal(cl_pure["obs"][k][0], sub_b["obs"][k][0]), f"clone[0] {k} != branch 0"
        assert np.array_equal(cl_pure["obs"][k][1], cur_b["obs"][k][1]), f"clone[1] {k} != branch 1"
        assert np.array_equal(cl_pure["obs"][k][2], sub_b["obs"][k][0]), f"clone[2] (dup) {k} != branch 0"
    # Clone+step on branch 2 vs step_branches_subset on identical branch 0
    nopt_b0 = int(sub_b["num_options"][0])
    a_step = min(1, max(0, nopt_b0 - 1))
    cl_step = sess.clone_branches([2], [a_step])
    ref_step = sess.step_branches_subset([0], [a_step])
    assert sess.active_branches() == 6 and cl_step["branch_indices"].tolist() == [5]
    for k in obs_keys:
        assert np.array_equal(cl_step["obs"][k][0], ref_step["obs"][k][0]), f"clone+step {k} != ref_step"
    assert float(cl_step["rewards"][0]) == float(ref_step["rewards"][0])
    assert bool(cl_step["dones"][0]) == bool(ref_step["dones"][0])
    assert int(cl_step["to_plays"][0]) == int(ref_step["to_plays"][0])
    assert int(cl_step["num_options"][0]) == int(ref_step["num_options"][0])
    # Nested clone-of-clone (branch 5 was itself created via clone_branches+step)
    cl_nest = sess.clone_branches([5])
    assert sess.active_branches() == 7 and cl_nest["branch_indices"].tolist() == [6]
    for k in obs_keys:
        assert np.array_equal(cl_nest["obs"][k][0], cl_step["obs"][k][0]), f"nested clone {k} != branch 5"
    sess.clear_branches()
    assert sess.active_branches() == 0

    ps_end = yg.get_profile_stats()
    print(
        f"ENV_ENGINE_AUDIT_CHECKS_PASS ptie_steps={ptie_steps} duels={n_duels} "
        f"steps={total_steps} saw_m1_to_ep_with_bp={saw_m1_to_ep_with_bp} "
        f"saw_opp_extra_faceup_tokens={saw_opp_extra_faceup} "
        f"v5_clone_branches_ok=True v5_turn_choice_my_extra_ok=True "
        f"options_truncated={ps_end.get('options_truncated')} "
        f"lua_guard_trips={ps_end.get('lua_guard_trips')} "
        f"(instr={ps_end.get('lua_instr_trips')} grp={ps_end.get('lua_group_trips')} proc={ps_end.get('proc_guard_trips')}) "
        f"max_groups={ps_end.get('max_seen_groups')} max_lua_ticks={ps_end.get('max_seen_lua_ticks')}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static-only", action="store_true")
    ap.add_argument("--n-duels", type=int, default=20)
    args = ap.parse_args()
    run_static_checks()
    if not args.static_only:
        run_env_checks(n_duels=args.n_duels)


if __name__ == "__main__":
    main()
