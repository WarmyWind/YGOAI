#include "ygoenv/ygopro/ygopro.h"
#include "ygoenv/ygopro/search_session.h"
#include "ygoenv/core/py_envpool.h"

using YGOProEnvSpec = PyEnvSpec<ygopro::YGOProEnvSpec>;
using YGOProEnvPool = PyEnvPool<ygopro::YGOProEnvPool>;

PYBIND11_MODULE(ygopro_ygoenv, m) {
  REGISTER(m, YGOProEnvSpec, YGOProEnvPool)

  m.def("init_module", &ygopro::init_module);
  m.def("register_deck", &ygopro::register_deck,
        pybind11::arg("name"),
        pybind11::arg("main_deck"),
        pybind11::arg("extra_deck"),
        pybind11::arg("archetype_name") = "",
        pybind11::arg("add_to_random_pool") = false);
  m.def("set_deck_weights", &ygopro::set_deck_weights, pybind11::arg("weights"));
  m.def("set_plr_seeds", &ygopro::set_plr_seeds, pybind11::arg("seeds"), pybind11::arg("plr_prob") = 0.0);
  m.def("reset_profile_stats", &ygopro::reset_profile_stats);
  m.def("get_profile_stats", []() {
    auto snap = ygopro::get_profile_snapshot();
    pybind11::dict res;
    res["total_steps"] = snap.total_steps;
    res["total_resets"] = snap.total_resets;
    res["single_action_skips"] = snap.single_action_skips;
    res["dedup_options_removed"] = snap.dedup_options_removed;
    res["total_pruned_steps"] = snap.total_pruned_steps;
    res["max_seen_options"] = snap.max_seen_options;
    res["max_seen_cards"] = snap.max_seen_cards;
    res["cards_truncated"] = snap.cards_truncated;
    res["options_truncated"] = snap.options_truncated;
    res["env_exceptions"] = snap.env_exceptions;
    res["lua_errors"] = snap.lua_errors;
    res["lua_guard_trips"] = snap.lua_guard_trips;
    res["lua_instr_trips"] = snap.lua_instr_trips;
    res["lua_group_trips"] = snap.lua_group_trips;
    res["proc_guard_trips"] = snap.proc_guard_trips;
    res["max_seen_groups"] = snap.max_seen_groups;
    res["max_seen_lua_ticks"] = snap.max_seen_lua_ticks;
    pybind11::dict msgs;
    for (const auto &e : snap.msgs) {
      pybind11::dict entry;
      entry["msg_id"] = e.msg_id;
      entry["steps"] = e.steps;
      entry["options_sum"] = e.options_sum;
      entry["avg_options"] =
          e.steps > 0 ? static_cast<double>(e.options_sum) / e.steps : 0.0;
      entry["truncated"] = e.truncated;
      entry["pruned"] = e.pruned;
      msgs[e.msg_name.c_str()] = entry;
    }
    res["msgs"] = msgs;
    return res;
  });

  pybind11::class_<ygopro::YGOSearchSession>(m, "YGOSearchSession")
      .def(pybind11::init<const std::string &, const std::string &, int, int, int, bool, bool, int, int, bool, bool, bool, int>(),
           pybind11::arg("deck1") = "CenturIon",
           pybind11::arg("deck2") = "CenturIon",
           pybind11::arg("max_options") = 48,
           pybind11::arg("max_cards") = 64,
           pybind11::arg("n_history_actions") = 48,
           pybind11::arg("prune_lossless") = true,
           pybind11::arg("skip_oppo_hidden_tokens") = true,
           pybind11::arg("num_threads") = 12,
           pybind11::arg("max_steps") = 1000,
           pybind11::arg("choose_turn_order") = true,
           pybind11::arg("public_event_history") = true,
           pybind11::arg("deck_order_critic") = false,
           pybind11::arg("deck_order_top_k") = 8)
      .def("reset", &ygopro::YGOSearchSession::reset,
           pybind11::arg("deck1") = "",
           pybind11::arg("deck2") = "",
           pybind11::arg("fixed_seed") = -1)
      .def("step", &ygopro::YGOSearchSession::step, pybind11::arg("action_idx"))
      .def("get_public_state", &ygopro::YGOSearchSession::get_public_state, pybind11::arg("my_side"))
      .def("spawn_determinized_branches", &ygopro::YGOSearchSession::spawn_determinized_branches,
           pybind11::arg("my_side"),
           pybind11::arg("opp_hand_list"),
           pybind11::arg("opp_set_st_list"),
           pybind11::arg("opp_deck_list"),
           pybind11::arg("rng_seeds"),
           pybind11::arg("root_actions"),
           pybind11::arg("opp_set_mzone_list") = std::vector<std::vector<uint32_t>>{},
           pybind11::arg("opp_extra_list") = std::vector<std::vector<uint32_t>>{})
      .def("step_branches", &ygopro::YGOSearchSession::step_branches, pybind11::arg("actions"))
      .def("step_branches_subset", &ygopro::YGOSearchSession::step_branches_subset,
           pybind11::arg("active_indices"),
           pybind11::arg("actions"))
      .def("clone_branches", &ygopro::YGOSearchSession::clone_branches,
           pybind11::arg("src_indices"),
           pybind11::arg("actions") = std::vector<int>{})
      .def("active_branches", &ygopro::YGOSearchSession::active_branches)
      .def("clear_branches", &ygopro::YGOSearchSession::clear_branches)
      .def("raw_action_history", &ygopro::YGOSearchSession::raw_action_history);
}
