#ifndef YGOENV_YGOPRO_YGOPRO_TYPES_H_
#define YGOENV_YGOPRO_YGOPRO_TYPES_H_

// clang-format off
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdlib.h>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <type_traits>
#include <unordered_map>

extern "C" {
#include <lua.h>
#include <lauxlib.h>
#include <lualib.h>
}


#include <fmt/core.h>
#include <fmt/ranges.h>
#include <SQLiteCpp/SQLiteCpp.h>
#include <SQLiteCpp/VariadicBind.h>
#include <ankerl/unordered_dense.h>
#include <unordered_set>

#include "ygoenv/core/BS_thread_pool.h"

#include "ygoenv/core/async_envpool.h"
#include "ygoenv/core/env.h"
#include "ygoenv/ygopro/phase_c_obs.h"

#include "ygopro-core/common.h"
#include "ygopro-core/card_data.h"
#include "ygopro-core/duel.h"
#include "ygopro-core/card.h"
#include "ygopro-core/effect.h"
#include "ygopro-core/group.h"
#include "ygopro-core/field.h"
#include "ygopro-core/ocgapi.h"

// clang-format on

namespace ygopro {

using byte = uint8_t;
using uint8 = uint8_t;
using int32 = int32_t;
using uint32 = uint32_t;

struct ProfileStats {
  static constexpr int kMaxMsg = 256;
  std::atomic<uint64_t> msg_steps[kMaxMsg]{};
  std::atomic<uint64_t> msg_options_sum[kMaxMsg]{};
  std::atomic<uint64_t> msg_truncated[kMaxMsg]{};
  std::atomic<uint64_t> msg_pruned[kMaxMsg]{};
  std::atomic<uint64_t> single_action_skips{0};
  std::atomic<uint64_t> dedup_options_removed{0};
  std::atomic<uint64_t> total_steps{0};
  std::atomic<uint64_t> total_resets{0};
  std::atomic<uint64_t> max_seen_options{0};
  std::atomic<uint64_t> max_seen_cards{0};
  std::atomic<uint64_t> cards_truncated{0};
  std::atomic<uint64_t> options_truncated{0};
  std::atomic<uint64_t> env_exceptions{0};
  std::atomic<uint64_t> lua_errors{0};
};

inline ProfileStats g_profile_stats;

inline void atomic_max(std::atomic<uint64_t> &target, uint64_t val) {
  uint64_t prev = target.load(std::memory_order_relaxed);
  while (val > prev &&
         !target.compare_exchange_weak(prev, val, std::memory_order_relaxed)) {
  }
}

inline void reset_profile_stats() {
  for (int i = 0; i < ProfileStats::kMaxMsg; ++i) {
    g_profile_stats.msg_steps[i].store(0, std::memory_order_relaxed);
    g_profile_stats.msg_options_sum[i].store(0, std::memory_order_relaxed);
    g_profile_stats.msg_truncated[i].store(0, std::memory_order_relaxed);
    g_profile_stats.msg_pruned[i].store(0, std::memory_order_relaxed);
  }
  g_profile_stats.single_action_skips.store(0, std::memory_order_relaxed);
  g_profile_stats.dedup_options_removed.store(0, std::memory_order_relaxed);
  g_profile_stats.total_steps.store(0, std::memory_order_relaxed);
  g_profile_stats.total_resets.store(0, std::memory_order_relaxed);
  g_profile_stats.max_seen_options.store(0, std::memory_order_relaxed);
  g_profile_stats.max_seen_cards.store(0, std::memory_order_relaxed);
  g_profile_stats.cards_truncated.store(0, std::memory_order_relaxed);
  g_profile_stats.options_truncated.store(0, std::memory_order_relaxed);
  g_profile_stats.env_exceptions.store(0, std::memory_order_relaxed);
  g_profile_stats.lua_errors.store(0, std::memory_order_relaxed);
#ifdef YGOAI_CORE_GUARD_V4
  ygoai_reset_lua_guard_trips();
#endif
}

struct MsgProfileEntry {
  int msg_id;
  std::string msg_name;
  uint64_t steps;
  uint64_t options_sum;
  uint64_t truncated;
  uint64_t pruned;
};

struct ProfileSnapshot {
  uint64_t total_steps;
  uint64_t total_resets;
  uint64_t single_action_skips;
  uint64_t dedup_options_removed;
  uint64_t total_pruned_steps;
  uint64_t max_seen_options;
  uint64_t max_seen_cards;
  uint64_t cards_truncated;
  uint64_t options_truncated;
  uint64_t env_exceptions;
  uint64_t lua_errors;
  uint64_t lua_guard_trips;
  uint64_t lua_instr_trips;
  uint64_t lua_group_trips;
  uint64_t proc_guard_trips;
  uint64_t max_seen_groups;
  uint64_t max_seen_lua_ticks;
  std::vector<MsgProfileEntry> msgs;
};

inline std::vector<std::vector<int>> combinations(int n, int r) {
  std::vector<std::vector<int>> combs;
  std::vector<bool> m(n);
  std::fill(m.begin(), m.begin() + r, true);

  do {
    std::vector<int> cs;
    cs.reserve(r);
    for (int i = 0; i < n; ++i) {
      if (m[i]) {
        cs.push_back(i);
      }
    }
    combs.push_back(cs);
  } while (std::prev_permutation(m.begin(), m.end()));

  return combs;
}

inline bool sum_to(const std::vector<int> &w, const std::vector<int> ind, int i,
                   int r) {
  if (r <= 0) {
    return false;
  }
  int n = ind.size();
  if (i == n - 1) {
    return r == 1 || (w[ind[i]] == r);
  }
  return sum_to(w, ind, i + 1, r - 1) || sum_to(w, ind, i + 1, r - w[ind[i]]);
}

inline bool sum_to(const std::vector<int> &w, const std::vector<int> ind,
                   int r) {
  return sum_to(w, ind, 0, r);
}

inline std::vector<std::vector<int>>
combinations_with_weight(const std::vector<int> &weights, int r) {
  int n = static_cast<int>(weights.size());
  std::vector<std::vector<int>> results;
  if (r <= 0 || n == 0) {
    return results;
  }
  std::vector<int> suffix_max(n + 1, 0);
  for (int i = n - 1; i >= 0; --i) {
    int mx = std::max(1, weights[i]);
    suffix_max[i] = suffix_max[i + 1] + mx;
  }
  if (r > suffix_max[0]) {
    return results;
  }
  std::vector<int> cur;
  cur.reserve(n);
  auto dfs = [&](auto &self, int idx, int rem) -> void {
    if (results.size() >= 4096) return;
    if (rem <= 0 || idx >= n || rem > suffix_max[idx]) return;
    for (int i = idx; i < n && results.size() < 4096; ++i) {
      if (rem > suffix_max[i]) break;
      int w1 = 1;
      int w2 = weights[i];
      int cands[2] = {w1, w2};
      int n_c = (w2 > 0 && w2 != w1) ? 2 : 1;
      for (int c_i = 0; c_i < n_c && results.size() < 4096; ++c_i) {
        int w_val = cands[c_i];
        if (w_val <= 0 || w_val > rem) continue;
        cur.push_back(i);
        if (w_val == rem) {
          results.push_back(cur);
        } else if (i + 1 < n && (rem - w_val) <= suffix_max[i + 1]) {
          self(self, i + 1, rem - w_val);
        }
        cur.pop_back();
      }
    }
  };
  dfs(dfs, 0, r);
  return results;
}

inline bool sum_to2(const std::vector<std::vector<int>> &w,
                    const std::vector<int> &ind, int i, int r) {
  if (r <= 0) {
    return false;
  }
  int n = static_cast<int>(ind.size());
  const auto &w_ = w[ind[i]];
  if (w_.empty()) {
    return false;
  }
  if (i == n - 1) {
    if (w_.size() == 1) {
      return w_[0] == r;
    } else {
      return w_[0] == r || w_[1] == r;
    }
  }
  if (w_.size() == 1) {
    return sum_to2(w, ind, i + 1, r - w_[0]);
  } else {
    return sum_to2(w, ind, i + 1, r - w_[0]) ||
           sum_to2(w, ind, i + 1, r - w_[1]);
  }
}

inline bool sum_to2(const std::vector<std::vector<int>> &w,
                    const std::vector<int> &ind, int r) {
  return sum_to2(w, ind, 0, r);
}

inline std::vector<std::vector<int>>
combinations_with_weight2(
  const std::vector<std::vector<int>> &weights, int r) {
  int n = static_cast<int>(weights.size());
  std::vector<std::vector<int>> results;
  if (r <= 0 || n == 0) {
    return results;
  }
  std::vector<int> suffix_max(n + 1, 0);
  for (int i = n - 1; i >= 0; --i) {
    int mx = 0;
    for (int wv : weights[i]) {
      if (wv > mx) mx = wv;
    }
    suffix_max[i] = suffix_max[i + 1] + mx;
  }
  if (r > suffix_max[0]) {
    return results;
  }
  std::vector<int> cur;
  cur.reserve(n);
  constexpr uint64_t kMaxDfsNodes = 500000;
  uint64_t dfs_nodes = 0;
  auto dfs = [&](auto &self, int idx, int rem) -> void {
    if (results.size() >= 4096 || ++dfs_nodes > kMaxDfsNodes) return;
    if (rem <= 0 || idx >= n || rem > suffix_max[idx]) return;
    for (int i = idx; i < n && results.size() < 4096 && dfs_nodes <= kMaxDfsNodes; ++i) {
      if (rem > suffix_max[i]) break;
      const auto &wvec = weights[i];
      if (wvec.empty()) continue;
      for (size_t j = 0; j < wvec.size() && results.size() < 4096 && dfs_nodes <= kMaxDfsNodes; ++j) {
        int w_val = wvec[j];
        if (w_val <= 0 || w_val > rem) continue;
        bool dup = false;
        for (size_t prev = 0; prev < j; ++prev) {
          if (wvec[prev] == w_val) {
            dup = true;
            break;
          }
        }
        if (dup) continue;
        cur.push_back(i);
        if (w_val == rem) {
          results.push_back(cur);
        } else if (i + 1 < n && (rem - w_val) <= suffix_max[i + 1]) {
          self(self, i + 1, rem - w_val);
        }
        cur.pop_back();
      }
    }
  };
  dfs(dfs, 0, r);
  std::sort(results.begin(), results.end());
  results.erase(std::unique(results.begin(), results.end()), results.end());
  return results;
}

inline std::vector<uint32_t>
parse_codes_from_opcodes(const std::vector<uint32_t> &opcodes) {
  int n = opcodes.size();
  std::vector<uint32_t> codes;

  if (n == 2) {
    codes.push_back(opcodes[0]);
    return codes;
  }

  if (((n - 2) % 3) != 0) {
    for (int i = 0; i < n; i++) {
      fmt::println("{}: {}", i, opcodes[i]);
    }
    throw std::runtime_error("invalid format of opcodes");
  }

  for (int i = 2; i < n; i += 3) {
    codes.push_back(opcodes[i]);
    if ((opcodes[i + 1] != 1073742080) || (opcodes[i + 2] != 1073741829)) {
      for (int i = 0; i < n; i++) {
        fmt::println("{}: {}", i, opcodes[i]);
      }
      auto err = fmt::format("invalid format of opcodes starting from {}", i);
      throw std::runtime_error(err);
    }
  }
  return codes;
}

static std::string msg_to_string(int msg) {
  switch (msg) {
  case MSG_RETRY:
    return "retry";
  case MSG_HINT:
    return "hint";
  case MSG_WIN:
    return "win";
  case MSG_SELECT_BATTLECMD:
    return "select_battlecmd";
  case MSG_SELECT_IDLECMD:
    return "select_idlecmd";
  case MSG_SELECT_EFFECTYN:
    return "select_effectyn";
  case MSG_SELECT_YESNO:
    return "select_yesno";
  case MSG_SELECT_OPTION:
    return "select_option";
  case MSG_SELECT_CARD:
    return "select_card";
  case MSG_SELECT_CHAIN:
    return "select_chain";
  case MSG_SELECT_PLACE:
    return "select_place";
  case MSG_SELECT_POSITION:
    return "select_position";
  case MSG_SELECT_TRIBUTE:
    return "select_tribute";
  case MSG_SELECT_COUNTER:
    return "select_counter";
  case MSG_SELECT_SUM:
    return "select_sum";
  case MSG_SELECT_DISFIELD:
    return "select_disfield";
  case MSG_SORT_CARD:
    return "sort_card";
  case MSG_SELECT_UNSELECT_CARD:
    return "select_unselect_card";
  case MSG_CONFIRM_DECKTOP:
    return "confirm_decktop";
  case MSG_CONFIRM_CARDS:
    return "confirm_cards";
  case MSG_SHUFFLE_DECK:
    return "shuffle_deck";
  case MSG_SHUFFLE_HAND:
    return "shuffle_hand";
  case MSG_SWAP_GRAVE_DECK:
    return "swap_grave_deck";
  case MSG_SHUFFLE_SET_CARD:
    return "shuffle_set_card";
  case MSG_REVERSE_DECK:
    return "reverse_deck";
  case MSG_DECK_TOP:
    return "deck_top";
  case MSG_SHUFFLE_EXTRA:
    return "shuffle_extra";
  case MSG_NEW_TURN:
    return "new_turn";
  case MSG_NEW_PHASE:
    return "new_phase";
  case MSG_CONFIRM_EXTRATOP:
    return "confirm_extratop";
  case MSG_MOVE:
    return "move";
  case MSG_POS_CHANGE:
    return "pos_change";
  case MSG_SET:
    return "set";
  case MSG_SWAP:
    return "swap";
  case MSG_FIELD_DISABLED:
    return "field_disabled";
  case MSG_SUMMONING:
    return "summoning";
  case MSG_SUMMONED:
    return "summoned";
  case MSG_SPSUMMONING:
    return "spsummoning";
  case MSG_SPSUMMONED:
    return "spsummoned";
  case MSG_FLIPSUMMONING:
    return "flipsummoning";
  case MSG_FLIPSUMMONED:
    return "flipsummoned";
  case MSG_CHAINING:
    return "chaining";
  case MSG_CHAINED:
    return "chained";
  case MSG_CHAIN_SOLVING:
    return "chain_solving";
  case MSG_CHAIN_SOLVED:
    return "chain_solved";
  case MSG_CHAIN_END:
    return "chain_end";
  case MSG_CHAIN_NEGATED:
    return "chain_negated";
  case MSG_CHAIN_DISABLED:
    return "chain_disabled";
  case MSG_RANDOM_SELECTED:
    return "random_selected";
  case MSG_BECOME_TARGET:
    return "become_target";
  case MSG_DRAW:
    return "draw";
  case MSG_DAMAGE:
    return "damage";
  case MSG_RECOVER:
    return "recover";
  case MSG_EQUIP:
    return "equip";
  case MSG_LPUPDATE:
    return "lpupdate";
  case MSG_CARD_TARGET:
    return "card_target";
  case MSG_CANCEL_TARGET:
    return "cancel_target";
  case MSG_PAY_LPCOST:
    return "pay_lpcost";
  case MSG_ADD_COUNTER:
    return "add_counter";
  case MSG_REMOVE_COUNTER:
    return "remove_counter";
  case MSG_ATTACK:
    return "attack";
  case MSG_BATTLE:
    return "battle";
  case MSG_ATTACK_DISABLED:
    return "attack_disabled";
  case MSG_DAMAGE_STEP_START:
    return "damage_step_start";
  case MSG_DAMAGE_STEP_END:
    return "damage_step_end";
  case MSG_MISSED_EFFECT:
    return "missed_effect";
  case MSG_TOSS_COIN:
    return "toss_coin";
  case MSG_TOSS_DICE:
    return "toss_dice";
  case MSG_ROCK_PAPER_SCISSORS:
    return "rock_paper_scissors";
  case MSG_HAND_RES:
    return "hand_res";
  case MSG_ANNOUNCE_RACE:
    return "announce_race";
  case MSG_ANNOUNCE_ATTRIB:
    return "announce_attrib";
  case MSG_ANNOUNCE_CARD:
    return "announce_card";
  case MSG_ANNOUNCE_NUMBER:
    return "announce_number";
  case MSG_CARD_HINT:
    return "card_hint";
  case MSG_TAG_SWAP:
    return "tag_swap";
  case MSG_RELOAD_FIELD:
    return "reload_field";
  case MSG_AI_NAME:
    return "ai_name";
  case MSG_SHOW_HINT:
    return "show_hint";
  case MSG_PLAYER_HINT:
    return "player_hint";
  case MSG_MATCH_KILL:
    return "match_kill";
  case MSG_CUSTOM_MSG:
    return "custom_msg";
  default:
    return "unknown_msg";
  }
}

// system string
static const std::map<int, std::string> system_strings = {
    // announce type
    {1050, "Monster"},
    {1051, "Spell"},
    {1052, "Trap"},
    {1054, "Normal"},
    {1055, "Effect"},
    {1056, "Fusion"},
    {1057, "Ritual"},
    {1058, "Trap Monsters"},
    {1059, "Spirit"},
    {1060, "Union"},
    {1061, "Gemini"},
    {1062, "Tuner"},
    {1063, "Synchro"},
    {1064, "Token"},
    {1066, "Quick-Play"},
    {1067, "Continuous"},
    {1068, "Equip"},
    {1069, "Field"},
    {1070, "Counter"},
    {1071, "Flip"},
    {1072, "Toon"},
    {1073, "Xyz"},
    {1074, "Pendulum"},
    {1075, "Special Summon"},
    {1076, "Link"},
    {1080, "(N/A)"},
    {1081, "Extra Monster Zone"},
    // announce type end
    // actions
    {1150, "Activate"},
    {1151, "Normal Summon"},
    {1152, "Special Summon"},
    {1153, "Set"},
    {1154, "Flip Summon"},
    {1155, "To Defense"},
    {1156, "To Attack"},
    {1157, "Attack"},
    {1158, "View"},
    {1159, "S/T Set"},
    {1160, "Put in Pendulum Zone"},
    {1161, "Do Effect"},
    {1162, "Reset Effect"},
    {1163, "Pendulum Summon"},
    {1164, "Synchro Summon"},
    {1165, "Xyz Summon"},
    {1166, "Link Summon"},
    {1167, "Tribute Summon"},
    {1168, "Ritual Summon"},
    {1169, "Fusion Summon"},
    {1190, "Add to hand"},
    {1191, "Send to GY"},
    {1192, "Banish"},
    {1193, "Return to Deck"},
    // actions end
    {1, "Normal Summon"},
    {30, "Replay rules apply. Continue this attack?"},
    {31, "Attack directly with this monster?"},
    {80, "Start Step of the Battle Phase."},
    {81, "During the End Phase."},
    {90, "Conduct this Normal Summon without Tributing?"},
    {91, "Use additional Summon?"},
    {92, "Tribute your opponent's monster?"},
    {93, "Continue selecting Materials?"},
    {94, "Activate this card's effect now?"},
    {95, "Use the effect of [%ls]?"},
    {96, "Use the effect of [%ls] to avoid destruction?"},
    {97, "Place [%ls] to a Spell & Trap Zone?"},
    {98, "Tribute a monster(s) your opponent controls?"},
    {200, "From [%ls], activate [%ls]?"},
    {203, "Chain another card or effect?"},
    {210, "Continue selecting?"},
    {218, "Pay LP by Effect of [%ls], instead?"},
    {219, "Detach Xyz material by Effect of [%ls], instead?"},
    {220, "Remove Counter(s) by Effect of [%ls], instead?"},
    {221, "On [%ls], Activate Trigger Effect of [%ls]?"},
    {222, "Activate Trigger Effect?"},
    {221, "On [%ls], Activate Trigger Effect of [%ls]?"},
    {1621, "Attack Negated"},
    {1622, "[%ls] Missed timing"}
};

static std::string get_system_string(int desc) {
  auto it = system_strings.find(desc);
  if (it != system_strings.end()) {
    return it->second;
  }
  throw std::runtime_error(
      fmt::format("Cannot find system string: {}", desc));
  // return "system string " + std::to_string(desc);
}

static std::string ltrim(std::string s) {
  s.erase(s.begin(),
          std::find_if(s.begin(), s.end(),
                       std::not1(std::ptr_fun<int, int>(std::isspace))));
  return s;
}


inline std::string ls_to_spec(uint8_t loc, uint8_t seq, uint8_t pos) {
  std::string spec;
  if (loc & LOCATION_HAND) {
    spec += "h";
  } else if (loc & LOCATION_MZONE) {
    spec += "m";
  } else if (loc & LOCATION_SZONE) {
    spec += "s";
  } else if (loc & LOCATION_GRAVE) {
    spec += "g";
  } else if (loc & LOCATION_REMOVED) {
    spec += "r";
  } else if (loc & LOCATION_EXTRA) {
    spec += "x";
  }
  spec += std::to_string(seq + 1);
  if (loc & LOCATION_OVERLAY) {
    spec.push_back('a' + pos);
  }
  return spec;
}

inline std::string ls_to_spec(uint8_t loc, uint8_t seq, uint8_t pos, bool opponent) {
  std::string spec = ls_to_spec(loc, seq, pos);
  if (opponent) {
    spec.insert(0, 1, 'o');
  }
  return spec;
}

inline std::tuple<uint8_t, uint8_t, uint8_t>
spec_to_ls(const std::string spec) {
  uint8_t loc;
  uint8_t seq;
  uint8_t pos = 0;
  int offset = 1;
  if (spec[0] == 'h') {
    loc = LOCATION_HAND;
  } else if (spec[0] == 'm') {
    loc = LOCATION_MZONE;
  } else if (spec[0] == 's') {
    loc = LOCATION_SZONE;
  } else if (spec[0] == 'g') {
    loc = LOCATION_GRAVE;
  } else if (spec[0] == 'r') {
    loc = LOCATION_REMOVED;
  } else if (spec[0] == 'x') {
    loc = LOCATION_EXTRA;
  } else if (std::isdigit(spec[0])) {
    loc = LOCATION_DECK;
    offset = 0;
  } else {
    std::string s = fmt::format("Invalid spec {}", spec);
    throw std::runtime_error(s);
  }
  int end = offset;
  while (end < spec.size() && std::isdigit(spec[end])) {
    end++;
  }
  seq = std::stoi(spec.substr(offset, end - offset)) - 1;
  if (end < spec.size()) {
    pos = spec[end] - 'a';
  }
  return {loc, seq, pos};
}


inline std::tuple<uint8_t, uint8_t, uint8_t, uint8_t>
spec_to_ls(uint8_t player, const std::string spec) {
  uint8_t controller = player;
  int offset = 0;
  if (spec[0] == 'o') {
    controller = 1 - player;
    offset++;
  }
  auto [loc, seq, pos] = spec_to_ls(spec.substr(offset));
  return {controller, loc, seq, pos};
}


static std::tuple<std::vector<uint32>, std::vector<uint32>, std::vector<uint32>> read_decks(const std::string &fp) {
  std::ifstream file(fp);
  std::string line;
  std::vector<uint32> main_deck, extra_deck, side_deck;
  bool found_extra = false;

  if (file.is_open()) {
    // Read the main deck
    while (std::getline(file, line)) {
      if (line.find("side") != std::string::npos) {
        break;
      }
      if (line.find("extra") != std::string::npos) {
        found_extra = true;
        break;
      }
      // Check if line contains only digits
      if (std::all_of(line.begin(), line.end(), ::isdigit)) {
        main_deck.push_back(std::stoul(line));
      }
    }

    if (main_deck.size() < 40) {
      std::string err = fmt::format("Main deck must contain at least 40 cards, found: {}, file: {}", main_deck.size(), fp);
      throw std::runtime_error(err);
    }

    // Read the extra deck
    if (found_extra) {
      while (std::getline(file, line)) {
        if (line.find("side") != std::string::npos) {
          break;
        }
        // Check if line contains only digits
        if (std::all_of(line.begin(), line.end(), ::isdigit)) {
          extra_deck.push_back(std::stoul(line));
        }
      }
    }

    // Read the side deck
    while (std::getline(file, line)) {
      // Check if line contains only digits
      if (std::all_of(line.begin(), line.end(), ::isdigit)) {
        side_deck.push_back(std::stoul(line));
      }
    }

    file.close();
  } else {
    throw std::runtime_error(fmt::format("Unable to open deck file: {}", fp));
  }

  return std::make_tuple(main_deck, extra_deck, side_deck);
}

template <class K = uint8_t>
ankerl::unordered_dense::map<K, uint8_t>
make_ids(const std::map<K, std::string> &m, int id_offset = 0,
         int m_offset = 0) {
  ankerl::unordered_dense::map<K, uint8_t> m2;
  int i = 0;
  for (const auto &[k, v] : m) {
    if (i < m_offset) {
      i++;
      continue;
    }
    m2[k] = i - m_offset + id_offset;
    i++;
  }
  return m2;
}

template <class K = char>
ankerl::unordered_dense::map<K, uint8_t>
make_ids(const std::vector<K> &cmds, int id_offset = 0, int m_offset = 0) {
  ankerl::unordered_dense::map<K, uint8_t> m2;
  for (int i = m_offset; i < cmds.size(); i++) {
    m2[cmds[i]] = i - m_offset + id_offset;
  }
  return m2;
}

static std::string reason_to_string(uint8_t reason) {
  // !victory 0x0 Surrendered
  // !victory 0x1 LP reached 0
  // !victory 0x2 Cards can't be drawn
  // !victory 0x3 Time limit up
  // !victory 0x4 Lost connection
  switch (reason) {
  case 0x0:
    return "Surrendered";
  case 0x1:
    return "LP reached 0";
  case 0x2:
    return "Cards can't be drawn";
  case 0x3:
    return "Time limit up";
  case 0x4:
    return "Lost connection";
  default:
    return "Unknown";
  }
}

#define DEFINE_BITMASK_X_TO_ID_FUN(name, x_map) \
inline uint8_t name(decltype(x_map)::key_type x) { \
  auto it = x_map.find(x); \
  if (it != x_map.end()) return it->second; \
  if (x != 0) { \
    auto low = static_cast<decltype(x)>(x & (~x + 1)); \
    auto it2 = x_map.find(low); \
    if (it2 != x_map.end()) return it2->second; \
  } \
  return 0; \
}

#define DEFINE_X_TO_ID_FUN(name, x_map) \
inline uint8_t name(decltype(x_map)::key_type x) { \
  auto it = x_map.find(x); \
  if (it != x_map.end()) { \
    return it->second; \
  } \
  throw std::runtime_error( \
    fmt::format("[" #name "] cannot find id: {}", x)); \
}

#define DEFINE_X_TO_STRING_FUN(name, x_map) \
inline std::string name(decltype(x_map)::key_type x) { \
  auto it = x_map.find(x); \
  if (it != x_map.end()) { \
    return it->second; \
  } \
  return "unknown"; \
}

static const ankerl::unordered_dense::map<int, uint8_t> system_string2id =
    make_ids(system_strings, 16);
inline uint8_t system_string_to_id(int x) {
  auto it = system_string2id.find(x);
  if (it != system_string2id.end()) {
    return it->second;
  }
  return 255;  // Safe fallback slot for newer 2025/2026 OCGCore system string IDs
}


static const std::map<uint8_t, std::string> location2str = {
    {LOCATION_DECK, "Deck"},
    {LOCATION_HAND, "Hand"},
    {LOCATION_MZONE, "Main Monster Zone"},
    {LOCATION_SZONE, "Spell & Trap Zone"},
    {LOCATION_GRAVE, "Graveyard"},
    {LOCATION_REMOVED, "Banished"},
    {LOCATION_EXTRA, "Extra Deck"},
};

static const ankerl::unordered_dense::map<uint8_t, uint8_t> location2id =
    make_ids(location2str, 1);
DEFINE_X_TO_ID_FUN(location_to_id, location2id)


#define POS_NONE 0x0 // xyz materials (overlay) ???

static const std::map<uint8_t, std::string> position2str = {
    {POS_NONE, "none"},
    {POS_FACEUP_ATTACK, "face-up attack"},
    {POS_FACEDOWN_ATTACK, "face-down attack"},
    {POS_ATTACK, "attack"},
    {POS_FACEUP_DEFENSE, "face-up defense"},
    {POS_FACEUP, "face-up"},
    {POS_FACEDOWN_DEFENSE, "face-down defense"},
    {POS_FACEDOWN, "face-down"},
    {POS_DEFENSE, "defense"},
};
DEFINE_X_TO_STRING_FUN(position_to_string, position2str)

static const ankerl::unordered_dense::map<uint8_t, uint8_t> position2id =
    make_ids(position2str);
DEFINE_X_TO_ID_FUN(position_to_id, position2id)


#define ATTRIBUTE_NONE 0x0 // token

static const std::map<uint8_t, std::string> attribute2str = {
    {ATTRIBUTE_NONE, "None"},   {ATTRIBUTE_EARTH, "Earth"},
    {ATTRIBUTE_WATER, "Water"}, {ATTRIBUTE_FIRE, "Fire"},
    {ATTRIBUTE_WIND, "Wind"},   {ATTRIBUTE_LIGHT, "Light"},
    {ATTRIBUTE_DARK, "Dark"},   {ATTRIBUTE_DEVINE, "Divine"},
};
DEFINE_X_TO_STRING_FUN(attribute_to_string, attribute2str)

static const ankerl::unordered_dense::map<uint8_t, uint8_t> attribute2id =
    make_ids(attribute2str);
DEFINE_BITMASK_X_TO_ID_FUN(attribute_to_id, attribute2id)


#define RACE_NONE 0x0 // token

static const std::map<uint32_t, std::string> race2str = {
    {RACE_NONE, "None"},
    {RACE_WARRIOR, "Warrior"},
    {RACE_SPELLCASTER, "Spellcaster"},
    {RACE_FAIRY, "Fairy"},
    {RACE_FIEND, "Fiend"},
    {RACE_ZOMBIE, "Zombie"},
    {RACE_MACHINE, "Machine"},
    {RACE_AQUA, "Aqua"},
    {RACE_PYRO, "Pyro"},
    {RACE_ROCK, "Rock"},
    {RACE_WINDBEAST, "Windbeast"},
    {RACE_PLANT, "Plant"},
    {RACE_INSECT, "Insect"},
    {RACE_THUNDER, "Thunder"},
    {RACE_DRAGON, "Dragon"},
    {RACE_BEAST, "Beast"},
    {RACE_BEASTWARRIOR, "Beast Warrior"},
    {RACE_DINOSAUR, "Dinosaur"},
    {RACE_FISH, "Fish"},
    {RACE_SEASERPENT, "Sea Serpent"},
    {RACE_REPTILE, "Reptile"},
    {RACE_PSYCHO, "Psycho"},
    {RACE_DEVINE, "Divine"},
    {RACE_CREATORGOD, "Creator God"},
    {RACE_WYRM, "Wyrm"},
    {RACE_CYBERSE, "Cyberse"},
    {RACE_ILLUSION, "Illusion"}};

static const ankerl::unordered_dense::map<uint32_t, uint8_t> race2id =
    make_ids(race2str);
DEFINE_BITMASK_X_TO_ID_FUN(race_to_id, race2id)


static const std::map<uint32_t, std::string> type2str = {
    {TYPE_MONSTER, "Monster"},
    {TYPE_SPELL, "Spell"},
    {TYPE_TRAP, "Trap"},
    {TYPE_NORMAL, "Normal"},
    {TYPE_EFFECT, "Effect"},
    {TYPE_FUSION, "Fusion"},
    {TYPE_RITUAL, "Ritual"},
    {TYPE_TRAPMONSTER, "Trap Monster"},
    {TYPE_SPIRIT, "Spirit"},
    {TYPE_UNION, "Union"},
    {TYPE_DUAL, "Dual"},
    {TYPE_TUNER, "Tuner"},
    {TYPE_SYNCHRO, "Synchro"},
    {TYPE_TOKEN, "Token"},
    {TYPE_QUICKPLAY, "Quick-play"},
    {TYPE_CONTINUOUS, "Continuous"},
    {TYPE_EQUIP, "Equip"},
    {TYPE_FIELD, "Field"},
    {TYPE_COUNTER, "Counter"},
    {TYPE_FLIP, "Flip"},
    {TYPE_TOON, "Toon"},
    {TYPE_XYZ, "XYZ"},
    {TYPE_PENDULUM, "Pendulum"},
    {TYPE_SPSUMMON, "Special"},
    {TYPE_LINK, "Link"},
};

inline std::vector<uint8_t> type_to_ids(uint32_t type) {
  std::vector<uint8_t> ids;
  ids.reserve(type2str.size());
  for (const auto &[k, v] : type2str) {
    ids.push_back(std::min(1u, type & k));
  }
  return ids;
}

static const std::map<int, std::string> phase2str = {
    {PHASE_DRAW, "draw phase"},
    {PHASE_STANDBY, "standby phase"},
    {PHASE_MAIN1, "main1 phase"},
    {PHASE_BATTLE_START, "battle start phase"},
    {PHASE_BATTLE_STEP, "battle step phase"},
    {PHASE_DAMAGE, "damage phase"},
    {PHASE_DAMAGE_CAL, "damage calculation phase"},
    {PHASE_BATTLE, "battle phase"},
    {PHASE_MAIN2, "main2 phase"},
    {PHASE_END, "end phase"},
};
DEFINE_X_TO_STRING_FUN(phase_to_string, phase2str)

static const ankerl::unordered_dense::map<int, uint8_t> phase2id =
    make_ids(phase2str);
DEFINE_X_TO_ID_FUN(phase_to_id, phase2id)


static const std::vector<int> _msgs = {
    MSG_SELECT_IDLECMD,  MSG_SELECT_CHAIN,     MSG_SELECT_CARD,
    MSG_SELECT_TRIBUTE,  MSG_SELECT_POSITION,  MSG_SELECT_EFFECTYN,
    MSG_SELECT_YESNO,    MSG_SELECT_BATTLECMD, MSG_SELECT_UNSELECT_CARD,
    MSG_SELECT_OPTION,   MSG_SELECT_PLACE,     MSG_SELECT_SUM,
    MSG_SELECT_DISFIELD, MSG_ANNOUNCE_ATTRIB,  MSG_ANNOUNCE_NUMBER,
    MSG_ANNOUNCE_CARD,   MSG_SELECT_COUNTER,   MSG_SORT_CARD,
    MSG_ANNOUNCE_RACE,   MSG_CHAINING,         MSG_CONFIRM_CARDS,
};

static const ankerl::unordered_dense::map<int, uint8_t> msg2id =
    make_ids(_msgs, 1);
inline uint8_t msg_to_id(int x) {
  auto it = msg2id.find(x);
  if (it != msg2id.end()) {
    return it->second;
  }
  return 29;  // Safe fallback inside embed(30, ...)
}


enum class ActionAct {
  None,
  Set,
  Repo,
  SpSummon,
  Summon,
  MSet,
  Attack,
  DirectAttack,
  Activate,
  Cancel,
};

inline std::string action_act_to_string(ActionAct act) {
  switch (act) {
  case ActionAct::None:
    return "None";
  case ActionAct::Set:
    return "Set";
  case ActionAct::Repo:
    return "Repo";
  case ActionAct::SpSummon:
    return "SpSummon";
  case ActionAct::Summon:
    return "Summon";
  case ActionAct::MSet:
    return "MSet";
  case ActionAct::Attack:
    return "Attack";
  case ActionAct::DirectAttack:
    return "DirectAttack";
  case ActionAct::Activate:
    return "Activate";
  case ActionAct::Cancel:
    return "Cancel";
  default:
    return "Unknown";
  }
}

enum class ActionPhase {
  None,
  Battle,
  Main2,
  End,
};

inline std::string action_phase_to_string(ActionPhase phase) {
  switch (phase) {
  case ActionPhase::None:
    return "None";
  case ActionPhase::Battle:
    return "Battle";
  case ActionPhase::Main2:
    return "Main2";
  case ActionPhase::End:
    return "End";
  default:
    return "Unknown";
  }
}

enum class ActionPlace {
  None,
  MZone1,
  MZone2,
  MZone3,
  MZone4,
  MZone5,
  MZone6,
  MZone7,
  SZone1,
  SZone2,
  SZone3,
  SZone4,
  SZone5,
  SZone6,
  SZone7,
  SZone8,
  OpMZone1,
  OpMZone2,
  OpMZone3,
  OpMZone4,
  OpMZone5,
  OpMZone6,
  OpMZone7,
  OpSZone1,
  OpSZone2,
  OpSZone3,
  OpSZone4,
  OpSZone5,
  OpSZone6,
  OpSZone7,
  OpSZone8,
};


inline std::vector<ActionPlace> flag_to_usable_places(
  uint32_t flag, bool reverse = false) {
  std::vector<ActionPlace> places;
  for (int j = 0; j < 4; j++) {
    uint32_t value = (flag >> (j * 8)) & 0xff;
    for (int i = 0; i < 8; i++) {
      bool avail = (value & (1 << i)) == 0;
      if (reverse) {
        avail = !avail;
      }
      if (avail) {
        ActionPlace place;
        if (j == 0) {
          place = static_cast<ActionPlace>(i + static_cast<int>(ActionPlace::MZone1));
        } else if (j == 1) {
          place = static_cast<ActionPlace>(i + static_cast<int>(ActionPlace::SZone1));
        } else if (j == 2) {
          place = static_cast<ActionPlace>(i + static_cast<int>(ActionPlace::OpMZone1));
        } else if (j == 3) {
          place = static_cast<ActionPlace>(i + static_cast<int>(ActionPlace::OpSZone1));
        }
        places.push_back(place);
      }
    }
  }
  return places;
}

inline std::string action_place_to_string(ActionPlace place) {
  int i = static_cast<int>(place);
  if (i == 0) {
    return "None";
  }
  else if (i >= static_cast<int>(ActionPlace::MZone1) && i <= static_cast<int>(ActionPlace::MZone7)) {
    return fmt::format("m{}", i - static_cast<int>(ActionPlace::MZone1) + 1);
  }
  else if (i >= static_cast<int>(ActionPlace::SZone1) && i <= static_cast<int>(ActionPlace::SZone8)) {
    return fmt::format("s{}", i - static_cast<int>(ActionPlace::SZone1) + 1);
  }
  else if (i >= static_cast<int>(ActionPlace::OpMZone1) && i <= static_cast<int>(ActionPlace::OpMZone7)) {
    return fmt::format("om{}", i - static_cast<int>(ActionPlace::OpMZone1) + 1);
  }
  else if (i >= static_cast<int>(ActionPlace::OpSZone1) && i <= static_cast<int>(ActionPlace::OpSZone8)) {
    return fmt::format("os{}", i - static_cast<int>(ActionPlace::OpSZone1) + 1);
  }
  else {
    return "Unknown";
  }
}


inline std::pair<uint8_t, uint8_t> float_transform(int x) {
  x = std::clamp(x, 0, 65535);
  return {
      static_cast<uint8_t>(x >> 8),
      static_cast<uint8_t>(x & 0xff),
  };
}

static std::vector<int> find_substrs(const std::string &str,
                                     const std::string &substr) {
  std::vector<int> res;
  int pos = 0;
  while ((pos = str.find(substr, pos)) != std::string::npos) {
    res.push_back(pos);
    pos += substr.length();
  }
  return res;
}

inline std::string time_now() {
  // strftime %Y-%m-%d %H-%M-%S
  time_t now = time(0);
  tm *ltm = localtime(&now);
  char buffer[80];
  strftime(buffer, 80, "%Y-%m-%d %H-%M-%S", ltm);
  return std::string(buffer);
}

// from ygopro/gframe/replay.h

// replay flag
#define REPLAY_COMPRESSED	0x1
#define REPLAY_TAG			0x2
#define REPLAY_DECODED		0x4
#define REPLAY_SINGLE_MODE	0x8
#define REPLAY_UNIFORM		0x10

// max size
#define MAX_REPLAY_SIZE	0x20000


struct ReplayHeader {
	unsigned int id;
	unsigned int version;
	unsigned int flag;
	unsigned int seed;
	unsigned int datasize;
	unsigned int start_time;
	unsigned char props[8];

	ReplayHeader()
		: id(0), version(0), flag(0), seed(0), datasize(0), start_time(0), props{ 0 } {}
};

// from ygopro/gframe/replay.h

using PlayerId = uint8_t;
using CardCode = uint32_t;
using CardId = uint16_t;

const int DESCRIPTION_LIMIT = 10000;
const int CARD_EFFECT_OFFSET = 10010;

class LegalAction {
public:
  std::string spec_ = "";
  ActionAct act_ = ActionAct::None;
  ActionPhase phase_ = ActionPhase::None;
  bool finish_ = false;
  uint8_t position_ = 0;
  int effect_ = -1;
  uint8_t number_ = 0;
  ActionPlace place_ = ActionPlace::None;
  uint8_t attribute_ = 0;

  int spec_index_ = 0;
  CardId cid_ = 0;
  int msg_ = 0;
  uint32_t response_ = 0;

  static LegalAction from_spec(const std::string &spec) {
    LegalAction la;
    la.spec_ = spec;
    return la;
  }

  static LegalAction act_spec(ActionAct act, const std::string &spec) {
    LegalAction la;
    la.act_ = act;
    la.spec_ = spec;
    return la;
  }

  static LegalAction finish() {
    LegalAction la;
    la.finish_ = true;
    return la;
  }

  static LegalAction cancel() {
    LegalAction la;
    la.act_ = ActionAct::Cancel;
    return la;
  }

  static LegalAction activate_spec(int effect_idx, const std::string &spec) {
    LegalAction la;
    la.act_ = ActionAct::Activate;
    la.effect_ = effect_idx;
    la.spec_ = spec;
    return la;
  }

  static LegalAction phase(ActionPhase phase) {
    LegalAction la;
    la.phase_ = phase;
    return la;
  }

  static LegalAction number(uint8_t number) {
    LegalAction la;
    la.number_ = number;
    return la;
  }

  static LegalAction place(ActionPlace place) {
    LegalAction la;
    la.place_ = place;
    return la;
  }

  static LegalAction attribute(int attribute) {
    LegalAction la;
    la.attribute_ = attribute;
    return la;
  }
};

class SpecInfo {
public:
  uint16_t index;
  CardId cid;
};

struct CardText {
  std::string name;
  std::string desc;
  std::vector<std::string> strings;
};

inline const CardText kEmptyCardText{};

class Card {
  friend class YGOProEnvImpl;

protected:
  CardCode code_ = 0;
  uint32_t alias_ = 0;
  uint64_t setcode_ = 0;
  uint32_t type_ = 0;
  uint32_t level_ = 0;
  uint32_t lscale_ = 0;
  uint32_t rscale_ = 0;
  int32_t attack_ = 0;
  int32_t defense_ = 0;
  uint32_t race_ = 0;
  uint32_t attribute_ = 0;
  uint32_t link_marker_ = 0;
  const CardText *text_ = &kEmptyCardText;

  uint32_t data_ = 0;

  uint32_t status_ = 0;
  PlayerId controler_ = 0;
  uint32_t location_ = 0;
  uint32_t sequence_ = 0;
  uint32_t position_ = 0;
  uint32_t counter_ = 0;

public:
  Card() = default;

  Card(CardCode code, uint32_t alias, uint64_t setcode, uint32_t type,
       uint32_t level, uint32_t lscale, uint32_t rscale, int32_t attack,
       int32_t defense, uint32_t race, uint32_t attribute, uint32_t link_marker,
       const CardText *text = &kEmptyCardText)
      : code_(code), alias_(alias), setcode_(setcode), type_(type),
        level_(level), lscale_(lscale), rscale_(rscale), attack_(attack),
        defense_(defense), race_(race), attribute_(attribute),
        link_marker_(link_marker), text_(text ? text : &kEmptyCardText) {}

  ~Card() = default;

  void set_location(uint32_t location) {
    controler_ = location & 0xff;
    location_ = (location >> 8) & 0xff;
    sequence_ = (location >> 16) & 0xff;
    position_ = (location >> 24) & 0xff;
  }

  void set_text(const CardText *text) { text_ = text ? text : &kEmptyCardText; }

  const std::string &name() const { return (text_ ? text_ : &kEmptyCardText)->name; }
  const std::string &desc() const { return (text_ ? text_ : &kEmptyCardText)->desc; }
  const uint32_t &type() const { return type_; }
  const uint32_t &level() const { return level_; }
  const std::vector<std::string> &strings() const {
    return (text_ ? text_ : &kEmptyCardText)->strings;
  }

  std::string get_spec(bool opponent) const {
    return ls_to_spec(location_, sequence_, position_, opponent);
  }

  std::string get_spec(PlayerId player) const {
    return get_spec(player != controler_);
  }

  std::string get_position() const { return position_to_string(position_); }

  std::string get_effect_description(CardCode code, int effect_idx) const {
    if (code == 0) {
      return get_system_string(effect_idx);
    }
    if (effect_idx == 0) {
      return "default";
    }
    effect_idx -= CARD_EFFECT_OFFSET;
    if (effect_idx < 0) {
      throw std::runtime_error(
          fmt::format("Invalid effect index: {}", effect_idx));
    }
    const auto &strs = strings();
    auto s = strs[effect_idx];
    if (s.empty()) {
      return "effect " + std::to_string(effect_idx);
    }
    return s;
  }
};

static_assert(std::is_trivially_copyable_v<Card>, "Card must be POD");

struct MDuel {
  intptr_t pduel;
  uint64_t seed;
  std::vector<CardCode> main_deck0;
  std::vector<CardCode> extra_deck0;
  std::string deck_name0;
  std::vector<CardCode> main_deck1;
  std::vector<CardCode> extra_deck1;
  std::string deck_name1;
};

struct card_script {
  byte *buf;
  int len;
};

static ankerl::unordered_dense::map<CardCode, Card> cards_;
static ankerl::unordered_dense::map<CardCode, std::unique_ptr<CardText>> card_texts_;
static ankerl::unordered_dense::map<CardCode, CardId> card_ids_;
static ankerl::unordered_dense::map<CardCode, card_data> cards_data_;
static ankerl::unordered_dense::map<std::string, card_script> cards_script_;

inline Card db_query_card(const SQLite::Database &db, CardCode code) {
  SQLite::Statement query1(db, "SELECT * FROM datas WHERE id=?");
  query1.bind(1, code);
  bool found = query1.executeStep();
  if (!found) {
    std::string msg = "[db_query_card] Card not found: " + std::to_string(code);
    throw std::runtime_error(msg);
  }

  uint32_t alias = query1.getColumn("alias");
  uint64_t setcode = query1.getColumn("setcode").getInt64();
  uint32_t type = query1.getColumn("type");
  uint32_t level_ = query1.getColumn("level");
  uint32_t level = level_ & 0xff;
  uint32_t lscale = (level_ >> 24) & 0xff;
  uint32_t rscale = (level_ >> 16) & 0xff;
  int32_t attack = query1.getColumn("atk");
  int32_t defense = query1.getColumn("def");
  uint32_t link_marker = 0;
  if (type & TYPE_LINK) {
    link_marker = static_cast<uint32_t>(defense);
    defense = 0;
  }
  uint32_t race = query1.getColumn("race");
  uint32_t attribute = query1.getColumn("attribute");

  SQLite::Statement query2(db, "SELECT * FROM texts WHERE id=?");
  query2.bind(1, code);
  const CardText *ct_ptr = &kEmptyCardText;
  if (query2.executeStep()) {
    auto ct = std::make_unique<CardText>();
    ct->name = query2.getColumn(1).getString();
    ct->desc = query2.getColumn(2).getString();
    for (int i = 3; i < query2.getColumnCount(); ++i) {
      ct->strings.push_back(query2.getColumn(i).getString());
    }
    ct_ptr = ct.get();
    card_texts_[code] = std::move(ct);
  }
  return Card(code, alias, setcode, type, level, lscale, rscale, attack,
              defense, race, attribute, link_marker, ct_ptr);
}

inline card_data db_query_card_data(const SQLite::Database &db, CardCode code) {
  SQLite::Statement query(db, "SELECT * FROM datas WHERE id=?");
  query.bind(1, code);
  query.executeStep();
  card_data card;
  card.code = code;
  card.alias = query.getColumn("alias");
  uint64_t setcode = query.getColumn("setcode").getInt64();
  write_setcode(card.setcode, setcode);
  card.type = query.getColumn("type");
  uint32_t level_ = query.getColumn("level");
  card.level = level_ & 0xff;
  card.lscale = (level_ >> 24) & 0xff;
  card.rscale = (level_ >> 16) & 0xff;
  card.attack = query.getColumn("atk");
  card.defense = query.getColumn("def");
  if (card.type & TYPE_LINK) {
    card.link_marker = card.defense;
    card.defense = 0;
  } else {
    card.link_marker = 0;
  }
  card.race = query.getColumn("race");
  card.attribute = query.getColumn("attribute");
  return card;
}

static ankerl::unordered_dense::map<std::string, std::vector<CardCode>>
    main_decks_;
static ankerl::unordered_dense::map<std::string, std::vector<CardCode>>
    extra_decks_;
static std::vector<std::string> deck_names_;
static ankerl::unordered_dense::map<std::string, int> deck_names_ids_;
static std::mutex deck_weights_mutex_;
static std::vector<double> deck_sampling_weights_;
static std::vector<double> deck_sampling_cdf_;
static std::atomic<bool> has_deck_weights_{false};

inline void set_deck_weights(const std::vector<double> &weights) {
  std::lock_guard<std::mutex> lk(deck_weights_mutex_);
  if (weights.empty()) {
    deck_sampling_weights_.clear();
    deck_sampling_cdf_.clear();
    has_deck_weights_.store(false, std::memory_order_release);
    return;
  }
  if (weights.size() != deck_names_.size()) {
    throw std::runtime_error(fmt::format(
        "[set_deck_weights] expected {} weights (deck_names_.size()), got {}",
        deck_names_.size(), weights.size()));
  }
  double total = 0.0;
  std::vector<double> clean(weights.size(), 0.0);
  for (size_t i = 0; i < weights.size(); ++i) {
    double w = (std::isfinite(weights[i]) && weights[i] > 0.0) ? weights[i] : 0.0;
    clean[i] = w;
    total += w;
  }
  if (total <= 0.0) {
    throw std::runtime_error("[set_deck_weights] sum of weights must be > 0");
  }
  std::vector<double> cdf(weights.size(), 0.0);
  double acc = 0.0;
  for (size_t i = 0; i < weights.size(); ++i) {
    acc += clean[i] / total;
    cdf[i] = acc;
  }
  cdf.back() = 1.0;
  deck_sampling_weights_ = std::move(clean);
  deck_sampling_cdf_ = std::move(cdf);
  has_deck_weights_.store(true, std::memory_order_release);
}

static std::mutex crn_seed_mutex_;
static std::vector<int> plr_seeds_;
static double plr_prob_{0.0};
static int crn_cur_seed_{1};
static int crn_uses_left_{0};
static std::mt19937_64 crn_rng_{0x9e3779b97f4a7c15ULL};

inline void set_plr_seeds(const std::vector<int> &seeds, double plr_prob) {
  std::lock_guard<std::mutex> lk(crn_seed_mutex_);
  plr_seeds_.clear();
  plr_seeds_.reserve(seeds.size());
  for (int s : seeds) {
    if (s >= 0) plr_seeds_.push_back(s);
  }
  plr_prob_ = std::max(0.0, std::min(1.0, plr_prob));
  crn_uses_left_ = 0;
}

inline bool has_plr_seeds_active() {
  std::lock_guard<std::mutex> lk(crn_seed_mutex_);
  return !plr_seeds_.empty() && plr_prob_ > 0.0;
}

inline int next_grouped_deal_seed(int group_size) {
  std::lock_guard<std::mutex> lk(crn_seed_mutex_);
  if (crn_uses_left_ <= 0) {
    if (!plr_seeds_.empty() && plr_prob_ > 0.0) {
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      if (u01(crn_rng_) < plr_prob_) {
        crn_cur_seed_ = plr_seeds_[crn_rng_() % plr_seeds_.size()];
      } else {
        crn_cur_seed_ = static_cast<int>((crn_rng_() >> 1) & 0x7fffffffU);
      }
    } else {
      crn_cur_seed_ = static_cast<int>((crn_rng_() >> 1) & 0x7fffffffU);
    }
    if (crn_cur_seed_ <= 0) crn_cur_seed_ = 1;
    crn_uses_left_ = std::max(1, group_size);
  }
  --crn_uses_left_;
  return crn_cur_seed_;
}

inline const Card &c_get_card(CardCode code) {
  auto it = cards_.find(code);
  if (it != cards_.end()) {
    return it->second;
  }
  throw std::runtime_error("[c_get_card] Card not found: " + std::to_string(code));
}

inline CardId &c_get_card_id(CardCode code) {
  auto it = card_ids_.find(code);
  if (it != card_ids_.end()) {
    return it->second;
  }
  throw std::runtime_error("[c_get_card_id] Card not found: " + std::to_string(code));
}

inline void sort_extra_deck(std::vector<CardCode> &deck) {
  std::vector<CardCode> c;
  std::vector<std::pair<CardCode, int>> fusion, xyz, synchro, link;

  for (auto code : deck) {
    const Card &cc = c_get_card(code);
    if (cc.type() & TYPE_FUSION) {
      fusion.push_back({code, cc.level()});
    } else if (cc.type() & TYPE_XYZ) {
      xyz.push_back({code, cc.level()});
    } else if (cc.type() & TYPE_SYNCHRO) {
      synchro.push_back({code, cc.level()});
    } else if (cc.type() & TYPE_LINK) {
      link.push_back({code, cc.level()});
    } else {
      throw std::runtime_error("Not extra deck card");
    }
  }

  auto cmp = [](const std::pair<CardCode, int> &a,
                const std::pair<CardCode, int> &b) {
    return a.second < b.second;
  };
  std::sort(fusion.begin(), fusion.end(), cmp);
  std::sort(xyz.begin(), xyz.end(), cmp);
  std::sort(synchro.begin(), synchro.end(), cmp);
  std::sort(link.begin(), link.end(), cmp);

  for (const auto &tc : fusion) {
    c.push_back(tc.first);
  }
  for (const auto &tc : xyz) {
    c.push_back(tc.first);
  }
  for (const auto &tc : synchro) {
    c.push_back(tc.first);
  }
  for (const auto &tc : link) {
    c.push_back(tc.first);
  }

  deck = c;
}

inline void preload_deck(const SQLite::Database &db,
                         const std::vector<CardCode> &deck) {
  for (const auto &code : deck) {
    auto it = cards_.find(code);
    if (it == cards_.end()) {
      cards_[code] = db_query_card(db, code);
      if (card_ids_.find(code) == card_ids_.end()) {
        throw std::runtime_error("Card not found in code list: " +
                                 std::to_string(code));
      }
    }

    auto it2 = cards_data_.find(code);
    if (it2 == cards_data_.end()) {
      cards_data_[code] = db_query_card_data(db, code);
    }
  }
}

inline uint32 card_reader_callback(CardCode code, card_data *card) {
  auto it = cards_data_.find(code);
  if (it == cards_data_.end()) {
    fmt::println("[card_reader_callback] Card not found: " + std::to_string(code));
    throw std::runtime_error("[card_reader_callback] Card not found: " + std::to_string(code));
  }
  *card = it->second;
  return 0;
}

inline byte *read_card_script(const std::string &path, int *lenptr) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    *lenptr = 0;
    return nullptr;
  }
  file.seekg(0, std::ios::end);
  int len = file.tellg();
  file.seekg(0, std::ios::beg);
  byte *buf = new byte[len];
  file.read((char *)buf, len);
  *lenptr = len;
  return buf;
}

inline byte *script_reader_callback(const char *name, int *lenptr) {
  std::string path(name);
  auto it = cards_script_.find(path);
  if (it == cards_script_.end()) {
    fmt::println("[script_reader_callback] Script not found: " + path);
    throw std::runtime_error("[script_reader_callback] Script not found: " + path);
  }
  *lenptr = it->second.len;
  return it->second.buf;
}

inline int lua_dump_writer(lua_State *L, const void *p, size_t sz, void *ud) {
  (void)L;
  auto *out = static_cast<std::vector<byte> *>(ud);
  const auto *bytes = static_cast<const byte *>(p);
  out->insert(out->end(), bytes, bytes + sz);
  return 0;
}

struct OcgLogContext {
  const char *deck0 = "";
  const char *deck1 = "";
  int turn = 0;
  int step = 0;
  int msg = 0;
};

inline thread_local const OcgLogContext *g_ocg_log_ctx = nullptr;

struct OcgLogScope {
  const OcgLogContext *prev;
  OcgLogContext ctx;
  OcgLogScope(const char *d0, const char *d1, int t, int s, int m)
      : prev(g_ocg_log_ctx), ctx{d0, d1, t, s, m} {
    g_ocg_log_ctx = &ctx;
  }
  ~OcgLogScope() { g_ocg_log_ctx = prev; }
};

inline uint32_t ocg_message_handler(intptr_t pduel, uint32_t msg_type) {
  char msgbuf[1024];
  msgbuf[0] = '\0';
  get_log_message(pduel, msgbuf);
  // Suppress V4 fast-prune sibling lua_pcall unwinds after the first guard trip in this process().
  if (std::strstr(msgbuf, "YGOAI_LUA_INSTR_ABORT") != nullptr) {
    return 0;
  }
  uint64_t n = g_profile_stats.lua_errors.fetch_add(1, std::memory_order_relaxed) + 1;
  uint64_t seen_cnt = 0;
  bool should_print = false;
  {
    static std::mutex log_mu;
    static std::unordered_map<std::string, uint64_t> seen;
    std::lock_guard<std::mutex> lk(log_mu);
    auto it = seen.find(msgbuf);
    if (it == seen.end()) {
      if (seen.size() < 64) {
        seen.emplace(msgbuf, 1);
        seen_cnt = 1;
        should_print = true;
      }
    } else {
      seen_cnt = ++(it->second);
      should_print = (seen_cnt == 10 || seen_cnt == 100 || seen_cnt == 1000);
    }
  }
  if (should_print) {
    if (const OcgLogContext *c = g_ocg_log_ctx) {
      std::fprintf(
          stderr,
          "[ocgcore:lua_err #%llu dup=%llu type=%u decks=%s vs %s turn=%d step=%d msg=%d] %s\n",
          static_cast<unsigned long long>(n),
          static_cast<unsigned long long>(seen_cnt), msg_type,
          c->deck0, c->deck1, c->turn, c->step, c->msg, msgbuf);
    } else {
      std::fprintf(stderr, "[ocgcore:lua_err #%llu dup=%llu type=%u] %s\n",
                   static_cast<unsigned long long>(n),
                   static_cast<unsigned long long>(seen_cnt), msg_type, msgbuf);
    }
    std::fflush(stderr);
  }
  return 0;
}

inline card_script compile_lua_chunk(lua_State *L, const std::string &path,
                                     byte *src, int src_len) {
  if (src == nullptr || src_len <= 0 || L == nullptr) {
    return {src, src_len};
  }
  int rc = luaL_loadbuffer(L, reinterpret_cast<const char *>(src), src_len,
                           path.c_str());
  if (rc == LUA_OK) {
    std::vector<byte> bc;
    bc.reserve(static_cast<size_t>(src_len));
    // strip=0 preserves exact file:line info for luaL_error / YGOAI_LUA_INSTR_LIMIT stack traces
    if (lua_dump(L, lua_dump_writer, &bc, 0) == 0 && !bc.empty()) {
      byte *bc_buf = new byte[bc.size()];
      std::memcpy(bc_buf, bc.data(), bc.size());
      lua_pop(L, 1);
      delete[] src;
      return {bc_buf, static_cast<int>(bc.size())};
    }
    lua_pop(L, 1);
  } else {
    lua_pop(L, 1);
  }
  return {src, src_len};
}

static void init_module(const std::string &db_path,
                        const std::string &code_list_file,
                        const std::map<std::string, std::string> &decks) {
  // parse code from code_list_file
  SQLite::Database db(db_path, SQLite::OPEN_READONLY);

  auto start = std::chrono::steady_clock::now();

  std::ifstream file(code_list_file);
  std::string line;
  int i = 0;
  CardCode code;
  int has_script, script_len;
  std::vector<CardCode> ordered_codes;
  std::vector<std::string> script_names;
  ordered_codes.reserve(16384);
  script_names.reserve(16384);
  while (std::getline(file, line)) {
    i++;
    std::istringstream iss(line);
    if (!(iss >> code >> has_script)) {
      std::cerr << "Failed to parse line in code_list: " << line << std::endl;
      continue;
    }
    card_ids_[code] = static_cast<CardId>(i);
    ordered_codes.push_back(code);
    if (has_script) {
      script_names.push_back("c" + std::to_string(code) + ".lua");
    }
  }

  // Bulk-load datas table in a single SQLite pass
  {
    SQLite::Statement q_datas(
        db,
        "SELECT id, alias, setcode, type, level, atk, def, race, attribute FROM datas");
    while (q_datas.executeStep()) {
      CardCode cid_code = static_cast<CardCode>(q_datas.getColumn(0).getInt64());
      if (card_ids_.find(cid_code) == card_ids_.end()) {
        continue;
      }
      uint32_t alias = q_datas.getColumn(1);
      uint64_t setcode = q_datas.getColumn(2).getInt64();
      uint32_t type = q_datas.getColumn(3);
      uint32_t level_ = q_datas.getColumn(4);
      uint32_t level = level_ & 0xff;
      uint32_t lscale = (level_ >> 24) & 0xff;
      uint32_t rscale = (level_ >> 16) & 0xff;
      int32_t attack = q_datas.getColumn(5);
      int32_t defense = q_datas.getColumn(6);
      uint32_t link_marker = 0;
      if (type & TYPE_LINK) {
        link_marker = static_cast<uint32_t>(defense);
        defense = 0;
      }
      uint32_t race = q_datas.getColumn(7);
      uint32_t attribute = q_datas.getColumn(8);

      cards_[cid_code] = Card(cid_code, alias, setcode, type, level, lscale,
                              rscale, attack, defense, race, attribute,
                              link_marker, &kEmptyCardText);

      card_data cd;
      cd.code = cid_code;
      cd.alias = alias;
      write_setcode(cd.setcode, setcode);
      cd.type = type;
      cd.level = level;
      cd.lscale = lscale;
      cd.rscale = rscale;
      cd.attack = attack;
      cd.defense = defense;
      cd.link_marker = link_marker;
      cd.race = race;
      cd.attribute = attribute;
      cards_data_[cid_code] = cd;
    }
  }

  // Bulk-load texts table in a single SQLite pass and wire cold text pointers
  {
    SQLite::Statement q_texts(db, "SELECT * FROM texts");
    int n_cols = q_texts.getColumnCount();
    while (q_texts.executeStep()) {
      CardCode cid_code = static_cast<CardCode>(q_texts.getColumn(0).getInt64());
      auto card_it = cards_.find(cid_code);
      if (card_it == cards_.end()) {
        continue;
      }
      auto ct = std::make_unique<CardText>();
      ct->name = q_texts.getColumn(1).getString();
      ct->desc = q_texts.getColumn(2).getString();
      ct->strings.reserve(std::max(0, n_cols - 3));
      for (int c = 3; c < n_cols; ++c) {
        ct->strings.push_back(q_texts.getColumn(c).getString());
      }
      card_it->second.set_text(ct.get());
      card_texts_[cid_code] = std::move(ct);
    }
  }

  // Fallback check if any code_list entry was missing from bulk tables
  for (CardCode c : ordered_codes) {
    if (cards_.find(c) == cards_.end()) {
      cards_[c] = db_query_card(db, c);
      cards_data_[c] = db_query_card_data(db, c);
    }
  }

  // Resolve ./script symlink once to avoid 13k+ 9P symlink traversals
  std::string real_script_dir = "./script";
  if (char *rp = ::realpath("./script", nullptr)) {
    real_script_dir = rp;
    std::free(rp);
  }

  // Pre-compile Lua scripts to bytecode (strip=0) when patch_ocgcore.py patched
  // luaL_loadbufferx(..., "t") -> "bt" (defines YGOAI_LUA_BYTECODE_CACHE). Falls back
  // transparently to raw UTF-8 source if unpatched.
#ifdef YGOAI_LUA_BYTECODE_CACHE
  lua_State *compile_L = luaL_newstate();
#else
  lua_State *compile_L = nullptr;
#endif
  for (const auto &fname : script_names) {
    std::string key_path = "./script/" + fname;
    std::string disk_path = real_script_dir + "/" + fname;
    byte *buf = read_card_script(disk_path, &script_len);
    cards_script_[key_path] = compile_L ? compile_lua_chunk(compile_L, key_path, buf, script_len)
                                        : card_script{buf, script_len};
  }

  auto end = std::chrono::steady_clock::now();
  auto milliseconds =
      std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
          .count();
  // fmt::println("load {} cards in {}ms", cards_data_.size(), milliseconds);

  for (const auto &[name, deck] : decks) {
    auto [main_deck, extra_deck, side_deck] = read_decks(deck);
    main_decks_[name] = main_deck;
    extra_decks_[name] = extra_deck;
    if (name[0] != '_') {
      deck_names_.push_back(name);
      deck_names_ids_[name] = deck_names_.size() - 1;
    }
  }

  for (auto &[name, deck] : extra_decks_) {
    sort_extra_deck(deck);
  }

  card_data card;
  cards_data_[0] = card;

  std::vector<std::string> preload = {
    "constant.lua",
    "utility.lua",
    "procedure.lua",
  };
  for (const auto &fname : preload) {
    std::string key_path = "./script/" + fname;
    std::string disk_path = real_script_dir + "/" + fname;
    byte *buf = read_card_script(disk_path, &script_len);
    cards_script_[key_path] = compile_L ? compile_lua_chunk(compile_L, key_path, buf, script_len)
                                        : card_script{buf, script_len};
  }
  if (compile_L) {
    lua_close(compile_L);
    compile_L = nullptr;
  }
  cards_script_["./script/c0.lua"] = {nullptr, 0};

  set_card_reader(card_reader_callback);
  set_script_reader(script_reader_callback);
  set_message_handler(ocg_message_handler);
}

static inline void register_deck(
    const std::string &name,
    const std::vector<CardCode> &main_deck,
    const std::vector<CardCode> &extra_deck,
    const std::string &archetype_name = "",
    bool add_to_random_pool = false) {
  if (main_deck.size() < 40 || main_deck.size() > 60) {
    throw std::runtime_error(
        fmt::format("[register_deck] Invalid main_deck size {} for '{}'", main_deck.size(), name));
  }
  if (extra_deck.size() > 15) {
    throw std::runtime_error(
        fmt::format("[register_deck] Invalid extra_deck size {} for '{}'", extra_deck.size(), name));
  }
  for (CardCode c : main_deck) {
    if (cards_data_.find(c) == cards_data_.end()) {
      throw std::runtime_error(fmt::format("[register_deck] Unknown card {} in main_deck '{}'", c, name));
    }
  }
  for (CardCode c : extra_deck) {
    if (cards_data_.find(c) == cards_data_.end()) {
      throw std::runtime_error(fmt::format("[register_deck] Unknown card {} in extra_deck '{}'", c, name));
    }
  }
  std::vector<CardCode> sorted_extra = extra_deck;
  sort_extra_deck(sorted_extra);
  main_decks_[name] = main_deck;
  extra_decks_[name] = std::move(sorted_extra);

  if (!archetype_name.empty()) {
    auto it = deck_names_ids_.find(archetype_name);
    if (it != deck_names_ids_.end()) {
      deck_names_ids_[name] = it->second;
    } else if (deck_names_ids_.find(name) == deck_names_ids_.end()) {
      deck_names_ids_[name] = 0;
    }
  } else if (deck_names_ids_.find(name) == deck_names_ids_.end()) {
    deck_names_ids_[name] = 0;
  }

  if (add_to_random_pool) {
    if (std::find(deck_names_.begin(), deck_names_.end(), name) == deck_names_.end()) {
      deck_names_.push_back(name);
      if (deck_names_ids_[name] == 0 && archetype_name.empty()) {
        deck_names_ids_[name] = static_cast<int>(deck_names_.size() - 1);
      }
    }
  }
}

inline std::string getline() {
  char *line = nullptr;
  size_t len = 0;
  ssize_t read;

  read = getline(&line, &len, stdin);

  if (read != -1) {
    // Remove line ending character(s)
    if (line[read - 1] == '\n')
      line[read - 1] = '\0'; // Replace newline character with null terminator
    else if (line[read - 2] == '\r' && line[read - 1] == '\n') {
      line[read - 2] = '\0'; // Replace carriage return and newline characters
                             // with null terminator
      line[read - 1] = '\0';
    }

    std::string input(line);
    free(line);
    return input;
  } else {
    exit(0);
  }

  free(line);
  return "";
}

class Player {
  friend class YGOProEnvImpl;

protected:
  const std::string nickname_;
  const int init_lp_;
  const PlayerId duel_player_;
  const bool verbose_;

  bool seen_waiting_ = false;

public:
  Player(const std::string &nickname, int init_lp, PlayerId duel_player,
         bool verbose = false)
      : nickname_(nickname), init_lp_(init_lp), duel_player_(duel_player),
        verbose_(verbose) {}
  virtual ~Player() = default;

  void notify(const std::string &text) {
    if (verbose_) {
      fmt::println("{} {}", duel_player_, text);
    }
  }

  const int &init_lp() const { return init_lp_; }

  virtual int think(const std::vector<LegalAction> &actions) = 0;
};

class GreedyAI : public Player {
protected:
public:
  GreedyAI(const std::string &nickname, int init_lp, PlayerId duel_player,
           bool verbose = false)
      : Player(nickname, init_lp, duel_player, verbose) {}

  int think(const std::vector<LegalAction> &actions) override { return 0; }
};

class RandomAI : public Player {
protected:
  std::mt19937 gen_;
  std::uniform_int_distribution<int> dist_;

public:
  RandomAI(int max_options, int seed, const std::string &nickname, int init_lp,
           PlayerId duel_player, bool verbose = false)
      : Player(nickname, init_lp, duel_player, verbose), gen_(seed),
        dist_(0, max_options - 1) {}

  int think(const std::vector<LegalAction> &actions) override {
    return dist_(gen_) % actions.size();
  }
};

class HumanPlayer : public Player {
protected:
public:
  HumanPlayer(const std::string &nickname, int init_lp, PlayerId duel_player,
              bool verbose = false)
      : Player(nickname, init_lp, duel_player, verbose) {}

  int think(const std::vector<LegalAction> &actions) override {
    while (true) {
      std::string input = getline();
      if (input == "quit") {
        exit(0);
      }
      int idx = -1;
      try {
        idx = std::stoi(input) - 1;
      } catch (std::invalid_argument &e) {
        fmt::println("{} Invalid input: {}", duel_player_, input);
        continue;
      }
      if (idx >= 0 && idx < actions.size()) {
        return idx;
      } else {
        fmt::println("{} Choose from {} actions", duel_player_, actions.size());
      }
    }
  }
};

class YGOProEnvFns {
public:
  static decltype(auto) DefaultConfig() {
    return MakeDict("deck1"_.Bind(std::string("OldSchool")),
                    "deck2"_.Bind(std::string("OldSchool")), "player"_.Bind(-1),
                    "play_mode"_.Bind(std::string("bot")),
                    "verbose"_.Bind(false), "max_options"_.Bind(16),
                    "max_cards"_.Bind(80), "n_history_actions"_.Bind(16),
                    "record"_.Bind(false), "async_reset"_.Bind(false),
                    "greedy_reward"_.Bind(true), "timeout"_.Bind(600),
                    "oppo_info"_.Bind(false), "max_steps"_.Bind(1000),
                    "prune_lossless"_.Bind(false), "prune_place"_.Bind(0),
                    "prune_position"_.Bind(0),
                    "skip_oppo_hidden_tokens"_.Bind(false),
                    "fixed_seed"_.Bind(-1),
                    "crn_group_size"_.Bind(1),
                    "crn_sp_env_count"_.Bind(-1),
                    "deck_order_critic"_.Bind(false),
                    "deck_order_top_k"_.Bind(8),
                    "choose_turn_order"_.Bind(false),
                    "public_event_history"_.Bind(false),
                    "toggle_domain_rand"_.Bind(false),
                    "enable_toggle_control"_.Bind(false));
  }
  template <typename Config>
  static decltype(auto) StateSpec(const Config &conf) {
    int n_action_feats = 12;
    return MakeDict(
        "obs:cards_"_.Bind(Spec<uint8_t>({conf["max_cards"_] * 2, 41})),
        "obs:card_ext_"_.Bind(Spec<uint8_t>({conf["max_cards"_] * 2, kCardExtDim})),
        "obs:global_"_.Bind(Spec<uint8_t>({23})),
        "obs:dyn_"_.Bind(Spec<uint8_t>({kDynDim})),
        "obs:actions_"_.Bind(
            Spec<uint8_t>({conf["max_options"_], n_action_feats})),
        "obs:h_actions_"_.Bind(
            Spec<uint8_t>({conf["n_history_actions"_], n_action_feats + 2})),
        "obs:mask_"_.Bind(Spec<uint8_t>({conf["max_cards"_] * 2, 14})),
        "info:num_options"_.Bind(Spec<int>({}, {0, conf["max_options"_] - 1})),
        "info:to_play"_.Bind(Spec<int>({}, {0, 1})),
        "info:is_selfplay"_.Bind(Spec<int>({}, {0, 1})),
        "info:win_reason"_.Bind(Spec<int>({}, {-1, 1})),
        "info:step_time"_.Bind(Spec<double>({2})),
        "info:deck"_.Bind(Spec<int>({2})),
        "info:first_seat"_.Bind(Spec<int>({}, {-1, 1})),
        "info:coin_winner"_.Bind(Spec<int>({}, {0, 1})),
        "info:deal_seed"_.Bind(Spec<int>({}))
      );
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config &conf) {
    return MakeDict(
        "action"_.Bind(Spec<int>({}, {0, conf["max_options"_] - 1})));
  }
};

using YGOProEnvSpec = EnvSpec<YGOProEnvFns>;

enum PlayMode { kHuman, kSelfPlay, kRandomBot, kGreedyBot, kCount };

// parse play modes seperated by '+'
inline std::vector<PlayMode> parse_play_modes(const std::string &play_mode) {
  std::vector<PlayMode> modes;
  std::istringstream ss(play_mode);
  std::string token;
  while (std::getline(ss, token, '+')) {
    if (token == "human") {
      modes.push_back(kHuman);
    } else if (token == "self") {
      modes.push_back(kSelfPlay);
    } else if (token == "bot") {
      modes.push_back(kGreedyBot);
    } else if (token == "random") {
      modes.push_back(kRandomBot);
    } else {
      throw std::runtime_error("Unknown play mode: " + token);
    }
  }
  // human mode can't be combined with other modes
  if (std::find(modes.begin(), modes.end(), kHuman) != modes.end() &&
      modes.size() > 1) {
    throw std::runtime_error("Human mode can't be combined with other modes");
  }
  return modes;
}

// rules = 1, Traditional
// rules = 0, Default
// rules = 4, Link
// rules = 5, MR5
constexpr int32_t rules_ = 5;
constexpr int32_t duel_options_ = ((rules_ & 0xFF) << 16) + (0 & 0xFFFF);

}  // namespace ygopro

#endif  // YGOENV_YGOPRO_YGOPRO_TYPES_H_
