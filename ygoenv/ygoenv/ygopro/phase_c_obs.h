#ifndef YGOENV_YGOPRO_PHASE_C_OBS_H_
#define YGOENV_YGOPRO_PHASE_C_OBS_H_

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ygopro {

static constexpr int kCardExtDim = 16;
static constexpr int kDynDim = 48;
// Strictly public B2 bits allowed for opponent hidden cards (SET_TURN|targeted|attacker|attacked|equipped|selected)
static constexpr uint8_t kPublicB2Mask = 0xFAu;

struct PhaseCChainRec {
  uint32_t code{0};
  uint8_t player{0};
  uint8_t eff_idx{0};
  const void *card_ptr{nullptr};
  uint32_t target_code{0};
  bool negated{false};
  bool disabled{false};
};

inline uint8_t pc_unpack_eff_idx(uint32_t code, uint32_t desc) {
  if (desc == 0) return 0;
  if (code > 0 && desc >= code * 16u && desc < code * 16u + 16u) {
    return static_cast<uint8_t>((desc - code * 16u) & 0x7u);
  }
  return static_cast<uint8_t>(desc & 0x7u);
}

inline uint8_t pc_loc_bit(uint8_t loc) {
  // LOCATION_DECK=0x01, HAND=0x02, MZONE=0x04, SZONE=0x08, GRAVE=0x10, REMOVED=0x20, EXTRA=0x40
  uint8_t base = loc & 0x7Fu;
  for (uint8_t b = 0; b < 7; ++b) {
    if (base & (1u << b)) return static_cast<uint8_t>(1u << b);
  }
  return 0;
}

inline uint8_t pc_encode_hint(uint32_t val) {
  if (val >= 500u && val <= 699u) return static_cast<uint8_t>((val - 500u) + 1u);
  if (val > 2000u) return 255u;
  return (val > 0u) ? static_cast<uint8_t>(std::min<uint32_t>(val, 254u)) : 0u;
}

struct PhaseCState {
  std::unordered_map<uint32_t, uint8_t> code_eff_turn[2];
  std::unordered_map<uint32_t, uint8_t> code_eff_duel[2];
  std::unordered_map<uint32_t, uint8_t> code_eff_neg[2];
  std::unordered_map<uint32_t, uint8_t> code_loc_turn[2];
  std::unordered_map<uint32_t, uint8_t> code_cnt_turn[2];
  std::unordered_map<const void *, uint8_t> inst_eff_turn;
  std::unordered_map<const void *, uint8_t> inst_eff_faceup;
  std::unordered_map<const void *, uint8_t> inst_cnt_turn;
  std::unordered_map<const void *, uint8_t> card_chain_idx;
  std::unordered_set<const void *> targeted_cards;
  std::unordered_set<const void *> equipped_cards;
  std::unordered_set<const void *> temp_banished_cards;
  std::unordered_set<const void *> selected_cards;
  const void *attacker_card{nullptr};
  const void *attack_target_card{nullptr};
  uint8_t attack_state{0};
  std::unordered_map<uint32_t, int> called_by_turns;
  std::vector<PhaseCChainRec> chain_stack;
  uint8_t last_hint_selectmsg{0};
  uint8_t select_sum_target{0};
  uint8_t lingering_draw_ht[2]{0, 0};  // b0: Maxx C / Purulia, b1: Fuwalos
  uint8_t linger_droll{0};
  uint8_t linger_banish_gy{0};
  uint8_t linger_no_banish{0};
  uint8_t linger_no_trap[2]{0, 0};
  uint32_t last_lock_code[2]{0, 0};
  void reset() {
    for (int p = 0; p < 2; ++p) {
      code_eff_turn[p].clear();
      code_eff_duel[p].clear();
      code_eff_neg[p].clear();
      code_loc_turn[p].clear();
      code_cnt_turn[p].clear();
      lingering_draw_ht[p] = 0;
      linger_no_trap[p] = 0;
      last_lock_code[p] = 0;
    }
    inst_eff_turn.clear();
    inst_eff_faceup.clear();
    inst_cnt_turn.clear();
    card_chain_idx.clear();
    targeted_cards.clear();
    equipped_cards.clear();
    temp_banished_cards.clear();
    selected_cards.clear();
    attacker_card = nullptr;
    attack_target_card = nullptr;
    attack_state = 0;
    called_by_turns.clear();
    chain_stack.clear();
    last_hint_selectmsg = 0;
    select_sum_target = 0;
    linger_droll = 0;
    linger_banish_gy = 0;
    linger_no_banish = 0;
  }

  void clear_attack() {
    attacker_card = nullptr;
    attack_target_card = nullptr;
    attack_state = 0;
  }

  void on_new_turn() {
    for (int p = 0; p < 2; ++p) {
      code_eff_turn[p].clear();
      code_eff_neg[p].clear();
      code_loc_turn[p].clear();
      code_cnt_turn[p].clear();
      lingering_draw_ht[p] = 0;
      linger_no_trap[p] = 0;
      last_lock_code[p] = 0;
    }
    inst_eff_turn.clear();
    inst_cnt_turn.clear();
    // NOTE: inst_eff_faceup (Baronne) & code_eff_duel (OPD) intentionally survive turn change!
    clear_attack();
    selected_cards.clear();
    last_hint_selectmsg = 0;
    select_sum_target = 0;
    linger_droll = 0;
    linger_no_banish = 0;
    if (linger_banish_gy > 0) linger_banish_gy--;
    for (auto it = called_by_turns.begin(); it != called_by_turns.end();) {
      if (--(it->second) <= 0) it = called_by_turns.erase(it);
      else ++it;
    }
  }

  void on_leave_or_facedown(const void *ptr, bool left_removed) {
    if (!ptr) return;
    inst_eff_turn.erase(ptr);
    inst_eff_faceup.erase(ptr);
    inst_cnt_turn.erase(ptr);
    equipped_cards.erase(ptr);
    if (left_removed) temp_banished_cards.erase(ptr);
  }

  void on_chaining(uint8_t pl, uint32_t code, uint8_t trig_loc, uint32_t desc, const void *ptr) {
    uint8_t p = (pl < 2) ? pl : 0;
    uint8_t eidx = pc_unpack_eff_idx(code, desc);
    uint8_t bit = static_cast<uint8_t>(1u << eidx);
    if (code > 0) {
      code_eff_turn[p][code] |= bit;
      code_eff_duel[p][code] |= bit;
      code_loc_turn[p][code] |= pc_loc_bit(trig_loc);
      uint8_t &cc = code_cnt_turn[p][code];
      if (cc < 15) ++cc;
    }
    if (ptr) {
      inst_eff_turn[ptr] |= bit;
      inst_eff_faceup[ptr] |= bit;
      uint8_t &ic = inst_cnt_turn[ptr];
      if (ic < 15) ++ic;
      uint8_t cidx = static_cast<uint8_t>(std::min<size_t>(chain_stack.size() + 1, 15));
      card_chain_idx[ptr] = cidx;
    }
    chain_stack.push_back({code, p, eidx, ptr, 0, false, false});
  }
  void on_become_target(const void *ptr, uint32_t target_code) {
    if (ptr) targeted_cards.insert(ptr);
    if (!chain_stack.empty() && target_code > 0 && chain_stack.back().target_code == 0) {
      chain_stack.back().target_code = target_code;
    }
  }

  void on_chain_negated(uint8_t cidx_1based) {
    if (cidx_1based >= 1 && cidx_1based <= chain_stack.size()) {
      auto &rec = chain_stack[cidx_1based - 1];
      rec.negated = true;
      if (rec.code > 0) code_eff_neg[rec.player][rec.code] |= static_cast<uint8_t>(1u << rec.eff_idx);
    }
  }

  void on_chain_disabled(uint8_t cidx_1based) {
    if (cidx_1based >= 1 && cidx_1based <= chain_stack.size()) {
      chain_stack[cidx_1based - 1].disabled = true;
    }
  }

  void on_chain_solved(uint8_t cidx_1based) {
    if (cidx_1based < 1 || cidx_1based > chain_stack.size()) return;
    const auto &rec = chain_stack[cidx_1based - 1];
    if (rec.negated || rec.disabled) return;
    // Public resolved lingering floodgate / draw-handtrap tracking (excludes negated/ashed activations!)
    switch (rec.code) {
      case 23434538u:  // Maxx "C"
      case 84192580u:  // Mulcharmy Purulia
        lingering_draw_ht[rec.player] |= 1u;
        break;
      case 42141493u:  // Mulcharmy Fuwalos
        lingering_draw_ht[rec.player] |= 2u;
        break;
      case 94145021u:  // Droll & Lock Bird
        linger_droll = 1;
        break;
      case 91800273u:  // Dimension Shifter (until end of NEXT turn -> 2)
        linger_banish_gy = 2;
        break;
      case 34267821u:  // Artifact Lancea
        linger_no_banish = 1;
        break;
      case 23002292u:  // Red Reboot (locks opponent's traps for rest of turn)
        linger_no_trap[1 - rec.player] = 1;
        break;
      case 24224830u:  // Called by the Grave (negates banished card name until end of next turn)
        if (rec.target_code > 0) called_by_turns[rec.target_code] = std::max(called_by_turns[rec.target_code], 2);
        break;
      default:
        break;
    }
  }

  void on_chain_end() {
    chain_stack.clear();
    card_chain_idx.clear();
    targeted_cards.clear();
  }
};

}  // namespace ygopro

#endif  // YGOENV_YGOPRO_PHASE_C_OBS_H_
