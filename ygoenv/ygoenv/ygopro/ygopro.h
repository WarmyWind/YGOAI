#ifndef YGOENV_YGOPRO_YGOPRO_H_
#define YGOENV_YGOPRO_YGOPRO_H_

#include "ygoenv/ygopro/ygopro_types.h"

namespace ygopro {

class YGOProEnvImpl {
protected:
  const EnvSpec<YGOProEnvFns> spec_;

  constexpr static int init_lp_ = 8000;
  constexpr static int startcount_ = 5;
  constexpr static int drawcount_ = 1;

  std::string deck1_;
  std::string deck2_;

  std::vector<uint32> main_deck0_;
  std::vector<uint32> main_deck1_;
  std::vector<uint32> extra_deck0_;
  std::vector<uint32> extra_deck1_;

  std::string deck_name_[2] = {"", ""};
  std::string nickname_[2] = {"Alice", "Bob"};

  const std::vector<PlayMode> play_modes_;

  // if play_mode_ == 'bot' or 'human', player_ is the order of the ai player
  // -1 means random, 0 and 1 means the first and second player respectively
  const int player_;

  PlayMode play_mode_;
  bool verbose_ = false;

  PlayerId ai_player_;

  intptr_t pduel_ = 0;
  std::unique_ptr<Player> players_[2]; //  abstract class must be pointer

  std::uniform_int_distribution<uint64_t> dist_int_;
  bool done_{true};
  bool truncated_{false};
  long step_count_{0};
  bool duel_started_{false};
  uint32_t eng_flag_{0};

  PlayerId winner_;
  uint8_t win_reason_;
  const bool greedy_reward_;
  const bool prune_lossless_;
  const int prune_place_;
  const int prune_position_;
  const bool skip_oppo_hidden_tokens_;
  int fixed_seed_;
  int cur_deal_seed_{0};
  const int crn_group_size_{1};
  const int crn_sp_env_count_{-1};
  const int env_id_{-1};
  const bool deck_order_critic_{false};
  const int deck_order_top_k_{8};
  const bool choose_turn_order_{false};
  bool pending_turn_choice_{false};
  int coin_winner_seat_{0};
  bool duel_swapped_{false};
  std::string seat_deck_name_[2] = {"", ""};
  uint8_t turn_summon_count_[2] = {0, 0};
  uint8_t turn_spsummon_count_[2] = {0, 0};
  const bool toggle_domain_rand_{false};
  const bool enable_toggle_control_{false};
  uint8_t toggle_mode_[2] = {0, 0};         // 0=AUTO (65%), 1=ON (20%), 2=SUPPRESSED (15%)
  uint8_t toggle_flash_mask_[2] = {0, 0};   // flashes observed BY duel player p (emitted by 1-p)
  uint8_t toggle_flash_count_[2] = {0, 0};  // flash cancel count observed BY duel player p this turn (0..15)
  uint8_t toggle_hide_rem_[2] = {0, 0};     // Phase B.5 v2: remaining optional prompts auto-passed silently by player p (single-window pre-commitment)
  uint8_t toggle_hide_under5_[2] = {0, 0};  // Reserved (Phase B.5 v2 removes 5th-summon hardcode)
  uint32_t toggle_hide_phase_[2] = {0, 0};  // Phase B.5 v2: phase in which player p flipped Toggle OFF
  uint32_t field_disabled_mask_{0};
  ActionAct last_chosen_act_[2] = {ActionAct::None, ActionAct::None};
  CardId last_chosen_cid_[2] = {0, 0};
  PhaseCState pc_;

  inline int ext_seat(int duel_p) const {
    return duel_swapped_ ? (1 - duel_p) : duel_p;
  }

  inline int duel_player(int ext_s) const {
    return duel_swapped_ ? (1 - ext_s) : ext_s;
  }

  int lp_[2];

  // turn player
  PlayerId tp_;
  int current_phase_;
  int turn_count_;

  int msg_;
  std::vector<LegalAction> legal_actions_;
  std::vector<int> action_remap_;
  PlayerId to_play_;
  std::function<void(int)> callback_;

  byte data_[SIZE_MESSAGE_BUFFER]{};
  int dp_ = 0;
  int dl_ = 0;

  byte query_buf_[8192]{};
  int qdp_ = 0;

  byte resp_buf_[SIZE_RETURN_VALUE]{};

  using IdleCardSpec = std::tuple<CardCode, std::string, uint32_t>;

  // chain
  PlayerId chaining_player_;

  const int n_history_actions_;
  const bool public_event_history_{false};

  // circular buffer for history actions
  TArray<uint8_t> history_actions_1_;
  TArray<uint8_t> history_actions_2_;
  TArray<uint8_t> public_history_;
  int ha_p_1_ = 0;
  int ha_p_2_ = 0;
  int pub_ha_p_ = 0;

  std::unordered_map<const ::card*, uint8_t> revealed_to_[2];

  // multi select
  int ms_idx_ = -1;
  int ms_mode_ = 0;
  int ms_min_ = 0;
  int ms_max_ = 0;
  int ms_must_ = 0;
  bool ms_cancelable_ = false;
  std::vector<std::string> ms_specs_;
  std::vector<std::vector<int>> ms_combs_;
  ankerl::unordered_dense::map<std::string, int> ms_spec2idx_;
  std::vector<int> ms_r_idxs_;

  // replay
  bool record_ = false;
  FILE* fp_ = nullptr;
  bool is_recording = false;

  // MSG_SELECT_COUNTER
  int n_counters_ = 0;

  std::mt19937 gen_;

  std::mt19937 duel_gen_;


public:
  // step return
  float ret_reward_ = 0;
  int ret_win_reason_ = 0;

  YGOProEnvImpl();

  YGOProEnvImpl(const EnvSpec<YGOProEnvFns> &spec, uint64_t env_seed, int env_id = -1)
      : spec_(spec), dist_int_(0, 0xffffffff),
        deck1_(spec.config["deck1"_]), deck2_(spec.config["deck2"_]),
        player_(spec.config["player"_]), players_{nullptr, nullptr},
        play_modes_(parse_play_modes(spec.config["play_mode"_])),
        verbose_(spec.config["verbose"_]), record_(spec.config["record"_]),
        n_history_actions_(spec.config["n_history_actions"_]),
        greedy_reward_(spec.config["greedy_reward"_]),
        prune_lossless_(spec.config["prune_lossless"_]),
        prune_place_(spec.config["prune_place"_]),
        prune_position_(spec.config["prune_position"_]),
        skip_oppo_hidden_tokens_(spec.config["skip_oppo_hidden_tokens"_]),
        fixed_seed_(spec.config["fixed_seed"_]),
        crn_group_size_(spec.config["crn_group_size"_]),
        crn_sp_env_count_(spec.config["crn_sp_env_count"_]),
        env_id_(env_id),
        deck_order_critic_(spec.config["deck_order_critic"_]),
        deck_order_top_k_(spec.config["deck_order_top_k"_]),
        choose_turn_order_(spec.config["choose_turn_order"_]),
        public_event_history_(spec.config["public_event_history"_]),
        toggle_domain_rand_(spec.config["toggle_domain_rand"_]),
        enable_toggle_control_(spec.config["enable_toggle_control"_]) {
    if (record_) {
      if (!verbose_) {
        throw std::runtime_error("record mode must be used with verbose mode and num_envs=1");
      }
    }
    // fmt::println("env_id: {}, seed: {}, x: {}", env_id_, seed_, dist_int_(gen_));

    gen_ = std::mt19937(env_seed);
    duel_gen_ = std::mt19937(dist_int_(gen_));

    int max_options = spec.config["max_options"_];
    int n_action_feats = spec.state_spec["obs:actions_"_].shape[1];
    history_actions_1_ = TArray<uint8_t>(Array(
        ShapeSpec(sizeof(uint8_t), {n_history_actions_, n_action_feats + 2})));
    history_actions_2_ = TArray<uint8_t>(Array(
        ShapeSpec(sizeof(uint8_t), {n_history_actions_, n_action_feats + 2})));
    public_history_ = TArray<uint8_t>(Array(
        ShapeSpec(sizeof(uint8_t), {n_history_actions_, n_action_feats + 2})));
    public_history_.Zero();
  }

  YGOProEnvImpl(const YGOProEnvImpl &) = delete;
  YGOProEnvImpl &operator=(const YGOProEnvImpl &) = delete;

  YGOProEnvImpl(YGOProEnvImpl &&other) noexcept
      : spec_(other.spec_),
        deck1_(std::move(other.deck1_)),
        deck2_(std::move(other.deck2_)),
        main_deck0_(std::move(other.main_deck0_)),
        main_deck1_(std::move(other.main_deck1_)),
        extra_deck0_(std::move(other.extra_deck0_)),
        extra_deck1_(std::move(other.extra_deck1_)),
        deck_name_{std::move(other.deck_name_[0]), std::move(other.deck_name_[1])},
        nickname_{std::move(other.nickname_[0]), std::move(other.nickname_[1])},
        play_modes_(other.play_modes_),
        player_(other.player_),
        play_mode_(other.play_mode_),
        verbose_(other.verbose_),
        ai_player_(other.ai_player_),
        pduel_(other.pduel_),
        players_{std::move(other.players_[0]), std::move(other.players_[1])},
        dist_int_(other.dist_int_),
        done_(other.done_),
        truncated_(other.truncated_),
        step_count_(other.step_count_),
        duel_started_(other.duel_started_),
        eng_flag_(other.eng_flag_),
        winner_(other.winner_),
        win_reason_(other.win_reason_),
        greedy_reward_(other.greedy_reward_),
        prune_lossless_(other.prune_lossless_),
        prune_place_(other.prune_place_),
        prune_position_(other.prune_position_),
        skip_oppo_hidden_tokens_(other.skip_oppo_hidden_tokens_),
        fixed_seed_(other.fixed_seed_),
        cur_deal_seed_(other.cur_deal_seed_),
        crn_group_size_(other.crn_group_size_),
        crn_sp_env_count_(other.crn_sp_env_count_),
        env_id_(other.env_id_),
        deck_order_critic_(other.deck_order_critic_),
        deck_order_top_k_(other.deck_order_top_k_),
        choose_turn_order_(other.choose_turn_order_),
        pending_turn_choice_(other.pending_turn_choice_),
        coin_winner_seat_(other.coin_winner_seat_),
        duel_swapped_(other.duel_swapped_),
        seat_deck_name_{std::move(other.seat_deck_name_[0]), std::move(other.seat_deck_name_[1])},
        turn_summon_count_{other.turn_summon_count_[0], other.turn_summon_count_[1]},
        turn_spsummon_count_{other.turn_spsummon_count_[0], other.turn_spsummon_count_[1]},
        toggle_domain_rand_(other.toggle_domain_rand_),
        enable_toggle_control_(other.enable_toggle_control_),
        toggle_mode_{other.toggle_mode_[0], other.toggle_mode_[1]},
        toggle_flash_mask_{other.toggle_flash_mask_[0], other.toggle_flash_mask_[1]},
        toggle_flash_count_{other.toggle_flash_count_[0], other.toggle_flash_count_[1]},
        toggle_hide_rem_{other.toggle_hide_rem_[0], other.toggle_hide_rem_[1]},
        toggle_hide_under5_{other.toggle_hide_under5_[0], other.toggle_hide_under5_[1]},
        toggle_hide_phase_{other.toggle_hide_phase_[0], other.toggle_hide_phase_[1]},
        field_disabled_mask_(other.field_disabled_mask_),
        last_chosen_act_{other.last_chosen_act_[0], other.last_chosen_act_[1]},
        last_chosen_cid_{other.last_chosen_cid_[0], other.last_chosen_cid_[1]},
        lp_{other.lp_[0], other.lp_[1]},
        tp_(other.tp_),
        current_phase_(other.current_phase_),
        turn_count_(other.turn_count_),
        msg_(other.msg_),
        legal_actions_(std::move(other.legal_actions_)),
        action_remap_(std::move(other.action_remap_)),
        pc_(std::move(other.pc_)),
        to_play_(other.to_play_),
        callback_(std::move(other.callback_)),
        dp_(other.dp_),
        dl_(other.dl_),
        qdp_(other.qdp_),
        chaining_player_(other.chaining_player_),
        n_history_actions_(other.n_history_actions_),
        public_event_history_(other.public_event_history_),
        history_actions_1_(std::move(other.history_actions_1_)),
        history_actions_2_(std::move(other.history_actions_2_)),
        public_history_(std::move(other.public_history_)),
        ha_p_1_(other.ha_p_1_),
        ha_p_2_(other.ha_p_2_),
        pub_ha_p_(other.pub_ha_p_),
        revealed_to_{std::move(other.revealed_to_[0]), std::move(other.revealed_to_[1])},
        ms_idx_(other.ms_idx_),
        ms_mode_(other.ms_mode_),
        ms_min_(other.ms_min_),
        ms_max_(other.ms_max_),
        ms_must_(other.ms_must_),
        ms_cancelable_(other.ms_cancelable_),
        ms_specs_(std::move(other.ms_specs_)),
        ms_combs_(std::move(other.ms_combs_)),
        ms_spec2idx_(std::move(other.ms_spec2idx_)),
        ms_r_idxs_(std::move(other.ms_r_idxs_)),
        record_(other.record_),
        fp_(other.fp_),
        is_recording(other.is_recording),
        n_counters_(other.n_counters_),
        gen_(other.gen_),
        duel_gen_(other.duel_gen_),
        ret_reward_(other.ret_reward_),
        ret_win_reason_(other.ret_win_reason_) {
    std::memcpy(data_, other.data_, sizeof(data_));
    std::memcpy(query_buf_, other.query_buf_, sizeof(query_buf_));
    std::memcpy(resp_buf_, other.resp_buf_, sizeof(resp_buf_));
    other.pduel_ = 0;
    other.duel_started_ = false;
    other.done_ = true;
    other.fp_ = nullptr;
    other.is_recording = false;
    other.callback_ = nullptr;
  }

  void release_duel() {
    if (is_recording && fp_ != nullptr) {
      fclose(fp_);
      fp_ = nullptr;
      is_recording = false;
    }
    if (duel_started_ && pduel_ != 0) {
      YGO_EndDuel(pduel_);
      pduel_ = 0;
      duel_started_ = false;
    }
    done_ = true;
    legal_actions_.clear();
    action_remap_.clear();
  }

  ~YGOProEnvImpl() {
    release_duel();
  }

  struct PublicStateInfo {
    std::string my_deck_name;
    int my_deck_id = 0;
    std::vector<uint32_t> my_hand_codes;
    std::vector<uint32_t> my_public_codes;
    std::vector<uint32_t> opp_public_codes;
    int opp_hand_hidden_count = 0;
    int opp_set_st_count = 0;
    int opp_set_mzone_count = 0;
    int opp_extra_hidden_count = 0;
    int opp_deck_count = 0;
    int turn = 0;
    int phase = 0;
    int to_play = 0;
    int first_seat = -1;
    int coin_winner = 0;
    long step_count = 0;
    bool can_replace_set_st = false;
  };

  inline int live_lp(PlayerId p) const {
    if (p < 2 && duel_started_ && pduel_ != 0) {
      const duel *pd = reinterpret_cast<const duel *>(pduel_);
      if (pd && pd->game_field) return pd->game_field->player[p].lp;
    }
    return (p < 2) ? lp_[p] : 0;
  }

  inline uint64_t make_dedup_key(CardCode code, uint8_t ctrl, uint8_t loc,
                                 uint8_t seq, uint8_t pos) const {
    ::card *pc = find_ocg_card(ctrl, loc, seq, -1);
    uint64_t flags = 0;
    if (pc) {
      if ((loc == LOCATION_GRAVE || loc == LOCATION_REMOVED) &&
          pc->get_status(STATUS_PROC_COMPLETE)) {
        flags |= 1ULL;
      }
      if (loc == LOCATION_REMOVED && pc_.temp_banished_cards.count(pc)) {
        flags |= 2ULL;
      }
      if (loc == LOCATION_HAND && ctrl < 2 &&
          (is_revealed_to(static_cast<PlayerId>(1 - ctrl), pc) ||
           (pc->current.position & POS_FACEUP))) {
        flags |= 4ULL;
      }
    }
    return (flags << 56) | (static_cast<uint64_t>(code) << 24) |
           (static_cast<uint64_t>(ctrl) << 16) |
           (static_cast<uint64_t>(loc) << 8) |
           static_cast<uint64_t>(pos);
  }

  inline ::card* find_ocg_card(PlayerId ctrl, uint8_t loc, uint8_t seq, int overlay_seq = -1) const {
    if (ctrl >= 2 || pduel_ == 0) return nullptr;
    if (loc & LOCATION_OVERLAY) {
      if (overlay_seq < 0) return nullptr;
      ::card *xyz = find_ocg_card(ctrl, static_cast<uint8_t>(loc & 0x7fu), seq, -1);
      if (xyz && static_cast<size_t>(overlay_seq) < xyz->xyz_materials.size()) {
        return xyz->xyz_materials[static_cast<size_t>(overlay_seq)];
      }
      return nullptr;
    }
    const duel *pd = reinterpret_cast<const duel *>(pduel_);
    const card_vector &vec = get_ocg_location_vec(pd, ctrl, loc);
    if (loc == LOCATION_MZONE || loc == LOCATION_SZONE) {
      if (seq < vec.size() && vec[seq] != nullptr) return vec[seq];
      for (::card *pc : vec) {
        if (pc && pc->current.sequence == seq) return pc;
      }
      return nullptr;
    }
    if (seq < vec.size()) return vec[seq];
    return nullptr;
  }

  inline bool is_revealed_to(PlayerId viewer, const ::card* pcard) const {
    if (viewer >= 2 || pcard == nullptr) return false;
    auto it = revealed_to_[viewer].find(pcard);
    if (it == revealed_to_[viewer].end()) return false;
    return it->second == pcard->current.location;
  }

  // ocgcore's card::get_select_sequence() masks selecting player's own LOCATION_DECK sequence
  // as a synthetic 0,1,2,... counter (anti-cheat in ygopro-core >=2023). Resolve back to the
  // physical card's current.sequence so spec_infos / actions_.cid_ / spec_index_ match the real
  // candidate card instead of random bottom-of-deck cards. Zero deck-order leak to Actor:
  // deck f_seq is masked to 0 and spec_index_ is strictly a gather index into f_cards.
  inline uint8_t resolve_select_deck_seq(
      int which, int idx, PlayerId player,
      uint8_t ctrl, uint8_t loc, uint8_t msg_seq, uint32_t expected_code = 0) const {
    if (loc != LOCATION_DECK || ctrl != player || pduel_ == 0 || idx < 0) return msg_seq;
    const duel *pd = reinterpret_cast<const duel *>(pduel_);
    const field *gf = pd ? pd->game_field : nullptr;
    if (!gf) return msg_seq;
    const card_vector &vec = (which == 0) ? gf->core.select_cards
                           : (which == 1) ? gf->core.unselect_cards
                                          : gf->core.must_select_cards;
    if (static_cast<size_t>(idx) < vec.size()) {
      const ::card *pc = vec[static_cast<size_t>(idx)];
      if (pc && pc->current.location == LOCATION_DECK && pc->current.controler == ctrl &&
          (expected_code == 0 || pc->data.code == expected_code)) {
        return static_cast<uint8_t>(pc->current.sequence);
      }
    }
    return msg_seq;
  }

  inline void erase_revealed_card(const ::card* pcard) {
    if (pcard == nullptr) return;
    revealed_to_[0].erase(pcard);
    revealed_to_[1].erase(pcard);
  }

  inline void clear_revealed_loc(PlayerId ctrl, uint8_t loc) {
    for (int v = 0; v < 2; ++v) {
      for (auto it = revealed_to_[v].begin(); it != revealed_to_[v].end(); ) {
        const ::card* pc = it->first;
        if (pc == nullptr || (pc->current.controler == ctrl && it->second == loc)) {
          it = revealed_to_[v].erase(it);
        } else {
          ++it;
        }
      }
    }
  }

  inline void clear_revealed_loc_all(uint8_t loc) {
    for (int v = 0; v < 2; ++v) {
      for (auto it = revealed_to_[v].begin(); it != revealed_to_[v].end(); ) {
        const ::card* pc = it->first;
        if (pc == nullptr || it->second == loc) {
          it = revealed_to_[v].erase(it);
        } else {
          ++it;
        }
      }
    }
  }

  bool truncated() const { return truncated_; }

  void set_deck_and_seed(const std::string &deck1, const std::string &deck2,
                         int fixed_seed) {
    deck1_ = deck1;
    deck2_ = deck2;
    fixed_seed_ = fixed_seed;
  }

  int map_action_index(int idx) const {
    if (pending_turn_choice_) {
      return (idx == 1) ? 1 : 0;
    }
    return (!action_remap_.empty() && idx >= 0 &&
            idx < static_cast<int>(action_remap_.size()))
               ? action_remap_[idx]
               : idx;
  }

  int num_legal_actions() const { return pending_turn_choice_ ? 2 : static_cast<int>(legal_actions_.size()); }
  PlayerId current_to_play() const {
    return pending_turn_choice_ ? static_cast<PlayerId>(coin_winner_seat_)
                                : static_cast<PlayerId>(ext_seat(to_play_));
  }
  int current_turn() const { return turn_count_; }
  int current_winner() const {
    if (!done_) return -1;
    if (winner_ == 0 || winner_ == 1) return ext_seat(winner_);
    return static_cast<int>(winner_);
  }
  const EnvSpec<YGOProEnvFns> &spec() const { return spec_; }

  void copy_player_history_from(const YGOProEnvImpl &src, int seat) {
    if (public_event_history_) {
      std::memcpy(public_history_.Data(), src.public_history_.Data(),
                  public_history_.size * public_history_.element_size);
      pub_ha_p_ = src.pub_ha_p_;
    }
    int dp = duel_player(seat);
    if (dp == 0) {
      std::memcpy(history_actions_1_.Data(), src.history_actions_1_.Data(),
                  history_actions_1_.size * history_actions_1_.element_size);
      ha_p_1_ = src.ha_p_1_;
    } else {
      std::memcpy(history_actions_2_.Data(), src.history_actions_2_.Data(),
                  history_actions_2_.size * history_actions_2_.element_size);
      ha_p_2_ = src.ha_p_2_;
    }
    if (dp == 0 || dp == 1) {
      toggle_flash_mask_[dp] = src.toggle_flash_mask_[dp];
      toggle_flash_count_[dp] = src.toggle_flash_count_[dp];
      toggle_hide_rem_[dp] = src.toggle_hide_rem_[dp];
      toggle_hide_under5_[dp] = src.toggle_hide_under5_[dp];
      toggle_hide_phase_[dp] = src.toggle_hide_phase_[dp];
      last_chosen_act_[dp] = src.last_chosen_act_[dp];
      last_chosen_cid_[dp] = src.last_chosen_cid_[dp];
    }
    field_disabled_mask_ = src.field_disabled_mask_;
  }

  void zero_player_history(int player) {
    if (player == 0) {
      history_actions_1_.Zero();
      ha_p_1_ = 0;
    } else {
      history_actions_2_.Zero();
      ha_p_2_ = 0;
    }
  }

  PublicStateInfo get_public_state(int my_seat) {
    PublicStateInfo ps;
    PlayerId my_side = static_cast<PlayerId>(duel_player(my_seat));
    int opp = 1 - my_side;
    ps.my_deck_name = pending_turn_choice_ ? seat_deck_name_[my_seat] : deck_name_[my_side];
    auto it = deck_names_ids_.find(ps.my_deck_name);
    ps.my_deck_id = (it != deck_names_ids_.end()) ? it->second : 0;
    ps.turn = turn_count_;
    ps.phase = (current_phase_ == 0) ? 0 : phase_to_id(current_phase_);
    ps.to_play = static_cast<int>(current_to_play());
    ps.first_seat = pending_turn_choice_ ? -1 : ext_seat(0);
    ps.coin_winner = coin_winner_seat_;
    ps.step_count = step_count_;
    ps.can_replace_set_st =
        !pending_turn_choice_ &&
        (msg_ == MSG_SELECT_IDLECMD || msg_ == MSG_SELECT_BATTLECMD ||
         msg_ == MSG_SELECT_CHAIN || msg_ == MSG_SELECT_EFFECTYN);

    if (pending_turn_choice_ || !duel_started_ || pduel_ == 0) {
      return ps;
    }

    for (const auto &c : get_cards_in_location(my_side, LOCATION_HAND)) {
      ps.my_hand_codes.push_back(c.code_);
    }
    for (uint8_t loc :
         {LOCATION_MZONE, LOCATION_SZONE, LOCATION_GRAVE, LOCATION_REMOVED}) {
      for (const auto &c : get_cards_in_location(my_side, loc)) {
        ps.my_public_codes.push_back(c.code_);
      }
    }

    // Strict oppo_info=False public extraction ONLY:
    const duel *pd = reinterpret_cast<const duel *>(pduel_);
    ps.opp_deck_count = static_cast<int>(pd->game_field->player[opp].list_main.size());
    for (const ::card *pcard : pd->game_field->player[opp].list_hand) {
      if (!pcard) continue;
      bool is_rev = (pcard->current.position & POS_FACEUP) || is_revealed_to(my_side, pcard);
      if (is_rev) {
        ps.opp_public_codes.push_back(pcard->data.code);
      } else {
        ps.opp_hand_hidden_count++;
      }
    }
    for (const ::card *pcard : pd->game_field->player[opp].list_mzone) {
      if (!pcard) continue;
      for (const ::card *xcard : pcard->xyz_materials) {
        if (xcard) ps.opp_public_codes.push_back(xcard->data.code);
      }
      if (!(pcard->current.position & POS_FACEDOWN) || is_revealed_to(my_side, pcard)) {
        ps.opp_public_codes.push_back(pcard->data.code);
      } else {
        ps.opp_set_mzone_count++;
      }
    }
    for (const ::card *pcard : pd->game_field->player[opp].list_szone) {
      if (!pcard) continue;
      for (const ::card *xcard : pcard->xyz_materials) {
        if (xcard) ps.opp_public_codes.push_back(xcard->data.code);
      }
      if (!(pcard->current.position & POS_FACEDOWN) || is_revealed_to(my_side, pcard)) {
        ps.opp_public_codes.push_back(pcard->data.code);
      } else if (pcard->current.sequence < 5) {
        ps.opp_set_st_count++;
      }
    }
    for (const ::card *pcard : pd->game_field->player[opp].list_grave) {
      if (pcard && !(pcard->current.position & POS_FACEDOWN)) {
        ps.opp_public_codes.push_back(pcard->data.code);
      }
    }
    for (const ::card *pcard : pd->game_field->player[opp].list_remove) {
      if (pcard && !(pcard->current.position & POS_FACEDOWN)) {
        ps.opp_public_codes.push_back(pcard->data.code);
      }
    }
    for (const ::card *pcard : pd->game_field->player[opp].list_extra) {
      if (!pcard) continue;
      if (!(pcard->current.position & POS_FACEDOWN) || is_revealed_to(my_side, pcard)) {
        ps.opp_public_codes.push_back(pcard->data.code);
      } else {
        ps.opp_extra_hidden_count++;
      }
    }
    return ps;
  }

  bool determinize_hidden_zones(
      int my_seat, const std::vector<CardCode> &opp_hand_codes,
      const std::vector<CardCode> &opp_set_st_codes,
      const std::vector<CardCode> &opp_deck_codes, uint32_t rng_seed,
      const std::vector<CardCode> &opp_set_mzone_codes = {},
      const std::vector<CardCode> &opp_extra_codes = {}) {
    int my_side = duel_player(my_seat);
    if (pending_turn_choice_ || !duel_started_ || done_ || pduel_ == 0 || to_play_ != my_side) {
      return false;
    }
    duel *pd = reinterpret_cast<duel *>(pduel_);
    field *gf = pd->game_field;
    if (!gf) {
      return false;
    }
    int opp = 1 - my_side;

    // A. Reset PRNG deterministically
    pd->random.seed(rng_seed);
    gen_ = std::mt19937(rng_seed);

    // Track cached specs whose physical sequence may shift when my_deck / opp_hand / opp_extra are rewritten
    struct SavedSpecRef {
      std::string old_spec;
      ::card *pc;
      uint8_t orig_ctrl;
      uint8_t orig_loc;
      uint8_t orig_pos;
      bool opp_rel;
    };
    std::vector<SavedSpecRef> saved_specs;
    auto track_spec = [&](const std::string &sp) {
      if (sp.empty()) return;
      uint32_t skey = parse_spec_key(sp);
      if (skey == kInvalidSpecKey) return;
      bool opp_rel = ((skey >> 24) & 0xffu) != 0;
      uint8_t loc = static_cast<uint8_t>((skey >> 16) & 0xffu);
      uint8_t seq = static_cast<uint8_t>((skey >> 8) & 0xffu);
      uint8_t pos = static_cast<uint8_t>(skey & 0xffu);
      PlayerId ctrl = static_cast<PlayerId>(opp_rel ? opp : my_side);
      bool may_shift = (!opp_rel && loc == LOCATION_DECK) ||
                       (opp_rel && (loc == LOCATION_HAND || loc == LOCATION_EXTRA));
      if (!may_shift) return;
      ::card *pc = find_ocg_card(ctrl, loc, seq, -1);
      if (pc) {
        saved_specs.push_back({sp, pc, static_cast<uint8_t>(ctrl), loc, pos, opp_rel});
      }
    };
    for (const auto &la : legal_actions_) track_spec(la.spec_);
    for (const auto &sp : ms_specs_) track_spec(sp);

    // B. Canonical sort + shuffle of own remaining deck (independent of hidden initial deck order)
    auto &my_deck = gf->player[my_side].list_main;
    std::stable_sort(my_deck.begin(), my_deck.end(),
                     [](const card *a, const card *b) {
                       return a->data.code < b->data.code;
                     });
    std::mt19937 deck_rng(rng_seed ^ 0x9e3779b9u);
    std::shuffle(my_deck.begin(), my_deck.end(), deck_rng);
    gf->reset_sequence(my_side, LOCATION_DECK);
    gf->core.shuffle_deck_check[my_side] = FALSE;

    // C. Protect ALL cards referenced by active/pending chains, delayed effects, processor units, or prompts.
    //    Validate every pointer against pd->cards / pd->effects / pd->groups / pd->sgroups before dereferencing
    //    because ocgcore type-puns card* into group* / effect* slots in processor_unit and tevent!
    std::unordered_set<card *> protected_cards;
    auto protect_card = [&](card *pc) {
      if (pc && pd->cards.find(pc) != pd->cards.end()) {
        protected_cards.insert(pc);
      }
    };
    auto protect_effect = [&](effect *pe) {
      if (!pe) return;
      if (pd->effects.find(pe) != pd->effects.end()) {
        protect_card(pe->get_handler());
        protect_card(pe->get_owner());
      } else if (pd->cards.find(reinterpret_cast<card *>(pe)) != pd->cards.end()) {
        protected_cards.insert(reinterpret_cast<card *>(pe));
      }
    };
    auto protect_group = [&](group *pg) {
      if (!pg) return;
      if (pd->groups.find(pg) != pd->groups.end() || pd->sgroups.find(pg) != pd->sgroups.end()) {
        for (card *pc : pg->container) {
          protect_card(pc);
        }
      } else if (pd->cards.find(reinterpret_cast<card *>(pg)) != pd->cards.end()) {
        protected_cards.insert(reinterpret_cast<card *>(pg));
      }
    };
    auto protect_chains = [&](const auto &chain_cont) {
      for (const auto &ch : chain_cont) {
        protect_effect(ch.triggering_effect);
        protect_group(ch.evt.event_cards);
        protect_effect(ch.evt.reason_effect);
      }
    };
    auto protect_events = [&](const auto &ev_cont) {
      for (const auto &ev : ev_cont) {
        protect_group(ev.event_cards);
        protect_effect(ev.reason_effect);
      }
    };
    protect_chains(gf->core.current_chain);
    protect_chains(gf->core.select_chains);
    protect_chains(gf->core.ignition_priority_chains);
    protect_chains(gf->core.continuous_chain);
    protect_chains(gf->core.solving_continuous);
    protect_chains(gf->core.sub_solving_continuous);
    protect_chains(gf->core.delayed_continuous_tp);
    protect_chains(gf->core.delayed_continuous_ntp);
    protect_chains(gf->core.desrep_chain);
    protect_chains(gf->core.new_fchain);
    protect_chains(gf->core.new_fchain_s);
    protect_chains(gf->core.new_ochain);
    protect_chains(gf->core.new_ochain_s);
    protect_chains(gf->core.new_fchain_b);
    protect_chains(gf->core.new_ochain_b);
    protect_chains(gf->core.new_ochain_h);
    protect_chains(gf->core.new_chains);
    for (const auto &kv : gf->core.quick_f_chain) {
      protect_effect(kv.first);
      protect_effect(kv.second.triggering_effect);
    }
    for (const auto &kv : gf->core.delayed_quick) {
      protect_effect(kv.first);
      protect_group(kv.second.event_cards);
      protect_effect(kv.second.reason_effect);
    }
    for (const auto &kv : gf->core.delayed_quick_tmp) {
      protect_effect(kv.first);
      protect_group(kv.second.event_cards);
      protect_effect(kv.second.reason_effect);
    }
    protect_events(gf->core.point_event);
    protect_events(gf->core.instant_event);
    protect_events(gf->core.queue_event);
    protect_events(gf->core.delayed_activate_event);
    protect_events(gf->core.full_event);
    protect_events(gf->core.single_event);
    protect_events(gf->core.solving_event);
    protect_events(gf->core.sub_solving_event);
    for (const auto &u : gf->core.units) {
      protect_effect(u.peffect);
      protect_group(u.ptarget);
    }
    for (const auto &u : gf->core.subunits) {
      protect_effect(u.peffect);
      protect_group(u.ptarget);
    }
    for (card *pc : gf->core.select_cards) protect_card(pc);
    for (card *pc : gf->core.unselect_cards) protect_card(pc);
    for (card *pc : gf->core.must_select_cards) protect_card(pc);
    for (const auto &ref : saved_specs) protect_card(ref.pc);

    // D. Replace unrevealed opp LOCATION_HAND (preserve pointer-keyed revealed_to_[my_side])
    std::vector<card *> rem_hand;
    uint8_t orig_hand_pos = POS_FACEDOWN;
    for (card *c : gf->player[opp].list_hand) {
      if (!c) continue;
      bool prot = (protected_cards.find(c) != protected_cards.end()) ||
                  (c->current.position & POS_FACEUP) || is_revealed_to(my_side, c);
      if (!prot) {
        orig_hand_pos = c->current.position;
        rem_hand.push_back(c);
      }
    }
    if (!rem_hand.empty() && !opp_hand_codes.empty()) {
      for (card *c : rem_hand) {
        erase_revealed_card(c);
        c->enable_field_effect(false);
        gf->remove_card(c);
      }
      for (size_t i = 0; i < rem_hand.size(); ++i) {
        CardCode code = opp_hand_codes[i % opp_hand_codes.size()];
        if (code == 0) continue;
        card *nc = pd->new_card(code);
        if (!nc) continue;
        nc->owner = opp;
        gf->add_card(opp, nc, LOCATION_HAND, 0);
        nc->current.position = orig_hand_pos;
        nc->enable_field_effect(true);
      }
      gf->reset_sequence(opp, LOCATION_HAND);
      gf->core.shuffle_hand_check[opp] = FALSE;
    }

    // E. Replace unrevealed facedown opp LOCATION_SZONE (only at safe top-level prompts)
    bool safe_st_msg =
        (msg_ == MSG_SELECT_IDLECMD || msg_ == MSG_SELECT_BATTLECMD ||
         msg_ == MSG_SELECT_CHAIN || msg_ == MSG_SELECT_EFFECTYN);
    if (safe_st_msg && !opp_set_st_codes.empty()) {
      size_t st_idx = 0;
      for (int seq = 0; seq < 5 && seq < static_cast<int>(gf->player[opp].list_szone.size()); ++seq) {
        card *c = gf->player[opp].list_szone[seq];
        if (!c || !(c->current.position & POS_FACEDOWN)) continue;
        if (protected_cards.find(c) != protected_cards.end()) continue;
        if (is_revealed_to(my_side, c)) continue;
        CardCode code = opp_set_st_codes[(st_idx++) % opp_set_st_codes.size()];
        if (code == 0) continue;
        uint8_t old_pos = c->current.position;
        uint16_t old_turnid = c->turnid;
        uint32_t old_set_turn = c->get_status(STATUS_SET_TURN);
        uint32_t old_proc = c->get_status(STATUS_PROC_COMPLETE);
        erase_revealed_card(c);
        c->enable_field_effect(false);
        gf->remove_card(c);

        card *nc = pd->new_card(code);
        if (!nc) continue;
        nc->owner = opp;
        gf->add_card(opp, nc, LOCATION_SZONE, static_cast<uint8_t>(seq));
        nc->current.position = old_pos;
        nc->turnid = old_turnid;
        nc->set_status(STATUS_SET_TURN, old_set_turn);
        nc->set_status(STATUS_PROC_COMPLETE, old_proc);
      }
    }

    // E2. Replace unrevealed facedown opp LOCATION_MZONE
    if (safe_st_msg && !opp_set_mzone_codes.empty()) {
      size_t mz_idx = 0;
      for (int seq = 0; seq < static_cast<int>(gf->player[opp].list_mzone.size()); ++seq) {
        card *c = gf->player[opp].list_mzone[seq];
        if (!c || !(c->current.position & POS_FACEDOWN)) continue;
        if (!c->xyz_materials.empty()) continue;
        if (protected_cards.find(c) != protected_cards.end()) continue;
        if (is_revealed_to(my_side, c)) continue;
        CardCode code = opp_set_mzone_codes[(mz_idx++) % opp_set_mzone_codes.size()];
        if (code == 0) continue;
        uint8_t old_pos = c->current.position;
        uint16_t old_turnid = c->turnid;
        uint32_t old_set_turn = c->get_status(STATUS_SET_TURN);
        uint32_t old_proc = c->get_status(STATUS_PROC_COMPLETE);
        erase_revealed_card(c);
        c->enable_field_effect(false);
        gf->remove_card(c);

        card *nc = pd->new_card(code);
        if (!nc) continue;
        nc->owner = opp;
        gf->add_card(opp, nc, LOCATION_MZONE, static_cast<uint8_t>(seq));
        nc->current.position = old_pos;
        nc->turnid = old_turnid;
        nc->set_status(STATUS_SET_TURN, old_set_turn);
        nc->set_status(STATUS_PROC_COMPLETE, old_proc);
      }
    }

    // F. Replace opp LOCATION_DECK (guarantee 100% replacement via cycling when non-empty)
    if (!opp_deck_codes.empty()) {
      std::vector<card *> rem_deck;
      rem_deck.reserve(gf->player[opp].list_main.size());
      for (card *c : gf->player[opp].list_main) {
        if (c && protected_cards.find(c) == protected_cards.end()) {
          rem_deck.push_back(c);
        }
      }
      for (card *c : rem_deck) {
        erase_revealed_card(c);
        c->enable_field_effect(false);
        gf->remove_card(c);
      }
      for (size_t i = 0; i < rem_deck.size(); ++i) {
        CardCode code = opp_deck_codes[i % opp_deck_codes.size()];
        if (code == 0) continue;
        card *nc = pd->new_card(code);
        if (!nc) continue;
        nc->owner = opp;
        gf->add_card(opp, nc, LOCATION_DECK, SEQ_DECKTOP);
        nc->current.position = POS_FACEDOWN_DEFENSE;
        nc->enable_field_effect(true);
      }
      gf->reset_sequence(opp, LOCATION_DECK);
      gf->core.shuffle_deck_check[opp] = FALSE;
    }

    // F2. Replace unrevealed facedown opp LOCATION_EXTRA
    if (!opp_extra_codes.empty()) {
      std::vector<card *> rem_extra;
      rem_extra.reserve(gf->player[opp].list_extra.size());
      for (card *c : gf->player[opp].list_extra) {
        if (c && (c->current.position & POS_FACEDOWN) &&
            protected_cards.find(c) == protected_cards.end() &&
            !is_revealed_to(my_side, c)) {
          rem_extra.push_back(c);
        }
      }
      for (card *c : rem_extra) {
        erase_revealed_card(c);
        c->enable_field_effect(false);
        gf->remove_card(c);
      }
      for (size_t i = 0; i < rem_extra.size(); ++i) {
        CardCode code = opp_extra_codes[i % opp_extra_codes.size()];
        if (code == 0) continue;
        card *nc = pd->new_card(code);
        if (!nc) continue;
        nc->owner = opp;
        gf->add_card(opp, nc, LOCATION_EXTRA, 0);
        nc->current.position = POS_FACEDOWN_DEFENSE;
        nc->enable_field_effect(true);
      }
      gf->reset_sequence(opp, LOCATION_EXTRA);
    }

    // G. Sync instant effects, remap shifted cached specs, & scrub opponent's private history buffer
    if (!saved_specs.empty()) {
      std::unordered_map<std::string, std::string> spec_remap;
      spec_remap.reserve(saved_specs.size());
      for (const auto &ref : saved_specs) {
        if (ref.pc && ref.pc->current.controler == ref.orig_ctrl &&
            ref.pc->current.location == ref.orig_loc) {
          std::string ns = ls_to_spec(ref.orig_loc, ref.pc->current.sequence, ref.orig_pos, ref.opp_rel);
          if (ns != ref.old_spec) {
            spec_remap[ref.old_spec] = std::move(ns);
          }
        }
      }
      if (!spec_remap.empty()) {
        for (auto &la : legal_actions_) {
          auto it = spec_remap.find(la.spec_);
          if (it != spec_remap.end()) {
            la.spec_ = it->second;
            la.spec_index_ = 0;
          }
        }
        for (auto &sp : ms_specs_) {
          auto it = spec_remap.find(sp);
          if (it != spec_remap.end()) {
            sp = it->second;
          }
        }
        if (!ms_spec2idx_.empty()) {
          ankerl::unordered_dense::map<std::string, int> new_map;
          new_map.reserve(ms_spec2idx_.size());
          for (const auto &[k, v] : ms_spec2idx_) {
            auto it = spec_remap.find(k);
            new_map.emplace(it != spec_remap.end() ? it->second : k, v);
          }
          ms_spec2idx_ = std::move(new_map);
        }
      }
    }
    gf->adjust_instant();
    zero_player_history(opp);
    return true;
  }

  int max_options() const { return spec_.config["max_options"_]; }

  int max_cards() const { return spec_.config["max_cards"_]; }

  bool done() const { return done_; }

  bool random_mode() const { return play_modes_.size() > 1; }

  bool self_play() const {
    return std::find(play_modes_.begin(), play_modes_.end(), kSelfPlay) !=
           play_modes_.end();
  }

  void update_time_stat(const clock_t& start, uint64_t time_count, double& time_stat) {
    double seconds = static_cast<double>(clock() - start) / CLOCKS_PER_SEC;
    time_stat = time_stat * (static_cast<double>(time_count) /
      (time_count + 1)) + seconds / (time_count + 1);
  }

  // void update_time_stat(const std::string& deck, double seconds) {
  //   uint64_t& time_count = deck_time_count_[deck];
  //   double& time_stat = deck_time_[deck];
  //   time_stat = time_stat * (static_cast<double>(time_count) /
  //     (time_count + 1)) + seconds / (time_count + 1);
  //   time_count++;
  // }

  inline std::string resolve_deck_name(const std::string &spec_name, std::mt19937 &gen) const {
    if (spec_name == "random") {
      if (has_deck_weights_.load(std::memory_order_acquire)) {
        std::vector<double> cdf;
        {
          std::lock_guard<std::mutex> lk(deck_weights_mutex_);
          cdf = deck_sampling_cdf_;
        }
        if (cdf.size() == deck_names_.size() && !cdf.empty()) {
          std::uniform_real_distribution<double> u01(0.0, 1.0);
          double r = u01(gen);
          auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
          size_t idx = static_cast<size_t>(std::distance(cdf.begin(), it));
          if (idx >= deck_names_.size()) idx = deck_names_.size() - 1;
          return deck_names_[idx];
        }
      }
      std::uniform_int_distribution<uint64_t> dist_int(0, deck_names_.size() - 1);
      return deck_names_[dist_int(gen)];
    }
    return spec_name;
  }

  MDuel new_duel_resolved(uint32_t seed, const std::string &dname0, const std::string &dname1) {
    auto pduel = YGO_CreateDuel(seed);
    MDuel mduel{pduel, seed};

    for (PlayerId i = 0; i < 2; i++) {
      YGO_SetPlayerInfo(pduel, i, init_lp_, startcount_, drawcount_);
      const std::string &dn = (i == 0) ? dname0 : dname1;
      auto [main_deck, extra_deck, deck_name] = load_deck_named(pduel, i, dn, duel_gen_);
      if (i == 0) {
        mduel.main_deck0 = main_deck;
        mduel.extra_deck0 = extra_deck;
        mduel.deck_name0 = deck_name;
      } else {
        mduel.main_deck1 = main_deck;
        mduel.extra_deck1 = extra_deck;
        mduel.deck_name1 = deck_name;
      }
    }
    YGO_StartDuel(pduel, duel_options_);
    return mduel;
  }

  MDuel new_duel(uint32_t seed) {
    auto pduel = YGO_CreateDuel(seed);
    MDuel mduel{pduel, seed};

    for (PlayerId i = 0; i < 2; i++) {
      YGO_SetPlayerInfo(pduel, i, init_lp_, startcount_, drawcount_);
      const std::string &spec_name = (i == 0) ? deck1_ : deck2_;
      std::string dn = resolve_deck_name(spec_name, duel_gen_);
      auto [main_deck, extra_deck, deck_name] = load_deck_named(pduel, i, dn, duel_gen_);
      if (i == 0) {
        mduel.main_deck0 = main_deck;
        mduel.extra_deck0 = extra_deck;
        mduel.deck_name0 = deck_name;
      } else {
        mduel.main_deck1 = main_deck;
        mduel.extra_deck1 = extra_deck;
        mduel.deck_name1 = deck_name;
      }
    }
    YGO_StartDuel(pduel, duel_options_);
    return mduel;
  }

  void init_duel_players_and_replay(const MDuel &mduel) {
    auto duel_seed = mduel.seed;
    pduel_ = mduel.pduel;

    deck_name_[0] = mduel.deck_name0;
    deck_name_[1] = mduel.deck_name1;
    main_deck0_ = mduel.main_deck0;
    extra_deck0_ = mduel.extra_deck0;
    main_deck1_ = mduel.main_deck1;
    extra_deck1_ = mduel.extra_deck1;

    for (PlayerId i = 0; i < 2; i++) {
      std::string nickname = i == 0 ? "Alice" : "Bob";
      int ext_i = ext_seat(i);
      if (ext_i == ai_player_) {
        nickname = "Agent";
      }
      nickname_[i] = nickname;
      if ((play_mode_ == kHuman) && (ext_i != ai_player_)) {
        players_[i] = std::make_unique<HumanPlayer>(nickname, init_lp_, i, verbose_);
      } else if (play_mode_ == kRandomBot) {
        players_[i] = std::make_unique<RandomAI>(max_options(), dist_int_(gen_), nickname, init_lp_, i, verbose_);
      } else {
        players_[i] = std::make_unique<GreedyAI>(nickname, init_lp_, i, verbose_);
      }
      lp_[i] = players_[i]->init_lp_;
    }

    if (record_) {
      if (is_recording && fp_ != nullptr) {
        fclose(fp_);
      }
      auto time_str = time_now();
      auto seed_ = duel_seed % 10000;
      std::string fname;
      while (true) {
        fname = fmt::format("./replay/a{} {:04d}.yrp", time_str, seed_);
        if (std::filesystem::exists(fname)) {
          seed_ = (seed_ + 1) % 10000;
        } else {
          break;
        }
      }
      fp_ = fopen(fname.c_str(), "wb");
      if (!fp_) {
        throw std::runtime_error("Failed to open file for replay: " + fname);
      }

      is_recording = true;

      ReplayHeader rh;
      rh.id = 0x31707279;
      rh.version = 0x00001360;
      rh.flag = REPLAY_UNIFORM;
      rh.seed = duel_seed;
      rh.start_time = (unsigned int)time(nullptr);
      fwrite(&rh, sizeof(rh), 1, fp_);

      for (PlayerId i = 0; i < 2; i++) {
        uint16_t name[20];
        memset(name, 0, 40);
        std::string name_str = fmt::format("{} {}", nickname_[i], deck_name_[i]);
        if (name_str.size() > 20) {
          name_str = name_str.substr(0, 20);
        }
        fmt::println("name: {}", name_str);
        str_to_uint16(name_str.c_str(), name);
        fwrite(name, 40, 1, fp_);
      }

      ReplayWriteInt32(init_lp_);
      ReplayWriteInt32(startcount_);
      ReplayWriteInt32(drawcount_);
      ReplayWriteInt32(duel_options_);

      for (PlayerId i = 0; i < 2; i++) {
        auto &main_deck = i == 0 ? main_deck0_ : main_deck1_;
        auto &extra_deck = i == 0 ? extra_deck0_ : extra_deck1_;
        ReplayWriteInt32(main_deck.size());
        for (auto code : main_deck) {
          ReplayWriteInt32(code);
        }
        ReplayWriteInt32(extra_deck.size());
        for (int j = int(extra_deck.size()) - 1; j >= 0; --j) {
          ReplayWriteInt32(extra_deck[j]);
        }
      }
    }

    duel_started_ = true;
    eng_flag_ = 0;
    winner_ = 255;
    win_reason_ = 255;
    turn_summon_count_[0] = turn_summon_count_[1] = 0;
    turn_spsummon_count_[0] = turn_spsummon_count_[1] = 0;
    toggle_flash_mask_[0] = toggle_flash_mask_[1] = 0;
    toggle_flash_count_[0] = toggle_flash_count_[1] = 0;
    toggle_hide_rem_[0] = toggle_hide_rem_[1] = 0;
    toggle_hide_under5_[0] = toggle_hide_under5_[1] = 0;
    toggle_hide_phase_[0] = toggle_hide_phase_[1] = 0;
    field_disabled_mask_ = 0;
    last_chosen_act_[0] = last_chosen_act_[1] = ActionAct::None;
    last_chosen_cid_[0] = last_chosen_cid_[1] = 0;
    pc_.reset();

    done_ = false;
    truncated_ = false;
    step_count_ = 0;

    next();
  }

  void reset() {
    g_profile_stats.total_resets.fetch_add(1, std::memory_order_relaxed);
    truncated_ = false;
    revealed_to_[0].clear();
    revealed_to_[1].clear();
    action_remap_.clear();
    legal_actions_.clear();
    const bool crn_eligible = (crn_sp_env_count_ < 0) || (env_id_ >= 0 && env_id_ < crn_sp_env_count_);
    if (fixed_seed_ >= 0) {
      cur_deal_seed_ = fixed_seed_;
      gen_ = std::mt19937(static_cast<uint32_t>(fixed_seed_));
      duel_gen_ = std::mt19937(dist_int_(gen_));
    } else if (crn_group_size_ > 1 && crn_eligible) {
      cur_deal_seed_ = next_grouped_deal_seed(crn_group_size_);
      gen_ = std::mt19937(static_cast<uint32_t>(cur_deal_seed_));
      duel_gen_ = std::mt19937(dist_int_(gen_));
    } else if (crn_eligible && has_plr_seeds_active()) {
      cur_deal_seed_ = next_grouped_deal_seed(1);
      gen_ = std::mt19937(static_cast<uint32_t>(cur_deal_seed_));
      duel_gen_ = std::mt19937(dist_int_(gen_));
    } else {
      cur_deal_seed_ = static_cast<int>((dist_int_(gen_) >> 1) & 0x7fffffffULL);
    }

    if (random_mode()) {
      play_mode_ = play_modes_[dist_int_(gen_) % play_modes_.size()];
    } else {
      play_mode_ = play_modes_[0];
    }

    if (play_mode_ != kSelfPlay) {
      if (player_ == -1) {
        ai_player_ = dist_int_(gen_) % 2;
      } else {
        ai_player_ = player_;
      }
    }

    turn_count_ = 0;
    current_phase_ = 0;
    tp_ = 0;
    msg_ = 0;
    ms_idx_ = -1;
    ms_cancelable_ = false;
    turn_summon_count_[0] = turn_summon_count_[1] = 0;
    turn_spsummon_count_[0] = turn_spsummon_count_[1] = 0;
    toggle_flash_mask_[0] = toggle_flash_mask_[1] = 0;
    toggle_flash_count_[0] = toggle_flash_count_[1] = 0;
    toggle_hide_rem_[0] = toggle_hide_rem_[1] = 0;
    toggle_hide_under5_[0] = toggle_hide_under5_[1] = 0;
    toggle_hide_phase_[0] = toggle_hide_phase_[1] = 0;
    field_disabled_mask_ = 0;
    last_chosen_act_[0] = last_chosen_act_[1] = ActionAct::None;
    last_chosen_cid_[0] = last_chosen_cid_[1] = 0;
    pc_.reset();
    if (toggle_domain_rand_) {
      for (int i = 0; i < 2; ++i) {
        uint64_t r = dist_int_(gen_) % 100ULL;
        toggle_mode_[i] = (r < 65ULL) ? 0 : ((r < 85ULL) ? 1 : 2);
      }
    } else {
      toggle_mode_[0] = 0;
      toggle_mode_[1] = 0;
    }

    history_actions_1_.Zero();
    history_actions_2_.Zero();
    public_history_.Zero();
    ha_p_1_ = 0;
    ha_p_2_ = 0;
    pub_ha_p_ = 0;

    if (is_recording && fp_ != nullptr) {
      fclose(fp_);
      fp_ = nullptr;
      is_recording = false;
    }
    if (duel_started_ && pduel_ != 0) {
      YGO_EndDuel(pduel_);
      pduel_ = 0;
      duel_started_ = false;
    }

    if (!choose_turn_order_) {
      pending_turn_choice_ = false;
      duel_swapped_ = false;
      coin_winner_seat_ = 0;
      MDuel mduel = new_duel(dist_int_(gen_));
      seat_deck_name_[0] = mduel.deck_name0;
      seat_deck_name_[1] = mduel.deck_name1;
      init_duel_players_and_replay(mduel);
      ret_reward_ = 0;
      ret_win_reason_ = 0;
      return;
    }

    seat_deck_name_[0] = resolve_deck_name(deck1_, duel_gen_);
    seat_deck_name_[1] = resolve_deck_name(deck2_, duel_gen_);
    coin_winner_seat_ = static_cast<int>(dist_int_(gen_) % 2);
    if (play_mode_ != kSelfPlay && coin_winner_seat_ != ai_player_) {
      // Bot won coin toss -> automatically goes first (duel player 0)
      duel_swapped_ = (coin_winner_seat_ == 1);
      pending_turn_choice_ = false;
      MDuel mduel = new_duel_resolved(
          dist_int_(gen_), seat_deck_name_[duel_player(0)], seat_deck_name_[duel_player(1)]);
      init_duel_players_and_replay(mduel);
    } else {
      pending_turn_choice_ = true;
      duel_swapped_ = false;
      duel_started_ = false;
      pduel_ = 0;
      eng_flag_ = 0;
      winner_ = 255;
      win_reason_ = 255;
      done_ = false;
      step_count_ = 0;
      lp_[0] = init_lp_;
      lp_[1] = init_lp_;
      to_play_ = static_cast<PlayerId>(coin_winner_seat_);
    }
    ret_reward_ = 0;
    ret_win_reason_ = 0;
  }

  void init_multi_select(
    int min, int max, int must, const std::vector<std::string> &specs,
    int mode = 0, const std::vector<std::vector<int>> &combs = {},
    bool cancelable = false) {
    ms_idx_ = 0;
    ms_mode_ = mode;
    ms_min_ = min;
    ms_max_ = max;
    ms_must_ = must;
    ms_cancelable_ = cancelable;
    ms_specs_ = specs;
    ms_r_idxs_.clear();
    ms_spec2idx_.clear();

    for (int j = 0; j < ms_specs_.size(); ++j) {
      const auto &spec = ms_specs_[j];
      ms_spec2idx_[spec] = j;
    }

    if (ms_mode_ == 0) {
      for (int j = 0; j < ms_specs_.size(); ++j) {
        const auto &spec = ms_specs_[j];
        legal_actions_.push_back(LegalAction::from_spec(spec));
      }
      if (ms_cancelable_) {
        legal_actions_.push_back(LegalAction::cancel());
      }
    } else {
      ms_combs_ = combs;
      _callback_multi_select_2_prepare();
    }
  }

  void handle_multi_select() {
    legal_actions_.clear();
    if (ms_mode_ == 0) {
      for (int j = 0; j < ms_specs_.size(); ++j) {
        if (ms_spec2idx_.find(ms_specs_[j]) != ms_spec2idx_.end()) {
          legal_actions_.push_back(
            LegalAction::from_spec(ms_specs_[j]));
        }
      }
      if (ms_idx_ == ms_max_ - 1) {
        if (ms_idx_ >= ms_min_) {
          legal_actions_.push_back(LegalAction::finish());
        }
        if (ms_cancelable_) {
          legal_actions_.push_back(LegalAction::cancel());
        }
        callback_ = [this](int idx) {
          _callback_multi_select(idx, true);
        };
      } else if (ms_idx_ >= ms_min_) {
        legal_actions_.push_back(LegalAction::finish());
        if (ms_cancelable_) {
          legal_actions_.push_back(LegalAction::cancel());
        }
        callback_ = [this](int idx) {
          _callback_multi_select(idx, false);
        };
      } else {
        if (ms_cancelable_) {
          legal_actions_.push_back(LegalAction::cancel());
        }
        callback_ = [this](int idx) {
          _callback_multi_select(idx, false);
        };
      }
    } else {
      _callback_multi_select_2_prepare();
      callback_ = [this](int idx) {
        _callback_multi_select_2(idx);
      };
    }
  }

  int get_ms_spec_idx(const std::string &spec) const {
    auto it = ms_spec2idx_.find(spec);
    if (it != ms_spec2idx_.end()) {
      return it->second;
    }
    // TODO(2): find the root cause
    // print ms_spec2idx
    show_deck(0);
    show_deck(1);
    show_buffer();
    show_turn();
    fmt::println("MS: idx: {}, mode: {}, min: {}, max: {}, must: {}, specs: {}, combs: {}, r_idx: {}", ms_idx_, ms_mode_, ms_min_, ms_max_, ms_must_, ms_specs_, ms_combs_, ms_r_idxs_);
    fmt::print("ms_spec2idx: ");
    for (const auto &[k, v] : ms_spec2idx_) {
      fmt::print("({}, {}), ", k, v);
    }
    fmt::print("\n");
    return -1;
    // throw std::runtime_error("Spec not found: " + spec);
  }

  void _callback_multi_select_2(int idx) {
    const auto &action = legal_actions_[idx];
    idx = get_ms_spec_idx(action.spec_);
    if (idx == -1) {
      // TODO(2): find the root cause
      std::vector<std::string> specs;
      for (const auto &la : legal_actions_) {
        specs.push_back(la.spec_);
      }
      fmt::println("specs: {}, idx: {}, spec: {}", specs, idx, action.spec_);
      throw std::runtime_error("Spec not found");
    }
    ms_r_idxs_.push_back(idx);
    std::vector<std::vector<int>> combs;
    for (auto &c : ms_combs_) {
      if (c[0] == idx) {
        c.erase(c.begin());
        if (c.empty()) {
          // TODO: maybe finish too early
          _callback_multi_select_2_finish();
          return;
        } else {
          combs.push_back(c);
        }
      }
    }
    ms_idx_++;
    ms_combs_ = combs;
  }

  void _callback_multi_select_2_prepare() {
    std::set<int> comb;
    for (const auto &c : ms_combs_) {
      comb.insert(c[0]);
    }
    for (auto &i : comb) {
      const auto &spec = ms_specs_[i];
      legal_actions_.push_back(LegalAction::from_spec(spec));
    }
  }

  void _callback_multi_select_2_finish() {
    ms_idx_ = -1;
    resp_buf_[0] = ms_r_idxs_.size() + ms_must_;
    for (int i = 0; i < ms_must_; ++i) {
      resp_buf_[i + 1] = 0;
    }
    for (int i = 0; i < ms_r_idxs_.size(); ++i) {
      resp_buf_[i + ms_must_ + 1] = ms_r_idxs_[i];
    }
    YGO_SetResponseb(pduel_, resp_buf_);
  }

  void _callback_multi_select(int idx, bool finish) {
    const auto &action = legal_actions_[idx];
    // fmt::println("Select card: {}, finish: {}", option, finish);
    if (action.act_ == ActionAct::Cancel) {
      ms_idx_ = -1;
      ms_cancelable_ = false;
      YGO_SetResponsei(pduel_, -1);
      return;
    }
    if (action.finish_) {
      finish = true;
    } else {
      idx = get_ms_spec_idx(action.spec_);
      if (idx != -1) {
        ms_r_idxs_.push_back(idx);
      } else {
        // TODO(2): find the root cause
        std::vector<std::string> specs;
        for (const auto &la : legal_actions_) {
          specs.push_back(la.spec_);
        }
        fmt::println("specs: {}, idx: {}, spec: {}", specs, idx, action.spec_);
        ms_idx_ = -1;
        resp_buf_[0] = ms_min_;
        for (int i = 0; i < ms_min_; ++i) {
          resp_buf_[i + 1] = i;
        }
        YGO_SetResponseb(pduel_, resp_buf_);
        return;
      }
    }
    if (finish) {
      ms_idx_ = -1;
      ms_cancelable_ = false;
      resp_buf_[0] = ms_r_idxs_.size();
      for (int i = 0; i < ms_r_idxs_.size(); ++i) {
        resp_buf_[i + 1] = ms_r_idxs_[i];
      }
      YGO_SetResponseb(pduel_, resp_buf_);
    } else {
      ms_idx_++;
      ms_spec2idx_.erase(action.spec_);
    }
  }

  void push_public_event(PlayerId acting_duel_player, const LegalAction& action) {
    if (!public_event_history_) {
      return;
    }
    pub_ha_p_--;
    if (pub_ha_p_ < 0) {
      pub_ha_p_ = n_history_actions_ - 1;
    }
    public_history_[pub_ha_p_].Zero();
    _set_obs_action(public_history_, pub_ha_p_, action);
    public_history_[pub_ha_p_](0) = static_cast<uint8_t>((acting_duel_player < 2) ? (acting_duel_player + 1) : 0);
    public_history_[pub_ha_p_](12) = static_cast<uint8_t>(turn_count_);
    public_history_[pub_ha_p_](13) = static_cast<uint8_t>(phase_to_id(current_phase_));
  }

  bool is_spec_publicly_visible(const LegalAction& act, PlayerId actor) const {
    if (act.act_ == ActionAct::Set || act.act_ == ActionAct::MSet || act.act_ == ActionAct::Cancel) {
      return false;
    }
    if (act.act_ == ActionAct::Summon || act.act_ == ActionAct::SpSummon ||
        act.act_ == ActionAct::Attack || act.act_ == ActionAct::DirectAttack ||
        act.act_ == ActionAct::Activate) {
      return true;
    }
    if (act.spec_.empty() || pduel_ == 0 || actor >= 2) {
      return false;
    }
    uint32_t skey = parse_spec_key(act.spec_);
    if (skey == kInvalidSpecKey) return false;
    bool opp_rel = ((skey >> 24) & 0xffu) != 0;
    uint8_t loc = static_cast<uint8_t>((skey >> 16) & 0xffu);
    uint8_t seq = static_cast<uint8_t>((skey >> 8) & 0xffu);
    PlayerId target_ctrl = opp_rel ? static_cast<PlayerId>(1 - actor) : actor;
    PlayerId opp_of_actor = static_cast<PlayerId>(1 - actor);
    uint8_t base_loc = loc & 0x7f;
    if (loc & LOCATION_OVERLAY) {
      return true;
    }
    const ::card *pc = find_ocg_card(target_ctrl, base_loc, seq);
    if (!pc) return false;
    if (base_loc == LOCATION_MZONE || base_loc == LOCATION_SZONE ||
        base_loc == LOCATION_GRAVE || base_loc == LOCATION_REMOVED ||
        base_loc == LOCATION_EXTRA) {
      return !(pc->current.position & POS_FACEDOWN) || is_revealed_to(opp_of_actor, pc);
    }
    if (base_loc == LOCATION_HAND) {
      return (pc->current.position & POS_FACEUP) || is_revealed_to(opp_of_actor, pc);
    }
    return false;
  }

  void update_history_actions(PlayerId player, const LegalAction& action) {
    if (action.act_ == ActionAct::Cancel) {
      return;
    }
    auto& ha_p = player == 0 ? ha_p_1_ : ha_p_2_;
    auto& history_actions = player == 0 ? history_actions_1_ : history_actions_2_;
    ha_p--;
    if (ha_p < 0) {
      ha_p = n_history_actions_ - 1;
    }
    history_actions[ha_p].Zero();
    _set_obs_action(history_actions, ha_p, action);
    // Spec index not available in history actions
    history_actions[ha_p](0) = 0;
    // history_actions[ha_p](12) = static_cast<uint8_t>(player);
    history_actions[ha_p](12) = static_cast<uint8_t>(turn_count_);
    history_actions[ha_p](13) = static_cast<uint8_t>(phase_to_id(current_phase_));
  }

  void show_deck(const std::vector<CardCode> &deck, const std::string &prefix) const {
    fmt::print("{} deck: [", prefix);
    for (int i = 0; i < deck.size(); i++) {
      fmt::print(" '{}'", c_get_card(deck[i]).name());
    }
    fmt::print(" ]\n");
  }

  void show_turn() const {
    fmt::println("turn: {}, phase: {}, tplayer: {}", turn_count_, phase_to_string(current_phase_), tp_);
  }

  void show_buffer() const {
    fmt::println("msg: {}, dp: {}, dl: {}", msg_to_string(msg_), dp_, dl_);
    for (int i = 0; i < dl_; ++i) {
      fmt::print("{:02x} ", data_[i]);
    }
    fmt::print("\n");
  }

  void show_deck(PlayerId player) const {
    fmt::print("Player {}'s deck: {}\n", player, deck_name_[player]);
    // show_deck(player == 0 ? main_deck0_ : main_deck1_, "Main");
    // show_deck(player == 0 ? extra_deck0_ : extra_deck1_, "Extra");
  }

  void show_history_actions(PlayerId player) const {
    const auto &ha = player == 0 ? history_actions_1_ : history_actions_2_;
    // print card ids of history actions
    for (int i = 0; i < n_history_actions_; ++i) {
      fmt::print("history {}\n", i);
      uint8_t msg_id = uint8_t(ha(i, 3));
      int msg = _msgs[msg_id - 1];
      fmt::print("msg: {},", msg_to_string(msg));
      uint8_t v1 = ha(i, 1);
      uint8_t v2 = ha(i, 2);
      CardId card_id = (static_cast<CardId>(v1) << 8) + static_cast<CardId>(v2);
      fmt::print(" {};", card_id);
      for (int j = 4; j < ha.Shape()[1]; j++) {
        fmt::print(" {}", uint8_t(ha(i, j)));
      }
      fmt::print("\n");
    }
  }

  void step(int idx) {
    step_raw(map_action_index(idx));
  }

  void step_raw(int real_idx) {
    if (done_) {
      return;
    }
    if (pending_turn_choice_) {
      int choice = (real_idx == 1) ? 1 : 0;
      duel_swapped_ = (coin_winner_seat_ == 0) ? (choice == 1) : (choice == 0);
      pending_turn_choice_ = false;
      legal_actions_.clear();
      action_remap_.clear();
      MDuel mduel = new_duel_resolved(
          dist_int_(gen_), seat_deck_name_[duel_player(0)], seat_deck_name_[duel_player(1)]);
      init_duel_players_and_replay(mduel);
      if (!done_) {
        ret_reward_ = 0;
        ret_win_reason_ = 0;
        return;
      }
      // Fall through to compute terminal reward if duel ended immediately
      float reward = 0.0f;
      int reason = 0;
      float base_reward = 1.0f;
      if (winner_ != 0 && winner_ != 1) {
        reward = 0.0f;
      } else if (play_mode_ == kSelfPlay) {
        reward = ext_seat(winner_) == coin_winner_seat_ ? base_reward : -base_reward;
      } else {
        reward = ext_seat(winner_) == ai_player_ ? base_reward : -base_reward;
      }
      if (win_reason_ == 0x01) reason = 1;
      else if (win_reason_ == 0x02) reason = -1;
      ret_reward_ = reward;
      ret_win_reason_ = reason;
      return;
    }
    if (!duel_started_) {
      return;
    }
    if (legal_actions_.empty()) {
      done_ = true;
      return;
    }
    if (real_idx < 0 || real_idx >= static_cast<int>(legal_actions_.size())) {
      real_idx = 0;
    }
    LegalAction act_hist = legal_actions_[real_idx];
    if (act_hist.msg_ == 0) {
      act_hist.msg_ = msg_;
    }
    if (act_hist.cid_ == 0 && !act_hist.spec_.empty()) {
      act_hist.cid_ = spec_to_card_id(act_hist.spec_, to_play_);
    }
    if (public_event_history_ && act_hist.act_ != ActionAct::Cancel) {
      LegalAction pub_act = act_hist;
      if (!is_spec_publicly_visible(pub_act, to_play_)) {
        pub_act.cid_ = 0;
      }
      push_public_event(to_play_, pub_act);
    }
    if (to_play_ < 2) {
      // Clear instantaneous "opp just flashed before this window" bit once observer acts
      toggle_flash_mask_[to_play_] &= static_cast<uint8_t>(~1u);
      if (msg_ != MSG_SELECT_PLACE && msg_ != MSG_SELECT_DISFIELD) {
        if (act_hist.act_ != ActionAct::None) {
          last_chosen_act_[to_play_] = act_hist.act_;
        }
        if (act_hist.cid_ != 0) {
          last_chosen_cid_[to_play_] = act_hist.cid_;
        }
      }
    }
    callback_(real_idx);
    if (ms_idx_ < 0) {
      pc_.last_hint_selectmsg = 0;
      pc_.select_sum_target = 0;
      pc_.selected_cards.clear();
    }
    update_history_actions(to_play_, act_hist);

    PlayerId player = to_play_;

    if (verbose_) {
      show_decision(real_idx);
    }

    if (ms_idx_ != -1) {
      handle_multi_select();
    } else {
      next();
    }

    step_count_++;
    if (!done_ && (step_count_ >= spec_.config["max_steps"_])) {
      _duel_end(2, 0x00);
      truncated_ = true;
      done_ = true;
      legal_actions_.clear();
    }

    float reward = 0;
    int reason = 0;
    if (done_) {
      float base_reward;
      if (greedy_reward_) {
        if (winner_ == 0) {
          if (turn_count_ <= 1) {
            // FTK
            base_reward = 16.0;
          } else if (turn_count_ <= 3) {
            base_reward = 8.0;
          } else if (turn_count_ <= 5) {
            base_reward = 4.0;
          } else if (turn_count_ <= 7) {
            base_reward = 2.0;
          } else {
            base_reward = 0.5 + 1.0 / (turn_count_ - 7);
          }
        } else {
          if (turn_count_ <= 1) {
            base_reward = 8.0;
          } else if (turn_count_ <= 3) {
            base_reward = 4.0;
          } else if (turn_count_ <= 5) {
            base_reward = 2.0;
          } else {
            base_reward = 0.5 + 1.0 / (turn_count_ - 5);
          }
        }
      } else {
        base_reward = 1.0;
      }

      if (winner_ != 0 && winner_ != 1) {
        reward = 0.0f;
      } else if (play_mode_ == kSelfPlay) {
        reward = winner_ == player ? base_reward : -base_reward;
      } else {
        reward = ext_seat(winner_) == ai_player_ ? base_reward : -base_reward;
      }

      if (win_reason_ == 0x01) {
        reason = 1;
      } else if (win_reason_ == 0x02) {
        reason = -1;
      }

      if (record_) {
        if (!is_recording || fp_ == nullptr) {
          throw std::runtime_error("Recording is not started");
        }
        fclose(fp_);
        is_recording = false;
      }
    }


    // update_time_stat(start, step_time_count_, step_time_);
    // step_time_count_++;

    // double step_time = 0;
    // if (done_) {
    //   step_time = step_time_;
    //   step_time_ = 0;
    //   step_time_count_ = 0;
    // }

    // if (done_) {
    //   update_time_stat(deck_name_[0], step_time_);
    //   update_time_stat(deck_name_[1], step_time_);
    //   step_time_ = 0;
    //   step_time_count_ = 0;
    // }
    // if (step_time_count_ % 3000 == 0) {
    //   fmt::println("Step time: {:.3f}", step_time_ * 1000);
    // }
    ret_reward_ = reward;
    ret_win_reason_ = reason;
  }

  using YGOProEnvSpec = EnvSpec<YGOProEnvFns>;
  using State =
      Dict<typename YGOProEnvSpec::StateKeys,
           typename SpecToTArray<typename YGOProEnvSpec::StateSpec::Values>::Type>;

  void _write_turn_choice_state(State &state) {
    state["obs:cards_"_].Zero();
    state["obs:card_ext_"_].Zero();
    state["obs:global_"_].Zero();
    state["obs:dyn_"_].Zero();
    state["obs:actions_"_].Zero();
    state["obs:h_actions_"_].Zero();
    state["obs:mask_"_].Zero();
    state["reward"_] = ret_reward_;
    state["info:to_play"_] = coin_winner_seat_;
    state["info:is_selfplay"_] = int(play_mode_ == kSelfPlay);
    state["info:win_reason"_] = 0;
    state["info:deck"_][0] = deck_names_ids_[seat_deck_name_[0]];
    state["info:deck"_][1] = deck_names_ids_[seat_deck_name_[1]];
    state["info:first_seat"_] = -1;
    state["info:coin_winner"_] = coin_winner_seat_;
    state["info:deal_seed"_] = cur_deal_seed_;
    state["info:num_options"_] = 2;

    const auto &my_main = main_decks_.at(seat_deck_name_[coin_winner_seat_]);
    const auto &my_extra = extra_decks_.at(seat_deck_name_[coin_winner_seat_]);
    const auto &op_main = main_decks_.at(seat_deck_name_[1 - coin_winner_seat_]);
    const auto &op_extra = extra_decks_.at(seat_deck_name_[1 - coin_winner_seat_]);

    auto &f_cards = state["obs:cards_"_];
    auto &mask = state["obs:mask_"_];
    const bool use_mask = spec_.config["oppo_info"_];
    const int max_c = std::max(1, max_cards() * 2 - 1);
    int offset = 0;

    for (size_t i = 0; i < my_main.size() && offset < max_c; ++i) {
      Card c = c_get_card(my_main[i]);
      c.controler_ = static_cast<uint32_t>(coin_winner_seat_);
      c.location_ = LOCATION_DECK;
      c.sequence_ = static_cast<uint32_t>(i);
      c.position_ = POS_FACEDOWN_DEFENSE;
      CardId cid = c_get_card_id(c.code_);
      _set_obs_card_(f_cards, offset, c, false, cid, false);
      if (use_mask) {
        _set_obs_mask_(mask, offset, c, false, cid);
      }
      offset++;
    }
    for (size_t i = 0; i < my_extra.size() && offset < max_c; ++i) {
      Card c = c_get_card(my_extra[i]);
      c.controler_ = static_cast<uint32_t>(coin_winner_seat_);
      c.location_ = LOCATION_EXTRA;
      c.sequence_ = static_cast<uint32_t>(i);
      c.position_ = POS_FACEDOWN_DEFENSE;
      CardId cid = c_get_card_id(c.code_);
      _set_obs_card_(f_cards, offset, c, false, cid, false);
      if (use_mask) {
        _set_obs_mask_(mask, offset, c, false, cid);
      }
      offset++;
    }
    if (use_mask && !skip_oppo_hidden_tokens_) {
      for (size_t i = 0; i < op_main.size() && offset < max_c; ++i) {
        Card c = c_get_card(op_main[i]);
        c.controler_ = static_cast<uint32_t>(1 - coin_winner_seat_);
        c.location_ = LOCATION_DECK;
        c.sequence_ = static_cast<uint32_t>(i);
        c.position_ = POS_FACEDOWN_DEFENSE;
        CardId cid = c_get_card_id(c.code_);
        _set_obs_card_(f_cards, offset, c, false, cid, false);
        // Leave mask(offset, 0..13) == 0 so Actor never observes opponent deck size/cards before turn-order choice
        offset++;
      }
      for (size_t i = 0; i < op_extra.size() && offset < max_c; ++i) {
        Card c = c_get_card(op_extra[i]);
        c.controler_ = static_cast<uint32_t>(1 - coin_winner_seat_);
        c.location_ = LOCATION_EXTRA;
        c.sequence_ = static_cast<uint32_t>(i);
        c.position_ = POS_FACEDOWN_DEFENSE;
        CardId cid = c_get_card_id(c.code_);
        _set_obs_card_(f_cards, offset, c, false, cid, false);
        // Leave mask(offset, 0..13) == 0 so Actor never observes opponent extra deck before turn-order choice
        offset++;
      }
    }

    // Competitive BO1 coin toss: opponent main/extra deck sizes are hidden before turn-order choice (constant 40/15)
    std::vector<int> loc_n_cards = {
        static_cast<int>(my_main.size()), 0, 0, 0, 0, 0, static_cast<int>(my_extra.size()),
        40, 0, 0, 0, 0, 0, 15,
    };
    _set_obs_global(state["obs:global_"_], static_cast<PlayerId>(0), loc_n_cards);
    state["obs:global_"_](6) = 1;
    state["obs:global_"_](7) = 1;

    auto &dyn = state["obs:dyn_"_];
    dyn(11) = 28;
    dyn(15) = 1;
    dyn(20) = 1;

    auto &act = state["obs:actions_"_];
    act(0, 3) = 28;
    act(0, 4) = 1;  // Go First
    act(1, 3) = 28;
    act(1, 4) = 2;  // Go Second
  }

  void WriteState(State &state) {
    if (pending_turn_choice_) {
      action_remap_.clear();
      _write_turn_choice_state(state);
      return;
    }
    float reward = ret_reward_;
    int win_reason = ret_win_reason_;
    int raw_n_options = static_cast<int>(legal_actions_.size());
    action_remap_.clear();
    state["reward"_] = reward;
    state["info:to_play"_] = ext_seat(to_play_);
    state["info:is_selfplay"_] = int(play_mode_ == kSelfPlay);
    state["info:win_reason"_] = win_reason;
    const std::string &dn0 = choose_turn_order_ ? seat_deck_name_[0] : deck_name_[0];
    const std::string &dn1 = choose_turn_order_ ? seat_deck_name_[1] : deck_name_[1];
    state["info:deck"_][0] = deck_names_ids_[dn0];
    state["info:deck"_][1] = deck_names_ids_[dn1];
    state["info:first_seat"_] = ext_seat(0);
    state["info:coin_winner"_] = coin_winner_seat_;
    state["info:deal_seed"_] = cur_deal_seed_;
    if (reward != 0.0) {
      state["info:step_time"_][0] = 0;
      state["info:step_time"_][1] = 0;
    }

    if (raw_n_options == 0) {
      state["info:num_options"_] = 1;
      state["obs:global_"_][22] = uint8_t(1);
      state["obs:card_ext_"_].Zero();
      state["obs:dyn_"_].Zero();
      return;
    }

    int m_idx = (msg_ >= 0 && msg_ < ProfileStats::kMaxMsg) ? msg_ : 0;
    g_profile_stats.total_steps.fetch_add(1, std::memory_order_relaxed);
    g_profile_stats.msg_steps[m_idx].fetch_add(1, std::memory_order_relaxed);
    g_profile_stats.msg_options_sum[m_idx].fetch_add(
        static_cast<uint64_t>(raw_n_options), std::memory_order_relaxed);
    atomic_max(g_profile_stats.max_seen_options,
               static_cast<uint64_t>(raw_n_options));

    SpecInfos spec_infos;
    std::vector<int> loc_n_cards;

    state["obs:card_ext_"_].Zero();
    if (spec_.config["oppo_info"_]) {
      auto [spec_infos_, loc_n_cards_] = _set_obs_cards_and_mask_direct(
          state["obs:cards_"_], state["obs:card_ext_"_], state["obs:mask_"_], to_play_);
      spec_infos = std::move(spec_infos_);
      loc_n_cards = std::move(loc_n_cards_);
    } else {
      auto [spec_infos_, loc_n_cards_] = _set_obs_cards_direct(
          state["obs:cards_"_], state["obs:card_ext_"_], to_play_);
      spec_infos = std::move(spec_infos_);
      loc_n_cards = std::move(loc_n_cards_);
    }

    _set_obs_global(state["obs:global_"_], to_play_, loc_n_cards);
    _set_obs_dyn(state["obs:dyn_"_], to_play_);

    // Priority-preserving truncation without mutating legal_actions_ or breaking callback_ indices
    if (raw_n_options > max_options()) {
      g_profile_stats.msg_truncated[m_idx].fetch_add(1, std::memory_order_relaxed);
      g_profile_stats.options_truncated.fetch_add(1, std::memory_order_relaxed);
      std::vector<int> control_idxs;
      std::vector<int> other_idxs;
      control_idxs.reserve(4);
      other_idxs.reserve(raw_n_options);
      for (int i = 0; i < raw_n_options; ++i) {
        const auto &la = legal_actions_[i];
        if (la.act_ == ActionAct::Cancel || la.finish_ ||
            la.phase_ != ActionPhase::None) {
          control_idxs.push_back(i);
        } else {
          other_idxs.push_back(i);
        }
      }
      int keep_ctrl = std::min<int>(static_cast<int>(control_idxs.size()), max_options());
      int keep_other = max_options() - keep_ctrl;
      action_remap_.reserve(max_options());
      for (int i = 0; i < keep_other && i < static_cast<int>(other_idxs.size()); ++i) {
        action_remap_.push_back(other_idxs[i]);
      }
      for (int i = 0; i < keep_ctrl; ++i) {
        action_remap_.push_back(control_idxs[i]);
      }

      std::vector<LegalAction> exposed_actions;
      exposed_actions.reserve(action_remap_.size());
      for (int orig_idx : action_remap_) {
        auto &action = legal_actions_[orig_idx];
        action.msg_ = msg_;
        const auto &spec = action.spec_;
        if (!spec.empty()) {
          const auto &spec_info = find_spec_info(spec_infos, spec);
          action.spec_index_ = spec_info.index;
          if (action.cid_ == 0) {
            action.cid_ = (spec_info.index != 0) ? spec_info.cid : spec_to_card_id(spec, to_play_);
          }
        }
        exposed_actions.push_back(action);
      }
      state["info:num_options"_] = static_cast<int>(exposed_actions.size());
      _set_obs_actions(state["obs:actions_"_], exposed_actions);
    } else {
      state["info:num_options"_] = raw_n_options;
      for (int i = 0; i < raw_n_options; ++i) {
        auto &action = legal_actions_[i];
        action.msg_ = msg_;
        const auto &spec = action.spec_;
        if (!spec.empty()) {
          const auto& spec_info = find_spec_info(spec_infos, spec);
          action.spec_index_ = spec_info.index;
          if (action.cid_ == 0) {
            action.cid_ = (spec_info.index != 0) ? spec_info.cid : spec_to_card_id(spec, to_play_);
          }
        }
      }
      _set_obs_actions(state["obs:actions_"_], legal_actions_);
    }

    // write history actions

    if (public_event_history_) {
      int ha_p = pub_ha_p_;
      int offset = n_history_actions_ - ha_p;
      int n_h_action_feats = public_history_.Shape()[1];
      state["obs:h_actions_"_].Assign(
          (uint8_t *)public_history_[ha_p].Data(), n_h_action_feats * offset);
      state["obs:h_actions_"_][offset].Assign(
          (uint8_t *)public_history_.Data(), n_h_action_feats * ha_p);

      for (int i = 0; i < n_history_actions_; ++i) {
        if (uint8_t(state["obs:h_actions_"_](i, 3)) == 0) {
          break;
        }
        uint8_t raw_byte = uint8_t(state["obs:h_actions_"_](i, 0));
        uint8_t raw_actor = raw_byte & 0x03u;
        uint8_t fl_code = (raw_byte >> 2) & 0x03u;
        uint8_t fl_obs_p = (raw_byte >> 4) & 0x01u;
        if (raw_actor == 1 || raw_actor == 2) {
          PlayerId actor_dp = static_cast<PlayerId>(raw_actor - 1);
          uint8_t base = static_cast<uint8_t>((actor_dp == to_play_) ? 1 : 2);
          if (fl_code > 0 && static_cast<PlayerId>(fl_obs_p) == to_play_) {
            base = (base == 1) ? static_cast<uint8_t>((fl_code == 2) ? 4 : 3) : 5;
          }
          state["obs:h_actions_"_](i, 0) = base;
        }
        int turn_diff = std::min(16, turn_count_ - uint8_t(state["obs:h_actions_"_](i, 12)));
        state["obs:h_actions_"_](i, 12) = static_cast<uint8_t>(turn_diff);
      }
    } else {
      auto ha_p = to_play_ == 0 ? ha_p_1_ : ha_p_2_;
      auto &history_actions = to_play_ == 0 ? history_actions_1_ : history_actions_2_;

      int offset = n_history_actions_ - ha_p;
      int n_h_action_feats = history_actions.Shape()[1];

      state["obs:h_actions_"_].Assign(
        (uint8_t *)history_actions[ha_p].Data(), n_h_action_feats * offset);
      state["obs:h_actions_"_][offset].Assign(
        (uint8_t *)history_actions.Data(), n_h_action_feats * ha_p);
      
      for (int i = 0; i < n_history_actions_; ++i) {
        if (uint8_t(state["obs:h_actions_"_](i, 3)) == 0) {
          break;
        }
        // state["obs:h_actions_"_](i, 12) = static_cast<uint8_t>(uint8_t(state["obs:h_actions_"_](i, 12)) == to_play_);
        int turn_diff = std::min(16, turn_count_ - uint8_t(state["obs:h_actions_"_](i, 12)));
        state["obs:h_actions_"_](i, 12) = static_cast<uint8_t>(turn_diff);
      }
    }
  }

private:
  static constexpr uint32_t kInvalidSpecKey = 0xffffffffu;

  static inline uint32_t make_spec_key(uint8_t loc, uint8_t seq, uint8_t pos, bool opponent) {
    uint8_t ov_pos = (loc & LOCATION_OVERLAY) ? pos : 0;
    return (static_cast<uint32_t>(opponent ? 1u : 0u) << 24) |
           (static_cast<uint32_t>(loc) << 16) |
           (static_cast<uint32_t>(seq) << 8) |
           static_cast<uint32_t>(ov_pos);
  }

  static inline uint32_t parse_spec_key(const std::string &spec) {
    const size_t n = spec.size();
    if (n == 0) return kInvalidSpecKey;
    size_t i = 0;
    bool opponent = false;
    if (spec[i] == 'o') {
      opponent = true;
      i++;
      if (i >= n) return kInvalidSpecKey;
    }
    uint8_t loc = 0;
    unsigned char ch = static_cast<unsigned char>(spec[i]);
    if (ch == 'h') {
      loc = LOCATION_HAND;
      i++;
    } else if (ch == 'm') {
      loc = LOCATION_MZONE;
      i++;
    } else if (ch == 's') {
      loc = LOCATION_SZONE;
      i++;
    } else if (ch == 'g') {
      loc = LOCATION_GRAVE;
      i++;
    } else if (ch == 'r') {
      loc = LOCATION_REMOVED;
      i++;
    } else if (ch == 'x') {
      loc = LOCATION_EXTRA;
      i++;
    } else if (std::isdigit(ch)) {
      loc = LOCATION_DECK;
    } else {
      return kInvalidSpecKey;
    }
    if (i >= n || !std::isdigit(static_cast<unsigned char>(spec[i]))) {
      return kInvalidSpecKey;
    }
    uint32_t seq_val = 0;
    while (i < n && std::isdigit(static_cast<unsigned char>(spec[i]))) {
      seq_val = seq_val * 10u + static_cast<uint32_t>(spec[i] - '0');
      i++;
    }
    if (seq_val == 0) return kInvalidSpecKey;
    uint8_t seq = static_cast<uint8_t>(seq_val - 1u);
    uint8_t pos = 0;
    if (i < n) {
      loc |= LOCATION_OVERLAY;
      pos = static_cast<uint8_t>(spec[i] - 'a');
    }
    return make_spec_key(loc, seq, pos, opponent);
  }

  using SpecInfos = ankerl::unordered_dense::map<uint32_t, SpecInfo>;

  static inline const card_vector &get_ocg_location_vec(const duel *pd, PlayerId player, uint8_t loc) {
    static const card_vector kEmpty;
    const auto &pl = pd->game_field->player[player];
    if (loc == LOCATION_MZONE) return pl.list_mzone;
    if (loc == LOCATION_SZONE) return pl.list_szone;
    if (loc == LOCATION_HAND) return pl.list_hand;
    if (loc == LOCATION_GRAVE) return pl.list_grave;
    if (loc == LOCATION_REMOVED) return pl.list_remove;
    if (loc == LOCATION_EXTRA) return pl.list_extra;
    if (loc == LOCATION_DECK) return pl.list_main;
    return kEmpty;
  }

  inline void fill_card_from_ocg(::card *pcard, Card &c, bool need_dynamic_stats) {
    c = c_get_card(pcard->data.code);
    c.set_location(pcard->get_info_location());
    if (!need_dynamic_stats) {
      return;
    }
    uint32_t level = pcard->get_level();
    if ((level & 0xff) > 0) {
      c.level_ = level & 0xff;
    }
    uint32_t rank = pcard->get_rank();
    if ((rank & 0xff) > 0) {
      c.level_ = rank & 0xff;
    }
    auto atk_def = pcard->get_atk_def();
    c.attack_ = atk_def.first;
    c.defense_ = atk_def.second;
    c.type_ = pcard->get_type();
    c.attribute_ = pcard->get_attribute();
    c.race_ = pcard->get_race();
    uint32_t cnt_sum = 0;
    for (const auto &cm : pcard->counters) {
      cnt_sum += cm.second;
    }
    c.counter_ = cnt_sum;
    c.status_ = pcard->status & (STATUS_DISABLED | STATUS_FORBIDDEN | STATUS_PROC_COMPLETE | STATUS_SET_TURN | STATUS_SUMMON_TURN);
    c.lscale_ = pcard->get_lscale();
    c.rscale_ = pcard->get_rscale();
    uint32_t link = pcard->get_link();
    uint32_t link_marker = pcard->get_link_marker();
    if ((link & 0xff) > 0) {
      c.level_ = link & 0xff;
    }
    if (link_marker > 0) {
      c.defense_ = link_marker;
    }
  }

  struct ZoneWriteCfg {
    int pi;           // 0 = to_play (me), 1 = opponent
    int loc_idx;      // canonical global_[8..21] slot: DECK=0, HAND=1, MZONE=2, SZONE=3, GRAVE=4, REMOVED=5, EXTRA=6
    uint8_t location;
    bool opp_hidden;
  };

  // M4: Public board & hands FIRST (both players), then EXTRA, then DECK LAST so 60-card mirrors NEVER drop public board!
  static constexpr std::array<ZoneWriteCfg, 14> kPriorityZones = {{
      {0, 2, LOCATION_MZONE, false},
      {1, 2, LOCATION_MZONE, false},
      {0, 3, LOCATION_SZONE, false},
      {1, 3, LOCATION_SZONE, false},
      {0, 4, LOCATION_GRAVE, false},
      {1, 4, LOCATION_GRAVE, false},
      {0, 5, LOCATION_REMOVED, false},
      {1, 5, LOCATION_REMOVED, false},
      {0, 1, LOCATION_HAND, true},
      {1, 1, LOCATION_HAND, true},
      {0, 6, LOCATION_EXTRA, true},
      {1, 6, LOCATION_EXTRA, true},
      {1, 0, LOCATION_DECK, true},   // Opp deck (<=top_k when skip_oppo_hidden_tokens_ & deck_order_critic_) before own full deck
      {0, 0, LOCATION_DECK, true},   // Own deck written top-of-deck first so bottom-of-deck drops last if ever >127
  }};

  // When !skip_oppo_hidden_tokens_, put own deck before full opponent deck
  static constexpr std::array<ZoneWriteCfg, 14> kPriorityZonesFull = {{
      {0, 2, LOCATION_MZONE, false},
      {1, 2, LOCATION_MZONE, false},
      {0, 3, LOCATION_SZONE, false},
      {1, 3, LOCATION_SZONE, false},
      {0, 4, LOCATION_GRAVE, false},
      {1, 4, LOCATION_GRAVE, false},
      {0, 5, LOCATION_REMOVED, false},
      {1, 5, LOCATION_REMOVED, false},
      {0, 1, LOCATION_HAND, true},
      {1, 1, LOCATION_HAND, true},
      {0, 6, LOCATION_EXTRA, true},
      {1, 6, LOCATION_EXTRA, true},
      {0, 0, LOCATION_DECK, true},
      {1, 0, LOCATION_DECK, true},
  }};

  void _set_obs_card_ext_(TArray<uint8_t> &f_ext, int offset, ::card *pcard,
                          PlayerId to_play, bool hide, bool is_overlay = false) {
    if (!pcard) return;
    const void *ptr = static_cast<const void *>(pcard);
    uint8_t b2 = 0;
    if (!is_overlay) {
      if (pcard->status & STATUS_PROC_COMPLETE) b2 |= (1u << 0);
      if (pcard->status & STATUS_SET_TURN) b2 |= (1u << 1);
      if (pcard->status & STATUS_SUMMON_TURN) b2 |= (1u << 2);
      if (pc_.targeted_cards.count(ptr)) b2 |= (1u << 3);
      if (pc_.attacker_card == ptr) b2 |= (1u << 4);
      if (pc_.attack_target_card == ptr) b2 |= (1u << 5);
      if (pc_.equipped_cards.count(ptr)) b2 |= (1u << 6);
      if (pc_.selected_cards.count(ptr)) b2 |= (1u << 7);
    }
    if (hide) {
      // Dual-path zero-leakage: opponent hidden card exposes ONLY strictly public B2 bits!
      f_ext(offset, 2) = static_cast<uint8_t>(b2 & kPublicB2Mask);
      return;
    }
    const uint32_t lm = is_overlay ? 0u : pcard->get_link_marker();
    f_ext(offset, 0) = static_cast<uint8_t>(lm & 0xFFu);
    uint8_t b1 = static_cast<uint8_t>((lm >> 8) & 1u);
    if (pcard->owner != to_play) b1 |= (1u << 1);
    if (pcard->current.controler == to_play && is_revealed_to(1 - to_play, pcard)) b1 |= (1u << 2);
    if (!is_overlay && (pcard->current.location == LOCATION_REMOVED) && pc_.temp_banished_cards.count(ptr)) b1 |= (1u << 3);
    if (!is_overlay && pcard->current.location == LOCATION_MZONE && (pcard->current.position & POS_FACEUP)) {
      if (pcard->is_affected_by_effect(EFFECT_IMMUNE_EFFECT)) b1 |= (1u << 4);
      if (pcard->is_affected_by_effect(EFFECT_CANNOT_BE_EFFECT_TARGET)) b1 |= (1u << 5);
      if (pcard->is_affected_by_effect(EFFECT_INDESTRUCTABLE_BATTLE)) b1 |= (1u << 6);
      if (pcard->is_affected_by_effect(EFFECT_INDESTRUCTABLE_EFFECT)) b1 |= (1u << 7);
    }
    f_ext(offset, 1) = b1;
    f_ext(offset, 2) = b2;
    uint8_t ls = static_cast<uint8_t>(std::min<uint32_t>(is_overlay ? 0u : pcard->get_lscale(), 15u));
    uint8_t rs = static_cast<uint8_t>(std::min<uint32_t>(is_overlay ? 0u : pcard->get_rscale(), 15u));
    f_ext(offset, 3) = static_cast<uint8_t>((ls << 4) | rs);
    uint8_t atkd = static_cast<uint8_t>(std::min<uint8_t>(is_overlay ? 0 : pcard->attacked_count, 15));
    uint8_t rem = 0;
    if (!is_overlay && pcard->current.location == LOCATION_MZONE && (pcard->current.position & POS_FACEUP_ATTACK) &&
        pcard->current.controler == tp_ && pcard->is_capable_attack()) {
      rem = 1;
      if (auto *ea = pcard->is_affected_by_effect(EFFECT_EXTRA_ATTACK)) {
        int tot = 1 + static_cast<int>(ea->get_value(pcard));
        rem = static_cast<uint8_t>(std::clamp(tot - static_cast<int>(pcard->attacked_count), 1, 15));
      }
    }
    f_ext(offset, 4) = static_cast<uint8_t>((atkd << 4) | rem);
    const uint8_t pl = (pcard->current.controler < 2) ? pcard->current.controler : 0;
    const uint32_t code = pcard->data.code;
    auto mget = [](const auto &mp, auto k) -> uint8_t { auto it = mp.find(k); return it != mp.end() ? it->second : 0; };
    f_ext(offset, 5) = mget(pc_.code_eff_turn[pl], code);
    f_ext(offset, 6) = mget(pc_.inst_eff_turn, ptr);
    f_ext(offset, 7) = mget(pc_.inst_eff_faceup, ptr);
    f_ext(offset, 8) = mget(pc_.code_eff_duel[pl], code);
    f_ext(offset, 9) = mget(pc_.code_eff_neg[pl], code);
    f_ext(offset, 10) = mget(pc_.code_loc_turn[pl], code);
    uint8_t cc = mget(pc_.code_cnt_turn[pl], code);
    uint8_t ic = mget(pc_.inst_cnt_turn, ptr);
    f_ext(offset, 11) = static_cast<uint8_t>((std::min<uint8_t>(cc, 15) << 4) | std::min<uint8_t>(ic, 15));
    uint32_t ecode = is_overlay ? code : pcard->get_code();
    if (ecode != code && ecode > 0) {
      CardId ecid = c_get_card_id(ecode);
      f_ext(offset, 12) = static_cast<uint8_t>(ecid >> 8);
      f_ext(offset, 13) = static_cast<uint8_t>(ecid & 0xFFu);
    }
    uint8_t cidx = static_cast<uint8_t>(mget(pc_.card_chain_idx, ptr) & 0x0Fu);
    if ((code > 0 && pc_.called_by_turns.count(code)) || (ecode > 0 && pc_.called_by_turns.count(ecode))) {
      cidx |= (1u << 4);
    }
    f_ext(offset, 14) = cidx;
  }

  std::tuple<SpecInfos, std::vector<int>> _set_obs_cards_direct(
      TArray<uint8_t> &f_cards, TArray<uint8_t> &f_ext, PlayerId to_play) {
    SpecInfos spec_infos;
    spec_infos.reserve(128);
    std::vector<int> loc_n_cards(14, 0);
    int offset = 0;
    const int max_c = std::max(1, max_cards() * 2 - 1);
    int total_seen = 0;
    bool overflowed = false;
    const duel *pd = reinterpret_cast<const duel *>(pduel_);
    const bool has_revealed = !revealed_to_[to_play].empty();
    const auto &zones = skip_oppo_hidden_tokens_ ? kPriorityZones : kPriorityZonesFull;
    for (const auto &cfg : zones) {
      const PlayerId player = (to_play + cfg.pi) % 2;
      const bool opponent = (cfg.pi == 1);
      const uint8_t location = cfg.location;
      const card_vector &vec = get_ocg_location_vec(pd, player, location);
      bool has_faceup = false;
      if (opponent && cfg.opp_hidden && !has_revealed) {
        if (location == LOCATION_EXTRA && pd->game_field->player[player].extra_p_count > 0) {
          has_faceup = true;
        } else {
          for (const ::card *pc_chk : vec) {
            if (pc_chk && (pc_chk->current.position & POS_FACEUP)) {
              has_faceup = true;
              break;
            }
          }
        }
      }
      bool hidden_for_opponent = opponent && cfg.opp_hidden && !has_revealed && !has_faceup;
      if (hidden_for_opponent) {
        int n_cards = static_cast<int>(vec.size());
        loc_n_cards[cfg.pi * 7 + cfg.loc_idx] = n_cards;
        if (!(skip_oppo_hidden_tokens_ &&
              (location == LOCATION_DECK || location == LOCATION_EXTRA))) {
          total_seen += n_cards;
          uint8_t loc_id = location_to_id(location);
          for (int i = 0; i < n_cards; i++) {
            if (offset < max_c) {
              f_cards(offset, 2) = loc_id;
              f_cards(offset, 4) = 1;
              if (location == LOCATION_HAND && i < static_cast<int>(vec.size())) {
                _set_obs_card_ext_(f_ext, offset, vec[i], to_play, true, false);
              }
              offset++;
            } else {
              overflowed = true;
            }
          }
        }
        continue;
      }
      int n_cards = 0;
      const bool check_skip_oppo = skip_oppo_hidden_tokens_ && opponent &&
                                   (location == LOCATION_DECK || location == LOCATION_EXTRA);
      const bool reverse_deck = (location == LOCATION_DECK);
      const int vec_n = static_cast<int>(vec.size());
      for (int vi = 0; vi < vec_n; ++vi) {
        ::card *pcard = vec[reverse_deck ? (vec_n - 1 - vi) : vi];
        if (!pcard) continue;
        const uint8_t base_loc = pcard->current.location;
        const uint8_t base_seq = pcard->current.sequence;
        for (size_t xi = 0; xi < pcard->xyz_materials.size(); ++xi) {
          n_cards++;
          ::card *xcard = pcard->xyz_materials[xi];
          if (!xcard) continue;
          Card cx = c_get_card(xcard->data.code);
          cx.controler_ = pcard->current.controler;
          cx.location_ = base_loc | LOCATION_OVERLAY;
          cx.sequence_ = base_seq;
          cx.position_ = static_cast<uint32_t>(xi);
          total_seen++;
          CardId card_id = c_get_card_id(cx.code_);
          if (offset < max_c) {
            _set_obs_card_(f_cards, offset, cx, false, card_id);
            _set_obs_card_ext_(f_ext, offset, xcard, to_play, false, true);
            offset++;
            spec_infos[make_spec_key(cx.location_, cx.sequence_, cx.position_, opponent)] = {
                static_cast<uint16_t>(offset), card_id};
          } else {
            overflowed = true;
          }
        }
        n_cards++;
        bool hide = false;
        if (opponent) {
          hide = (location != LOCATION_GRAVE) && ((pcard->current.position & POS_FACEUP) == 0);
          if (hide && has_revealed && is_revealed_to(to_play, pcard)) {
            hide = false;
          }
        }
        if (check_skip_oppo && hide) {
          continue;
        }
        total_seen++;
        Card c;
        fill_card_from_ocg(pcard, c, !hide);
        CardId card_id = hide ? 0 : c_get_card_id(c.code_);
        if (offset < max_c) {
          _set_obs_card_(f_cards, offset, c, hide, card_id);
          _set_obs_card_ext_(f_ext, offset, pcard, to_play, hide, false);
          offset++;
          spec_infos[make_spec_key(c.location_, c.sequence_, c.position_, opponent)] = {
              static_cast<uint16_t>(offset), card_id};
        } else {
          overflowed = true;
        }
      }
      loc_n_cards[cfg.pi * 7 + cfg.loc_idx] = n_cards;
    }
    atomic_max(g_profile_stats.max_seen_cards, static_cast<uint64_t>(total_seen));
    if (overflowed) {
      g_profile_stats.cards_truncated.fetch_add(1, std::memory_order_relaxed);
    }
    return {spec_infos, loc_n_cards};
  }

  std::tuple<SpecInfos, std::vector<int>> _set_obs_cards_and_mask_direct(
      TArray<uint8_t> &f_cards, TArray<uint8_t> &f_ext, TArray<uint8_t> &mask, PlayerId to_play) {
    SpecInfos spec_infos;
    spec_infos.reserve(128);
    std::vector<int> loc_n_cards(14, 0);
    int offset = 0;
    const int max_c = std::max(1, max_cards() * 2 - 1);
    int total_seen = 0;
    bool overflowed = false;
    const duel *pd = reinterpret_cast<const duel *>(pduel_);
    const bool has_revealed = !revealed_to_[to_play].empty();
    const auto &zones = skip_oppo_hidden_tokens_ ? kPriorityZones : kPriorityZonesFull;
    for (const auto &cfg : zones) {
      const PlayerId player = (to_play + cfg.pi) % 2;
      const bool opponent = (cfg.pi == 1);
      const uint8_t location = cfg.location;
      const card_vector &vec = get_ocg_location_vec(pd, player, location);
      const int vec_n = static_cast<int>(vec.size());
      bool has_faceup = false;
      if (opponent && cfg.opp_hidden && !has_revealed) {
        if (location == LOCATION_EXTRA && pd->game_field->player[player].extra_p_count > 0) {
          has_faceup = true;
        } else {
          for (const ::card *pc_chk : vec) {
            if (pc_chk && (pc_chk->current.position & POS_FACEUP)) {
              has_faceup = true;
              break;
            }
          }
        }
      }
      const bool all_hidden_for_oppo = opponent && !has_revealed && cfg.opp_hidden && !has_faceup;
      const bool check_skip_oppo = skip_oppo_hidden_tokens_ && opponent &&
                                   (location == LOCATION_DECK || location == LOCATION_EXTRA);
      // M3: Bilateral top-k opponent deck for Critic only (strictly all-zero mask -> 0.0 Actor leak & bit-exact eval parity!)
      const bool emit_opp_deck_topk = opponent && (location == LOCATION_DECK) &&
                                      deck_order_critic_ && (deck_order_top_k_ > 0);
      if (all_hidden_for_oppo && check_skip_oppo && !emit_opp_deck_topk) {
        loc_n_cards[cfg.pi * 7 + cfg.loc_idx] = vec_n;
        continue;
      }
      int n_cards = 0;
      const bool reverse_deck = (location == LOCATION_DECK);
      for (int vi = 0; vi < vec_n; ++vi) {
        ::card *pcard = vec[reverse_deck ? (vec_n - 1 - vi) : vi];
        if (!pcard) continue;
        const uint8_t base_loc = pcard->current.location;
        const uint8_t base_seq = pcard->current.sequence;
        for (size_t xi = 0; xi < pcard->xyz_materials.size(); ++xi) {
          n_cards++;
          ::card *xcard = pcard->xyz_materials[xi];
          if (!xcard) continue;
          Card cx = c_get_card(xcard->data.code);
          cx.controler_ = pcard->current.controler;
          cx.location_ = base_loc | LOCATION_OVERLAY;
          cx.sequence_ = base_seq;
          cx.position_ = static_cast<uint32_t>(xi);
          total_seen++;
          CardId card_id = c_get_card_id(cx.code_);
          if (offset < max_c) {
            _set_obs_card_(f_cards, offset, cx, false, card_id, false);
            _set_obs_card_ext_(f_ext, offset, xcard, to_play, false, true);
            _set_obs_mask_(mask, offset, cx, false, card_id);
            offset++;
            spec_infos[make_spec_key(cx.location_, cx.sequence_, cx.position_, opponent)] = {
                static_cast<uint16_t>(offset), card_id};
          } else {
            overflowed = true;
          }
        }
        n_cards++;
        bool opp_facedown = opponent && (location != LOCATION_GRAVE) &&
                            ((pcard->current.position & POS_FACEUP) == 0);
        bool is_rev = false;
        if (opp_facedown && has_revealed) {
          is_rev = is_revealed_to(to_play, pcard);
        }
        bool mask_hide = opp_facedown && !is_rev;
        bool critic_only_opp_topk = false;
        if (check_skip_oppo && mask_hide) {
          if (emit_opp_deck_topk) {
            int top_rank = vec_n - static_cast<int>(base_seq);
            if (top_rank >= 1 && top_rank <= deck_order_top_k_) {
              critic_only_opp_topk = true;
            } else {
              continue;
            }
          } else {
            continue;
          }
        }
        Card c;
        fill_card_from_ocg(pcard, c, true);
        CardId real_cid = c_get_card_id(c.code_);
        total_seen++;
        if (offset < max_c) {
          _set_obs_card_(f_cards, offset, c, false, real_cid, false, vec_n);
          _set_obs_card_ext_(f_ext, offset, pcard, to_play, false, false);
          if (critic_only_opp_topk) {
            // All-zero mask row -> mask_raw_cards() zeroes all 41 bytes (incl. loc=0) so Actor pads it out completely!
            offset++;
          } else if (all_hidden_for_oppo) {
            mask(offset, 1) = 1;
            mask(offset, 3) = 1;
            offset++;
          } else {
            CardId mask_cid = mask_hide ? 0 : real_cid;
            _set_obs_mask_(mask, offset, c, mask_hide, mask_cid);
            offset++;
            spec_infos[make_spec_key(c.location_, c.sequence_, c.position_, opponent)] = {
                static_cast<uint16_t>(offset), mask_cid};
          }
        } else {
          overflowed = true;
        }
      }
      loc_n_cards[cfg.pi * 7 + cfg.loc_idx] = n_cards;
    }
    atomic_max(g_profile_stats.max_seen_cards, static_cast<uint64_t>(total_seen));
    if (overflowed) {
      g_profile_stats.cards_truncated.fetch_add(1, std::memory_order_relaxed);
    }
    return {spec_infos, loc_n_cards};
  }

  std::tuple<SpecInfos, std::vector<int>> _set_obs_cards(TArray<uint8_t> &f_cards, PlayerId to_play) {
    SpecInfos spec_infos;
    spec_infos.reserve(128);
    std::vector<int> loc_n_cards;
    loc_n_cards.reserve(14);
    int offset = 0;
    const int max_c = std::max(1, max_cards() * 2 - 1);
    int total_seen = 0;
    bool overflowed = false;
    static constexpr std::array<std::pair<uint8_t, bool>, 7> kConfigs = {{
        {LOCATION_DECK, true},   {LOCATION_HAND, true},
        {LOCATION_MZONE, false}, {LOCATION_SZONE, false},
        {LOCATION_GRAVE, false}, {LOCATION_REMOVED, false},
        {LOCATION_EXTRA, true},
    }};
    for (auto pi = 0; pi < 2; pi++) {
      const PlayerId player = (to_play + pi) % 2;
      const bool opponent = pi == 1;
      for (const auto &cfg : kConfigs) {
        uint8_t location = cfg.first;
        bool hidden_for_opponent = cfg.second;
        // check this
        if (opponent && (!revealed_to_[to_play].empty())) {
          hidden_for_opponent = false;
        }
        if (opponent && hidden_for_opponent) {
          auto n_cards = YGO_QueryFieldCount(pduel_, player, location);
          loc_n_cards.push_back(n_cards);
          if (!(skip_oppo_hidden_tokens_ &&
                (location == LOCATION_DECK || location == LOCATION_EXTRA))) {
            total_seen += n_cards;
            for (auto i = 0; i < n_cards; i++) {
              if (offset < max_c) {
                f_cards(offset, 2) = location_to_id(location);
                f_cards(offset, 4) = 1;
                offset++;
              } else {
                overflowed = true;
              }
            }
          }
        } else {
          std::vector<Card> cards = get_cards_in_location(player, location);
          int n_cards = cards.size();
          loc_n_cards.push_back(n_cards);
          for (int i = 0; i < n_cards; ++i) {
            const auto &c = cards[i];
            auto spec = c.get_spec(opponent);
            bool hide = false;
            if (opponent) {
              hide = c.position_ & POS_FACEDOWN;
              const ::card *pc = find_ocg_card(player, c.location_ & 0x7f, c.sequence_);
              if (hide && pc && is_revealed_to(to_play, pc)) {
                hide = false;
              }
            }
            if (skip_oppo_hidden_tokens_ && opponent && hide &&
                (location == LOCATION_DECK || location == LOCATION_EXTRA)) {
              continue;
            }
            total_seen++;
            CardId card_id = 0;
            if (!hide) {
              card_id = c_get_card_id(c.code_);
            }
            if (offset < max_c) {
              _set_obs_card_(f_cards, offset, c, hide, card_id);
              offset++;
              spec_infos[parse_spec_key(spec)] = {static_cast<uint16_t>(offset), card_id};
            } else {
              overflowed = true;
            }
          }
        }
      }
    }
    atomic_max(g_profile_stats.max_seen_cards, static_cast<uint64_t>(total_seen));
    if (overflowed) {
      g_profile_stats.cards_truncated.fetch_add(1, std::memory_order_relaxed);
    }
    return {spec_infos, loc_n_cards};
  }

  void _set_obs_g_cards(TArray<uint8_t> &f_cards, PlayerId to_play) {
    int offset = 0;
    const int max_c = std::max(1, max_cards() * 2 - 1);
    static constexpr std::array<uint8_t, 7> kLocations = {
        LOCATION_DECK, LOCATION_HAND, LOCATION_MZONE,
        LOCATION_SZONE, LOCATION_GRAVE, LOCATION_REMOVED,
        LOCATION_EXTRA,
    };
    for (auto pi = 0; pi < 2; pi++) {
      const PlayerId player = (to_play + pi) % 2;
      const bool opponent = pi == 1;
      for (auto location : kLocations) {
        std::vector<Card> cards = get_cards_in_location(player, location);
        int n_cards = cards.size();
        bool all_hidden_for_oppo = opponent && revealed_to_[to_play].empty() &&
            (location == LOCATION_DECK || location == LOCATION_HAND || location == LOCATION_EXTRA);
        for (int i = 0; i < n_cards; ++i) {
          const auto &c = cards[i];
          if (skip_oppo_hidden_tokens_ && opponent &&
              (location == LOCATION_DECK || location == LOCATION_EXTRA)) {
            if (all_hidden_for_oppo) {
              continue;
            }
            bool hide = (c.position_ & POS_FACEDOWN) != 0;
            const ::card *pc = find_ocg_card(player, c.location_ & 0x7f, c.sequence_);
            if (hide && pc && is_revealed_to(to_play, pc)) {
              hide = false;
            }
            if (hide) {
              continue;
            }
          }
          if (offset >= max_c) {
            g_profile_stats.cards_truncated.fetch_add(1, std::memory_order_relaxed);
            return;
          }
          CardId card_id = c_get_card_id(c.code_);
          _set_obs_card_(f_cards, offset, c, false, card_id, false);
          offset++;
        }
      }
    }
  }

  std::tuple<SpecInfos, std::vector<int>> _set_obs_mask(TArray<uint8_t> &mask, PlayerId to_play) {
    SpecInfos spec_infos;
    spec_infos.reserve(128);
    std::vector<int> loc_n_cards;
    loc_n_cards.reserve(14);
    int offset = 0;
    const int max_c = std::max(1, max_cards() * 2 - 1);
    int total_seen = 0;
    bool overflowed = false;
    static constexpr std::array<std::pair<uint8_t, bool>, 7> kConfigs = {{
        {LOCATION_DECK, true},   {LOCATION_HAND, true},
        {LOCATION_MZONE, false}, {LOCATION_SZONE, false},
        {LOCATION_GRAVE, false}, {LOCATION_REMOVED, false},
        {LOCATION_EXTRA, true},
    }};
    for (auto pi = 0; pi < 2; pi++) {
      const PlayerId player = (to_play + pi) % 2;
      const bool opponent = pi == 1;
      for (const auto &cfg : kConfigs) {
        uint8_t location = cfg.first;
        bool hidden_for_opponent = cfg.second;
        // check this
        if (opponent && (!revealed_to_[to_play].empty())) {
          hidden_for_opponent = false;
        }
        if (opponent && hidden_for_opponent) {
          auto n_cards = YGO_QueryFieldCount(pduel_, player, location);
          loc_n_cards.push_back(n_cards);
          if (!(skip_oppo_hidden_tokens_ &&
                (location == LOCATION_DECK || location == LOCATION_EXTRA))) {
            total_seen += n_cards;
            for (auto i = 0; i < n_cards; i++) {
              if (offset < max_c) {
                mask(offset, 1) = 1;
                mask(offset, 3) = 1;
                offset++;
              } else {
                overflowed = true;
              }
            }
          }
        } else {
          std::vector<Card> cards = get_cards_in_location(player, location);
          int n_cards = cards.size();
          loc_n_cards.push_back(n_cards);
          for (int i = 0; i < n_cards; ++i) {
            const auto &c = cards[i];
            auto spec = c.get_spec(opponent);
            bool hide = false;
            if (opponent) {
              hide = c.position_ & POS_FACEDOWN;
              const ::card *pc = find_ocg_card(player, c.location_ & 0x7f, c.sequence_);
              if (hide && pc && is_revealed_to(to_play, pc)) {
                hide = false;
              }
            }
            if (skip_oppo_hidden_tokens_ && opponent && hide &&
                (location == LOCATION_DECK || location == LOCATION_EXTRA)) {
              continue;
            }
            total_seen++;
            CardId card_id = 0;
            if (!hide) {
              card_id = c_get_card_id(c.code_);
            }
            if (offset < max_c) {
              _set_obs_mask_(mask, offset, c, hide, card_id);
              offset++;
              spec_infos[parse_spec_key(spec)] = {static_cast<uint16_t>(offset), card_id};
            } else {
              overflowed = true;
            }
          }
        }
      }
    }
    atomic_max(g_profile_stats.max_seen_cards, static_cast<uint64_t>(total_seen));
    if (overflowed) {
      g_profile_stats.cards_truncated.fetch_add(1, std::memory_order_relaxed);
    }
    return {spec_infos, loc_n_cards};
  }

  void _set_obs_card_(TArray<uint8_t> &f_cards, int offset, const Card &c,
                      bool hide, CardId card_id = 0, bool global = false, int loc_size = 0) {
    // check offset exceeds max_cards
    uint8_t location = c.location_;
    bool overlay = location & LOCATION_OVERLAY;
    if (overlay) {
      location = location & 0x7f;
    }
    if (overlay) {
      hide = false;
    }

    if (!hide) {
      f_cards(offset, 0) = static_cast<uint8_t>(card_id >> 8);
      f_cards(offset, 1) = static_cast<uint8_t>(card_id & 0xff);
    }
    f_cards(offset, 2) = location_to_id(location);

    uint8_t seq = 0;
    if (location == LOCATION_MZONE || location == LOCATION_SZONE ||
        location == LOCATION_GRAVE) {
      seq = c.sequence_ + 1;
    } else if (deck_order_critic_ && spec_.config["oppo_info"_] && !hide &&
               location == LOCATION_DECK && loc_size > 0) {
      int top_rank = loc_size - static_cast<int>(c.sequence_);
      if (deck_order_top_k_ > 0) {
        seq = (top_rank >= 1 && top_rank <= deck_order_top_k_) ? static_cast<uint8_t>(top_rank) : 0;
      } else {
        seq = static_cast<uint8_t>(std::min<int>(75, std::max<int>(1, top_rank)));
      }
    }
    f_cards(offset, 3) = seq;
    f_cards(offset, 4) = global ? c.controler_ : ((c.controler_ != to_play_) ? 1 : 0);
    if (overlay) {
      f_cards(offset, 5) = position_to_id(POS_FACEUP);
      f_cards(offset, 6) = 1;
    } else {
      if (location == LOCATION_DECK || location == LOCATION_HAND || location == LOCATION_EXTRA) {
        if (hide || (c.position_ & POS_FACEDOWN)) {
          f_cards(offset, 5) = position_to_id(POS_FACEDOWN);
        }
        // else {
        //   fmt::println("location: {}, position: {}", location2str.at(location), position_to_string(c.position_));
        // }
      } else {
        f_cards(offset, 5) = position_to_id(c.position_);
      }
    }
    if (!hide) {
      f_cards(offset, 7) = attribute_to_id(c.attribute_);
      f_cards(offset, 8) = race_to_id(c.race_);
      f_cards(offset, 9) = c.level_;
      f_cards(offset, 10) = std::min(c.counter_, static_cast<uint32_t>(15));
      f_cards(offset, 11) = static_cast<uint8_t>((c.status_ & (STATUS_DISABLED | STATUS_FORBIDDEN)) != 0);
      auto [atk1, atk2] = float_transform(c.attack_);
      f_cards(offset, 12) = atk1;
      f_cards(offset, 13) = atk2;

      auto [def1, def2] = float_transform(c.defense_);
      f_cards(offset, 14) = def1;
      f_cards(offset, 15) = def2;

      auto type_ids = type_to_ids(c.type_);
      for (int j = 0; j < type_ids.size(); ++j) {
        f_cards(offset, 16 + j) = type_ids[j];
      }
    }
  }

  void _set_obs_mask_(TArray<uint8_t> &mask, int offset, const Card &c,
                      bool hide, CardId card_id = 0, bool global = false) {
    // check offset exceeds max_cards
    uint8_t location = c.location_;
    bool overlay = location & LOCATION_OVERLAY;
    if (overlay) {
      location = location & 0x7f;
    }
    if (overlay) {
      hide = false;
    }

    if (!hide) {
      if (card_id != 0) {
        mask(offset, 0) = 1;
      }
    }
    mask(offset, 1) = 1;

    if (location == LOCATION_MZONE || location == LOCATION_SZONE ||
        location == LOCATION_GRAVE) {
      mask(offset, 2) = 1;
    }
    mask(offset, 3) = 1;
    if (overlay) {
      mask(offset, 4) = 1;
      mask(offset, 5) = 1;
    } else {
      if (location == LOCATION_DECK || location == LOCATION_HAND || location == LOCATION_EXTRA) {
        if (hide || (c.position_ & POS_FACEDOWN)) {
          mask(offset, 4) = 1;
        }
      } else {
        mask(offset, 4) = 1;
      }
    }
    if (!hide) {
      mask(offset, 6) = 1;
      mask(offset, 7) = 1;
      mask(offset, 8) = 1;
      mask(offset, 9) = 1;
      mask(offset, 10) = 1;
      mask(offset, 11) = 1;
      mask(offset, 12) = 1;
      mask(offset, 13) = 1;
    }
  }

  void _set_obs_global(TArray<uint8_t> &feat, PlayerId player, const std::vector<int> &loc_n_cards) {
    uint8_t me = player;
    uint8_t op = 1 - player;

    auto [me_lp_1, me_lp_2] = float_transform(live_lp(me));
    feat(0) = me_lp_1;
    feat(1) = me_lp_2;

    auto [op_lp_1, op_lp_2] = float_transform(live_lp(op));
    feat(2) = op_lp_1;
    feat(3) = op_lp_2;

    feat(4) = std::min(turn_count_, 16);
    feat(5) = (current_phase_ == 0) ? 0 : phase_to_id(current_phase_);
    feat(6) = (me == 0) ? 1 : 0;
    feat(7) = (me == tp_) ? 1 : 0;

    for (int i = 0; i < loc_n_cards.size(); i++) {
      feat(8 + i) = static_cast<uint8_t>(loc_n_cards[i]);
    }
  }

  static uint8_t card_chain_type_code(const ::card *hc) {
    if (!hc) return 0;
    if (hc->data.type & (TYPE_COUNTER | TYPE_QUICKPLAY)) return 4;
    if (hc->data.type & TYPE_TRAP) return 3;
    if (hc->data.type & TYPE_SPELL) return 2;
    return 1;
  }

  void _set_obs_dyn(TArray<uint8_t> &dyn, PlayerId duel_me) {
    for (int i = 0; i < kDynDim; ++i) {
      dyn(i) = 0;
    }
    if (pending_turn_choice_) {
      dyn(11) = 28;
      dyn(15) = 1;
      dyn(20) = 1;
      return;
    }
    duel *pd = reinterpret_cast<duel *>(pduel_);
    field *gf = pd ? pd->game_field : nullptr;
    if (!gf) return;

    PlayerId duel_op = 1 - duel_me;
    const auto &cc = gf->core.current_chain;
    const size_t csz = cc.size();
    dyn(0) = static_cast<uint8_t>(std::min<size_t>(csz, 15));
    if (csz > 0) {
      const auto &top = cc.back();
      const auto &c1 = cc.front();
      dyn(1) = (top.triggering_player == duel_me) ? 1 : 2;
      dyn(2) = (c1.triggering_player == duel_me) ? 1 : 2;
      ::card *hc = top.triggering_effect ? top.triggering_effect->get_handler() : nullptr;
      dyn(3) = card_chain_type_code(hc);
      if (hc) {
        auto it_c = card_ids_.find(hc->data.code);
        CardId cid = (it_c != card_ids_.end()) ? it_c->second : 0;
        dyn(16) = static_cast<uint8_t>(cid >> 8);
        dyn(17) = static_cast<uint8_t>(cid & 0xff);
      }
      if (csz >= 2) {
        const auto &prev = cc[csz - 2];
        ::card *phc = prev.triggering_effect ? prev.triggering_effect->get_handler() : nullptr;
        if (phc) {
          auto it_p = card_ids_.find(phc->data.code);
          CardId pcid = (it_p != card_ids_.end()) ? it_p->second : 0;
          dyn(18) = static_cast<uint8_t>(pcid >> 8);
          dyn(19) = static_cast<uint8_t>(pcid & 0xff);
        }
      }
    }
    dyn(4) = gf->core.chain_solving ? 1 : 0;

    dyn(5) = static_cast<uint8_t>(std::min<int32_t>(std::max<int32_t>(0, gf->core.summon_count[duel_me]), 7));
    dyn(6) = gf->core.extra_summon[duel_me] ? 1 : 0;
    dyn(7) = static_cast<uint8_t>(std::min<int32_t>(std::max<int32_t>(0, gf->core.summon_count[duel_op]), 7));
    dyn(8) = static_cast<uint8_t>(std::min<int>(turn_summon_count_[duel_me] + turn_spsummon_count_[duel_me], 15));
    dyn(9) = static_cast<uint8_t>(std::min<int>(turn_summon_count_[duel_op] + turn_spsummon_count_[duel_op], 15));

    auto is_field_eff_active = [](effect *pe) -> bool {
      if (!pe || !(pe->type & EFFECT_TYPE_FIELD) || !pe->is_flag(EFFECT_FLAG_PLAYER_TARGET)) {
        return false;
      }
      // Pure C++ status check (never call pe->is_available() here: it invokes Lua and mutates field_id/status!)
      if (!pe->is_flag(EFFECT_FLAG_FIELD_ONLY)) {
        ::card *h = pe->handler;
        if (!h || h->current.controler == PLAYER_NONE) return false;
        if ((pe->reset_flag & RESET_PHASE) == 0) {
          if (!h->get_status(STATUS_EFFECT_ENABLED) && !pe->is_flag(EFFECT_FLAG_IMMEDIATELY_APPLY)) return false;
          if ((h->current.location & LOCATION_ONFIELD) && !(h->current.position & POS_FACEUP)) return false;
          if (h->get_status(STATUS_FORBIDDEN | STATUS_BATTLE_DESTROYED)) return false;
          if (!pe->is_flag(EFFECT_FLAG_CANNOT_DISABLE) && h->get_status(STATUS_DISABLED)) return false;
        }
      }
      return true;
    };

    auto has_player_lock = [&](uint32_t eff_code, PlayerId target_p, bool &has_partial) -> bool {
      auto range = gf->effects.aura_effect.equal_range(eff_code);
      bool found = false;
      for (auto it = range.first; it != range.second; ++it) {
        effect *pe = it->second;
        if (!is_field_eff_active(pe)) {
          continue;
        }
        ::card *h = pe->handler;
        uint8_t hp = h ? h->current.controler : pe->effect_owner;
        bool affects = (hp == target_p) ? (pe->s_range != 0) : (pe->o_range != 0);
        if (affects) {
          found = true;
          if (pe->target != 0) has_partial = true;
        }
      }
      return found;
    };

    bool dummy_p = false, partial_ss = false;
    uint8_t rmask = 0;
    if (has_player_lock(EFFECT_CANNOT_SPECIAL_SUMMON, duel_me, partial_ss)) rmask |= (1u << 0);
    if (has_player_lock(EFFECT_CANNOT_SUMMON, duel_me, dummy_p)) rmask |= (1u << 1);
    if (has_player_lock(EFFECT_CANNOT_ACTIVATE, duel_me, dummy_p)) rmask |= (1u << 2);
    if (has_player_lock(EFFECT_CANNOT_ATTACK, duel_me, dummy_p) ||
        has_player_lock(EFFECT_CANNOT_BP, duel_me, dummy_p)) rmask |= (1u << 3);
    if (has_player_lock(EFFECT_CANNOT_DRAW, duel_me, dummy_p) ||
        has_player_lock(EFFECT_CANNOT_TO_HAND, duel_me, dummy_p)) rmask |= (1u << 4);
    if (partial_ss) rmask |= (1u << 5);
    if (has_player_lock(EFFECT_CANNOT_DRAW, duel_op, dummy_p) ||
        has_player_lock(EFFECT_CANNOT_TO_HAND, duel_op, dummy_p)) rmask |= (1u << 6);
    if (has_player_lock(EFFECT_CANNOT_SPECIAL_SUMMON, duel_op, dummy_p)) rmask |= (1u << 7);
    dyn(10) = rmask;

    dyn(11) = msg_to_id(msg_);
    dyn(12) = (ms_idx_ >= 0) ? static_cast<uint8_t>(std::min(ms_min_, 15)) : 0;
    dyn(13) = (ms_idx_ >= 0) ? static_cast<uint8_t>(std::min(ms_max_, 15)) : 0;
    dyn(14) = (ms_idx_ >= 0) ? static_cast<uint8_t>(std::min(ms_idx_, 15)) : 0;
    dyn(15) = 0;
    dyn(20) = (choose_turn_order_ ? (coin_winner_seat_ == ext_seat(duel_me)) : (duel_me == 0)) ? 1 : 0;

    // Phase B.3: Active Set Infinite Impermanence negated columns (observer coords 0..4) + disabled zones
    uint8_t imperm_mask = 0;
    auto dis_range = gf->effects.aura_effect.equal_range(EFFECT_DISABLE);
    for (auto it = dis_range.first; it != dis_range.second; ++it) {
      effect *pe = it->second;
      if (!pe || !(pe->type & EFFECT_TYPE_FIELD)) continue;
      ::card *oh = pe->owner;
      if (!oh || oh->data.code != 10045474) continue;
      if ((pe->s_range & LOCATION_SZONE) == 0 || pe->label.empty()) continue;
      int seq = static_cast<int>(pe->label[0]);
      if (seq < 0 || seq > 4) continue;
      uint8_t hp = pe->get_handler_player();
      int col = (hp == duel_me) ? seq : (4 - seq);
      imperm_mask |= static_cast<uint8_t>(1u << col);
    }
    uint8_t dis_flags = 0;
    uint32_t fd_me = (duel_me == 0) ? (field_disabled_mask_ & 0xffffu) : (field_disabled_mask_ >> 16);
    uint32_t fd_op = (duel_op == 0) ? (field_disabled_mask_ & 0xffffu) : (field_disabled_mask_ >> 16);
    uint32_t my_dis = gf->player[duel_me].disabled_location | fd_me;
    uint32_t op_dis = gf->player[duel_op].disabled_location | fd_op;
    if ((my_dis & 0x7fu) != 0) dis_flags |= (1u << 5);
    if ((my_dis & 0x1f00u) != 0) dis_flags |= (1u << 6);
    if ((op_dis & 0x1f7fu) != 0) dis_flags |= (1u << 7);
    dyn(21) = static_cast<uint8_t>((imperm_mask & 0x1fu) | dis_flags);

    // Phase B.4: Priority-Window Toggle Reading (strictly observable flash cues, zero card-ID leakage)
    uint8_t fmask = toggle_flash_mask_[duel_me];
    uint8_t fcnt = static_cast<uint8_t>(std::min<uint8_t>(toggle_flash_count_[duel_me], 15));
    uint8_t silent_flags = 0;
    int my_tot_sum = static_cast<int>(turn_summon_count_[duel_me]) + static_cast<int>(turn_spsummon_count_[duel_me]);
    bool in_bp = (current_phase_ >= PHASE_BATTLE_START && current_phase_ <= PHASE_BATTLE);
    if (duel_me == tp_ && my_tot_sum >= 5 && ((fmask & (1u << 3)) == 0)) silent_flags |= (1u << 4);
    if (duel_me == tp_ && in_bp && ((fmask & (1u << 4)) == 0)) silent_flags |= (1u << 5);
    if (duel_me == tp_ && my_tot_sum >= 1 && fcnt == 0) silent_flags |= (1u << 6);
    if (csz > 0 && ((fmask & (1u << 5)) == 0)) silent_flags |= (1u << 7);
    dyn(22) = fmask;
    dyn(23) = static_cast<uint8_t>((fcnt & 0x0fu) | silent_flags);

    // Phase C: obs:dyn_[24..47] (strictly public, zero-init residual in DynStateEncoderP2)
    dyn(24) = pc_.last_hint_selectmsg;
    if (!pc_.chain_stack.empty()) {
      const auto &ctop = pc_.chain_stack.back();
      dyn(25) = static_cast<uint8_t>((ctop.eff_idx & 0x0fu) | (ctop.negated ? 0x10u : 0u) | (ctop.disabled ? 0x20u : 0u));
      if (csz >= 3) {
        const auto &c3 = cc[csz - 3];
        ::card *hc3 = c3.triggering_effect ? c3.triggering_effect->get_handler() : nullptr;
        if (hc3) {
          CardId c3id = c_get_card_id(hc3->data.code);
          dyn(26) = static_cast<uint8_t>(c3id >> 8);
          dyn(27) = static_cast<uint8_t>(c3id & 0xffu);
        }
      }
    }
    // Public Battle-Phase ATK-vs-LP delta + exact non-overlay MZone counts (excludes Xyz materials!)
    int my_mz_cnt = 0, op_mz_cnt = 0, my_atk_sum = 0, my_max_atk = 0, my_atk_cnt = 0;
    int op_max_stat = 0;
    bool op_has_def = false;
    for (::card *mc : gf->player[duel_me].list_mzone) {
      if (!mc) continue;
      my_mz_cnt++;
      if ((mc->current.position & POS_FACEUP_ATTACK) && (duel_me != tp_ || mc->is_capable_attack())) {
        int a = std::max(0, mc->get_attack());
        my_atk_sum += a;
        if (a > my_max_atk) my_max_atk = a;
        my_atk_cnt++;
      }
    }
    for (::card *oc : gf->player[duel_op].list_mzone) {
      if (!oc) continue;
      op_mz_cnt++;
      bool is_fd = (oc->current.position & POS_FACEDOWN) != 0;
      bool in_def = (oc->current.position & POS_DEFENSE) != 0;
      if (in_def) op_has_def = true;
      int st = is_fd ? 2000 : std::max(0, in_def ? oc->get_defense() : oc->get_attack());
      if (st > op_max_stat) op_max_stat = st;
    }
    int op_lp = std::max(0, live_lp(duel_op));
    if (my_atk_cnt > 0) {
      int bkt = std::clamp((my_atk_sum - op_lp) / 500 + 10, 1, 20);
      bool can_attack_now = (turn_count_ > 1) && (duel_me == tp_) && (current_phase_ < PHASE_MAIN2);
      bool lethal = can_attack_now && (
                    (op_mz_cnt == 0 && my_atk_sum >= op_lp) ||
                    (op_mz_cnt == 1 && !op_has_def && my_max_atk >= op_max_stat && (my_atk_sum - op_max_stat) >= op_lp));
      dyn(28) = static_cast<uint8_t>(bkt | (lethal ? 0x80u : 0u));
    }
    dyn(29) = pc_.attack_state;
    // Resolved lingering floodgate / draw-handtrap flags (distinguishes resolved Maxx C from Ashed!)
    uint8_t ling = 0;
    if (pc_.lingering_draw_ht[duel_me] & 1u) ling |= (1u << 0);
    if (pc_.lingering_draw_ht[duel_op] & 1u) ling |= (1u << 1);
    if (pc_.lingering_draw_ht[duel_me] & 2u) ling |= (1u << 2);
    if (pc_.lingering_draw_ht[duel_op] & 2u) ling |= (1u << 3);
    if (pc_.linger_banish_gy > 0 || gf->effects.aura_effect.count(EFFECT_TO_GRAVE_REDIRECT) > 0) ling |= (1u << 4);
    if (pc_.linger_no_banish > 0 || gf->effects.aura_effect.count(EFFECT_CANNOT_REMOVE) > 0) ling |= (1u << 5);
    if (pc_.linger_no_trap[duel_me] > 0) ling |= (1u << 6);
    if (pc_.linger_droll > 0) ling |= (1u << 7);
    dyn(30) = ling;
    // Specific active self-lock card ID + ED lock type mask
    uint32_t lk_code = pc_.last_lock_code[duel_me];
    uint8_t ed_lmask = 0;
    if (rmask & (1u << 0)) ed_lmask |= (partial_ss ? (1u << 4) : (1u << 5));
    auto ss_r = gf->effects.aura_effect.equal_range(EFFECT_CANNOT_SPECIAL_SUMMON);
    for (auto it = ss_r.first; it != ss_r.second; ++it) {
      effect *pe = it->second;
      if (is_field_eff_active(pe) && pe->owner && pe->owner->data.code > 0) {
        ::card *lh = pe->handler;
        uint8_t lhp = lh ? lh->current.controler : pe->effect_owner;
        bool aff_me = (lhp == duel_me) ? (pe->s_range != 0) : (pe->o_range != 0);
        if (aff_me) {
          lk_code = pe->owner->data.code;
          if (pe->target == 0) ed_lmask |= (1u << 5);
        }
      }
    }
    if (lk_code > 0) {
      CardId lcid = c_get_card_id(lk_code);
      dyn(31) = static_cast<uint8_t>(lcid >> 8);
      dyn(32) = static_cast<uint8_t>(lcid & 0xffu);
    }
    dyn(33) = ed_lmask;
    dyn(34) = pc_.select_sum_target;
    dyn(35) = static_cast<uint8_t>(std::min(my_mz_cnt, 15));
    dyn(36) = static_cast<uint8_t>(std::min(op_mz_cnt, 15));
  }

  const SpecInfo& find_spec_info(SpecInfos &spec_infos, const std::string &spec) {
    static const SpecInfo kZeroSpecInfo{0, 0};
    uint32_t skey = parse_spec_key(spec);
    auto it = spec_infos.find(skey);
    if (it == spec_infos.end()) {
      if (verbose_) {
        show_deck(0);
        show_deck(1);
        show_buffer();
        show_turn();
        fmt::println("MS: idx: {}, mode: {}, min: {}, max: {}, must: {}, specs: {}, combs: {}", ms_idx_, ms_mode_, ms_min_, ms_max_, ms_must_, ms_specs_, ms_combs_);
        fmt::println("Spec: {}, Spec2index:", spec);
        for (auto &[k, v] : spec_infos) {
          fmt::print("{}: {} {}, ", k, v.index, v.cid);
        }
        fmt::print("\n");
      }
      return kZeroSpecInfo;
    }
    return it->second;
  }

  void _set_obs_action_spec(
    TArray<uint8_t> &feat, int i, int idx) {
    feat(i, 0) = static_cast<uint8_t>(idx);
  }

  void _set_obs_action_card_id(
    TArray<uint8_t> &feat, int i, CardId cid) {
    feat(i, 1) = static_cast<uint8_t>(cid >> 8);
    feat(i, 2) = static_cast<uint8_t>(cid & 0xff);
  }

  void _set_obs_action_msg(TArray<uint8_t> &feat, int i, int msg) {
    feat(i, 3) = msg_to_id(msg);
  }

  void _set_obs_action_act(TArray<uint8_t> &feat, int i, ActionAct act) {
    feat(i, 4) = static_cast<uint8_t>(act);
  }

  void _set_obs_action_finish(TArray<uint8_t> &feat, int i) {
    feat(i, 5) = 1;
  }

  void _set_obs_action_effect(TArray<uint8_t> &feat, int i, int effect) {
    // 0: None
    // 1: default
    // 2-15: card effect
    // 16+: system
    if (effect == -1) {
      effect = 0;
    } else if (effect == 0) {
      effect = 1;
    } else if (effect >= CARD_EFFECT_OFFSET) {
      effect = effect - CARD_EFFECT_OFFSET + 2;
    } else {
      effect = system_string_to_id(effect);
    }
    feat(i, 6) = static_cast<uint8_t>(effect);
  }

  void _set_obs_action_phase(TArray<uint8_t> &feat, int i, ActionPhase phase){
    feat(i, 7) = static_cast<uint8_t>(phase);
  }

  void _set_obs_action_position(TArray<uint8_t> &feat, int i, uint8_t position) {
    feat(i, 8) = position_to_id(position);
  }

  void _set_obs_action_number(TArray<uint8_t> &feat, int i, uint8_t number) {
    feat(i, 9) = number;
  }

  void _set_obs_action_place(TArray<uint8_t> &feat, int i, ActionPlace place) {
    feat(i, 10) = static_cast<uint8_t>(place);
  }

  void _set_obs_action_attrib(TArray<uint8_t> &feat, int i, uint8_t attrib) {
    feat(i, 11) = attribute_to_id(attrib);
  }

  void _set_obs_action(TArray<uint8_t> &feat, int i, const LegalAction &action) {
    auto msg = action.msg_;
    _set_obs_action_msg(feat, i, msg);
    _set_obs_action_card_id(feat, i, action.cid_);
    if (msg == MSG_SELECT_CARD || msg == MSG_SELECT_TRIBUTE ||
        msg == MSG_SELECT_SUM || msg == MSG_SELECT_UNSELECT_CARD) {
      if (action.finish_) {
        _set_obs_action_finish(feat, i);
      } else if (action.act_ == ActionAct::Cancel) {
        _set_obs_action_act(feat, i, action.act_);
      } else {
        _set_obs_action_spec(feat, i, action.spec_index_);
      }
    } else if (msg == MSG_SELECT_POSITION) {
      _set_obs_action_position(feat, i, action.position_);
    } else if (msg == MSG_SELECT_EFFECTYN) {
      _set_obs_action_spec(feat, i, action.spec_index_);
      _set_obs_action_act(feat, i, action.act_);
      _set_obs_action_effect(feat, i, action.effect_);
    } else if (msg == MSG_SELECT_YESNO || msg == MSG_SELECT_OPTION) {
      _set_obs_action_act(feat, i, action.act_);
      _set_obs_action_effect(feat, i, action.effect_);
    } else if (
      msg == MSG_SELECT_BATTLECMD ||
      msg == MSG_SELECT_IDLECMD ||
      msg == MSG_SELECT_CHAIN) {
      _set_obs_action_phase(feat, i, action.phase_);
      _set_obs_action_spec(feat, i, action.spec_index_);
      _set_obs_action_act(feat, i, action.act_);
      _set_obs_action_effect(feat, i, action.effect_);
      if (msg == MSG_SELECT_CHAIN && action.number_ != 0) {
        _set_obs_action_number(feat, i, action.number_);
      }
    } else if (msg == MSG_SELECT_PLACE || msg == MSG_SELECT_DISFIELD) {
      _set_obs_action_place(feat, i, action.place_);
      if (action.act_ != ActionAct::None) {
        _set_obs_action_act(feat, i, action.act_);
      }
    } else if (msg == MSG_ANNOUNCE_CARD) {
      // card id, already set
    } else if (msg == MSG_ANNOUNCE_ATTRIB) {
      _set_obs_action_attrib(feat, i, action.attribute_);
    } else if (msg == MSG_ANNOUNCE_NUMBER) {
      _set_obs_action_number(feat, i, action.number_);
    } else if (msg == MSG_CHAINING || msg == MSG_CONFIRM_CARDS) {
      _set_obs_action_act(feat, i, action.act_);
      _set_obs_action_effect(feat, i, action.effect_);
    } else if (msg == MSG_ANNOUNCE_RACE) {
      // Encode race index 1..26 safely in effect slot (200 + idx, within embed(256))
      feat(i, 6) = static_cast<uint8_t>(200 + std::min<int>(action.number_, 50));
    } else if (msg == MSG_SELECT_COUNTER || msg == MSG_SORT_CARD) {
      _set_obs_action_spec(feat, i, action.spec_index_);
      _set_obs_action_act(feat, i, action.act_);
    } else {
      throw std::runtime_error("Unsupported message " + msg_to_string(msg));
    }
  }

  CardId spec_to_card_id(const std::string &spec, PlayerId player) {
    PlayerId viewer = player;
    uint32_t skey = parse_spec_key(spec);
    if (skey == kInvalidSpecKey) return 0;
    bool opponent = ((skey >> 24) & 0xffu) != 0;
    uint8_t loc = static_cast<uint8_t>((skey >> 16) & 0xffu);
    uint8_t seq = static_cast<uint8_t>((skey >> 8) & 0xffu);
    uint8_t pos = static_cast<uint8_t>(skey & 0xffu);
    if (opponent) {
      player = static_cast<PlayerId>(1 - player);
    }
    const ::card *pc = find_ocg_card(
        player, loc, seq, (loc & LOCATION_OVERLAY) ? static_cast<int>(pos) : -1);
    if (!pc) return 0;
    if (opponent && !(loc & LOCATION_OVERLAY)) {
      bool hide = (loc != LOCATION_GRAVE) && ((pc->current.position & POS_FACEUP) == 0);
      if (hide && !is_revealed_to(viewer, pc)) {
        return 0;
      }
    }
    return c_get_card_id(pc->data.code);
  }

  void _set_obs_actions(TArray<uint8_t> &feat, const std::vector<LegalAction> &actions) {
    for (int i = 0; i < actions.size(); ++i) {
      _set_obs_action(feat, i, actions[i]);
    }
  }


  void str_to_uint16(const char* src, uint16_t* dest) {
      for (int i = 0; i < strlen(src); i += 1) {
        dest[i] = src[i];
      }

      // Add null terminator
      dest[strlen(src) + 1] = '\0';
  }

  void ReplayWriteInt8(int8_t value) {
    fwrite(&value, sizeof(value), 1, fp_);
  }

  void ReplayWriteInt32(int32_t value) {
    fwrite(&value, sizeof(value), 1, fp_);
  }

  // ygopro-core API
  intptr_t YGO_CreateDuel(uint32_t seed) {
    std::mt19937 rnd(seed);
    // return create_duel(rnd());
    duel* pduel = new duel();
    pduel->random.seed(rnd());
    return (intptr_t)pduel;
  }

  void YGO_SetPlayerInfo(intptr_t pduel, int32 playerid, int32 lp, int32 startcount, int32 drawcount) const {
    set_player_info(pduel, playerid, lp, startcount, drawcount);
  }

  void YGO_NewCard(intptr_t pduel, uint32 code, uint8 owner, uint8 playerid, uint8 location, uint8 sequence, uint8 position) const {
    new_card(pduel, code, owner, playerid, location, sequence, position);
  }

  void YGO_StartDuel(intptr_t pduel, int32 options) const {
    start_duel(pduel, options);
  }

  void YGO_EndDuel(intptr_t pduel) const {
    // end_duel(pduel);
    duel* pd = (duel*)pduel;
    delete pd;
  }

  int32 YGO_GetMessage(intptr_t pduel, byte* buf) {
    return get_message(pduel, buf);
  }

  uint32 YGO_Process(intptr_t pduel) {
    return process(pduel);
  }

  int32 YGO_QueryCard(intptr_t pduel, uint8 playerid, uint8 location, uint8 sequence, int32 query_flag, byte* buf) {
    return query_card(pduel, playerid, location, sequence, query_flag, buf, 0);
  }

  int32 YGO_QueryFieldCount(intptr_t pduel, uint8 playerid, uint8 location) {
    return query_field_count(pduel, playerid, location);
  }

  int32 YGO_QueryFieldCard(intptr_t pduel, uint8 playerid, uint8 location, uint32 query_flag, byte* buf) {
    return query_field_card(pduel, playerid, location, query_flag, buf, 0);
  }

  void YGO_SetResponsei(intptr_t pduel, int32 value) {
    if (record_) {
      ReplayWriteInt8(4);
      ReplayWriteInt32(value);
    }
    set_responsei(pduel, value);
  }

  void YGO_SetResponseb(intptr_t pduel, byte* buf) {
    if (record_) {
      switch (msg_) {
        case MSG_SORT_CARD:
          ReplayWriteInt8(1);
          fwrite(buf, 1, 1, fp_);
          break;
        case MSG_SELECT_COUNTER:
          ReplayWriteInt8(2 * n_counters_);
          fwrite(buf, 2 * n_counters_, 1, fp_);
          break;
        case MSG_SELECT_PLACE:
        case MSG_SELECT_DISFIELD:
          ReplayWriteInt8(3);
          fwrite(buf, 3, 1, fp_);
          break;
        default:
          ReplayWriteInt8(buf[0] + 1);
          fwrite(buf, buf[0] + 1, 1, fp_);
          break;
      }
    }
    set_responseb(pduel, buf);
  }

  // ygopro-core API

  void show_decision(int idx) {
    std::string s;
    const auto& a = legal_actions_[idx];
    if (!a.spec_.empty()) {
      s = a.spec_;
    } else if (a.place_ != ActionPlace::None) {
      s = action_place_to_string(a.place_);
    } else if (a.position_ != 0) {
      s = position_to_string(a.position_);
    } else {
      s = fmt::format("{}", a);
    }
    fmt::print("Player {} chose \"{}\" in {}\n", to_play_, s, legal_actions_);
  }

  std::tuple<std::vector<CardCode>, std::vector<CardCode>, std::string>
  load_deck_named(
    intptr_t pduel, PlayerId player, const std::string &deck_name_in,
    std::mt19937& gen, bool shuffle = true) const {
    std::string deck_name = resolve_deck_name(deck_name_in, gen);
    std::vector<CardCode> main_deck = main_decks_.at(deck_name);
    std::vector<CardCode> extra_deck = extra_decks_.at(deck_name);

    if (verbose_) {
      fmt::println("{} {}: {}, main({}), extra({})", player, nickname_[player],
        deck_name, main_deck.size(), extra_deck.size());
    }

    if (shuffle) {
      std::shuffle(main_deck.begin(), main_deck.end(), gen);
    }

    for (int i = 0; i < main_deck.size(); i++) {
      YGO_NewCard(pduel, main_deck[i], player, player, LOCATION_DECK, 0,
               POS_FACEDOWN_DEFENSE);
    }

    for (int i = int(extra_deck.size()) - 1; i >= 0; --i) {
      YGO_NewCard(pduel, extra_deck[i], player, player, LOCATION_EXTRA, 0,
               POS_FACEDOWN_DEFENSE);
    }

    return {main_deck, extra_deck, deck_name};
  }

  std::tuple<std::vector<CardCode>, std::vector<CardCode>, std::string>
  load_deck(
    intptr_t pduel, PlayerId player, std::mt19937& gen, bool shuffle = true) const {
    std::string deck_name = player == 0 ? deck1_ : deck2_;
    return load_deck_named(pduel, player, deck_name, gen, shuffle);
  }

  void next() {
    int proc_iters = 0;
    constexpr int kMaxProcIters = 10000;
    constexpr int kMaxInnerIters = 4096;
    while (duel_started_) {
      if (eng_flag_ == PROCESSOR_END) {
        break;
      }
      if (++proc_iters > kMaxProcIters) {
        static std::atomic<uint64_t> loop_prints{0};
        g_profile_stats.env_exceptions.fetch_add(1, std::memory_order_relaxed);
        if (loop_prints.fetch_add(1, std::memory_order_relaxed) < 20) {
          std::fprintf(
              stderr,
              "[ocgcore:loop_guard] Aborting infinite loop (>%d iters) in %s vs %s (turn=%d, msg=%d, step=%d)\n",
              kMaxProcIters, deck_name_[0].c_str(), deck_name_[1].c_str(),
              static_cast<int>(turn_count_), static_cast<int>(msg_),
              static_cast<int>(step_count_));
          std::fflush(stderr);
        }
        _duel_end(2, 0);
        ret_reward_ = 0.0f;
        break;
      }
      uint32_t res;
      {
        OcgLogScope _log_scope(deck_name_[0].c_str(), deck_name_[1].c_str(),
                               static_cast<int>(turn_count_),
                               static_cast<int>(step_count_),
                               static_cast<int>(msg_));
        res = YGO_Process(pduel_);
      }
#ifdef YGOAI_CORE_GUARD_V4
      if (int _trip = ygoai_is_proc_tripped()) {
        static std::atomic<uint64_t> guard_prints{0};
        if (guard_prints.fetch_add(1, std::memory_order_relaxed) < 64) {
          const char *_rname = (_trip == 1) ? "instr" : (_trip == 2) ? "group" : "proc";
          std::fprintf(
              stderr,
              "[ocgcore:guard_abort reason=%s decks=%s vs %s turn=%d step=%d msg=%d "
              "totals=(ins=%llu grp=%llu proc=%llu) maxG=%llu maxT=%llu]\n",
              _rname, deck_name_[0].c_str(), deck_name_[1].c_str(),
              static_cast<int>(turn_count_), static_cast<int>(step_count_),
              static_cast<int>(msg_),
              static_cast<unsigned long long>(ygoai_get_lua_instr_trips()),
              static_cast<unsigned long long>(ygoai_get_lua_group_trips()),
              static_cast<unsigned long long>(ygoai_get_proc_guard_trips()),
              static_cast<unsigned long long>(ygoai_get_max_seen_groups()),
              static_cast<unsigned long long>(ygoai_get_max_lua_ticks()));
          std::fflush(stderr);
        }
        if (duel_started_) {
          _duel_end(2, 0);
        }
        ret_reward_ = 0.0f;
        break;
      }
#endif
      dl_ = res & PROCESSOR_BUFFER_LEN;
      eng_flag_ = res & PROCESSOR_FLAG;

      if (dl_ == 0) {
        continue;
      }
      YGO_GetMessage(pduel_, data_);
      dp_ = 0;
      int inner_iters = 0;
      while ((dp_ < dl_) || (ms_idx_ != -1)) {
        if (++inner_iters > kMaxInnerIters) {
          static std::atomic<uint64_t> inner_prints{0};
          g_profile_stats.env_exceptions.fetch_add(1, std::memory_order_relaxed);
          if (inner_prints.fetch_add(1, std::memory_order_relaxed) < 20) {
            std::fprintf(
                stderr,
                "[ocgcore:inner_loop_guard] Aborting inner loop (>%d iters) in %s vs %s (turn=%d, msg=%d)\n",
                kMaxInnerIters, deck_name_[0].c_str(), deck_name_[1].c_str(),
                static_cast<int>(turn_count_), static_cast<int>(msg_));
            std::fflush(stderr);
          }
          _duel_end(2, 0);
          ret_reward_ = 0.0f;
          break;
        }
        if (ms_idx_ != -1) {
          handle_multi_select();
        } else {
          handle_message();
          if (legal_actions_.empty()) {
            continue;
          }
        }
        if ((play_mode_ == kSelfPlay) || (to_play_ == duel_player(ai_player_))) {
          if (legal_actions_.size() == 1) {
            g_profile_stats.single_action_skips.fetch_add(
                1, std::memory_order_relaxed);
            auto la = legal_actions_[0];
            la.msg_ = msg_;
            if (la.cid_ == 0 && !la.spec_.empty()) {
              la.cid_ = spec_to_card_id(la.spec_, to_play_);
            }
            if (public_event_history_ && la.act_ != ActionAct::Cancel) {
              LegalAction pub_act = la;
              if (!is_spec_publicly_visible(pub_act, to_play_)) {
                pub_act.cid_ = 0;
              }
              push_public_event(to_play_, pub_act);
            }
            callback_(0);
            if (ms_idx_ < 0) {
              pc_.last_hint_selectmsg = 0;
              pc_.select_sum_target = 0;
              pc_.selected_cards.clear();
            }
            if (to_play_ < 2 && msg_ != MSG_SELECT_PLACE && msg_ != MSG_SELECT_DISFIELD) {
              if (la.act_ != ActionAct::None) {
                last_chosen_act_[to_play_] = la.act_;
              }
              if (la.cid_ != 0) {
                last_chosen_cid_[to_play_] = la.cid_;
              }
            }
            update_history_actions(to_play_, la);
            if (verbose_) {
              show_decision(0);
            }
          } else {
            return;
          }
        } else {
          auto idx = players_[to_play_]->think(legal_actions_);
          callback_(idx);
          if (verbose_) {
            show_decision(idx);
          }
        }
      }
    }
    done_ = true;
    legal_actions_.clear();
  }

  uint8_t read_u8() { return data_[dp_++]; }

  uint16_t read_u16() {
    uint16_t v = *reinterpret_cast<uint16_t *>(data_ + dp_);
    dp_ += 2;
    return v;
  }

  uint32 read_u32() {
    uint32 v = *reinterpret_cast<uint32_t *>(data_ + dp_);
    dp_ += 4;
    return v;
  }

  uint32 q_read_u8() {
    uint8_t v = *reinterpret_cast<uint8_t *>(query_buf_ + qdp_);
    qdp_ += 1;
    return v;
  }

  uint32 q_read_u32() {
    uint32_t v = *reinterpret_cast<uint32_t *>(query_buf_ + qdp_);
    qdp_ += 4;
    return v;
  }

  CardCode get_card_code(PlayerId player, uint8_t loc, uint8_t seq) {
    int32_t flags = QUERY_CODE;
    int32_t bl = YGO_QueryCard(pduel_, player, loc, seq, flags, query_buf_);
    qdp_ = 0;
    if (bl <= 0) {
      throw std::runtime_error("[get_card_code] Invalid card");
    }
    qdp_ += 8;
    return q_read_u32();
  }

  Card get_card(PlayerId player, uint8_t loc, uint8_t seq) {
    int32_t flags = QUERY_CODE | QUERY_ATTACK | QUERY_DEFENSE | QUERY_POSITION |
                    QUERY_LEVEL | QUERY_RANK | QUERY_LSCALE | QUERY_RSCALE |
                    QUERY_LINK;
    int32_t bl = YGO_QueryCard(pduel_, player, loc, seq, flags, query_buf_);
    qdp_ = 0;
    if (bl <= 0) {
      show_deck(0);
      show_deck(1);
      show_turn();
      show_buffer();
      auto s = fmt::format("[get_card] Invalid card (bl <= 0), player: {}, loc: {}, seq: {}", player, loc, seq);
      throw std::runtime_error(s);
    }
    uint32_t f = q_read_u32();
    if (f == LEN_EMPTY) {
      return Card();
    }
    f = q_read_u32();
    CardCode code = q_read_u32();
    Card c = c_get_card(code);
    uint32_t position = q_read_u32();
    c.set_location(position);
    uint32_t level = q_read_u32();
    if ((level & 0xff) > 0) {
      c.level_ = level & 0xff;
    }
    uint32_t rank = q_read_u32();
    if ((rank & 0xff) > 0) {
      c.level_ = rank & 0xff;
    }
    c.attack_ = q_read_u32();
    c.defense_ = q_read_u32();
    c.lscale_ = q_read_u32();
    c.rscale_ = q_read_u32();
    uint32_t link = q_read_u32();
    uint32_t link_marker = q_read_u32();
    if ((link & 0xff) > 0) {
      c.level_ = link & 0xff;
    }
    if (link_marker > 0) {
      c.defense_ = link_marker;
    }
    return c;
  }

  std::vector<Card> get_cards_in_location(PlayerId player, uint8_t loc) {
    int32_t flags = QUERY_CODE | QUERY_POSITION | QUERY_LEVEL | QUERY_RANK |
                    QUERY_ATTACK | QUERY_DEFENSE | QUERY_EQUIP_CARD |
                    QUERY_OVERLAY_CARD | QUERY_COUNTERS | QUERY_STATUS |
                    QUERY_LSCALE | QUERY_RSCALE | QUERY_LINK;
    int32_t bl = YGO_QueryFieldCard(pduel_, player, loc, flags, query_buf_);
    qdp_ = 0;
    std::vector<Card> cards;
    cards.reserve(64);
    while (true) {
      if (qdp_ >= bl) {
        break;
      }
      uint32_t f = q_read_u32();
      if (f == LEN_EMPTY) {
        continue;
        ;
      }
      f = q_read_u32();
      CardCode code = q_read_u32();
      Card c = c_get_card(code);

      uint8_t controller = q_read_u8();
      uint8_t location = q_read_u8();
      uint8_t sequence = q_read_u8();
      uint8_t position = q_read_u8();
      c.controler_ = controller;
      c.location_ = location;
      c.sequence_ = sequence;
      c.position_ = position;

      uint32_t level = q_read_u32();
      if ((level & 0xff) > 0) {
        c.level_ = level & 0xff;
      }
      uint32_t rank = q_read_u32();
      if ((rank & 0xff) > 0) {
        c.level_ = rank & 0xff;
      }
      c.attack_ = q_read_u32();
      c.defense_ = q_read_u32();

      // TODO(2): equip_target
      if (f & QUERY_EQUIP_CARD) {
        q_read_u32();
      }

      uint32_t n_xyz = q_read_u32();
      for (int i = 0; i < n_xyz; ++i) {
        auto code = q_read_u32();
        Card c_ = c_get_card(code);
        c_.controler_ = controller;
        c_.location_ = location | LOCATION_OVERLAY;
        c_.sequence_ = sequence;
        c_.position_ = i;
        cards.push_back(c_);
      }

      // TODO(2): counters
      uint32_t n_counters = q_read_u32();
      for (int i = 0; i < n_counters; ++i) {
        if (i == 0) {
          c.counter_ = q_read_u32();
        }
        else {
          q_read_u32();
        }
      }

      c.status_ = q_read_u32();
      c.lscale_ = q_read_u32();
      c.rscale_ = q_read_u32();

      uint32_t link = q_read_u32();
      uint32_t link_marker = q_read_u32();
      if ((link & 0xff) > 0) {
        c.level_ = link & 0xff;
      }
      if (link_marker > 0) {
        c.defense_ = link_marker;
      }
      cards.push_back(c);
    }
    return cards;
  }

  std::vector<Card> read_cardlist(bool extra = false, bool extra8 = false) {
    std::vector<Card> cards;
    auto count = read_u8();
    cards.reserve(count);
    for (int i = 0; i < count; ++i) {
      auto code = read_u32();
      auto controller = read_u8();
      auto loc = read_u8();
      auto seq = read_u8();
      auto card = get_card(controller, loc, seq);
      if (extra) {
        if (extra8) {
          card.data_ = read_u8();
        } else {
          card.data_ = read_u32();
        }
      }
      cards.push_back(card);
    }
    return cards;
  }

  std::vector<IdleCardSpec> read_cardlist_spec(PlayerId player, bool extra = false, bool extra8 = false) {
    std::vector<IdleCardSpec> card_specs;
    auto count = read_u8();
    card_specs.reserve(count);
    for (int i = 0; i < count; ++i) {
      CardCode code = read_u32();
      auto controller = read_u8();
      auto loc = read_u8();
      auto seq = read_u8();
      uint32_t data = 0;
      if (extra) {
        if (extra8) {
          data = read_u8();
        } else {
          data = read_u32();
        }
      }
      card_specs.push_back({code, ls_to_spec(loc, seq, 0, player != controller), data});
    }
    return card_specs;
  }

  std::tuple<CardCode, int> unpack_desc(CardCode code, uint32_t desc) {
    if (desc < DESCRIPTION_LIMIT) {
      return {0, desc};
    }
    CardCode code_ = desc >> 4;
    int idx = desc & 0xf;
    if (idx < 0 || idx >= 14) {
      fmt::print("Code: {}, Code_: {}, Desc: {}\n", code, code_, desc);
      show_deck(0);
      show_deck(1);
      show_buffer();
      show_turn();
      throw std::runtime_error("Invalid effect index: " + std::to_string(idx));
    }
    return {code_, idx + CARD_EFFECT_OFFSET};
  }

  std::string cardlist_info_for_player(const Card &card, PlayerId pl) {
    std::string spec = card.get_spec(pl);
    if (card.location_ == LOCATION_DECK) {
      spec = "deck";
    }
    if ((card.controler_ != pl) && (card.position_ & POS_FACEDOWN)) {
      return position_to_string(card.position_) + "card (" + spec + ")";
    }
    return card.name() + " (" + spec + ")";
  }

  inline void skip_bytes(int n) {
    if (n <= 0) return;
    dp_ = (dp_ + n <= dl_) ? (dp_ + n) : dl_;
  }

  #include "ygoenv/ygopro/ygopro_messages.inl"


  void _damage(uint8_t player, uint32_t amount) {
    lp_[player] -= amount;
    if (verbose_) {
      auto& lp = players_[player];
      lp->notify(fmt::format("Your lp decreased by {}, now {}", amount, lp_[player]));
      players_[1 - player]->notify(fmt::format("{}'s lp decreased by {}, now {}",
                                   lp->nickname_, amount, lp_[player]));
    }
  }

  void _recover(uint8_t player, uint32_t amount) {
    lp_[player] += amount;
    if (verbose_) {
      auto& lp = players_[player];
      lp->notify(fmt::format("Your lp increased by {}, now {}", amount, lp_[player]));
      players_[1 - player]->notify(fmt::format("{}'s lp increased by {}, now {}",
                                   lp->nickname_, amount, lp_[player]));
    }
  }

  static void encode_action_place(ActionPlace place, PlayerId player,
                                  uint8_t &plr, uint8_t &loc, uint8_t &seq) {
    int i = static_cast<int>(place);
    plr = player;
    if (i >= static_cast<int>(ActionPlace::MZone1) &&
        i <= static_cast<int>(ActionPlace::MZone7)) {
      loc = LOCATION_MZONE;
      seq = static_cast<uint8_t>(i - static_cast<int>(ActionPlace::MZone1));
    } else if (i >= static_cast<int>(ActionPlace::SZone1) &&
               i <= static_cast<int>(ActionPlace::SZone8)) {
      loc = LOCATION_SZONE;
      seq = static_cast<uint8_t>(i - static_cast<int>(ActionPlace::SZone1));
    } else if (i >= static_cast<int>(ActionPlace::OpMZone1) &&
               i <= static_cast<int>(ActionPlace::OpMZone7)) {
      plr = 1 - player;
      loc = LOCATION_MZONE;
      seq = static_cast<uint8_t>(i - static_cast<int>(ActionPlace::OpMZone1));
    } else if (i >= static_cast<int>(ActionPlace::OpSZone1) &&
               i <= static_cast<int>(ActionPlace::OpSZone8)) {
      plr = 1 - player;
      loc = LOCATION_SZONE;
      seq = static_cast<uint8_t>(i - static_cast<int>(ActionPlace::OpSZone1));
    }
  }

  ActionPlace choose_smart_place(PlayerId player,
                                 const std::vector<ActionPlace> &places) {
    bool all_own_mmz = true;
    bool all_own_st = true;
    bool all_own_emz = true;
    for (ActionPlace ap : places) {
      int i = static_cast<int>(ap);
      if (i < static_cast<int>(ActionPlace::MZone1) ||
          i > static_cast<int>(ActionPlace::MZone5)) {
        all_own_mmz = false;
      }
      if (i < static_cast<int>(ActionPlace::SZone1) ||
          i > static_cast<int>(ActionPlace::SZone5)) {
        all_own_st = false;
      }
      if (ap != ActionPlace::MZone6 && ap != ActionPlace::MZone7) {
        all_own_emz = false;
      }
    }

    if (!all_own_mmz && !all_own_st && !all_own_emz) {
      return prune_place_ >= 2 ? places[0] : ActionPlace::None;
    }

    bool opp_set_col[5] = {false, false, false, false, false};
    bool opp_emz_col[5] = {false, false, false, false, false};
    PlayerId opp = 1 - player;
    auto opp_sz = get_cards_in_location(opp, LOCATION_SZONE);
    for (const auto &c : opp_sz) {
      if (c.sequence_ < 5 && (c.position_ & POS_FACEDOWN)) {
        opp_set_col[4 - c.sequence_] = true;
      }
    }
    if (all_own_mmz) {
      auto opp_mz = get_cards_in_location(opp, LOCATION_MZONE);
      for (const auto &c : opp_mz) {
        if (c.sequence_ == 5) {
          opp_emz_col[3] = true;
        } else if (c.sequence_ == 6) {
          opp_emz_col[1] = true;
        }
      }
    }

    if (all_own_emz) {
      bool has6 = false, has7 = false;
      for (ActionPlace ap : places) {
        if (ap == ActionPlace::MZone6) has6 = true;
        if (ap == ActionPlace::MZone7) has7 = true;
      }
      if (has6 && has7) {
        return (opp_set_col[3] && !opp_set_col[1]) ? ActionPlace::MZone7
                                                   : ActionPlace::MZone6;
      }
      return places[0];
    }

    static constexpr int kMmzRank[5] = {3, 0, 2, 1, 4};  // pref order: {1,3,2,0,4}
    static constexpr int kStRank[5] = {3, 1, 0, 2, 4};   // pref order: {2,1,3,0,4}
    const int *ranks = all_own_mmz ? kMmzRank : kStRank;
    int base = all_own_mmz ? static_cast<int>(ActionPlace::MZone1)
                           : static_cast<int>(ActionPlace::SZone1);

    ActionPlace best = places[0];
    int best_score = 1000000;
    uint8_t imperm_col_mask = 0;
    if (all_own_st && pduel_ != 0) {
      duel *pd_p = reinterpret_cast<duel *>(pduel_);
      field *gf_p = pd_p ? pd_p->game_field : nullptr;
      if (gf_p) {
        auto dis_r = gf_p->effects.aura_effect.equal_range(EFFECT_DISABLE);
        for (auto it = dis_r.first; it != dis_r.second; ++it) {
          effect *pe = it->second;
          if (!pe || !(pe->type & EFFECT_TYPE_FIELD)) continue;
          ::card *oh = pe->owner;
          if (!oh || oh->data.code != 10045474 || (pe->s_range & LOCATION_SZONE) == 0 || pe->label.empty()) continue;
          int sq = static_cast<int>(pe->label[0]);
          if (sq >= 0 && sq <= 4) {
            int col = (pe->get_handler_player() == player) ? sq : (4 - sq);
            imperm_col_mask |= static_cast<uint8_t>(1u << col);
          }
        }
      }
    }
    for (ActionPlace ap : places) {
      int seq = static_cast<int>(ap) - base;
      int score = ranks[seq];
      if (opp_set_col[seq]) {
        score += 10;
      }
      if (all_own_st && ((imperm_col_mask >> seq) & 1u)) {
        score += 100;
      }
      if (all_own_mmz && opp_emz_col[seq]) {
        score += 2;
      }
      if (score < best_score) {
        best_score = score;
        best = ap;
      }
    }
    return best;
  }

  void _duel_end(uint8_t player, uint8_t reason) {
    winner_ = player;
    win_reason_ = reason;
    YGO_EndDuel(pduel_);

    duel_started_ = false;
  }
};

class YGOProEnv : public Env<YGOProEnvSpec> {
protected:
  const int max_episode_steps_;
  const int timeout_;

  int elapsed_step_;

  std::uniform_int_distribution<uint64_t> dist_int_;

  std::unique_ptr<BS::thread_pool> pools_[5];

  const int max_timeout_{5};

  std::vector<YGOProEnvImpl> env_impls_;

  bool done_{true};

public:
  YGOProEnv(const Spec &spec, int env_id)
      : Env<YGOProEnvSpec>(spec, env_id),
        max_episode_steps_(spec.config["max_episode_steps"_]),
        elapsed_step_(max_episode_steps_ + 1),
        timeout_(spec.config["timeout"_]),
        dist_int_(0, 0xffffffff) {
    env_impls_.reserve(max_timeout_);
    env_impls_.emplace_back(spec, dist_int_(gen_), env_id);
  }

  bool IsDone() override { return done_; }

  BS::thread_pool& get_pool(int idx) {
    if (idx < 0 || idx >= max_timeout_) {
      throw std::runtime_error("Invalid pool index");
    }
    if (!pools_[idx]) {
      pools_[idx] = std::make_unique<BS::thread_pool>(1);
    }
    return *pools_[idx];
  }

  void handle_timeout() {
    env_impls_.emplace_back(spec_, dist_int_(gen_), env_id_);
    if (env_impls_.capacity() > max_timeout_) {
      throw std::runtime_error("Too many timeouts");
    }
    done_ = true;
    State state = Allocate();
    state["reward"_] = 1.0;
    state["info:to_play"_] = 1;
    state["info:is_selfplay"_] = 1;
    state["info:win_reason"_] = 1;
    state["info:num_options"_] = 1;
    state["obs:global_"_][22] = uint8_t(1);
  }

  void handle_env_exception(const char *where, const char *err_msg) {
    uint64_t cnt = g_profile_stats.env_exceptions.fetch_add(1, std::memory_order_relaxed) + 1;
    if (cnt <= 20 || (cnt % 100) == 0) {
      fmt::println("[YGOProEnv:E4] Isolated {} exception #{} in env {}: {}",
                   where, cnt, env_id_, err_msg);
    }
    if (!env_impls_.empty()) {
      env_impls_.pop_back();
    }
    env_impls_.emplace_back(spec_, dist_int_(gen_), env_id_);
    done_ = true;
    elapsed_step_ = max_episode_steps_ + 1;
    State state = Allocate();
    state["obs:cards_"_].Zero();
    state["obs:card_ext_"_].Zero();
    state["obs:global_"_].Zero();
    state["obs:dyn_"_].Zero();
    state["obs:actions_"_].Zero();
    state["obs:h_actions_"_].Zero();
    state["obs:mask_"_].Zero();
    state["reward"_] = 0.0f;
    state["discount"_] = 1.0f;
    state["trunc"_] = true;
    state["info:to_play"_] = 0;
    state["info:is_selfplay"_] = 1;
    state["info:win_reason"_] = 0;
    state["info:num_options"_] = 1;
    state["obs:global_"_][22] = uint8_t(1);
  }

  void Reset() override {
    int idx = static_cast<int>(env_impls_.size()) - 1;
    try {
      if (timeout_ <= 0) {
        env_impls_[idx].reset();
      } else {
        auto& pool = get_pool(idx);
        auto fut = pool.submit_task([this, idx]() {
          env_impls_[idx].reset();
        });
        if (fut.wait_for(std::chrono::seconds(timeout_)) != std::future_status::ready) {
          throw std::runtime_error("Reset timeout");
        }
        fut.get();
      }
      auto &env_impl = env_impls_[idx];
      elapsed_step_ = 0;
      done_ = env_impl.done();
      State state = Allocate();
      env_impl.WriteState(state);
      if (env_impl.truncated()) {
        state["trunc"_] = true;
        state["discount"_] = 1.0f;
      }
    } catch (const std::exception &e) {
      handle_env_exception("Reset", e.what());
    } catch (...) {
      handle_env_exception("Reset", "unknown C++ exception");
    }
  }

  void Step(const Action &action) override {
    int idx = static_cast<int>(env_impls_.size()) - 1;
    int action_idx = action["action"_];
    try {
      if (timeout_ <= 0) {
        env_impls_[idx].step(action_idx);
        auto& env_impl = env_impls_[idx];
        done_ = env_impl.done();
        State state = Allocate();
        env_impl.WriteState(state);
        if (env_impl.truncated()) {
          state["trunc"_] = true;
          state["discount"_] = 1.0f;
        }
        return;
      }
      auto& pool = get_pool(idx);
      std::string async_err;
      bool has_err = false;
      pool.detach_task([this, action_idx, idx, &async_err, &has_err]() {
        try {
          env_impls_[idx].step(action_idx);
        } catch (const std::exception &e) {
          async_err = e.what();
          has_err = true;
        } catch (...) {
          async_err = "unknown C++ exception";
          has_err = true;
        }
      });
      if (!pool.wait_for(std::chrono::seconds(timeout_))) {
        handle_timeout();
        fmt::println("Env {} timeout, new env created", env_id_);
      } else if (has_err) {
        handle_env_exception("Step(async)", async_err.c_str());
      } else {
        auto& env_impl = env_impls_[idx];
        done_ = env_impl.done();
        State state = Allocate();
        env_impl.WriteState(state);
        if (env_impl.truncated()) {
          state["trunc"_] = true;
          state["discount"_] = 1.0f;
        }
      }
    } catch (const std::exception &e) {
      handle_env_exception("Step", e.what());
    } catch (...) {
      handle_env_exception("Step", "unknown C++ exception");
    }
  }

};

using YGOProEnvPool = AsyncEnvPool<YGOProEnv>;

inline ProfileSnapshot get_profile_snapshot() {
  ProfileSnapshot snap;
  snap.total_steps = g_profile_stats.total_steps.load(std::memory_order_relaxed);
  snap.total_resets = g_profile_stats.total_resets.load(std::memory_order_relaxed);
  snap.single_action_skips =
      g_profile_stats.single_action_skips.load(std::memory_order_relaxed);
  snap.dedup_options_removed =
      g_profile_stats.dedup_options_removed.load(std::memory_order_relaxed);
  snap.total_pruned_steps = 0;
  snap.max_seen_options =
      g_profile_stats.max_seen_options.load(std::memory_order_relaxed);
  snap.max_seen_cards =
      g_profile_stats.max_seen_cards.load(std::memory_order_relaxed);
  snap.cards_truncated =
      g_profile_stats.cards_truncated.load(std::memory_order_relaxed);
  snap.options_truncated =
      g_profile_stats.options_truncated.load(std::memory_order_relaxed);
  snap.env_exceptions =
      g_profile_stats.env_exceptions.load(std::memory_order_relaxed);
  snap.lua_errors =
      g_profile_stats.lua_errors.load(std::memory_order_relaxed);
#ifdef YGOAI_CORE_GUARD_V4
  snap.lua_guard_trips = ygoai_get_lua_guard_trips();
  snap.lua_instr_trips = ygoai_get_lua_instr_trips();
  snap.lua_group_trips = ygoai_get_lua_group_trips();
  snap.proc_guard_trips = ygoai_get_proc_guard_trips();
  snap.max_seen_groups = ygoai_get_max_seen_groups();
  snap.max_seen_lua_ticks = ygoai_get_max_lua_ticks();
#else
  snap.lua_guard_trips = 0;
  snap.lua_instr_trips = 0;
  snap.lua_group_trips = 0;
  snap.proc_guard_trips = 0;
  snap.max_seen_groups = 0;
  snap.max_seen_lua_ticks = 0;
#endif
  for (int m = 0; m < ProfileStats::kMaxMsg; ++m) {
    uint64_t steps =
        g_profile_stats.msg_steps[m].load(std::memory_order_relaxed);
    uint64_t pruned =
        g_profile_stats.msg_pruned[m].load(std::memory_order_relaxed);
    snap.total_pruned_steps += pruned;
    if (steps > 0 || pruned > 0) {
      snap.msgs.push_back(MsgProfileEntry{
          m,
          msg_to_string(m),
          steps,
          g_profile_stats.msg_options_sum[m].load(std::memory_order_relaxed),
          g_profile_stats.msg_truncated[m].load(std::memory_order_relaxed),
          pruned,
      });
    }
  }
  return snap;
}

} // namespace ygopro

template <>
struct fmt::formatter<ygopro::LegalAction>: formatter<string_view> {

    // Format the LegalAction object
    template <typename FormatContext>
    auto format(const ygopro::LegalAction& action, FormatContext& ctx) const {
        std::stringstream ss;
        ss << "{";
        if (!action.spec_.empty()) {
          ss << "spec='" << action.spec_ << "', ";
        }
        if (action.cid_ != 0) {
          ss << "cid=" << action.cid_ << ", ";
        }
        if (action.act_ != ygopro::ActionAct::None) {
          ss << "act=" << ygopro::action_act_to_string(action.act_) << ", ";
        }
        if (action.phase_ != ygopro::ActionPhase::None) {
          ss << "phase=" << ygopro::action_phase_to_string(action.phase_) << ", ";
        }
        if (action.finish_) {
          ss << "finish=true, ";
        }
        if (action.position_ != 0) {
          ss << "position=" << ygopro::position_to_string(action.position_) << ", ";
        }
        if (action.effect_ != -1) {
          ss << "effect=" << action.effect_ << ", ";
        }
        if (action.number_ != 0) {
          ss << "number=" << int(action.number_) << ", ";
        }
        if (action.place_ != ygopro::ActionPlace::None) {
          ss << "place=" << ygopro::action_place_to_string(action.place_) << ", ";
        }
        if (action.attribute_ != 0) {
          ss << "attribute=" << ygopro::attribute_to_string(action.attribute_) << ", ";
        }
        std::string s = ss.str();
        if (s.back() == ' ') {
          s.pop_back();
          s.pop_back();
        }
        s.push_back('}');
        return format_to(ctx.out(), "{}", s);
    }
};

#endif // YGOENV_YGOPRO_YGOPRO_H_
