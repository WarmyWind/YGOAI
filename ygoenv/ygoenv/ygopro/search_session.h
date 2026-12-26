#ifndef YGOENV_YGOPRO_SEARCH_SESSION_H_
#define YGOENV_YGOPRO_SEARCH_SESSION_H_

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "ygoenv/core/BS_thread_pool.h"
#include "ygoenv/ygopro/ygopro.h"

namespace py = pybind11;

namespace ygopro {

inline ShapeSpec FixedShapeSpec(ShapeSpec s) {
  for (int &d : s.shape) {
    if (d < 0) d = 1;
  }
  return s;
}

inline YGOProEnvImpl::State MakeStandaloneState(const YGOProEnvSpec &spec) {
  std::vector<Array> arrs;
  arrs.reserve(YGOProEnvImpl::State::kSize);
  std::apply(
      [&](auto &&... s) {
        (arrs.emplace_back(FixedShapeSpec(static_cast<const ShapeSpec &>(s))), ...);
      },
      spec.state_spec.AllValues());
  return YGOProEnvImpl::State(std::move(arrs));
}

inline void ZeroObsState(YGOProEnvImpl::State &st) {
  st["obs:cards_"_].Zero();
  st["obs:card_ext_"_].Zero();
  st["obs:global_"_].Zero();
  st["obs:dyn_"_].Zero();
  st["obs:actions_"_].Zero();
  st["obs:h_actions_"_].Zero();
  st["obs:mask_"_].Zero();
  st["reward"_] = 0.0f;
  st["info:num_options"_] = 1;
  st["info:to_play"_] = 0;
  st["info:win_reason"_] = 0;
}

class YGOSearchSession {
public:
  YGOSearchSession(const std::string &deck1 = "CenturIon",
                   const std::string &deck2 = "CenturIon",
                   int max_options = 48,
                   int max_cards = 64,
                   int n_history_actions = 32,
                   bool prune_lossless = true,
                   bool skip_oppo_hidden_tokens = true,
                   int num_threads = 12,
                   int max_steps = 1000,
                   bool choose_turn_order = true,
                   bool public_event_history = true,
                   bool deck_order_critic = false,
                   int deck_order_top_k = 8)
      : max_options_(max_options),
        max_cards_(max_cards),
        n_history_actions_(n_history_actions),
        num_threads_(std::max(1, num_threads)),
        pool_(num_threads_),
        real_spec_(MakeConfig(deck1, deck2, max_options, max_cards, n_history_actions,
                              prune_lossless, skip_oppo_hidden_tokens, false, max_steps,
                              choose_turn_order, public_event_history, false, deck_order_top_k)),
        branch_spec_(MakeConfig(deck1, deck2, max_options, max_cards, n_history_actions,
                                prune_lossless, skip_oppo_hidden_tokens, true, max_steps,
                                choose_turn_order, public_event_history, deck_order_critic, deck_order_top_k)),
        real_state_(MakeStandaloneState(real_spec_)),
        cur_deck1_(deck1),
        cur_deck2_(deck2) {
    real_env_ = std::make_unique<YGOProEnvImpl>(real_spec_, 12345ULL);
  }

  py::tuple reset(const std::string &deck1 = "",
                  const std::string &deck2 = "",
                  int fixed_seed = -1) {
    if (!deck1.empty()) cur_deck1_ = deck1;
    if (!deck2.empty()) cur_deck2_ = deck2;
    if (fixed_seed < 0) {
      auto_seed_ = (auto_seed_ * 6364136223846793005ULL + 1442695040888963407ULL);
      cur_fixed_seed_ = static_cast<int>((auto_seed_ >> 32) & 0x7fffffffU);
    } else {
      cur_fixed_seed_ = fixed_seed;
    }
    raw_action_history_.clear();
    clear_branches();
    cum_replay_ms_ = 0.0;
    real_env_->set_deck_and_seed(cur_deck1_, cur_deck2_, cur_fixed_seed_);
    real_env_->reset();
#ifdef __GLIBC__
    malloc_trim(0);
#endif
    ZeroObsState(real_state_);
    real_env_->WriteState(real_state_);
    return py::make_tuple(CopyStateToObsDict(real_state_, false), MakeInfoDict(*real_env_, real_state_));
  }

  py::tuple step(int action_idx) {
    if (!real_env_->done()) {
      int real_idx = real_env_->map_action_index(action_idx);
      raw_action_history_.push_back(real_idx);
      auto t0 = std::chrono::steady_clock::now();
      real_env_->step_raw(real_idx);
      auto t1 = std::chrono::steady_clock::now();
      cum_replay_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    ZeroObsState(real_state_);
    real_env_->WriteState(real_state_);
    float rew = real_env_->ret_reward_;
    bool done = real_env_->done();
    return py::make_tuple(CopyStateToObsDict(real_state_, false), rew, done, MakeInfoDict(*real_env_, real_state_));
  }

  py::dict get_public_state(int my_side) {
    auto ps = real_env_->get_public_state(my_side);
    py::dict d;
    d["my_deck_name"] = ps.my_deck_name;
    d["my_deck_id"] = ps.my_deck_id;
    d["my_hand_codes"] = ps.my_hand_codes;
    d["my_public_codes"] = ps.my_public_codes;
    d["opp_public_codes"] = ps.opp_public_codes;
    d["opp_hand_hidden_count"] = ps.opp_hand_hidden_count;
    d["opp_set_st_count"] = ps.opp_set_st_count;
    d["opp_set_mzone_count"] = ps.opp_set_mzone_count;
    d["opp_extra_hidden_count"] = ps.opp_extra_hidden_count;
    d["opp_deck_count"] = ps.opp_deck_count;
    d["turn"] = ps.turn;
    d["phase"] = ps.phase;
    d["to_play"] = ps.to_play;
    d["first_seat"] = ps.first_seat;
    d["coin_winner"] = ps.coin_winner;
    d["step_count"] = ps.step_count;
    d["can_replace_set_st"] = ps.can_replace_set_st;
    d["cum_replay_ms"] = cum_replay_ms_;
    return d;
  }

  py::dict spawn_determinized_branches(
      int my_side,
      const std::vector<std::vector<uint32_t>> &opp_hand_list,
      const std::vector<std::vector<uint32_t>> &opp_set_st_list,
      const std::vector<std::vector<uint32_t>> &opp_deck_list,
      const std::vector<uint32_t> &rng_seeds,
      const std::vector<int> &root_actions,
      const std::vector<std::vector<uint32_t>> &opp_set_mzone_list = {},
      const std::vector<std::vector<uint32_t>> &opp_extra_list = {}) {
    const int B = static_cast<int>(opp_hand_list.size());
    if (static_cast<int>(opp_set_st_list.size()) != B ||
        static_cast<int>(opp_deck_list.size()) != B ||
        static_cast<int>(rng_seeds.size()) != B ||
        static_cast<int>(root_actions.size()) != B) {
      throw std::runtime_error("All batch lists passed to spawn_determinized_branches must have equal length");
    }
    if (!opp_set_mzone_list.empty() && static_cast<int>(opp_set_mzone_list.size()) != B) {
      throw std::runtime_error("opp_set_mzone_list length mismatch");
    }
    if (!opp_extra_list.empty() && static_cast<int>(opp_extra_list.size()) != B) {
      throw std::runtime_error("opp_extra_list length mismatch");
    }

    EnsureWorkers(B);
    active_branches_ = B;
    branch_ok_.assign(B, 0);
    root_history_len_ = static_cast<int>(raw_action_history_.size());

    std::vector<int> real_roots(B, -1);
    for (int b = 0; b < B; ++b) {
      if (root_actions[b] >= 0) {
        real_roots[b] = real_env_->map_action_index(root_actions[b]);
      }
    }

    static const std::vector<uint32_t> kEmptyCodes;
    branch_specs_.resize(B);
    for (int b = 0; b < B; ++b) {
      auto &sp = branch_specs_[b];
      sp.my_side = my_side;
      sp.opp_hand = opp_hand_list[b];
      sp.opp_set_st = opp_set_st_list[b];
      sp.opp_deck = opp_deck_list[b];
      sp.opp_set_mzone = opp_set_mzone_list.empty() ? kEmptyCodes : opp_set_mzone_list[b];
      sp.opp_extra = opp_extra_list.empty() ? kEmptyCodes : opp_extra_list[b];
      sp.rng_seed = rng_seeds[b];
      sp.root_real_action = real_roots[b];
      sp.post_root_real_actions.clear();
    }

    auto batch = AllocBatchBuffers(B);

    {
      py::gil_scoped_release release;
      RunParallel(B, [&](int b) {
          auto &w = *branch_workers_[b];
          auto &st = branch_states_[b];
          const auto &sp = branch_specs_[b];
          ZeroObsState(st);
          w.set_deck_and_seed(cur_deck1_, cur_deck2_, cur_fixed_seed_);
          w.reset();
          for (int a : raw_action_history_) {
            if (w.done()) break;
            w.step_raw(a);
          }
          w.copy_player_history_from(*real_env_, sp.my_side);
          bool ok = !w.done() && w.determinize_hidden_zones(
              sp.my_side, sp.opp_hand, sp.opp_set_st, sp.opp_deck,
              sp.rng_seed, sp.opp_set_mzone, sp.opp_extra);
          float rew = 0.0f;
          if (ok && sp.root_real_action >= 0) {
            w.step_raw(sp.root_real_action);
            rew = w.ret_reward_;
          }
          w.WriteState(st);
          CopyStateRow(st, b, batch);
          batch.ptr_rew[b] = rew;
          batch.ptr_done[b] = w.done() ? 1 : 0;
          batch.ptr_tp[b] = static_cast<int32_t>(w.current_to_play());
          batch.ptr_winner[b] = static_cast<int32_t>(w.current_winner());
          batch.ptr_nopt[b] = *static_cast<const int32_t *>(st["info:num_options"_].Data());
          batch.ptr_ok[b] = ok ? 1 : 0;
          branch_ok_[b] = ok ? 1 : 0;
      });
    }
    return PackBatchResult(B, batch);
  }

  py::dict step_branches(const std::vector<int> &actions) {
    const int B = active_branches_;
    if (static_cast<int>(actions.size()) != B) {
      throw std::runtime_error("actions length mismatch with active_branches");
    }
    auto batch = AllocBatchBuffers(B);

    {
      py::gil_scoped_release release;
      RunParallel(B, [&](int b) {
          auto &w = *branch_workers_[b];
          auto &st = branch_states_[b];
          bool ok = branch_ok_[b] != 0;
          bool was_done = w.done();
          float rew = 0.0f;
          if (ok && !was_done) {
            int real_act = w.map_action_index(actions[b]);
            w.step_raw(real_act);
            branch_specs_[b].post_root_real_actions.push_back(real_act);
            rew = w.ret_reward_;
          }
          ZeroObsState(st);
          w.WriteState(st);
          CopyStateRow(st, b, batch);
          batch.ptr_rew[b] = rew;
          batch.ptr_done[b] = w.done() ? 1 : 0;
          batch.ptr_tp[b] = static_cast<int32_t>(w.current_to_play());
          batch.ptr_winner[b] = static_cast<int32_t>(w.current_winner());
          batch.ptr_nopt[b] = *static_cast<const int32_t *>(st["info:num_options"_].Data());
          batch.ptr_ok[b] = ok ? 1 : 0;
      });
    }
    return PackBatchResult(B, batch);
  }

  py::dict step_branches_subset(
      const std::vector<int> &active_indices,
      const std::vector<int> &actions) {
    const int M = static_cast<int>(active_indices.size());
    if (static_cast<int>(actions.size()) != M) {
      throw std::runtime_error("active_indices and actions length mismatch in step_branches_subset");
    }
    std::vector<uint8_t> seen(static_cast<std::size_t>(active_branches_), 0);
    for (int idx : active_indices) {
      if (idx < 0 || idx >= active_branches_) {
        throw std::runtime_error("branch index out of range in step_branches_subset");
      }
      if (seen[idx]) {
        throw std::runtime_error("duplicate branch index in step_branches_subset");
      }
      seen[idx] = 1;
    }
    auto batch = AllocBatchBuffers(M);
    if (M > 0) {
      py::gil_scoped_release release;
      RunParallel(M, [&](int m) {
          const int b = active_indices[m];
          auto &w = *branch_workers_[b];
          auto &st = branch_states_[b];
          bool ok = branch_ok_[b] != 0;
          bool was_done = w.done();
          float rew = 0.0f;
          if (ok && !was_done) {
            int real_act = w.map_action_index(actions[m]);
            w.step_raw(real_act);
            branch_specs_[b].post_root_real_actions.push_back(real_act);
            rew = w.ret_reward_;
          }
          ZeroObsState(st);
          w.WriteState(st);
          CopyStateRow(st, m, batch);
          batch.ptr_rew[m] = rew;
          batch.ptr_done[m] = w.done() ? 1 : 0;
          batch.ptr_tp[m] = static_cast<int32_t>(w.current_to_play());
          batch.ptr_winner[m] = static_cast<int32_t>(w.current_winner());
          batch.ptr_nopt[m] = *static_cast<const int32_t *>(st["info:num_options"_].Data());
          batch.ptr_ok[m] = ok ? 1 : 0;
      });
    }
    return PackBatchResult(M, batch);
  }

  py::dict clone_branches(
      const std::vector<int> &src_indices,
      const std::vector<int> &actions = {}) {
    const int K = static_cast<int>(src_indices.size());
    if (!actions.empty() && static_cast<int>(actions.size()) != K) {
      throw std::runtime_error("actions length mismatch with src_indices in clone_branches");
    }
    if (K > 0 && static_cast<int>(raw_action_history_.size()) != root_history_len_) {
      throw std::runtime_error("clone_branches called after session.step() mutated root state");
    }
    for (int src : src_indices) {
      if (src < 0 || src >= active_branches_) {
        throw std::runtime_error("source branch index out of range in clone_branches");
      }
    }
    const int old_B = active_branches_;
    const int new_B = old_B + K;

    // Copy specs and resolve any post-clone action mapping on live source branches
    // BEFORE resizing branch_specs_ or releasing the GIL.
    std::vector<BranchReplaySpec> cloned_specs;
    cloned_specs.reserve(K);
    std::vector<int> step_real_actions(K, -1);
    for (int i = 0; i < K; ++i) {
      const int src = src_indices[i];
      cloned_specs.push_back(branch_specs_[src]);
      if (!actions.empty() && actions[i] >= 0 &&
          branch_ok_[src] != 0 && !branch_workers_[src]->done()) {
        step_real_actions[i] = branch_workers_[src]->map_action_index(actions[i]);
      }
    }

    EnsureWorkers(new_B);
    branch_ok_.resize(new_B, 0);
    branch_specs_.resize(new_B);
    for (int i = 0; i < K; ++i) {
      branch_specs_[old_B + i] = std::move(cloned_specs[i]);
    }
    active_branches_ = new_B;

    auto batch = AllocBatchBuffers(K);
    py::array_t<int32_t> branch_indices({K});
    int32_t *ptr_bidx = branch_indices.mutable_data();
    for (int i = 0; i < K; ++i) {
      ptr_bidx[i] = old_B + i;
    }

    if (K > 0) {
      py::gil_scoped_release release;
      RunParallel(K, [&](int i) {
          const int dst = old_B + i;
          auto &w = *branch_workers_[dst];
          auto &st = branch_states_[dst];
          auto &sp = branch_specs_[dst];
          ZeroObsState(st);
          w.set_deck_and_seed(cur_deck1_, cur_deck2_, cur_fixed_seed_);
          w.reset();
          for (int a : raw_action_history_) {
            if (w.done()) break;
            w.step_raw(a);
          }
          w.copy_player_history_from(*real_env_, sp.my_side);
          bool ok = !w.done() && w.determinize_hidden_zones(
              sp.my_side, sp.opp_hand, sp.opp_set_st, sp.opp_deck,
              sp.rng_seed, sp.opp_set_mzone, sp.opp_extra);
          if (ok && sp.root_real_action >= 0 && !w.done()) {
            w.step_raw(sp.root_real_action);
          }
          for (int ra : sp.post_root_real_actions) {
            if (!ok || w.done()) break;
            w.step_raw(ra);
          }
          float rew = 0.0f;
          if (ok && step_real_actions[i] >= 0 && !w.done()) {
            w.step_raw(step_real_actions[i]);
            sp.post_root_real_actions.push_back(step_real_actions[i]);
            rew = w.ret_reward_;
          }
          w.WriteState(st);
          CopyStateRow(st, i, batch);
          batch.ptr_rew[i] = rew;
          batch.ptr_done[i] = w.done() ? 1 : 0;
          batch.ptr_tp[i] = static_cast<int32_t>(w.current_to_play());
          batch.ptr_winner[i] = static_cast<int32_t>(w.current_winner());
          batch.ptr_nopt[i] = *static_cast<const int32_t *>(st["info:num_options"_].Data());
          batch.ptr_ok[i] = ok ? 1 : 0;
          branch_ok_[dst] = ok ? 1 : 0;
      });
    }
    py::dict out = PackBatchResult(K, batch);
    out["branch_indices"] = std::move(branch_indices);
    return out;
  }

  int active_branches() const { return active_branches_; }

  void clear_branches() {
    if (!branch_workers_.empty()) {
      py::gil_scoped_release release;
      RunParallel(static_cast<int>(branch_workers_.size()), [&](int b) {
        if (branch_workers_[b]) branch_workers_[b]->release_duel();
      });
    }
    active_branches_ = 0;
    root_history_len_ = 0;
    branch_ok_.clear();
    branch_specs_.clear();
  }

  std::vector<int> raw_action_history() const { return raw_action_history_; }

private:
  struct BranchReplaySpec {
    int my_side = 0;
    std::vector<uint32_t> opp_hand;
    std::vector<uint32_t> opp_set_st;
    std::vector<uint32_t> opp_deck;
    std::vector<uint32_t> opp_set_mzone;
    std::vector<uint32_t> opp_extra;
    uint32_t rng_seed = 0;
    int root_real_action = -1;
    std::vector<int> post_root_real_actions;
  };

  struct __attribute__((visibility("hidden"))) BatchBuffers {
    py::array_t<uint8_t> cards;
    py::array_t<uint8_t> card_ext;
    py::array_t<uint8_t> global_arr;
    py::array_t<uint8_t> dyn_arr;
    py::array_t<uint8_t> actions;
    py::array_t<uint8_t> h_actions;
    py::array_t<uint8_t> mask;
    py::array_t<float> rewards;
    py::array_t<uint8_t> dones;
    py::array_t<int32_t> to_plays;
    py::array_t<int32_t> winners;
    py::array_t<int32_t> num_options;
    py::array_t<uint8_t> ok;

    uint8_t *ptr_cards = nullptr;
    uint8_t *ptr_card_ext = nullptr;
    uint8_t *ptr_global = nullptr;
    uint8_t *ptr_dyn = nullptr;
    uint8_t *ptr_actions = nullptr;
    uint8_t *ptr_h_actions = nullptr;
    uint8_t *ptr_mask = nullptr;
    float *ptr_rew = nullptr;
    uint8_t *ptr_done = nullptr;
    int32_t *ptr_tp = nullptr;
    int32_t *ptr_winner = nullptr;
    int32_t *ptr_nopt = nullptr;
    uint8_t *ptr_ok = nullptr;
    std::size_t row_cards = 0;
    std::size_t row_card_ext = 0;
    std::size_t row_global = 0;
    std::size_t row_dyn = 0;
    std::size_t row_actions = 0;
    std::size_t row_h_actions = 0;
    std::size_t row_mask = 0;
  };

  static EnvSpec<YGOProEnvFns> MakeConfig(const std::string &deck1,
                                          const std::string &deck2,
                                          int max_options,
                                          int max_cards,
                                          int n_history_actions,
                                          bool prune_lossless,
                                          bool skip_oppo_hidden_tokens,
                                          bool oppo_info,
                                          int max_steps,
                                          bool choose_turn_order = true,
                                          bool public_event_history = true,
                                          bool deck_order_critic = false,
                                          int deck_order_top_k = 8) {
    auto cfg = YGOProEnvSpec::kDefaultConfig;
    cfg["deck1"_] = deck1;
    cfg["deck2"_] = deck2;
    cfg["play_mode"_] = std::string("self");
    cfg["max_options"_] = max_options;
    cfg["max_cards"_] = max_cards;
    cfg["n_history_actions"_] = n_history_actions;
    cfg["prune_lossless"_] = prune_lossless;
    cfg["skip_oppo_hidden_tokens"_] = skip_oppo_hidden_tokens;
    cfg["oppo_info"_] = oppo_info;
    cfg["greedy_reward"_] = false;
    cfg["timeout"_] = 0;
    cfg["max_steps"_] = max_steps;
    cfg["choose_turn_order"_] = choose_turn_order;
    cfg["public_event_history"_] = public_event_history;
    cfg["deck_order_critic"_] = deck_order_critic;
    cfg["deck_order_top_k"_] = deck_order_top_k;
    return YGOProEnvSpec(cfg);
  }

  void EnsureWorkers(int B) {
    while (static_cast<int>(branch_workers_.size()) < B) {
      uint64_t seed = 90000ULL + static_cast<uint64_t>(branch_workers_.size());
      branch_workers_.push_back(std::make_unique<YGOProEnvImpl>(branch_spec_, seed));
      branch_states_.push_back(MakeStandaloneState(branch_spec_));
    }
  }

  BatchBuffers AllocBatchBuffers(int B) const {
    BatchBuffers buf;
    const int nc = max_cards_ * 2;
    buf.row_cards = static_cast<std::size_t>(nc) * 41;
    buf.row_card_ext = static_cast<std::size_t>(nc) * kCardExtDim;
    buf.row_global = 23;
    buf.row_dyn = kDynDim;
    buf.row_actions = static_cast<std::size_t>(max_options_) * 12;
    buf.row_h_actions = static_cast<std::size_t>(n_history_actions_) * 14;
    buf.row_mask = static_cast<std::size_t>(nc) * 14;

    buf.cards = py::array_t<uint8_t>({B, nc, 41});
    buf.card_ext = py::array_t<uint8_t>({B, nc, kCardExtDim});
    buf.global_arr = py::array_t<uint8_t>({B, 23});
    buf.dyn_arr = py::array_t<uint8_t>({B, kDynDim});
    buf.actions = py::array_t<uint8_t>({B, max_options_, 12});
    buf.h_actions = py::array_t<uint8_t>({B, n_history_actions_, 14});
    buf.mask = py::array_t<uint8_t>({B, nc, 14});
    buf.rewards = py::array_t<float>({B});
    buf.dones = py::array_t<uint8_t>({B});
    buf.to_plays = py::array_t<int32_t>({B});
    buf.winners = py::array_t<int32_t>({B});
    buf.num_options = py::array_t<int32_t>({B});
    buf.ok = py::array_t<uint8_t>({B});

    buf.ptr_cards = buf.cards.mutable_data();
    buf.ptr_card_ext = buf.card_ext.mutable_data();
    buf.ptr_global = buf.global_arr.mutable_data();
    buf.ptr_dyn = buf.dyn_arr.mutable_data();
    buf.ptr_actions = buf.actions.mutable_data();
    buf.ptr_h_actions = buf.h_actions.mutable_data();
    buf.ptr_mask = buf.mask.mutable_data();
    buf.ptr_rew = buf.rewards.mutable_data();
    buf.ptr_done = buf.dones.mutable_data();
    buf.ptr_tp = buf.to_plays.mutable_data();
    buf.ptr_winner = buf.winners.mutable_data();
    buf.ptr_nopt = buf.num_options.mutable_data();
    buf.ptr_ok = buf.ok.mutable_data();

    // Large observation arrays are overwritten in full by CopyStateRow from ZeroObsState(st),
    // so only zero the small scalar outputs defensively.
    std::memset(buf.ptr_rew, 0, static_cast<std::size_t>(B) * sizeof(float));
    std::memset(buf.ptr_done, 0, static_cast<std::size_t>(B));
    std::memset(buf.ptr_tp, 0, static_cast<std::size_t>(B) * sizeof(int32_t));
    std::memset(buf.ptr_winner, 0, static_cast<std::size_t>(B) * sizeof(int32_t));
    std::memset(buf.ptr_nopt, 0, static_cast<std::size_t>(B) * sizeof(int32_t));
    std::memset(buf.ptr_ok, 0, static_cast<std::size_t>(B));
    return buf;
  }

  static void CopyStateRow(const YGOProEnvImpl::State &st, int b, BatchBuffers &buf) {
    std::memcpy(buf.ptr_cards + b * buf.row_cards, st["obs:cards_"_].Data(), buf.row_cards);
    std::memcpy(buf.ptr_card_ext + b * buf.row_card_ext, st["obs:card_ext_"_].Data(), buf.row_card_ext);
    std::memcpy(buf.ptr_global + b * buf.row_global, st["obs:global_"_].Data(), buf.row_global);
    std::memcpy(buf.ptr_dyn + b * buf.row_dyn, st["obs:dyn_"_].Data(), buf.row_dyn);
    std::memcpy(buf.ptr_actions + b * buf.row_actions, st["obs:actions_"_].Data(), buf.row_actions);
    std::memcpy(buf.ptr_h_actions + b * buf.row_h_actions, st["obs:h_actions_"_].Data(), buf.row_h_actions);
    std::memcpy(buf.ptr_mask + b * buf.row_mask, st["obs:mask_"_].Data(), buf.row_mask);
  }

  static py::dict PackBatchResult(int /*B*/, BatchBuffers &buf) {
    py::dict obs;
    obs["cards_"] = std::move(buf.cards);
    obs["card_ext_"] = std::move(buf.card_ext);
    obs["global_"] = std::move(buf.global_arr);
    obs["dyn_"] = std::move(buf.dyn_arr);
    obs["actions_"] = std::move(buf.actions);
    obs["h_actions_"] = std::move(buf.h_actions);
    obs["mask_"] = std::move(buf.mask);

    py::dict out;
    out["obs"] = std::move(obs);
    out["rewards"] = std::move(buf.rewards);
    out["dones"] = buf.dones.attr("astype")("bool");
    out["to_plays"] = std::move(buf.to_plays);
    out["winners"] = std::move(buf.winners);
    out["num_options"] = std::move(buf.num_options);
    out["ok"] = buf.ok.attr("astype")("bool");
    return out;
  }

  py::dict CopyStateToObsDict(const YGOProEnvImpl::State &st, bool include_mask) const {
    auto copy_u8 = [](const Array &src) {
      py::array_t<uint8_t> out(src.Shape());
      std::memcpy(out.mutable_data(), src.Data(), src.size * src.element_size);
      return out;
    };
    py::dict obs;
    obs["cards_"] = copy_u8(st["obs:cards_"_]);
    obs["card_ext_"] = copy_u8(st["obs:card_ext_"_]);
    obs["global_"] = copy_u8(st["obs:global_"_]);
    obs["dyn_"] = copy_u8(st["obs:dyn_"_]);
    obs["actions_"] = copy_u8(st["obs:actions_"_]);
    obs["h_actions_"] = copy_u8(st["obs:h_actions_"_]);
    if (include_mask) {
      obs["mask_"] = copy_u8(st["obs:mask_"_]);
    } else {
      py::array_t<uint8_t> z({max_cards_ * 2, 14});
      std::memset(z.mutable_data(), 0, static_cast<std::size_t>(max_cards_ * 2) * 14);
      obs["mask_"] = std::move(z);
    }
    return obs;
  }

  static py::dict MakeInfoDict(const YGOProEnvImpl &env, const YGOProEnvImpl::State &st) {
    py::dict info;
    info["num_options"] = *static_cast<const int32_t *>(st["info:num_options"_].Data());
    info["to_play"] = *static_cast<const int32_t *>(st["info:to_play"_].Data());
    info["first_seat"] = *static_cast<const int32_t *>(st["info:first_seat"_].Data());
    info["coin_winner"] = *static_cast<const int32_t *>(st["info:coin_winner"_].Data());
    info["winner"] = env.current_winner();
    py::array_t<int32_t> deck({2});
    auto *dp = deck.mutable_data();
    const auto *src_dp = static_cast<const int32_t *>(st["info:deck"_].Data());
    dp[0] = src_dp[0];
    dp[1] = src_dp[1];
    info["deck"] = std::move(deck);
    return info;
  }

  template <typename Fn>
  void RunParallel(int n, Fn &&fn) {
    if (n <= 0) return;
    const int n_tasks = std::min(n, num_threads_);
    if (n_tasks <= 1) {
      for (int i = 0; i < n; ++i) fn(i);
      return;
    }
    std::atomic<int> next_idx{0};
    std::vector<std::future<void>> futs;
    futs.reserve(n_tasks - 1);
    auto worker = [&]() {
      while (true) {
        int i = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (i >= n) break;
        fn(i);
      }
    };
    for (int t = 0; t < n_tasks - 1; ++t) {
      futs.push_back(pool_.submit_task(worker));
    }
    // Participate on caller thread too, and always join all workers before rethrowing.
    std::exception_ptr first_err;
    try {
      worker();
    } catch (...) {
      first_err = std::current_exception();
    }
    for (auto &f : futs) {
      try {
        f.get();
      } catch (...) {
        if (!first_err) first_err = std::current_exception();
      }
    }
    if (first_err) std::rethrow_exception(first_err);
  }

  int max_options_;
  int max_cards_;
  int n_history_actions_;
  int num_threads_;
  BS::thread_pool pool_;
  EnvSpec<YGOProEnvFns> real_spec_;
  EnvSpec<YGOProEnvFns> branch_spec_;
  YGOProEnvImpl::State real_state_;
  std::unique_ptr<YGOProEnvImpl> real_env_;
  std::string cur_deck1_;
  std::string cur_deck2_;
  int cur_fixed_seed_ = -1;
  uint64_t auto_seed_ = 104729ULL;
  std::vector<int> raw_action_history_;
  std::vector<std::unique_ptr<YGOProEnvImpl>> branch_workers_;
  std::vector<YGOProEnvImpl::State> branch_states_;
  int active_branches_ = 0;
  int root_history_len_ = 0;
  std::vector<uint8_t> branch_ok_;
  std::vector<BranchReplaySpec> branch_specs_;
  double cum_replay_ms_ = 0.0;
};

} // namespace ygopro

#endif // YGOENV_YGOPRO_SEARCH_SESSION_H_
