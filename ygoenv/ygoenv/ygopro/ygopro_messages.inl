// Modularized OCGCore message handler included inside class ygopro::YGOProEnvImpl.
  // This function does the following:
  // 1. read msg_ from data_ and update dp_
  // 2. (optional) print information if verbose_ is true
  // 3. update to_play_ and options_ if need action
  void handle_message() {
    msg_ = int(data_[dp_++]);
    legal_actions_ = {};

    if (verbose_) {
      fmt::println("Message {}, length {}, dp {}", msg_to_string(msg_), dl_, dp_);
    }

    if (msg_ == MSG_DRAW) {
      if (!verbose_) {
        if (dp_ + 2 <= dl_) {
          read_u8();
          auto drawed = read_u8();
          skip_bytes(static_cast<int>(drawed) * 4);
        } else {
          dp_ = dl_;
        }
        return;
      }
      auto player = read_u8();
      auto drawed = read_u8();
      std::vector<uint32> codes;
      for (int i = 0; i < drawed; ++i) {
        uint32 code = read_u32();
        codes.push_back(code & 0x7fffffff);
      }
      const auto &pl = players_[player];
      pl->notify(fmt::format("Drew {} cards:", drawed));
      for (int i = 0; i < drawed; ++i) {
        const auto &c = c_get_card(codes[i]);
        pl->notify(fmt::format("{}: {}", i + 1, c.name()));
      }
      const auto &op = players_[1 - player];
      op->notify(fmt::format("Opponent drew {} cards.", drawed));
    } else if (msg_ == MSG_NEW_TURN) {
      tp_ = int(read_u8());
      turn_count_++;
      turn_summon_count_[0] = turn_summon_count_[1] = 0;
      turn_spsummon_count_[0] = turn_spsummon_count_[1] = 0;
      toggle_flash_mask_[0] = toggle_flash_mask_[1] = 0;
      toggle_flash_count_[0] = toggle_flash_count_[1] = 0;
      toggle_hide_rem_[0] = toggle_hide_rem_[1] = 0;
      toggle_hide_under5_[0] = toggle_hide_under5_[1] = 0;
      toggle_hide_phase_[0] = toggle_hide_phase_[1] = 0;
      pc_.on_new_turn();
      if (!verbose_) {
        return;
      }
      auto& player = players_[tp_];
      player->notify("Your turn.");
      players_[1 - tp_]->notify(fmt::format("{}'s turn.", player->nickname_));
    } else if (msg_ == MSG_NEW_PHASE) {
      current_phase_ = int(read_u16());
      if (current_phase_ < PHASE_BATTLE_START || current_phase_ > PHASE_BATTLE) {
        pc_.clear_attack();
      }
      if (!verbose_) {
        return;
      }
      auto phase_str = phase_to_string(current_phase_);
      for (int i = 0; i < 2; ++i) {
        players_[i]->notify(fmt::format("Entering {} phase.", phase_str));
      }
    } else if (msg_ == MSG_MOVE) {
      CardCode code = read_u32();
      uint32_t location = read_u32();
      uint32_t newloc = read_u32();
      uint32_t reason = read_u32();
      Card card = c_get_card(code);
      card.set_location(location);
      Card cnew = c_get_card(code);
      cnew.set_location(newloc);
      if (card.location_ != cnew.location_ || card.controler_ != cnew.controler_ ||
          ((cnew.position_ & POS_FACEDOWN) && !(card.position_ & POS_FACEDOWN))) {
        const ::card *dst_pc = find_ocg_card(
            cnew.controler_, cnew.location_, cnew.sequence_,
            (cnew.location_ & LOCATION_OVERLAY) ? static_cast<int>(cnew.position_) : -1);
        erase_revealed_card(dst_pc);
        pc_.on_leave_or_facedown(dst_pc, card.location_ == LOCATION_REMOVED && cnew.location_ != LOCATION_REMOVED);
        if (dst_pc && cnew.location_ == LOCATION_REMOVED && (reason & REASON_TEMPORARY)) {
          pc_.temp_banished_cards.insert(dst_pc);
        }
        // C2: Track cards moved to hand from a face-up public zone until hand is shuffled or card leaves hand
        if (dst_pc && cnew.location_ == LOCATION_HAND && cnew.controler_ < 2) {
          bool from_public =
              ((card.location_ & (LOCATION_GRAVE | LOCATION_MZONE | LOCATION_SZONE |
                                  LOCATION_REMOVED | LOCATION_EXTRA)) != 0) &&
              !(card.location_ & LOCATION_OVERLAY) &&
              !(card.position_ & POS_FACEDOWN);
          if (from_public) {
            revealed_to_[1 - cnew.controler_][dst_pc] = LOCATION_HAND;
          }
        }
      }
      if (!verbose_) {
        return;
      }
      auto& pl = players_[card.controler_];
      auto& op = players_[1 - card.controler_];

      auto plspec = card.get_spec(false);
      auto opspec = card.get_spec(true);
      auto plnewspec = cnew.get_spec(false);
      auto opnewspec = cnew.get_spec(true);

      auto getspec = [&](auto& p) { return p.get() == pl.get() ? plspec : opspec; };
      auto getnewspec = [&](auto& p) {
        return p.get() == pl.get() ? plnewspec : opnewspec;
      };
      bool card_visible = true;
      if ((card.position_ & POS_FACEDOWN) && (cnew.position_ & POS_FACEDOWN)) {
        card_visible = false;
      }
      auto getvisiblename = [&](auto& p) {
        return card_visible ? card.name() : "Face-down card";
      };

      if ((reason & REASON_DESTROY) && (card.location_ != cnew.location_)) {
        pl->notify(fmt::format("Card {} ({}) destroyed.", plspec, card.name()));
        op->notify(fmt::format("Card {} ({}) destroyed.", opspec, card.name()));
      } else if ((card.location_ == cnew.location_) &&
                 (card.location_ & LOCATION_ONFIELD)) {
        if (card.controler_ != cnew.controler_) {
          pl->notify(
              fmt::format("Your card {} ({}) changed controller to {} and is "
                          "now located at {}.",
                          plspec, card.name(), op->nickname_, plnewspec));
          op->notify(
              fmt::format("You now control {}'s card {} ({}) and it's located "
                          "at {}.",
                          pl->nickname_, opspec, card.name(), opnewspec));
        } else {
          pl->notify(fmt::format("Your card {} ({}) switched its zone to {}.",
                                 plspec, card.name(), plnewspec));
          op->notify(fmt::format("{}'s card {} ({}) switched its zone to {}.",
                                 pl->nickname_, opspec, card.name(), opnewspec));
        }
      } else if ((reason & REASON_DISCARD) &&
                 (card.location_ != cnew.location_)) {
        pl->notify(fmt::format("You discarded {} ({})", plspec, card.name()));
        op->notify(fmt::format("{} discarded {} ({})", pl->nickname_, opspec,
                               card.name()));
      } else if ((card.location_ == LOCATION_REMOVED) &&
                 (cnew.location_ & LOCATION_ONFIELD)) {
        pl->notify(
            fmt::format("Your banished card {} ({}) returns to the field at "
                        "{}.",
                        plspec, card.name(), plnewspec));
        op->notify(
            fmt::format("{}'s banished card {} ({}) returns to the field at "
                        "{}.",
                        pl->nickname_, opspec, card.name(), opnewspec));
      } else if ((card.location_ == LOCATION_GRAVE) &&
                 (cnew.location_ & LOCATION_ONFIELD)) {
        pl->notify(
            fmt::format("Your card {} ({}) returns from the graveyard to the "
                        "field at {}.",
                        plspec, card.name(), plnewspec));
        op->notify(
            fmt::format("{}'s card {} ({}) returns from the graveyard to the "
                        "field at {}.",
                        pl->nickname_, opspec, card.name(), opnewspec));
      } else if ((cnew.location_ == LOCATION_HAND) &&
                 (card.location_ != cnew.location_)) {
        pl->notify(
            fmt::format("Card {} ({}) returned to hand.", plspec, card.name()));
      } else if ((reason & (REASON_RELEASE | REASON_SUMMON)) &&
                 (card.location_ != cnew.location_)) {
        pl->notify(fmt::format("You tribute {} ({}).", plspec, card.name()));
        op->notify(fmt::format("{} tributes {} ({}).", pl->nickname_, opspec,
                               getvisiblename(op)));
      } else if ((card.location_ == (LOCATION_OVERLAY | LOCATION_MZONE)) &&
                 (cnew.location_ & LOCATION_GRAVE)) {
        pl->notify(fmt::format("You detached {}.", card.name()));
        op->notify(fmt::format("{} detached {}.", pl->nickname_, card.name()));
      } else if ((card.location_ != cnew.location_) &&
                 (cnew.location_ == LOCATION_GRAVE)) {
        pl->notify(fmt::format("Your card {} ({}) was sent to the graveyard.",
                               plspec, card.name()));
        op->notify(fmt::format("{}'s card {} ({}) was sent to the graveyard.",
                               pl->nickname_, opspec, card.name()));
      } else if ((card.location_ != cnew.location_) &&
                 (cnew.location_ == LOCATION_REMOVED)) {
        pl->notify(
            fmt::format("Your card {} ({}) was banished.", plspec, card.name()));
        op->notify(fmt::format("{}'s card {} ({}) was banished.", pl->nickname_,
                               opspec, getvisiblename(op)));
      } else if ((card.location_ != cnew.location_) &&
                 (cnew.location_ == LOCATION_DECK)) {
        pl->notify(fmt::format("Your card {} ({}) returned to your deck.",
                               plspec, card.name()));
        op->notify(fmt::format("{}'s card {} ({}) returned to their deck.",
                               pl->nickname_, opspec, getvisiblename(op)));
      } else if ((card.location_ != cnew.location_) &&
                 (cnew.location_ == LOCATION_EXTRA)) {
        pl->notify(fmt::format("Your card {} ({}) returned to your extra deck.",
                               plspec, card.name()));
        op->notify(
            fmt::format("{}'s card {} ({}) returned to their extra deck.",
                        pl->nickname_, opspec, getvisiblename(op)));
      } else if ((card.location_ == LOCATION_DECK) &&
                 (cnew.location_ == LOCATION_SZONE) &&
                 (cnew.position_ != POS_FACEDOWN)) {
        pl->notify(fmt::format("Activating {} ({})", plnewspec, card.name()));
        op->notify(fmt::format("{} activating {} ({})", pl->nickname_, opspec,
                               cnew.name()));
      }
    } else if (msg_ == MSG_SWAP) {
      if (!verbose_) {
        skip_bytes(16);
        return;
      }
      CardCode code1 = read_u32();
      uint32_t loc1 = read_u32();
      CardCode code2 = read_u32();
      uint32_t loc2 = read_u32();
      Card cards[2];
      cards[0] = c_get_card(code1);
      cards[1] = c_get_card(code2);
      cards[0].set_location(loc1);
      cards[1].set_location(loc2);

      for (PlayerId pl = 0; pl < 2; pl++) {
        for (int i = 0; i < 2; i++) {
          auto c = cards[i];
          auto spec = c.get_spec(pl);
          auto plname = players_[1 - c.controler_]->nickname_;
          players_[pl]->notify("Card " + c.name() + " swapped control towards " +
                               plname + " and is now located at " + spec + ".");
        }
      }
    } else if (msg_ == MSG_SET) {
      if (!verbose_) {
        skip_bytes(8);
        return;
      }
      CardCode code = read_u32();
      uint32_t location = read_u32();
      Card card = c_get_card(code);
      card.set_location(location);
      auto c = card.controler_;
      auto& cpl = players_[c];
      auto& opl = players_[1 - c];
      cpl->notify(fmt::format("You set {} ({}) in {} position.", card.name(),
                              card.get_spec(c), card.get_position()));
      opl->notify(fmt::format("{} sets {} in {} position.", cpl->nickname_,
                              card.get_spec(PlayerId(1 - c)),
                              card.get_position()));
    } else if (msg_ == MSG_EQUIP) {
      auto ec = read_u8(); auto el = read_u8(); auto es = read_u8(); [[maybe_unused]] auto ep = read_u8();
      auto tc = read_u8(); auto tl = read_u8(); auto ts = read_u8(); [[maybe_unused]] auto tp_e = read_u8();
      if (const ::card *epc = find_ocg_card(ec, el, es)) pc_.equipped_cards.insert(epc);
      if (const ::card *tpc = find_ocg_card(tc, tl, ts)) pc_.equipped_cards.insert(tpc);
      if (!verbose_) {
        return;
      }
      Card card = get_card(ec, el, es);
      Card target = get_card(tc, tl, ts);
      for (PlayerId pl = 0; pl < 2; pl++) {
        auto c = cardlist_info_for_player(card, pl);
        auto t = cardlist_info_for_player(target, pl);
        players_[pl]->notify(fmt::format("{} equipped to {}.", c, t));
      }
    } else if (msg_ == MSG_HINT) {
      auto hint_type = read_u8();
      auto player = read_u8();
      auto value = read_u32();

      if (hint_type == HINT_SELECTMSG) {
        pc_.last_hint_selectmsg = pc_encode_hint(value);
      }
      // non-GUI don't need hint
      return;
      if (hint_type == HINT_SELECTMSG) {
        if (value > 2000) {
          CardCode code = value;
          players_[player]->notify(fmt::format("{} select {}",
                                               players_[player]->nickname_,
                                               c_get_card(code).name()));
        } else {
          players_[player]->notify(get_system_string(value));
        }
      } else if (hint_type == HINT_NUMBER) {
        players_[1 - player]->notify(
            fmt::format("Choice of player: {}", value));
      } else {
        fmt::println("Unknown hint type {} with value {}", hint_type, value);
      }
    } else if (msg_ == MSG_CARD_HINT) {
      if (!verbose_) {
        skip_bytes(9);
        return;
      }
      uint8_t player = read_u8();
      uint8_t loc = read_u8();
      uint8_t seq = read_u8();
      uint8_t pos = read_u8();
      uint8_t type = read_u8();
      uint32_t value = read_u32();
      if (type == CHINT_RACE) {
        Card card = get_card(player, loc, seq);
        if (card.code_ == 0) {
          return;
        }
        std::string races_str = "TODO";
        for (PlayerId pl = 0; pl < 2; pl++) {
          players_[pl]->notify(fmt::format("{} ({}) selected {}.",
                                           card.get_spec(pl), card.name(),
                                           races_str));
        }
      } else if (type == CHINT_ATTRIBUTE) {
        Card card = get_card(player, loc, seq);
        if (card.code_ == 0) {
          return;
        }
        std::string attributes_str = "TODO";
        for (PlayerId pl = 0; pl < 2; pl++) {
          players_[pl]->notify(fmt::format("{} ({}) selected {}.",
                                           card.get_spec(pl), card.name(),
                                           attributes_str));
        }
      } else {
        fmt::println("Unknown card hint type {} with value {}", type, value);
      }
    } else if (msg_ == MSG_POS_CHANGE) {
      CardCode code = read_u32();
      uint32_t loc_pc = read_u32();
      uint8_t prevpos = static_cast<uint8_t>((loc_pc >> 24) & 0xffu);
      uint8_t newpos = read_u8();
      if ((newpos & POS_FACEDOWN) && !(prevpos & POS_FACEDOWN)) {
        pc_.on_leave_or_facedown(find_ocg_card(loc_pc & 0xffu, (loc_pc >> 8) & 0xffu, (loc_pc >> 16) & 0xffu), false);
      }
      if (!verbose_) {
        return;
      }
      Card card = c_get_card(code);
      card.set_location(loc_pc);
      card.position_ = newpos;

      auto& pl = players_[card.controler_];
      auto& op = players_[1 - card.controler_];
      auto plspec = card.get_spec(false);
      auto opspec = card.get_spec(true);
      auto prevpos_str = position_to_string(prevpos);
      auto pos_str = position_to_string(card.position_);
      pl->notify("The position of card " + plspec + " (" + card.name() +
                 ") changed from " + prevpos_str + " to " + pos_str + ".");
      op->notify("The position of card " + opspec + " (" + card.name() +
                 ") changed from " + prevpos_str + " to " + pos_str + ".");
    } else if (msg_ == MSG_BECOME_TARGET) {
      auto u_cnt = read_u8();
      uint32_t first_target = 0;
      for (int ui = 0; ui < static_cast<int>(u_cnt) && (dp_ + 4 <= dl_); ++ui) {
        uint32_t tgt = read_u32();
        if (ui == 0) first_target = tgt;
        uint8_t tc = tgt & 0xffu;
        uint8_t tl = (tgt >> 8) & 0xffu;
        uint8_t ts = (tgt >> 16) & 0xffu;
        uint8_t tp_pos = (tgt >> 24) & 0xffu;
        const ::card *tpc = find_ocg_card(tc, tl, ts, (tl & LOCATION_OVERLAY) ? static_cast<int>(tp_pos) : -1);
        uint32_t tcode = (tpc && ((tl & LOCATION_OVERLAY) || !(tpc->current.position & POS_FACEDOWN))) ? tpc->data.code : 0u;
        pc_.on_become_target(tpc, tcode);
      }
      if (!verbose_) {
        return;
      }
      uint32_t target = first_target;
      uint8_t tc = target & 0xff;
      uint8_t tl = (target >> 8) & 0xff;
      uint8_t tseq = (target >> 16) & 0xff;
      Card card = get_card(tc, tl, tseq);
      auto name = players_[chaining_player_]->nickname_;
      for (PlayerId pl = 0; pl < 2; pl++) {
        auto spec = card.get_spec(pl);
        auto tcname = card.name();
        if ((card.controler_ != pl) && (card.position_ & POS_FACEDOWN)) {
          tcname = position_to_string(card.position_) + " card";
        }
        players_[pl]->notify(name + " targets " + spec + " (" + tcname + ")");
      }
    } else if (msg_ == MSG_CONFIRM_DECKTOP) {
      if (!verbose_) {
        if (dp_ + 2 <= dl_) {
          read_u8();
          auto size = read_u8();
          skip_bytes(static_cast<int>(size) * 7);
        } else {
          dp_ = dl_;
        }
        return;
      }
      auto player = read_u8();
      auto size = read_u8();
      std::vector<Card> cards;
      for (int i = 0; i < size; ++i) {
        read_u32();
        auto c = read_u8();
        auto loc = read_u8();
        auto seq = read_u8();
        cards.push_back(get_card(c, loc, seq));
      }

      for (PlayerId pl = 0; pl < 2; pl++) {
        auto& p = players_[pl];
        if (pl == player) {
          p->notify(fmt::format("You reveal {} cards from your deck:", size));
        } else {
          p->notify(fmt::format("{} reveals {} cards from their deck:",
                                players_[player]->nickname_, size));
        }
        for (int i = 0; i < size; ++i) {
          p->notify(fmt::format("{}: {}", i + 1, cards[i].name()));
        }
      }
    } else if (msg_ == MSG_RANDOM_SELECTED) {
      if (!verbose_) {
        if (dp_ + 2 <= dl_) {
          read_u8();
          auto count = read_u8();
          skip_bytes(static_cast<int>(count) * 4);
        } else {
          dp_ = dl_;
        }
        return;
      }
      auto player = read_u8();
      auto count = read_u8();
      std::vector<Card> cards;

      for (int i = 0; i < count; ++i) {
        auto c = read_u8();
        auto loc = read_u8();
        if (loc & LOCATION_OVERLAY) {
          throw std::runtime_error("Overlay not supported for random selected");
        }
        auto seq = read_u8();
        auto pos = read_u8();
        cards.push_back(get_card(c, loc, seq));
      }

      for (PlayerId pl = 0; pl < 2; pl++) {
        auto& p = players_[pl];
        auto s = "card is";
        if (count > 1) {
          s = "cards are";
        }
        if (pl == player) {
          p->notify(fmt::format("Your {} {} randomly selected:", s, count));
        } else {
          p->notify(fmt::format("{}'s {} {} randomly selected:",
                                players_[player]->nickname_, s, count));
        }
        for (int i = 0; i < count; ++i) {
          p->notify(fmt::format("{}: {}", cards[i].get_spec(pl), cards[i].name()));
        }
      }
    } else if (msg_ == MSG_PLAYER_HINT) {
      if (!verbose_) {
        skip_bytes(6);
        return;
      }
      skip_bytes(6);
      // TODO(3): implement output
    } else if (msg_ == MSG_CARD_TARGET) {
      if (!verbose_) {
        skip_bytes(8);
        return;
      }
      auto c1 = read_u8();
      auto l1 = read_u8();
      auto s1 = read_u8();
      read_u8();
      auto c2 = read_u8();
      auto l2 = read_u8();
      auto s2 = read_u8();
      read_u8();

      Card card1 = get_card(c1, l1, s1);
      Card card2 = get_card(c2, l2, s2);
      for (PlayerId pl = 0; pl < 2; pl++) {
        auto& p = players_[pl];
        auto spec1 = card1.get_spec(pl);
        auto spec2 = card2.get_spec(pl);
        auto c1name = card1.name();
        auto c2name = card2.name();
        if ((card1.controler_ != pl) && (card1.position_ & POS_FACEDOWN)) {
          c1name = position_to_string(card1.position_) + " card";
        }
        if ((card2.controler_ != pl) && (card2.position_ & POS_FACEDOWN)) {
          c2name = position_to_string(card2.position_) + " card";
        }
        p->notify(fmt::format(" {} ({}) targets {} ({})", spec1, c1name, spec2, c2name));
      }
    } else if (msg_ == MSG_CONFIRM_CARDS) {
      auto player = read_u8();
      [[maybe_unused]] auto skip_panel = read_u8();
      auto size = read_u8();
      std::vector<Card> cards;
      for (int i = 0; i < size; ++i) {
        CardCode code = read_u32();
        auto c = read_u8();
        auto loc = read_u8();
        auto seq = read_u8();
        if (verbose_) {
          cards.push_back(get_card(c, loc, seq));
        }
        if (player < 2 && c < 2 && c != player) {
          if (const ::card *pc = find_ocg_card(c, loc, seq)) {
            revealed_to_[player][pc] = loc;
          }
          if (public_event_history_) {
            LegalAction ev;
            ev.msg_ = MSG_CONFIRM_CARDS;
            ev.act_ = ActionAct::Activate;
            auto it_cid = card_ids_.find(code);
            ev.cid_ = (it_cid != card_ids_.end()) ? it_cid->second : 0;
            push_public_event(c, ev);
          }
        }
      }
      if (!verbose_) {
        return;
      }

      auto& pl = players_[player];
      auto& op = players_[1 - player];

      op->notify(fmt::format("{} shows you {} cards.", pl->nickname_, size));
      for (int i = 0; i < size; ++i) {
        pl->notify(fmt::format("{}: {}", i + 1, cards[i].name()));
      }
    } else if (msg_ == MSG_MISSED_EFFECT) {
      if (!verbose_) {
        skip_bytes(8);
        return;
      }
      dp_ += 4;
      CardCode code = read_u32();
      Card card = c_get_card(code);
      for (PlayerId pl = 0; pl < 2; pl++) {
        auto spec = card.get_spec(pl);
        auto str = get_system_string(1622);
        std::string fmt_str = "[%ls]";
        str = str.replace(str.find(fmt_str), fmt_str.length(), card.name());
        players_[pl]->notify(str);
      }
    } else if (msg_ == MSG_SORT_CARD) {
      // TODO(3): implement action
      if (!verbose_) {
        if (dp_ + 2 <= dl_) {
          read_u8();
          auto size = read_u8();
          skip_bytes(static_cast<int>(size) * 7);
        } else {
          dp_ = dl_;
        }
        resp_buf_[0] = 255;
        YGO_SetResponseb(pduel_, resp_buf_);
        return;
      }
      auto player = read_u8();
      auto size = read_u8();
      std::vector<Card> cards;
      for (int i = 0; i < size; ++i) {
        read_u32();
        auto c = read_u8();
        auto loc = read_u8();
        auto seq = read_u8();
        cards.push_back(get_card(c, loc, seq));
      }
      auto& pl = players_[player];
      pl->notify(
          "Sort " + std::to_string(size) +
          " cards by entering numbers separated by spaces (c = cancel):");
      for (int i = 0; i < size; ++i) {
        pl->notify(fmt::format("{}: {}", i + 1, cards[i].name()));
      }

      fmt::println("sort card action not implemented");
      resp_buf_[0] = 255;
      YGO_SetResponseb(pduel_, resp_buf_);

      // // generate all permutations
      // std::vector<int> perm(size);
      // std::iota(perm.begin(), perm.end(), 0);
      // std::vector<std::vector<int>> perms;
      // do {
      //   auto option = std::accumulate(perm.begin(), perm.end(),
      //   std::string(),
      //                                 [&](std::string &acc, int i) {
      //                                   return acc + std::to_string(i + 1) +
      //                                   " ";
      //                                 });
      //   options_.push_back(option);
      // } while (std::next_permutation(perm.begin(), perm.end()));
      // options_.push_back("c");
      // callback_ = [this](int idx) {
      //   const auto &option = options_[idx];
      //   if (option == "c") {
      //     resp_buf_[0] = 255;
      //     YGO_SetResponseb(pduel_, resp_buf_);
      //     return;
      //   }
      //   std::istringstream iss(option);
      //   int x;
      //   int i = 0;
      //   while (iss >> x) {
      //     resp_buf_[i] = uint8_t(x);
      //     i++;
      //   }
      //   YGO_SetResponseb(pduel_, resp_buf_);
      // };
    } else if (msg_ == MSG_ADD_COUNTER) {
      if (!verbose_) {
        skip_bytes(7);
        return;
      }
      auto ctype = read_u16();
      auto player = read_u8();
      auto loc = read_u8();
      auto seq = read_u8();
      auto count = read_u16();
      auto c = get_card(player, loc, seq);
      auto& pl = players_[player];
      PlayerId op_id = 1 - player;
      auto& op = players_[op_id];
      // TODO(3): counter type to string
      pl->notify(fmt::format("{} counter(s) of type {} placed on {} ().", count, "UNK", c.name(), c.get_spec(player)));
      op->notify(fmt::format("{} counter(s) of type {} placed on {} ().", count, "UNK", c.name(), c.get_spec(op_id)));
    } else if (msg_ == MSG_REMOVE_COUNTER) {
      if (!verbose_) {
        skip_bytes(7);
        return;
      }
      auto ctype = read_u16();
      auto player = read_u8();
      auto loc = read_u8();
      auto seq = read_u8();
      auto count = read_u16();
      auto c = get_card(player, loc, seq);
      auto& pl = players_[player];
      PlayerId op_id = 1 - player;
      auto& op = players_[op_id];
      pl->notify(fmt::format("{} counter(s) of type {} removed from {} ().", count, "UNK", c.name(), c.get_spec(player)));
      op->notify(fmt::format("{} counter(s) of type {} removed from {} ().", count, "UNK", c.name(), c.get_spec(op_id)));
    } else if (msg_ == MSG_ATTACK_DISABLED) {
      if (!verbose_) {
        return;
      }
      for (PlayerId pl = 0; pl < 2; pl++) {
        players_[pl]->notify(get_system_string(1621));
      }
    } else if (msg_ == MSG_SHUFFLE_SET_CARD) {
      uint8_t shuf_loc = read_u8();
      clear_revealed_loc_all(shuf_loc);
      if (dp_ < dl_) {
        auto ct = read_u8();
        skip_bytes(static_cast<int>(ct) * 8);  // ct old info_locs + ct new info_locs
      }
      if (!verbose_) {
        return;
      }
    } else if (msg_ == MSG_FIELD_DISABLED) {
      field_disabled_mask_ = read_u32();
    } else if (msg_ == MSG_SHUFFLE_DECK) {
      auto player = read_u8();
      if (player < 2) {
        clear_revealed_loc(player, LOCATION_DECK);
      }
      if (!verbose_) {
        return;
      }
      auto& pl = players_[player];
      auto& op = players_[1 - player];
      pl->notify("You shuffled your deck.");
      op->notify(pl->nickname_ + " shuffled their deck.");
    } else if (msg_ == MSG_SHUFFLE_EXTRA) {
      auto player = read_u8();
      if (player < 2) {
        clear_revealed_loc(player, LOCATION_EXTRA);
      }
      if (!verbose_) {
        if (dp_ < dl_) {
          auto count = read_u8();
          skip_bytes(static_cast<int>(count) * 4);
        }
        return;
      }
      auto count = read_u8();
      for (int i = 0; i < count; ++i) {
        read_u32();
      }
      auto& pl = players_[player];
      auto& op = players_[1 - player];
      pl->notify(fmt::format("You shuffled your extra deck ({}).", count));
      op->notify(fmt::format("{} shuffled their extra deck ({}).", pl->nickname_, count));
    } else if (msg_ == MSG_SHUFFLE_HAND) {
      auto player = read_u8();
      if (dp_ < dl_) {
        auto count = read_u8();
        skip_bytes(static_cast<int>(count) * 4);
      }
      if (!verbose_) {
        return;
      }

      auto& pl = players_[player];
      auto& op = players_[1 - player];
      pl->notify("You shuffled your hand.");
      op->notify(pl->nickname_ + " shuffled their hand.");
    } else if (msg_ == MSG_SUMMONED) {
      // 0-byte payload
    } else if (msg_ == MSG_SUMMONING) {
      CardCode code = read_u32();
      uint32_t loc = read_u32();
      uint8_t ctrl = static_cast<uint8_t>(loc & 0xff);
      if (ctrl < 2 && turn_summon_count_[ctrl] < 250) {
        turn_summon_count_[ctrl]++;
      }
      if (!verbose_) {
        return;
      }
      Card card = c_get_card(code);
      card.set_location(loc);
      const auto &nickname = players_[card.controler_]->nickname_;
      for (auto& pl : players_) {
        pl->notify(nickname + " summoning " + card.name() + " (" +
                   std::to_string(card.attack_) + "/" +
                   std::to_string(card.defense_) + ") in " +
                   card.get_position() + " position.");
      }
    } else if (msg_ == MSG_SPSUMMONED) {
      // 0-byte payload
    } else if (msg_ == MSG_FLIPSUMMONED) {
      // 0-byte payload
    } else if (msg_ == MSG_FLIPSUMMONING) {
      auto code = read_u32();
      auto location = read_u32();
      // Wave 4C fix: Flip Summons do NOT count toward Nibiru (Normal + Special Summons only).
      if (!verbose_) {
        return;
      }

      Card card = c_get_card(code);
      card.set_location(location);

      auto& cpl = players_[card.controler_];
      for (PlayerId pl = 0; pl < 2; pl++) {
        auto spec = card.get_spec(pl);
        players_[1 - pl]->notify(cpl->nickname_ + " flip summons " + spec +
                                 " (" + card.name() + ")");
      }
    } else if (msg_ == MSG_SPSUMMONING) {
      CardCode code = read_u32();
      uint32_t loc = read_u32();
      uint8_t ctrl = static_cast<uint8_t>(loc & 0xff);
      if (ctrl < 2 && turn_spsummon_count_[ctrl] < 250) {
        turn_spsummon_count_[ctrl]++;
      }
      if (!verbose_) {
        return;
      }
      Card card = c_get_card(code);
      card.set_location(loc);
      const auto &nickname = players_[card.controler_]->nickname_;
      for (PlayerId p = 0; p < 2; p++) {
        auto& pl = players_[p];
        auto pos = card.get_position();
        auto atk = std::to_string(card.attack_);
        auto def = std::to_string(card.defense_);
        std::string name = p == card.controler_ ? "You" : nickname;
        if (card.type_ & TYPE_LINK) {
          pl->notify(name + " special summoning " + card.name() + " (" +
                     atk + ") in " + pos + " position.");
        } else {
          pl->notify(name + " special summoning " + card.name() + " (" +
                     atk + "/" + def + ") in " + pos + " position.");
        }
      }
    } else if (msg_ == MSG_CHAIN_NEGATED) {
      if (dp_ < dl_) pc_.on_chain_negated(read_u8());
    } else if (msg_ == MSG_CHAIN_DISABLED) {
      if (dp_ < dl_) pc_.on_chain_disabled(read_u8());
    } else if (msg_ == MSG_CHAIN_SOLVED) {
      if (dp_ < dl_) pc_.on_chain_solved(read_u8());
      clear_revealed_loc_all(LOCATION_DECK);
    } else if (msg_ == MSG_CHAIN_SOLVING) {
      if (dp_ < dl_) read_u8();
    } else if (msg_ == MSG_CHAINED) {
      if (dp_ < dl_) read_u8();
    } else if (msg_ == MSG_CHAIN_END) {
      pc_.on_chain_end();
    } else if (msg_ == MSG_CHAINING) {
      CardCode code = read_u32();
      uint32_t loc = read_u32();
      [[maybe_unused]] auto tc = read_u8();
      [[maybe_unused]] auto tl = read_u8();
      [[maybe_unused]] auto ts = read_u8();
      [[maybe_unused]] uint32_t desc = read_u32();
      [[maybe_unused]] auto cs = read_u8();
      uint8_t c = static_cast<uint8_t>(loc & 0xff);
      if (c < 2) {
        chaining_player_ = c;
        uint8_t cloc = static_cast<uint8_t>((loc >> 8) & 0xffu);
        uint8_t cseq = static_cast<uint8_t>((loc >> 16) & 0xffu);
        uint8_t cpos = static_cast<uint8_t>((loc >> 24) & 0xffu);
        const ::card *cpc = find_ocg_card(c, cloc, cseq, (cloc & LOCATION_OVERLAY) ? static_cast<int>(cpos) : -1);
        pc_.on_chaining(c, code, tl, desc, cpc);
        if (public_event_history_) {
          auto it_cid = card_ids_.find(code);
          CardId cid = (it_cid != card_ids_.end()) ? it_cid->second : 0;
          bool is_dup = ((uint8_t(public_history_[pub_ha_p_](0)) & 0x03u) == (c + 1)) &&
                        (uint8_t(public_history_[pub_ha_p_](1)) == static_cast<uint8_t>(cid >> 8)) &&
                        (uint8_t(public_history_[pub_ha_p_](2)) == static_cast<uint8_t>(cid & 0xff));
          if (!is_dup) {
            LegalAction ev;
            ev.msg_ = MSG_CHAINING;
            ev.act_ = ActionAct::Activate;
            ev.cid_ = cid;
            push_public_event(c, ev);
          }
        }
      }
      if (!verbose_) {
        return;
      }
      Card card = c_get_card(code);
      card.set_location(loc);
      PlayerId o = 1 - c;
      chaining_player_ = c;
      players_[c]->notify("Activating " + card.get_spec(c) + " (" + card.name() +
                          ")");
      players_[o]->notify(players_[c]->nickname_ + " activating " +
                          card.get_spec(o) + " (" + card.name() + ")");
    } else if (msg_ == MSG_DAMAGE) {
      auto player = read_u8();
      auto amount = read_u32();
      _damage(player, amount);
    } else if (msg_ == MSG_RECOVER) {
      auto player = read_u8();
      auto amount = read_u32();
      _recover(player, amount);
    } else if (msg_ == MSG_LPUPDATE) {
      auto player = read_u8();
      auto lp = read_u32();
      if (lp >= lp_[player]) {
        _recover(player, lp - lp_[player]);
      } else {
        _damage(player, lp_[player] - lp);
      }
    } else if (msg_ == MSG_PAY_LPCOST) {
      auto player = read_u8();
      auto cost = read_u32();
      lp_[player] -= cost;
      if (!verbose_) {
        return;
      }
      auto& pl = players_[player];
      pl->notify("You pay " + std::to_string(cost) + " LP. Your LP is now " +
                 std::to_string(lp_[player]) + ".");
      players_[1 - player]->notify(
          pl->nickname_ + " pays " + std::to_string(cost) + " LP. " +
          pl->nickname_ + "'s LP is now " + std::to_string(lp_[player]) + ".");
    } else if (msg_ == MSG_ATTACK) {
      auto attacker = read_u32();
      PlayerId ac = attacker & 0xff;
      auto aloc = (attacker >> 8) & 0xff;
      auto aseq = (attacker >> 16) & 0xff;
      auto apos = (attacker >> 24) & 0xff;
      auto target = read_u32();
      PlayerId tc = target & 0xff;
      auto tloc = (target >> 8) & 0xff;
      auto tseq = (target >> 16) & 0xff;
      auto tpos = (target >> 24) & 0xff;
      pc_.clear_attack();
      if (!((ac == 0) && (aloc == 0) && (aseq == 0) && (apos == 0))) {
        pc_.attacker_card = find_ocg_card(ac, aloc, aseq);
        if ((tc == 0) && (tloc == 0) && (tseq == 0) && (tpos == 0)) {
          pc_.attack_state = 1;  // direct attack declared
        } else {
          pc_.attack_target_card = find_ocg_card(tc, tloc, tseq);
          pc_.attack_state = 2;  // monster attack declared
        }
      }
      if (!verbose_) {
        return;
      }

      if ((ac == 0) && (aloc == 0) && (aseq == 0) && (apos == 0)) {
        return;
      }

      Card acard = get_card(ac, aloc, aseq);
      auto name = players_[ac]->nickname_;
      if ((tc == 0) && (tloc == 0) && (tseq == 0) && (tpos == 0)) {
        for (PlayerId i = 0; i < 2; i++) {
          players_[i]->notify(name + " prepares to attack with " +
                              acard.get_spec(i) + " (" + acard.name() + ")");
        }
        return;
      }

      Card tcard = get_card(tc, tloc, tseq);
      for (PlayerId i = 0; i < 2; i++) {
        auto aspec = acard.get_spec(i);
        auto tspec = tcard.get_spec(i);
        auto tcname = tcard.name();
        if ((tcard.controler_ != i) && (tcard.position_ & POS_FACEDOWN)) {
          tcname = tcard.get_position() + " card";
        }
        players_[i]->notify(name + " prepares to attack " + tspec + " (" +
                            tcname + ") with " + aspec + " (" + acard.name() +
                            ")");
      }
    } else if (msg_ == MSG_DAMAGE_STEP_START) {
      pc_.attack_state = 3;
      if (!verbose_) {
        return;
      }
      for (int i = 0; i < 2; i++) {
        players_[i]->notify("begin damage");
      }
    } else if (msg_ == MSG_DAMAGE_STEP_END) {
      pc_.clear_attack();
      if (!verbose_) {
        return;
      }
      for (int i = 0; i < 2; i++) {
        players_[i]->notify("end damage");
      }
    } else if (msg_ == MSG_BATTLE) {
      if (!verbose_) {
        skip_bytes(26);
        return;
      }
      auto attacker = read_u32();
      auto aa = read_u32();
      auto ad = read_u32();
      auto bd0 = read_u8();
      auto target = read_u32();
      auto da = read_u32();
      auto dd = read_u32();
      auto bd1 = read_u8();

      auto ac = attacker & 0xff;
      auto aloc = (attacker >> 8) & 0xff;
      auto aseq = (attacker >> 16) & 0xff;

      auto tc = target & 0xff;
      auto tloc = (target >> 8) & 0xff;
      auto tseq = (target >> 16) & 0xff;
      auto tpos = (target >> 24) & 0xff;

      Card acard = get_card(ac, aloc, aseq);
      Card tcard;
      if (tloc != 0) {
        tcard = get_card(tc, tloc, tseq);
      }
      for (int i = 0; i < 2; i++) {
        auto& pl = players_[i];
        std::string attacker_points;
        if (acard.type_ & TYPE_LINK) {
          attacker_points = std::to_string(aa);
        } else {
          attacker_points = std::to_string(aa) + "/" + std::to_string(ad);
        }
        if (tloc != 0) {
          std::string defender_points;
          if (tcard.type_ & TYPE_LINK) {
            defender_points = std::to_string(da);
          } else {
            defender_points = std::to_string(da) + "/" + std::to_string(dd);
          }
          pl->notify(acard.name() + "(" + attacker_points + ")" + " attacks " +
                     tcard.name() + " (" + defender_points + ")");
        } else {
          pl->notify(acard.name() + "(" + attacker_points + ")" + " attacks");
        }
      }
    } else if (msg_ == MSG_WIN) {
      auto player = read_u8();
      auto reason = read_u8();
      _duel_end(player, reason);
      if (verbose_) {
        auto l_reason = reason_to_string(reason);
        if (player < 2) {
          auto& winner = players_[player];
          auto& loser = players_[1 - player];
          winner->notify("You won (" + l_reason + ").");
          loser->notify("You lost (" + l_reason + ").");
        } else {
          for (PlayerId pl = 0; pl < 2; ++pl) {
            players_[pl]->notify("Draw (" + l_reason + ").");
          }
        }
      }
    } else if (msg_ == MSG_RETRY) {
      throw std::runtime_error("Retry");
    } else if (msg_ == MSG_SELECT_BATTLECMD) {
      auto player = read_u8();
      auto activatable = read_cardlist_spec(player, true);
      auto attackable = read_cardlist_spec(player, true, true);
      bool to_m2 = read_u8();
      bool to_ep = read_u8();

      auto& pl = players_[player];
      if (verbose_) {
        pl->notify("Battle menu:");
      }
      for (const auto [code_t, spec, desc] : activatable) {
        CardCode code = code_t;
        if(code & 0x80000000) {
          code &= 0x7fffffff;
        }
        auto [code_d, eff_idx] = unpack_desc(code, desc);
        if (desc == 0) {
          code_d = code;
        }
        auto la = LegalAction::activate_spec(eff_idx, spec);
        if (code_d != 0) {
          la.cid_ = c_get_card_id(code_d);
        }
        legal_actions_.push_back(la);
        if (verbose_) {
          auto c = c_get_card(code);
          int cmd_idx = legal_actions_.size();
          std::string s = fmt::format(
            "{}: activate {}({}) [{}/{}] ({})",
            cmd_idx, c.name(), spec, c.attack_, c.defense_, c.get_effect_description(code_d, eff_idx));
        }
      }
      for (const auto [code, spec, data] : attackable) {
        bool direct_attackable = data & 0x1;
        auto act = direct_attackable ? ActionAct::DirectAttack : ActionAct::Attack;

        legal_actions_.push_back(
          LegalAction::act_spec(act, spec));
        if (verbose_) {
          auto [controller, loc, seq, pos] = spec_to_ls(player, spec);
          auto c = get_card(controller, loc, seq);
          int cmd_idx = legal_actions_.size();
          auto attack_str = direct_attackable ? "direct attack" : "attack";
          std::string s = fmt::format(
            "{}: {} {}({}) ", cmd_idx, attack_str, c.name(), spec);
          if (c.type_ & TYPE_LINK) {
            s += fmt::format("[{}]", c.attack_);
          } else {
            s += fmt::format("[{}/{}]", c.attack_, c.defense_);
          }
          pl->notify(s);
        }
      }
      if (to_m2) {
        legal_actions_.push_back(
          LegalAction::phase(ActionPhase::Main2));
        int cmd_idx = legal_actions_.size();
        if (verbose_) {
          pl->notify(fmt::format("{}: Main phase 2.", cmd_idx));
        }
      }
      if (to_ep) {
        legal_actions_.push_back(
          LegalAction::phase(ActionPhase::End));
        int cmd_idx = legal_actions_.size();
        if (verbose_) {
          pl->notify(fmt::format("{}: End phase.", cmd_idx));
        }
      }
      int n_activatables = activatable.size();
      int n_attackables = attackable.size();
      to_play_ = player;
      callback_ = [this, n_activatables, n_attackables, to_ep, to_m2](int idx) {
        const auto &la = legal_actions_[idx];
        if (idx < n_activatables) {
          YGO_SetResponsei(pduel_, idx << 16);
        } else if (idx < (n_activatables + n_attackables)) {
          idx = idx - n_activatables;
          YGO_SetResponsei(pduel_, (idx << 16) + 1);
        } else if ((la.phase_ == ActionPhase::End) && to_ep) {
          YGO_SetResponsei(pduel_, 3);
        } else if ((la.phase_ == ActionPhase::Main2) && to_m2) {
          YGO_SetResponsei(pduel_, 2);
        } else {
          throw std::runtime_error("Invalid option");
        }
      };
    } else if (msg_ == MSG_SELECT_UNSELECT_CARD) {
      // TODO: add feature of selected cards (also for multi select)
      auto player = read_u8();
      bool finishable = read_u8();
      bool cancelable = read_u8();
      auto min = read_u8();
      auto max = read_u8();
      auto select_size = read_u8();

      std::vector<std::string> select_specs;
      select_specs.reserve(select_size);
      struct CandMeta {
        CardCode code;
        uint8_t ctrl;
        uint8_t loc;
        uint8_t seq;
        uint8_t pos;
      };
      std::vector<CandMeta> select_meta;
      select_meta.reserve(select_size);
      if (verbose_) {
        auto& pl = players_[player];
        pl->notify("Select " + std::to_string(min) + " to " +
                   std::to_string(max) + " cards:");
        for (int i = 0; i < select_size; ++i) {
          auto code = read_u32();
          auto loc = read_u32();
          Card card = c_get_card(code);
          card.set_location(loc);
          card.sequence_ = resolve_select_deck_seq(
              0, i, player, static_cast<uint8_t>(card.controler_),
              static_cast<uint8_t>(card.location_), static_cast<uint8_t>(card.sequence_), code);
          auto spec = card.get_spec(player);
          select_specs.push_back(spec);
          select_meta.push_back({code, static_cast<uint8_t>(card.controler_),
                                 static_cast<uint8_t>(card.location_),
                                 static_cast<uint8_t>(card.sequence_),
                                 static_cast<uint8_t>(card.position_)});
          auto s = fmt::format("{}: {}({})", i + 1, card.name(), spec);
          pl->notify(s);
        }
      } else {
        for (int i = 0; i < select_size; ++i) {
          auto code = read_u32();
          auto controller = read_u8();
          auto loc = read_u8();
          auto seq = read_u8();
          auto pos = read_u8();
          seq = resolve_select_deck_seq(0, i, player, controller, loc, seq, code);
          auto spec = ls_to_spec(loc, seq, pos, controller != player);
          select_specs.push_back(spec);
          select_meta.push_back({code, controller, loc, seq, pos});
        }
      }

      auto unselect_size = read_u8();
      std::vector<std::string> unselect_specs;
      unselect_specs.reserve(unselect_size);
      pc_.selected_cards.clear();
      for (int ui = 0; ui < static_cast<int>(unselect_size) && (dp_ + 8 <= dl_); ++ui) {
        auto ucode = read_u32();
        auto uctrl = read_u8(); auto uloc = read_u8(); auto useq = read_u8(); auto upos = read_u8();
        useq = resolve_select_deck_seq(1, ui, player, uctrl, uloc, useq, ucode);
        unselect_specs.push_back(ls_to_spec(uloc, useq, upos, uctrl != player));
        if (const ::card *upc = find_ocg_card(uctrl, uloc, useq, (uloc & LOCATION_OVERLAY) ? static_cast<int>(upos) : -1)) {
          pc_.selected_cards.insert(upc);
        }
      }

      std::vector<int> kept_orig_idxs;
      kept_orig_idxs.reserve(select_size);
      if (prune_lossless_ && select_size > 1) {
        std::vector<uint64_t> seen_keys;
        seen_keys.reserve(select_size);
        for (int j = 0; j < select_size; ++j) {
          const auto &m = select_meta[j];
          bool is_pile = (m.loc == LOCATION_DECK || m.loc == LOCATION_HAND ||
                          m.loc == LOCATION_EXTRA || m.loc == LOCATION_GRAVE ||
                          m.loc == LOCATION_REMOVED);
          bool is_hidden_opp = (m.ctrl != player) &&
                               (m.loc == LOCATION_HAND || m.loc == LOCATION_DECK ||
                                m.loc == LOCATION_EXTRA || (m.pos & POS_FACEDOWN));
          if (is_pile && !is_hidden_opp && m.code != 0) {
            uint64_t key = make_dedup_key(m.code, m.ctrl, m.loc, m.seq, m.pos);
            bool dup = false;
            for (uint64_t k : seen_keys) {
              if (k == key) {
                dup = true;
                break;
              }
            }
            if (dup) {
              continue;
            }
            seen_keys.push_back(key);
          }
          kept_orig_idxs.push_back(j);
        }
        if (kept_orig_idxs.size() < static_cast<size_t>(select_size)) {
          g_profile_stats.dedup_options_removed.fetch_add(
              static_cast<uint64_t>(select_size - kept_orig_idxs.size()),
              std::memory_order_relaxed);
        }
      } else {
        for (int j = 0; j < select_size; ++j) {
          kept_orig_idxs.push_back(j);
        }
      }

      for (int orig_idx : kept_orig_idxs) {
        legal_actions_.push_back(LegalAction::from_spec(select_specs[orig_idx]));
      }

      if (finishable) {
        legal_actions_.push_back(LegalAction::finish());
      }

      // Deadlock guard: if select_size==0 and !finishable, expose unselect_cards
      if (legal_actions_.empty() && !unselect_specs.empty()) {
        for (size_t ui = 0; ui < unselect_specs.size(); ++ui) {
          legal_actions_.push_back(LegalAction::from_spec(unselect_specs[ui]));
          kept_orig_idxs.push_back(static_cast<int>(select_size) + static_cast<int>(ui));
        }
      }

      // Suppress zero-cost UI-undo Cancel whenever any legal card/unselect/finish exists:
      // all 12/12 cancelable scripts in the 436-card pool are pure UI back-buttons, and
      // exposing Cancel causes SpSummon <-> Cancel infinite loops (9/10 argmax, 8/10 sample)
      // plus max_steps=1000 draw reward hacking. Keep Cancel strictly as a last-resort deadlock escape.
      if (legal_actions_.empty() && cancelable) {
        legal_actions_.push_back(LegalAction::cancel());
      }

      to_play_ = player;
      callback_ = [this, kept_orig_idxs](int idx) {
        if (legal_actions_[idx].finish_ || legal_actions_[idx].act_ == ActionAct::Cancel) {
          YGO_SetResponsei(pduel_, -1);
        } else {
          resp_buf_[0] = 1;
          resp_buf_[1] = static_cast<byte>(kept_orig_idxs[idx]);
          YGO_SetResponseb(pduel_, resp_buf_);
        }
      };

    } else if (msg_ == MSG_SELECT_CARD) {
      auto player = read_u8();
      bool cancelable = read_u8();
      auto min = read_u8();
      auto max = read_u8();
      auto size = read_u8();

      if (min == 0) {
        throw std::runtime_error("Min == 0 not implemented for select card");
      }

      std::vector<std::string> specs;
      specs.reserve(size);
      struct CardCandMeta {
        CardCode code;
        uint8_t ctrl;
        uint8_t loc;
        uint8_t seq;
        uint8_t pos;
      };
      std::vector<CardCandMeta> cand_meta;
      cand_meta.reserve(size);
      if (verbose_) {
        std::vector<Card> cards;
        for (int i = 0; i < size; ++i) {
          auto code = read_u32();
          auto loc = read_u32();
          Card card = c_get_card(code);
          card.set_location(loc);
          card.sequence_ = resolve_select_deck_seq(
              0, i, player, static_cast<uint8_t>(card.controler_),
              static_cast<uint8_t>(card.location_), static_cast<uint8_t>(card.sequence_), code);
          cards.push_back(card);
          cand_meta.push_back({code, static_cast<uint8_t>(card.controler_),
                               static_cast<uint8_t>(card.location_),
                               static_cast<uint8_t>(card.sequence_),
                               static_cast<uint8_t>(card.position_)});
        }
        auto& pl = players_[player];
        pl->notify("Select " + std::to_string(min) + " to " +
                   std::to_string(max) + " cards separated by spaces:");
        for (const auto &card : cards) {
          auto spec = card.get_spec(player);
          specs.push_back(spec);
          int i = specs.size();
          if (card.controler_ != player && card.position_ & POS_FACEDOWN) {
            pl->notify(
              fmt::format("{}: {} card ({})", i, card.get_position(), spec));
          } else {
            pl->notify(
              fmt::format("{}: {} ({})", i, card.name(), spec));
          }
        }
      } else {
        for (int i = 0; i < size; ++i) {
          auto code = read_u32();
          auto controller = read_u8();
          auto loc = read_u8();
          auto seq = read_u8();
          auto pos = read_u8();
          seq = resolve_select_deck_seq(0, i, player, controller, loc, seq, code);
          auto spec = ls_to_spec(loc, seq, pos, controller != player);
          specs.push_back(spec);
          cand_meta.push_back({code, controller, loc, seq, pos});
        }
      }

      // Suppress zero-cost UI-undo Cancel whenever candidates exist (see MSG_SELECT_UNSELECT_CARD note).
      const bool expose_cancel = cancelable && specs.empty();

      if (prune_lossless_ && !expose_cancel && (min == max) && (max == size)) {
        resp_buf_[0] = size;
        for (int i = 0; i < size; ++i) {
          resp_buf_[i + 1] = i;
        }
        g_profile_stats.msg_pruned[MSG_SELECT_CARD].fetch_add(
            1, std::memory_order_relaxed);
        YGO_SetResponseb(pduel_, resp_buf_);
        return;
      }

      if (prune_lossless_ && !expose_cancel && min == 1 && max == 1 && size > 1) {
        std::vector<int> kept_orig_idxs;
        kept_orig_idxs.reserve(size);
        std::vector<uint64_t> seen_keys;
        seen_keys.reserve(size);
        for (int j = 0; j < size; ++j) {
          const auto &m = cand_meta[j];
          bool is_pile = (m.loc == LOCATION_DECK || m.loc == LOCATION_HAND ||
                          m.loc == LOCATION_EXTRA || m.loc == LOCATION_GRAVE ||
                          m.loc == LOCATION_REMOVED);
          bool is_hidden_opp = (m.ctrl != player) &&
                               (m.loc == LOCATION_HAND || m.loc == LOCATION_DECK ||
                                m.loc == LOCATION_EXTRA || (m.pos & POS_FACEDOWN));
          if (is_pile && !is_hidden_opp && m.code != 0) {
            uint64_t key = make_dedup_key(m.code, m.ctrl, m.loc, m.seq, m.pos);
            bool dup = false;
            for (uint64_t k : seen_keys) {
              if (k == key) {
                dup = true;
                break;
              }
            }
            if (dup) {
              continue;
            }
            seen_keys.push_back(key);
          }
          kept_orig_idxs.push_back(j);
        }
        if (kept_orig_idxs.size() < static_cast<size_t>(size)) {
          g_profile_stats.dedup_options_removed.fetch_add(
              static_cast<uint64_t>(size - kept_orig_idxs.size()),
              std::memory_order_relaxed);
          for (int orig_idx : kept_orig_idxs) {
            legal_actions_.push_back(LegalAction::from_spec(specs[orig_idx]));
          }
          to_play_ = player;
          callback_ = [this, kept_orig_idxs](int idx) {
            resp_buf_[0] = 1;
            resp_buf_[1] = static_cast<byte>(kept_orig_idxs[idx]);
            YGO_SetResponseb(pduel_, resp_buf_);
          };
          return;
        }
      }

      init_multi_select(min, max, 0, specs, 0, {}, expose_cancel);

      to_play_ = player;
      callback_ = [this](int idx) {
        _callback_multi_select(idx, ms_max_ == 1);
      };
    } else if (msg_ == MSG_SELECT_TRIBUTE) {
      auto player = read_u8();
      bool cancelable = read_u8();
      auto min = read_u8();
      auto max = read_u8();
      auto size = read_u8();

      if (min == 0) {
        throw std::runtime_error("Min == 0 not implemented for select tribute");
      }

      std::vector<int> release_params;
      release_params.reserve(size);
      std::vector<std::string> specs;
      specs.reserve(size);
      if (verbose_) {
        std::vector<Card> cards;
        for (int i = 0; i < size; ++i) {
          auto code = read_u32();
          auto controller = read_u8();
          auto loc = read_u8();
          auto seq = read_u8();
          auto release_param = read_u8();
          seq = resolve_select_deck_seq(0, i, player, controller, loc, seq, code);
          Card card = get_card(controller, loc, seq);
          cards.push_back(card);
          release_params.push_back(release_param);
        }
        auto& pl = players_[player];
        pl->notify("Select " + std::to_string(min) + " to " +
                   std::to_string(max) +
                   " cards to tribute separated by spaces:");
        for (const auto &card : cards) {
          auto spec = card.get_spec(player);
          specs.push_back(spec);
          pl->notify(
            fmt::format("{}: {} ({})", specs.size(), card.name(), spec));
        }
      } else {
        for (int i = 0; i < size; ++i) {
          auto code = read_u32();
          auto controller = read_u8();
          auto loc = read_u8();
          auto seq = read_u8();
          auto release_param = read_u8();
          seq = resolve_select_deck_seq(0, i, player, controller, loc, seq, code);
          auto spec = ls_to_spec(loc, seq, 0, controller != player);
          specs.push_back(spec);

          release_params.push_back(release_param);
        }
      }

      bool has_weight =
          std::any_of(release_params.begin(), release_params.end(),
                      [](int i) { return i != 1; });

      if (min != max) {
        throw std::runtime_error(
          fmt::format("min({}) != max({}), not implemented for select tribute", min, max));
      }

      if (has_weight) {
        throw std::runtime_error("weight not implemented for select tribute");
        // combs = combinations_with_weight(release_params, min);
      }

      // Suppress zero-cost UI-undo Cancel whenever candidates exist (see MSG_SELECT_UNSELECT_CARD note).
      const bool expose_cancel = cancelable && specs.empty();

      if (prune_lossless_ && !expose_cancel && (min == max) && (max == size) &&
          !has_weight) {
        resp_buf_[0] = size;
        for (int i = 0; i < size; ++i) {
          resp_buf_[i + 1] = i;
        }
        g_profile_stats.msg_pruned[MSG_SELECT_TRIBUTE].fetch_add(
            1, std::memory_order_relaxed);
        YGO_SetResponseb(pduel_, resp_buf_);
        return;
      }

      init_multi_select(min, max, 0, specs, 0, {}, expose_cancel);

      to_play_ = player;
      callback_ = [this](int idx) {
        _callback_multi_select(idx, ms_max_ == 1);
      };
    } else if (msg_ == MSG_SELECT_SUM) {
      // ritual summoning mode 1 (max)
      auto mode = read_u8();
      auto player = read_u8();
      auto val = read_u32();
      pc_.select_sum_target = static_cast<uint8_t>(std::min<uint32_t>(val, 255u));
      int _min = read_u8();
      int _max = read_u8();
      auto must_select_size = read_u8();

      if (mode == 0) {
        if (must_select_size > 2) {
          throw std::runtime_error(
              " must select size: " + std::to_string(must_select_size) +
              " not implemented for MSG_SELECT_SUM");
        }
      } else {
        throw std::runtime_error("mode: " + std::to_string(mode) +
                                 " not implemented for MSG_SELECT_SUM");
      }

      std::vector<int> select_params;
      std::vector<std::string> select_specs;

      int expected = val;
      if (verbose_) {
        std::vector<Card> must_select;
        must_select.reserve(must_select_size);
        for (int i = 0; i < must_select_size; ++i) {
          auto code = read_u32();
          auto controller = read_u8();
          auto loc = read_u8();
          auto seq = read_u8();
          auto param = read_u32();
          seq = resolve_select_deck_seq(2, i, player, controller, loc, seq, code);
          Card card = get_card(controller, loc, seq);
          must_select.push_back(card);
          expected -= (param & 0xff);
        }
        auto& pl = players_[player];
        pl->notify("Select cards with a total value of " +
                   std::to_string(expected) + ", seperated by spaces.");
        for (const auto &card : must_select) {
          auto spec = card.get_spec(player);
          pl->notify(card.name() + " (" + spec +
                     ") must be selected, automatically selected.");
        }
      } else {
        for (int i = 0; i < must_select_size; ++i) {
          auto code = read_u32();
          auto controller = read_u8();
          auto loc = read_u8();
          auto seq = read_u8();
          auto param = read_u32();
          seq = resolve_select_deck_seq(2, i, player, controller, loc, seq, code);
          auto spec = ls_to_spec(loc, seq, 0, controller != player);
          expected -= (param & 0xff);
        }
      }

      uint8_t select_size = read_u8();
      select_params.reserve(select_size);
      select_specs.reserve(select_size);

      if (verbose_) {
        std::vector<Card> select;
        select.reserve(select_size);
        for (int i = 0; i < select_size; ++i) {
          auto code = read_u32();
          auto controller = read_u8();
          auto loc = read_u8();
          auto seq = read_u8();
          auto param = read_u32();
          seq = resolve_select_deck_seq(0, i, player, controller, loc, seq, code);
          Card card = get_card(controller, loc, seq);
          select.push_back(card);
          select_params.push_back(param);
        }
        auto& pl = players_[player];
        for (const auto &card : select) {
          auto spec = card.get_spec(player);
          select_specs.push_back(spec);
          pl->notify(
            fmt::format("{}: {} ({})", select_specs.size(), card.name(), spec));
        }
      } else {
        for (int i = 0; i < select_size; ++i) {
          auto code = read_u32();
          auto controller = read_u8();
          auto loc = read_u8();
          auto seq = read_u8();
          auto param = read_u32();
          seq = resolve_select_deck_seq(0, i, player, controller, loc, seq, code);
          auto spec = ls_to_spec(loc, seq, 0, controller != player);
          select_specs.push_back(spec);
          select_params.push_back(param);
        }
      }

      std::vector<std::vector<int>> card_levels;
      for (int i = 0; i < select_size; ++i) {
        std::vector<int> levels;
        int level1 = select_params[i] & 0xff;
        int level2 = (select_params[i] >> 16);
        if (level1 > 0) {
          levels.push_back(level1);
        }
        if (level2 > 0) {
          levels.push_back(level2);
        }
        card_levels.push_back(levels);
      }

      // We assume any card_level can be the first

      std::vector<std::vector<int>> combs =
          combinations_with_weight2(card_levels, expected);
      
      for (auto &comb : combs) {
        std::sort(comb.begin(), comb.end());
      }

      init_multi_select(
        _min, _max, must_select_size, select_specs, 1, combs);

      to_play_ = player;
      callback_ = [this](int idx) {
        _callback_multi_select_2(idx);
      };

    } else if (msg_ == MSG_SELECT_CHAIN) {
      auto player = read_u8();
      auto size = read_u8();
      auto spe_count = read_u8();
      bool forced = false;
      dp_ += 8;
      // auto hint_timing = read_u32();
      // auto other_timing = read_u32();

      std::vector<CardCode> codes;
      std::vector<uint32_t> descs;
      std::vector<std::string> specs;
      for (int i = 0; i < size; ++i) {
        auto flag = read_u8();
        if (read_u8()) {
          forced = true;
        }
        CardCode code = read_u32();
        codes.push_back(code);
        PlayerId c = read_u8();
        uint8_t loc = read_u8();
        uint8_t seq = read_u8();
        uint8_t pos = read_u8();
        specs.push_back(ls_to_spec(loc, seq, pos, c != player));
        uint32_t desc = read_u32();
        descs.push_back(desc);
      }

      if ((size == 0) && (spe_count == 0)) {
        // non-GUI don't need this
        // if (verbose_) {
        //   fmt::println("keep processing");
        // }
        YGO_SetResponsei(pduel_, -1);
        return;
      }

      auto& pl = players_[player];
      auto& op = players_[1 - player];
      chaining_player_ = player;
      if (!op->seen_waiting_) {
        if (verbose_) {
          op->notify("Waiting for opponent.");
        }
        op->seen_waiting_ = true;
      }

      if (verbose_) {
        pl->notify("Select chain:");
      }

      for (int i = 0; i < size; i++) {
        CardCode code = codes[i];
        uint32_t desc = descs[i];
        auto spec = specs[i];
        auto [code_d, eff_idx] = unpack_desc(code, desc);
        if (desc == 0) {
          code_d = code;
        }
        auto la = LegalAction::activate_spec(eff_idx, spec);
        if (code_d != 0) {
          la.cid_ = c_get_card_id(code_d);
        }
        legal_actions_.push_back(la);
        if (verbose_) {
          auto c = c_get_card(code);
          std::string s = fmt::format(
            "{}: {}({}) ({})",
            i + 1, c.name(), spec, c.get_effect_description(code_d, eff_idx));
          pl->notify(s);
        }
      }

      // Phase B.5 v2 (Pre-Commitment Single-Window): if player previously toggled OFF (Cancel+Hide),
      // wake up on phase change; otherwise silently auto-pass this 1 optional chain window (zero flash, no 5th-summon cheat!).
      int tp_sum_chain = (tp_ < 2) ? (static_cast<int>(turn_summon_count_[tp_]) + static_cast<int>(turn_spsummon_count_[tp_])) : 0;
      if (enable_toggle_control_ && player < 2 && toggle_hide_rem_[player] > 0) {
        bool phase_changed = (toggle_hide_phase_[player] != current_phase_);
        if (phase_changed) {
          toggle_hide_rem_[player] = 0;
        } else if (!forced && size > 0) {
          toggle_hide_rem_[player]--;
          legal_actions_.clear();
          YGO_SetResponsei(pduel_, -1);
          return;
        }
      }

      if (!forced) {
        legal_actions_.push_back(LegalAction::cancel());
        if (verbose_) {
          pl->notify(fmt::format("{}: cancel", size + 1));
        }
        if (enable_toggle_control_ && size > 0 && player < 2 && toggle_mode_[player] != 2 &&
            static_cast<int>(legal_actions_.size()) < max_options()) {
          LegalAction la_hide = LegalAction::cancel();
          la_hide.number_ = 1;  // Phase B.5: Cancel + Toggle OFF (hide flash, forfeit next 2 optional prompts in phase)
          legal_actions_.push_back(la_hide);
          if (verbose_) {
            pl->notify(fmt::format("{}: cancel_toggle_off", legal_actions_.size()));
          }
        }
      }
      // Phase B.4: Compute observable MD Toggle flash visibility & public context bits if player chooses Cancel
      bool flash_visible = false;
      uint8_t flash_ctx_bits = 0;
      if (!forced && size > 0 && player < 2) {
        uint8_t tmode = toggle_mode_[player];
        if (tmode == 0) {
          flash_visible = (spe_count > 0);
        } else if (tmode == 1) {
          flash_visible = true;
        } else {
          flash_visible = false;
        }
        if (flash_visible) {
          PlayerId obs_p = 1 - player;
          duel *pd_c = reinterpret_cast<duel *>(pduel_);
          field *gf_c = pd_c ? pd_c->game_field : nullptr;
          bool in_chain = gf_c && !gf_c->core.current_chain.empty();
          int tp_sum = tp_sum_chain;
          if (current_phase_ == PHASE_DRAW || current_phase_ == PHASE_STANDBY) {
            flash_ctx_bits |= (1u << 1);
          } else if (current_phase_ == PHASE_MAIN1 || current_phase_ == PHASE_MAIN2) {
            flash_ctx_bits |= (tp_sum >= 5) ? (1u << 3) : (1u << 2);
          } else if (current_phase_ >= PHASE_BATTLE_START && current_phase_ <= PHASE_BATTLE) {
            flash_ctx_bits |= (1u << 4);
          }
          if (in_chain) flash_ctx_bits |= (1u << 5);
          if (tp_ == obs_p) flash_ctx_bits |= (1u << 6);
          else flash_ctx_bits |= (1u << 7);
        }
      }
      to_play_ = player;
      callback_ = [this, forced, player, flash_visible, flash_ctx_bits](int idx) {
        const auto &action = legal_actions_[idx];
        if (action.act_ == ActionAct::Cancel) {
          if (forced) {
            fmt::print("cancel not allowed in forced chain\n");
            YGO_SetResponsei(pduel_, 0);
            return;
          }
          if (enable_toggle_control_ && action.number_ == 1 && player < 2) {
            // Phase B.5 v2: Active Toggle OFF -> suppress flash AND pay real cost of skipping next 1 optional window in phase (no 5th-summon cheat)
            toggle_hide_rem_[player] = 1;
            toggle_hide_phase_[player] = current_phase_;
            toggle_hide_under5_[player] = 0;
            YGO_SetResponsei(pduel_, -1);
            return;
          }
          if (flash_visible && player < 2) {
            PlayerId obs_p = 1 - player;
            toggle_flash_mask_[obs_p] |= static_cast<uint8_t>(1u | flash_ctx_bits);
            if (toggle_flash_count_[obs_p] < 15) {
              toggle_flash_count_[obs_p]++;
            }
            if (public_event_history_ && uint8_t(public_history_[pub_ha_p_](3)) != 0) {
              uint8_t cur_a = uint8_t(public_history_[pub_ha_p_](0)) & 0x03u;
              if (cur_a == 1u || cur_a == 2u) {
                uint8_t fl_code = (flash_ctx_bits & (1u << 5)) ? 2u : 1u;
                public_history_[pub_ha_p_](0) = static_cast<uint8_t>(
                    cur_a | (fl_code << 2) | (static_cast<uint8_t>(obs_p) << 4));
              }
            }
          }
          YGO_SetResponsei(pduel_, -1);
          return;
        }
        YGO_SetResponsei(pduel_, idx);
      };
    } else if (msg_ == MSG_SELECT_YESNO) {
      auto player = read_u8();
      auto desc = read_u32();
      auto [code, eff_idx] = unpack_desc(0, desc);
      if (desc == 0) {
        show_buffer();
        auto s = fmt::format("Unknown desc {} in select_yesno", desc);
        throw std::runtime_error(s);
      }
      auto la = LegalAction::activate_spec(eff_idx, "");
      if (code != 0) {
        la.cid_ = c_get_card_id(code);
      }
      legal_actions_.push_back(la);
      if (verbose_) {
        auto& pl = players_[player];
        std::string s;
        if (code == 0) {
          s = get_system_string(eff_idx);
        } else {
          Card c = c_get_card(code);
          int cmd_idx = legal_actions_.size();
          eff_idx -= CARD_EFFECT_OFFSET;
          if (eff_idx >= c.strings().size()) {
            throw std::runtime_error(
              fmt::format("Unknown effect {} of {}", eff_idx, c.name()));
          }
          auto str = c.strings()[eff_idx];
          if (str.empty()) {
            str = "effect " + std::to_string(eff_idx);
          }
          s = fmt::format("{} ({})", c.name(), str);
        }
        pl->notify("1: " + s);
        pl->notify("2: No");
      }
      // TODO: maybe add card id to cancel
      legal_actions_.push_back(LegalAction::cancel());
      to_play_ = player;
      callback_ = [this](int idx) {
        if (idx == 0) {
          YGO_SetResponsei(pduel_, 1);
        } else if (idx == 1) {
          YGO_SetResponsei(pduel_, 0);
        }
      };
    } else if (msg_ == MSG_SELECT_EFFECTYN) {
      auto player = read_u8();

      CardCode code = read_u32();
      auto ct = read_u8();
      auto loc = read_u8();
      auto seq = read_u8();
      auto pos = read_u8();
      auto desc = read_u32();
      std::string spec = ls_to_spec(loc, seq, pos, ct != player);
      auto [code_d, eff_idx] = unpack_desc(code, desc);
      if (desc == 0) {
        code_d = code;
      }
      auto la = LegalAction::activate_spec(eff_idx, spec);
      if (code_d != 0) {
        la.cid_ = c_get_card_id(code_d);
      }
      legal_actions_.push_back(la);

      if (verbose_) {
        Card c = c_get_card(code);
        auto& pl = players_[player];
        auto name = c.name();
        std::string s;
        if (code_d == 0) {
          s = get_system_string(desc);
          std::string fmt_str = "[%ls]";
          auto pos = find_substrs(s, fmt_str);
          if (pos.size() == 0) {
            // nothing to replace
          } else if (pos.size() == 1) {
            auto p = pos[0];
            s = s.substr(0, p) + name + s.substr(p + fmt_str.size());
          } else if (pos.size() == 2) {
            auto p1 = pos[0];
            auto p2 = pos[1];
            s = s.substr(0, p1) + spec +
                s.substr(p1 + fmt_str.size(), p2 - p1 - fmt_str.size()) + name +
                s.substr(p2 + fmt_str.size());
          } else {
            throw std::runtime_error("Unknown effectyn desc " +
                                     std::to_string(desc) + " of " + name);
          }
        } else {
          s = fmt::format(
            "{}({}) ({})", c.name(), spec, c.get_effect_description(code_d, eff_idx));
        }
        pl->notify("1: " + s);
        pl->notify("2: No");
      }

      // TODO: maybe add card info to cancel
      legal_actions_.push_back(LegalAction::cancel());
      to_play_ = player;
      callback_ = [this](int idx) {
        if (idx == 0) {
          YGO_SetResponsei(pduel_, 1);
        } else if (idx == 1) {
          YGO_SetResponsei(pduel_, 0);
        }
      };
    } else if (msg_ == MSG_SELECT_OPTION) {
      auto player = read_u8();
      auto size = read_u8();
      if (verbose_) {
        players_[player]->notify("Select an option:");
      }
      for (int i = 0; i < size; ++i) {
        auto desc = read_u32();
        auto [code, eff_idx] = unpack_desc(0, desc);
        if (desc == 0) {
          show_buffer();
          auto s = fmt::format("Unknown desc {} in select_option", desc);
          throw std::runtime_error(s);
        }
        auto la = LegalAction::activate_spec(eff_idx, "");
        if (code != 0) {
          la.cid_ = c_get_card_id(code);
        }
        legal_actions_.push_back(la);
        if (verbose_) {
          std::string s;
          if (code == 0) {
            s = get_system_string(eff_idx);
          } else {
            Card c = c_get_card(code);
            int cmd_idx = legal_actions_.size();
            eff_idx -= CARD_EFFECT_OFFSET;
            if (eff_idx >= c.strings().size()) {
              throw std::runtime_error(
                fmt::format("Unknown effect {} of {}", eff_idx, c.name()));
            }
            auto str = c.strings()[eff_idx];
            if (str.empty()) {
              str = "effect " + std::to_string(eff_idx);
            }
            s = fmt::format("{} ({})", c.name(), str);
          }
          players_[player]->notify(std::to_string(i + 1) + ": " + s);
        }
      }

      to_play_ = player;
      callback_ = [this](int idx) {
        YGO_SetResponsei(pduel_, idx);
      };
    } else if (msg_ == MSG_SELECT_IDLECMD) {
      int32_t player = read_u8();
      auto summonable_ = read_cardlist_spec(player);
      auto spsummon_ = read_cardlist_spec(player);
      auto repos_ = read_cardlist_spec(player);
      auto idle_mset_ = read_cardlist_spec(player);
      auto idle_set_ = read_cardlist_spec(player);
      auto idle_activate_ = read_cardlist_spec(player, true);
      bool to_bp_ = read_u8();
      bool to_ep_ = read_u8();
      read_u8(); // can_shuffle

      int offset = 0;

      auto& pl = players_[player];
      if (verbose_) {
        pl->notify("Select a card and action to perform.");
      }
      for (const auto &[code, spec, data] : summonable_) {
        legal_actions_.push_back(LegalAction::act_spec(ActionAct::Summon, spec));
        if (verbose_) {
          const auto &name = c_get_card(code).name();
          int cmd_idx = legal_actions_.size();
          pl->notify(fmt::format(
            "{}: Summon {} in face-up attack position", cmd_idx, name));
        }
      }
      offset += summonable_.size();
      int spsummon_offset = offset;
      for (const auto &[code, spec, data] : spsummon_) {
        legal_actions_.push_back(LegalAction::act_spec(ActionAct::SpSummon, spec));
        if (verbose_) {
          const auto &name = c_get_card(code).name();
          int cmd_idx = legal_actions_.size();
          pl->notify(fmt::format(
            "{}: Special summon {}", cmd_idx, name));
        }
      }
      offset += spsummon_.size();
      int repos_offset = offset;
      for (const auto &[code, spec, data] : repos_) {
        legal_actions_.push_back(LegalAction::act_spec(ActionAct::Repo, spec));
        if (verbose_) {
          const auto &name = c_get_card(code).name();
          int cmd_idx = legal_actions_.size();
          pl->notify(fmt::format(
            "{}: Change position of {}", cmd_idx, name));
        }
      }
      offset += repos_.size();
      int mset_offset = offset;
      for (const auto &[code, spec, data] : idle_mset_) {
        legal_actions_.push_back(LegalAction::act_spec(ActionAct::MSet, spec));
        if (verbose_) {
          const auto &name = c_get_card(code).name();
          int cmd_idx = legal_actions_.size();
          pl->notify(fmt::format(
            "{}: Summon {} in face-down defense position", cmd_idx, name));
        }
      }
      offset += idle_mset_.size();
      int set_offset = offset;
      for (const auto &[code, spec, data] : idle_set_) {
        legal_actions_.push_back(LegalAction::act_spec(ActionAct::Set, spec));
        if (verbose_) {
          const auto &name = c_get_card(code).name();
          int cmd_idx = legal_actions_.size();
          pl->notify(fmt::format(
            "{}: Set {}", cmd_idx, name));
        }
      }
      offset += idle_set_.size();
      int activate_offset = offset;
      for (const auto &[code_t, spec, desc] : idle_activate_) {
        CardCode code = code_t;
        if(code & 0x80000000) {
          code &= 0x7fffffff;
        }
        auto [code_d, eff_idx] = unpack_desc(code, desc);
        if (desc == 0) {
          code_d = code;
        }
        auto la = LegalAction::activate_spec(eff_idx, spec);
        if (code_d != 0) {
          la.cid_ = c_get_card_id(code_d);
        }
        legal_actions_.push_back(la);
        if (verbose_) {
          auto c = c_get_card(code);
          int cmd_idx = legal_actions_.size();
          std::string s = fmt::format(
            "{}: Activate {}({}) ({})",
            cmd_idx, c.name(), spec, c.get_effect_description(code_d, eff_idx));
          pl->notify(s);
        }
      }

      if (to_bp_) {
        legal_actions_.push_back(LegalAction::phase(ActionPhase::Battle));
        if (verbose_) {
          int cmd_idx = legal_actions_.size();
          pl->notify(fmt::format("{}: Enter the battle phase.", cmd_idx));
        }
      }
      if (to_ep_) {
        legal_actions_.push_back(LegalAction::phase(ActionPhase::End));
        if (verbose_) {
          int cmd_idx = legal_actions_.size();
          pl->notify(fmt::format("{}: End phase.", cmd_idx));
        }
      }

      to_play_ = player;
      callback_ = [this, spsummon_offset, repos_offset, mset_offset, set_offset,
                   activate_offset](int idx) {
        const auto &action = legal_actions_[idx];
        if (action.phase_ == ActionPhase::Battle) {
          YGO_SetResponsei(pduel_, 6);
        } else if (action.phase_ == ActionPhase::End) {
          YGO_SetResponsei(pduel_, 7);
        } else {
          auto act = action.act_;
          if (act == ActionAct::Summon) {
            uint32_t idx_ = idx;
            YGO_SetResponsei(pduel_, idx_ << 16);
          } else if (act == ActionAct::SpSummon) {
            uint32_t idx_ = idx - spsummon_offset;
            YGO_SetResponsei(pduel_, (idx_ << 16) + 1);
          } else if (act == ActionAct::Repo) {
            uint32_t idx_ = idx - repos_offset;
            YGO_SetResponsei(pduel_, (idx_ << 16) + 2);
          } else if (act == ActionAct::MSet) {
            uint32_t idx_ = idx - mset_offset;
            YGO_SetResponsei(pduel_, (idx_ << 16) + 3);
          } else if (act == ActionAct::Set) {
            uint32_t idx_ = idx - set_offset;
            YGO_SetResponsei(pduel_, (idx_ << 16) + 4);
          } else if (act == ActionAct::Activate) {
            uint32_t idx_ = idx - activate_offset;
            YGO_SetResponsei(pduel_, (idx_ << 16) + 5);
          }
        }
      };
    } else if (msg_ == MSG_SELECT_PLACE || msg_ == MSG_SELECT_DISFIELD) {
      // TODO(1): add card informaton to select place
      auto player = read_u8();
      auto count = read_u8();
      if (count == 0) {
        count = 1;
      }
      if (count != 1) {
        auto s = fmt::format("Select place count {} not implemented for {}",
                              count, msg_ == MSG_SELECT_PLACE ? "place" : "disfield");
        throw std::runtime_error(s);
      }
      auto flag = read_u32();
      auto places = flag_to_usable_places(flag);
      if (msg_ == MSG_SELECT_PLACE && prune_place_ >= 1 && places.size() > 1) {
        ActionPlace chosen = choose_smart_place(player, places);
        if (chosen != ActionPlace::None) {
          uint8_t plr = player;
          uint8_t loc = LOCATION_MZONE;
          uint8_t seq = 0;
          encode_action_place(chosen, player, plr, loc, seq);
          resp_buf_[0] = plr;
          resp_buf_[1] = loc;
          resp_buf_[2] = seq;
          g_profile_stats.msg_pruned[MSG_SELECT_PLACE].fetch_add(
              1, std::memory_order_relaxed);
          YGO_SetResponseb(pduel_, resp_buf_);
          return;
        }
      }
      if (verbose_) {
        auto place_s = msg_ == MSG_SELECT_PLACE ? "place" : "disfield";
        auto s = fmt::format("Select {} for card, one of:", place_s);
        players_[player]->notify(s);
      }
      for (int i = 0; i < places.size(); ++i) {
        LegalAction la_p = LegalAction::place(places[i]);
        if (msg_ == MSG_SELECT_PLACE && player < 2) {
          la_p.act_ = last_chosen_act_[player];
          la_p.cid_ = last_chosen_cid_[player];
        }
        legal_actions_.push_back(la_p);
        if (verbose_) {
          auto s = fmt::format("{}: {}", i + 1, action_place_to_string(places[i]));
          players_[player]->notify(s);
        }
      }
      to_play_ = player;
      callback_ = [this, player](int idx) {
        auto place = legal_actions_[idx].place_;
        uint8_t plr = player;
        uint8_t loc = LOCATION_MZONE;
        uint8_t seq = 0;
        encode_action_place(place, player, plr, loc, seq);
        resp_buf_[0] = plr;
        resp_buf_[1] = loc;
        resp_buf_[2] = seq;
        YGO_SetResponseb(pduel_, resp_buf_);
      };
    } else if (msg_ == MSG_SELECT_COUNTER) {
      auto player = read_u8();
      auto counter_type = read_u16();
      int counter_count = read_u16();
      int count = read_u8();
      if (count > 2) {
        throw std::runtime_error("Select counter count " +
                                 std::to_string(count) + " not implemented");
      }
      auto& pl = players_[player];
      if (verbose_) {
        pl->notify(fmt::format("Type new {} for {} card(s), separated by spaces.", "UNKNOWN_COUNTER", count));
      }
      std::vector<int> counters;
      counters.reserve(count);
      for (int i = 0; i < count; ++i) {
        auto code = read_u32();
        auto controller = read_u8();
        auto loc = read_u8();
        auto seq = read_u8();
        auto counter = read_u16();
        counters.push_back(counter & 0xffff);

        if (verbose_) {
          pl->notify(c_get_card(code).name() + ": " + std::to_string(counter));
        }
        // auto spec = ls_to_spec(loc, seq, 0, controller != player);
        // options_.push_back(spec);
      }
      // TODO(2): implement action
      n_counters_ = count;
      uint16_t resp1 = static_cast<uint16_t>(std::min(counter_count, counters[0]));
      memcpy(resp_buf_, &resp1, 2);
      counter_count -= counters[0];
      if (count == 2) {
        uint16_t resp2 = 0;
        if (counter_count > 0) {
          resp2 = static_cast<uint16_t>(counter_count);
        }
        memcpy(resp_buf_ + 2, &resp2, 2);
      }
      YGO_SetResponseb(pduel_, resp_buf_);
    } else if (msg_ == MSG_ANNOUNCE_NUMBER) {
      auto player = read_u8();
      int count = read_u8();
      std::vector<int> numbers;
      for (int i = 0; i < count; ++i) {
        int number = read_u32();
        if (number <= 0 || number > 12) {
          throw std::runtime_error("Number " + std::to_string(number) +
                                   " not implemented for announce number");
        }
        numbers.push_back(number);
        legal_actions_.push_back(LegalAction::number(number));
      }
      if (verbose_) {
        auto& pl = players_[player];
        std::string str = "Select a number, one of:";
        pl->notify(str);
        for (int i = 0; i < count; ++i) {
          pl->notify(fmt::format("{}: {}", i + 1, numbers[i]));
        }
      }
      to_play_ = player;
      callback_ = [this](int idx) {
        YGO_SetResponsei(pduel_, idx);
      };
    } else if (msg_ == MSG_ANNOUNCE_RACE) {
      auto player = read_u8();
      int count = read_u8();
      uint32_t flag = read_u32();
      std::vector<int> races;
      for (int i = 0; i < 26; i++) {
        if (flag & (1u << i)) {
          races.push_back(i);
        }
      }
      if (count <= 1) {
        for (int r_bit : races) {
          LegalAction la;
          la.number_ = static_cast<uint8_t>(r_bit + 1);
          la.response_ = (1u << r_bit);
          legal_actions_.push_back(la);
        }
      } else {
        auto combs = combinations(static_cast<int>(races.size()), std::min<int>(count, static_cast<int>(races.size())));
        int cap = std::min<int>(static_cast<int>(combs.size()), max_options());
        for (int c_i = 0; c_i < cap; c_i++) {
          uint32_t mask = 0;
          for (int idx_b : combs[c_i]) {
            mask |= (1u << races[idx_b]);
          }
          LegalAction la;
          la.number_ = static_cast<uint8_t>(races[combs[c_i][0]] + 1);
          la.response_ = mask;
          legal_actions_.push_back(la);
        }
      }
      to_play_ = player;
      callback_ = [this](int idx) {
        YGO_SetResponsei(pduel_, legal_actions_[idx].response_);
      };
    } else if (msg_ == MSG_ANNOUNCE_ATTRIB) {
      auto player = read_u8();
      int count = read_u8();
      auto flag = read_u32();

      int n_attrs = 7;

      std::vector<uint8_t> attrs;
      for (int i = 0; i < n_attrs; i++) {
        if (flag & (1 << i)) {
          attrs.push_back(i + 1);
        }
      }
      if (verbose_) {
        auto& pl = players_[player];
        pl->notify("Select " + std::to_string(count) +
                   " attributes separated by spaces:");
        for (int i = 0; i < attrs.size(); i++) {
          pl->notify(fmt::format("{}: {}", i + 1, attribute_to_string(1 << (attrs[i] - 1))));
        }
      }

      if (count <= 1) {
        for (int i = 0; i < attrs.size(); i++) {
          LegalAction la = LegalAction::attribute(1 << (attrs[i] - 1));
          la.response_ = (1u << (attrs[i] - 1));
          legal_actions_.push_back(la);
        }
      } else {
        auto combs = combinations(static_cast<int>(attrs.size()), std::min<int>(count, static_cast<int>(attrs.size())));
        int cap = std::min<int>(static_cast<int>(combs.size()), max_options());
        for (int c_i = 0; c_i < cap; c_i++) {
          uint32_t mask = 0;
          for (int idx_b : combs[c_i]) {
            mask |= (1u << (attrs[idx_b] - 1));
          }
          LegalAction la = LegalAction::attribute(1 << (attrs[combs[c_i][0]] - 1));
          la.response_ = mask;
          legal_actions_.push_back(la);
        }
      }

      to_play_ = player;
      callback_ = [this](int idx) {
        YGO_SetResponsei(pduel_, legal_actions_[idx].response_);
      };
    } else if (msg_ == MSG_ANNOUNCE_CARD) {
      auto player = read_u8();
      int count = read_u8();

      std::vector<uint32_t> opcodes;
      opcodes.reserve(count);
      for (int i = 0; i < count; i++) {
        opcodes.push_back(read_u32());
      }

      auto codes = parse_codes_from_opcodes(opcodes);

      if (verbose_) {
        auto& pl = players_[player];
        pl->notify("Select 1 card from the following cards:");
        for (int i = 0; i < codes.size(); i++) {
          pl->notify(fmt::format("{}: {}", i + 1, c_get_card(codes[i]).name()));
        }
      }

      for (auto code : codes) {
        LegalAction la;
        la.cid_ = c_get_card_id(code);
        la.response_ = code;
        legal_actions_.push_back(la);
      }

      to_play_ = player;
      callback_ = [this](int idx) {
        const auto &action = legal_actions_[idx];
        uint32_t resp = action.response_;
        YGO_SetResponsei(pduel_, resp);
      };
    } else if (msg_ == MSG_SELECT_POSITION) {
      auto player = read_u8();
      auto code = read_u32();
      auto valid_pos = read_u8();
      if (prune_position_ >= 1 &&
          valid_pos == (POS_FACEUP_ATTACK | POS_FACEUP_DEFENSE)) {
        const Card &c = c_get_card(code);
        int32_t atk = c.attack_;
        int32_t def = c.defense_;
        uint8_t chosen = POS_FACEUP_DEFENSE;
        if (turn_count_ == 1) {
          chosen = (def >= atk || atk < 2000 || def >= 1500)
                       ? POS_FACEUP_DEFENSE
                       : POS_FACEUP_ATTACK;
        } else if (player == tp_ && current_phase_ < PHASE_MAIN2) {
          chosen = (atk >= def && atk >= 1500) ? POS_FACEUP_ATTACK
                                               : POS_FACEUP_DEFENSE;
        } else {
          chosen = (def >= atk || atk < 2500) ? POS_FACEUP_DEFENSE
                                              : POS_FACEUP_ATTACK;
        }
        g_profile_stats.msg_pruned[MSG_SELECT_POSITION].fetch_add(
            1, std::memory_order_relaxed);
        YGO_SetResponsei(pduel_, chosen);
        return;
      }
      CardId cid = c_get_card_id(code);

      if (verbose_) {
        auto& pl = players_[player];
        auto card = c_get_card(code);
        pl->notify("Select position for " + card.name() + ":");
      }

      for (auto pos : {POS_FACEUP_ATTACK, POS_FACEDOWN_ATTACK,
                       POS_FACEUP_DEFENSE, POS_FACEDOWN_DEFENSE}) {
        if (valid_pos & pos) {
          LegalAction la;
          la.cid_ = cid;
          la.position_ = pos;
          legal_actions_.push_back(la);
          int cmd_idx = legal_actions_.size();
          if (verbose_) {
            auto& pl = players_[player];
            pl->notify(fmt::format("{}: {}", cmd_idx, position_to_string(pos)));
          }
        }
      }

      to_play_ = player;
      callback_ = [this](int idx) {
        uint8_t pos = legal_actions_[idx].position_;
        YGO_SetResponsei(pduel_, pos);
      };
    } else if (msg_ == MSG_TOSS_COIN || msg_ == MSG_TOSS_DICE) {
      if (dp_ + 2 <= dl_) {
        read_u8();
        auto cnt = read_u8();
        skip_bytes(static_cast<int>(cnt));
      } else {
        dp_ = dl_;
      }
    } else if (msg_ == MSG_DECK_TOP) {
      skip_bytes(6);
    } else if (msg_ == MSG_CONFIRM_EXTRATOP) {
      if (dp_ + 2 <= dl_) {
        read_u8();
        auto cnt = read_u8();
        skip_bytes(static_cast<int>(cnt) * 7);
      } else {
        dp_ = dl_;
      }
    } else if (msg_ == MSG_REVERSE_DECK) {
      // 0-byte payload
    } else if (msg_ == MSG_SWAP_GRAVE_DECK) {
      if (dp_ < dl_) {
        auto p = read_u8();
        if (p < 2) clear_revealed_loc(p, LOCATION_DECK);
      }
    } else if (msg_ == MSG_CANCEL_TARGET) {
      skip_bytes(8);
    } else if (msg_ == MSG_MATCH_KILL) {
      skip_bytes(4);
    } else if (msg_ == MSG_HAND_RES) {
      skip_bytes(1);
    } else {
      show_deck(0);
      show_deck(1);
      show_buffer();
      throw std::runtime_error(
        fmt::format("Unknown message {}, length {}, dp {}",
        msg_to_string(msg_), dl_, dp_));
    }
  }
