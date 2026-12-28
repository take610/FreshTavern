//! 37.2 Tavern spells and the spells new or returning cards give.

use super::new372_b::INVOCATIONS;
use super::*;
use crate::cards::CardKind;

const SKELETON: &str = "BG_ICC_026t";

/// Attach `card` (a spell giving a minion a text) to the minion.
fn attach(c: &mut Ctx, t: EntityId, card: CardId) {
    if let Some(m) = c.minion_mut(t) {
        m.attached.push(card);
    }
}

/// Two amounts in one attachment number (each up to 32767).
pub(crate) fn pack_gain(a: i32, h: i32) -> i32 {
    let half = |v: i32| v.clamp(0, i32::from(i16::MAX));
    (half(a) << 16) | half(h)
}

/// Attach the spell to `t` as "At the end of your turn, gain +n/+n". The amount is fixed when the
/// spell is cast and includes what "your Tavern spells give an extra..." adds then, as replays
/// show.
fn attach_gain(c: &mut Ctx, me: Me, t: EntityId, n: i32) {
    let (a, h) = c.spell_extra(me.side);
    if let Some(m) = c.minion_mut(t) {
        m.attach(me.card, pack_gain(a.saturating_add(n), h.saturating_add(n)));
    }
}

/// The end of turn effect of `attach_gain`.
fn attached_gain(c: &mut Ctx, me: Me) {
    c.buff(me.eid, me.data >> 16, me.data & 0xffff);
}

/// Elemental Invocation: give a minion +a/+a; an Elemental also gets `kw` until next turn.
fn invocation(c: &mut Ctx, me: Me, t: EntityId, a: i32, kw: Kw) {
    if c.find_any(t).is_none() {
        return;
    }
    spell_buff(c, me, t, a, a);
    if c.find_any(t).is_some_and(|m| m.is(Races::ELEMENTAL)) {
        c.give_kw_temp(t, kw);
    }
}

fn invocation_script(f: crate::script::FxT) -> Script {
    Script {
        spell: Some(f),
        spell_target: TargetSpec::FriendlyOrTavern,
        ..E
    }
}

pub fn scripts() -> Vec<(&'static str, Script)> {
    vec![
        // Echoing Roar: give a friendly minion "At the end of your turn, gain +3/+3" (the
        // spell is attached as the enchantment, with the amount: `attach_gain`).
        (
            "BG28_814",
            Script {
                spell: Some(|c, me, t| attach_gain(c, me, t, 3)),
                spell_target: TargetSpec::Friendly,
                end_of_turn: Some(attached_gain),
                // "... gain +3/+3."
                shown: Some(|c, sh| shown_spell_stats(c, sh, 3, 3)),
                ..E
            },
        ),
        // Dragonstorm: give your Dragons "At the end of your turn, gain +2/+2."
        (
            "DBF_136015",
            Script {
                spell: Some(|c, me, _| {
                    for t in c.friendly_where(me.side, |m| m.is(Races::DRAGON)) {
                        attach_gain(c, me, t, 2);
                    }
                }),
                end_of_turn: Some(attached_gain),
                // "... gain +2/+2."
                shown: Some(|c, sh| shown_spell_stats(c, sh, 2, 2)),
                ..E
            },
        ),
        // Unholy Ritual: give an Undead "Deathrattle: Summon one 1/1 Skeleton." (37.2.2; two
        // Skeletons before)
        (
            "DBF_135260",
            Script {
                spell: Some(|c, me, t| {
                    if c.minion(t).is_some_and(|m| m.is(Races::UNDEAD)) {
                        attach(c, t, me.card);
                    }
                }),
                spell_target: TargetSpec::FriendlyRace(Races::UNDEAD),
                deathrattle: Some(|c, me| summon_n(c, me, SKELETON, 1, false)),
                ..E
            },
        ),
        // Goldrinn's Blessing: your Beasts have +2/+2 this game (wherever they are; 37.2.2).
        (
            "DBF_136104",
            Script {
                spell: Some(|c, me, _| {
                    // A Tavern spell: "your Tavern spells give an extra..." adds to it.
                    let (a, h) = c.spell_extra(me.side);
                    c.bump_player_stat(me.side, |s| {
                        s.beast_atk = s.beast_atk.saturating_add(a.saturating_add(2));
                        s.beast_hp = s.beast_hp.saturating_add(h.saturating_add(2));
                    });
                }),
                // "Your Beasts have +2/+2 this game (wherever they are)."
                shown: Some(|c, sh| {
                    let (a, h) = c.spell_extra(sh.side);
                    vec![a.saturating_add(2), h.saturating_add(2)]
                }),
                ..E
            },
        ),
        // Sanctify: give your minions with Divine Shield +4/+2 (37.2.2; +4 Attack before).
        (
            "BG33_817",
            Script {
                spell: Some(|c, me, _| {
                    for t in c.friendly_where(me.side, |m| m.has(Kw::DIVINE_SHIELD)) {
                        spell_buff(c, me, t, 4, 2);
                    }
                }),
                shown: Some(|c, sh| {
                    let (a, h) = c.spell_extra(sh.side);
                    vec![a.saturating_add(4), h.saturating_add(2)]
                }),
                ..E
            },
        ),
        // Deepwater Clan: give a minion +2/+2; give your Murlocs +2/+2.
        (
            "BG35_149",
            Script {
                spell: Some(|c, me, t| {
                    if c.find_any(t).is_some() {
                        spell_buff(c, me, t, 2, 2);
                    }
                    for m in c.friendly_where(me.side, |m| m.is(Races::MURLOC)) {
                        spell_buff(c, me, m, 2, 2);
                    }
                }),
                spell_target: TargetSpec::FriendlyOrTavern,
                shown: Some(|c, sh| {
                    let (a, h) = c.spell_extra(sh.side);
                    vec![2 + a, 2 + h, 2 + a, 2 + h]
                }),
                ..E
            },
        ),
        // Elemental Invocations: +3/+3 Taunt, +4/+4 Reborn, +5/+5 Windfury, +6/+6 Divine Shield
        // (the keyword only on an Elemental, until next turn).
        (
            INVOCATIONS[0],
            Script {
                shown: Some(|c, sh| shown_spell_stats(c, sh, 3, 3)),
                ..invocation_script(|c, me, t| invocation(c, me, t, 3, Kw::TAUNT))
            },
        ),
        (
            INVOCATIONS[1],
            Script {
                shown: Some(|c, sh| shown_spell_stats(c, sh, 4, 4)),
                ..invocation_script(|c, me, t| invocation(c, me, t, 4, Kw::REBORN))
            },
        ),
        (
            INVOCATIONS[2],
            Script {
                shown: Some(|c, sh| shown_spell_stats(c, sh, 5, 5)),
                ..invocation_script(|c, me, t| invocation(c, me, t, 5, Kw::WINDFURY))
            },
        ),
        (
            INVOCATIONS[3],
            Script {
                shown: Some(|c, sh| shown_spell_stats(c, sh, 6, 6)),
                ..invocation_script(|c, me, t| invocation(c, me, t, 6, Kw::DIVINE_SHIELD))
            },
        ),
        // Command the Elements: get all 4 Elemental Invocations.
        (
            "DBF_135226",
            Script {
                spell: Some(|c, me, _| {
                    for i in INVOCATIONS {
                        c.give_card(me.side, cid(i));
                    }
                }),
                ..E
            },
        ),
        // Tumultuous Growth: choose a minion; cast 2 random Tavern spells (targeting it if
        // possible). Never itself: since 37.2.1 effects that cast random Tavern spells can't
        // cast it (`castable_at_random`).
        (
            TUMULTUOUS_GROWTH,
            Script {
                spell: Some(|c, me, t| {
                    let tier = c.tier(me.side);
                    for _ in 0..2 {
                        let Some(s) = c.random_spell(|d| {
                            d.kind == CardKind::TavernSpell
                                && d.pools.spell
                                && d.tier <= tier
                                && castable_at_random(d)
                        }) else {
                            return;
                        };
                        let targeted =
                            script(s).is_some_and(|x| x.spell_target != TargetSpec::None);
                        let target = if targeted && c.find_any(t).is_some() {
                            t
                        } else {
                            0
                        };
                        c.you_cast(me.side, s, 0, target, 0);
                    }
                }),
                spell_target: TargetSpec::FriendlyOrTavern,
                ..E
            },
        ),
    ]
}
