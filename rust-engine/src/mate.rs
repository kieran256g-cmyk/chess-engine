use crate::{
    models::tactical_score,
    search::{drawn, next_clock, Game},
};
use chess::{Board, ChessMove, Color, MoveGen};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Mate(usize, Option<ChessMove>),
    Refuted,
    Horizon,
}

#[derive(Debug)]
pub struct Proof {
    pub distance: usize,
    pub first: ChessMove,
    pub nodes: u64,
}

pub struct Solver<'a> {
    halt: &'a AtomicBool,
    deadline: Option<Instant>,
    attacker: Color,
    history: Vec<u64>,
    // Hash collisions here can only change move order, never the proof.
    hints: Vec<Option<(u64, ChessMove)>>,
    nodes: u64,
}
impl<'a> Solver<'a> {
    pub fn new(g: &Game, halt: &'a AtomicBool, deadline: Option<Instant>) -> Self {
        Self {
            halt,
            deadline,
            attacker: g.board.side_to_move(),
            history: g.history.clone(),
            hints: vec![None; 16384],
            nodes: 0,
        }
    }
    pub fn solve(&mut self, g: &Game, max_plies: Option<usize>) -> Option<Proof> {
        let mut depth = 1;
        loop {
            if max_plies.is_some_and(|cap| depth > cap) {
                return None;
            }
            if self.expired() {
                return None;
            }
            match self.prove(&g.board, g.halfmove, depth).ok()? {
                Outcome::Mate(distance, Some(first)) => {
                    return Some(Proof {
                        first,
                        distance,
                        nodes: self.nodes,
                    });
                }
                Outcome::Refuted | Outcome::Mate(_, None) => return None,
                Outcome::Horizon => depth = depth.checked_add(2)?,
            }
        }
    }
    fn expired(&self) -> bool {
        self.halt.load(Ordering::Relaxed) || self.deadline.is_some_and(|t| Instant::now() >= t)
    }
    fn prove(&mut self, b: &Board, clock: u16, remaining: usize) -> Result<Outcome, ()> {
        self.nodes += 1;
        if self.halt.load(Ordering::Relaxed) || (self.nodes & 63 == 0 && self.expired()) {
            return Err(());
        }
        let attack_turn = b.side_to_move() == self.attacker;
        // Generate legal moves before checking draws, so checkmate takes
        // precedence over the halfmove rule on the mating move.
        let legal = MoveGen::new_legal(b);
        if legal.len() == 0 {
            return Ok(if !attack_turn && *b.checkers() != chess::EMPTY {
                Outcome::Mate(0, None)
            } else {
                Outcome::Refuted
            });
        }
        if drawn(b, clock, &self.history) {
            return Ok(Outcome::Refuted);
        }
        if remaining == 0 {
            return Ok(Outcome::Horizon);
        }

        let key = b.get_hash();
        let slot = (key as usize) & (self.hints.len() - 1);
        let hint = self.hints[slot].filter(|&(k, _)| k == key).map(|(_, m)| m);
        let mut moves: Vec<_> = legal
            .map(|m| {
                let child = b.make_move_new(m);
                let check = *child.checkers() != chess::EMPTY;
                let rank = if Some(m) == hint { 100_000 } else { 0 }
                    + if check { 20_000 } else { 0 }
                    + tactical_score(b, m);
                (rank, m, child)
            })
            .collect();
        moves.sort_unstable_by_key(|(rank, _, _)| -rank);

        let mut open = false;
        let mut longest = 0;
        for (_, m, child) in moves {
            // A non-check cannot be a mate on this last ply, but it may
            // still lead to a mate at a deeper iteration.
            if attack_turn && remaining == 1 && *child.checkers() == chess::EMPTY {
                open = true;
                continue;
            }
            self.history.push(child.get_hash());
            let outcome = self.prove(&child, next_clock(b, m, clock), remaining - 1);
            self.history.pop();
            match outcome? {
                Outcome::Mate(n, _) if attack_turn => {
                    self.hints[slot] = Some((key, m));
                    return Ok(Outcome::Mate(n + 1, Some(m)));
                }
                Outcome::Refuted if !attack_turn => {
                    self.hints[slot] = Some((key, m));
                    return Ok(Outcome::Refuted);
                }
                Outcome::Mate(n, _) => longest = longest.max(n + 1),
                Outcome::Horizon => open = true,
                Outcome::Refuted => {}
            }
        }
        Ok(if open {
            Outcome::Horizon
        } else if attack_turn {
            Outcome::Refuted
        } else {
            Outcome::Mate(longest, None)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn game(fen: &str, clock: u16) -> Game {
        Game::new(Board::from_str(fen).unwrap(), clock)
    }

    #[test]
    fn sees_quiet_king_move_and_proves_every_reply() {
        let g = game("8/8/8/8/4K3/7k/Q7/8 w - - 0 1", 0);
        let halt = AtomicBool::new(false);
        assert!(Solver::new(&g, &halt, None).solve(&g, Some(1)).is_none());
        let proof = Solver::new(&g, &halt, None).solve(&g, Some(3)).unwrap();
        assert_eq!(proof.first.to_string(), "e4f4");
        assert_eq!(proof.distance, 3);
        let after = g.board.make_move_new(proof.first);
        assert_eq!(*after.checkers(), chess::EMPTY);
        assert!(MoveGen::new_legal(&after).len() > 0);
        for reply in MoveGen::new_legal(&after) {
            let b = after.make_move_new(reply);
            assert!(MoveGen::new_legal(&b)
                .any(|m| b.make_move_new(m).status() == chess::BoardStatus::Checkmate));
        }
    }

    #[test]
    fn defender_must_lose_after_each_of_two_replies() {
        let g = game("5Q2/8/8/8/8/2K5/8/1k6 w - - 0 1", 0);
        let halt = AtomicBool::new(false);
        let mut solver = Solver::new(&g, &halt, None);
        let m = ChessMove::from_str("f8f2").unwrap();
        let child = g.board.make_move_new(m);
        assert_eq!(MoveGen::new_legal(&child).len(), 2);
        solver.history.push(child.get_hash());
        assert_eq!(solver.prove(&child, 1, 2), Ok(Outcome::Mate(2, None)));
    }

    #[test]
    fn actual_mate_beats_halfmove_rule_but_a_draw_refutes_a_quiet_setup() {
        let halt = AtomicBool::new(false);
        let g = game("7k/5Q2/6K1/8/8/8/8/8 w - - 99 1", 99);
        assert_eq!(
            Solver::new(&g, &halt, None)
                .solve(&g, Some(1))
                .unwrap()
                .distance,
            1
        );
        let g = game("8/8/8/8/4K3/7k/Q7/8 w - - 99 1", 99);
        assert!(Solver::new(&g, &halt, None).solve(&g, None).is_none());
    }

    #[test]
    fn refuses_draws_and_interrupted_searches() {
        let halt = AtomicBool::new(false);
        let g = game("7k/8/8/8/8/8/8/K7 w - - 0 1", 0);
        assert!(Solver::new(&g, &halt, None).solve(&g, None).is_none());
        let g = game("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", 0);
        assert!(Solver::new(&g, &halt, Some(Instant::now()))
            .solve(&g, None)
            .is_none());
        halt.store(true, Ordering::Relaxed);
        assert!(Solver::new(&g, &halt, None).solve(&g, None).is_none());
    }
}
