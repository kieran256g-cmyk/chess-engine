use crate::{
    config::Config,
    models::{is_tactical, tactical_score, Models},
};
use chess::{Board, ChessMove, MoveGen, Piece};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

const MATE: i32 = 30_000;
const INF: i32 = 32_000;
type Score = Result<i32, ()>;

#[derive(Clone)]
pub struct Game {
    pub board: Board,
    pub halfmove: u16,
    pub history: Vec<u64>,
}
impl Game {
    pub fn new(board: Board, halfmove: u16) -> Self {
        Self {
            board,
            halfmove,
            history: vec![board.get_hash()],
        }
    }
    pub fn play(&mut self, m: ChessMove) {
        self.halfmove = next_clock(&self.board, m, self.halfmove);
        self.board = self.board.make_move_new(m);
        self.history.push(self.board.get_hash());
    }
}
fn next_clock(b: &Board, m: ChessMove, clock: u16) -> u16 {
    if b.piece_on(m.get_source()) == Some(Piece::Pawn) || is_tactical(b, m) {
        0
    } else {
        clock.saturating_add(1)
    }
}
fn drawn(b: &Board, clock: u16, history: &[u64]) -> bool {
    if clock >= 100 {
        return true;
    }
    if clock >= 8
        && history
            .iter()
            .rev()
            .take(usize::from(clock) + 1)
            .step_by(2)
            .filter(|&&h| h == b.get_hash())
            .take(3)
            .count()
            >= 3
    {
        return true;
    }
    if [Piece::Pawn, Piece::Rook, Piece::Queen]
        .iter()
        .any(|&p| b.pieces(p).popcnt() != 0)
    {
        return false;
    }
    let bishops = *b.pieces(Piece::Bishop);
    let knights = b.pieces(Piece::Knight).popcnt();
    if bishops.popcnt() + knights <= 1 {
        return true;
    }
    if knights != 0 {
        return false;
    }
    let dark = 0xaa55_aa55_aa55_aa55;
    bishops.0 & dark == 0 || bishops.0 & !dark == 0
}

#[derive(Default, Clone, Copy)]
struct Entry {
    key: u64,
    depth: u8,
    best: Option<ChessMove>,
}

pub struct Limits {
    pub depth: u8,
    pub deadline: Option<Instant>,
    pub nodes: Option<u64>,
}
pub struct Search<'a> {
    models: &'a Models,
    config: &'a Config,
    halt: &'a AtomicBool,
    limits: Limits,
    nodes: u64,
    history: Vec<u64>,
    table: Vec<Entry>,
}
impl<'a> Search<'a> {
    pub fn new(
        models: &'a Models,
        config: &'a Config,
        halt: &'a AtomicBool,
        limits: Limits,
    ) -> Self {
        Self {
            models,
            config,
            halt,
            limits,
            nodes: 0,
            history: Vec::new(),
            table: vec![Entry::default(); config.transposition_entries],
        }
    }
    pub fn best_move(
        &mut self,
        g: &Game,
        mut info: impl FnMut(u8, i32, u64, ChessMove),
    ) -> Option<ChessMove> {
        self.history.clone_from(&g.history);
        let b = &g.board;
        let mut best = MoveGen::new_legal(b).next()?;
        if drawn(b, g.halfmove, &self.history) {
            return Some(best);
        }
        let tactical = self.models.tactical_roots(b);
        for d in 1..=self.limits.depth {
            match self.root(b, g.halfmove, d, best, tactical.as_deref()) {
                Ok((s, m)) => {
                    best = m;
                    info(d, s, self.nodes, m);
                    if s.abs() >= MATE - i32::from(d) {
                        break;
                    }
                }
                Err(()) => break,
            }
        }
        Some(best)
    }
    fn visit(&mut self) -> Result<(), ()> {
        self.nodes += 1;
        if self.halt.load(Ordering::Relaxed)
            || self.limits.nodes.is_some_and(|n| self.nodes > n)
            || (self.nodes == 1 || self.nodes & 127 == 0)
                && self.limits.deadline.is_some_and(|t| Instant::now() >= t)
        {
            Err(())
        } else {
            Ok(())
        }
    }
    fn ordering(&self, b: &Board, moves: &mut [ChessMove], best: Option<ChessMove>, learned: bool) {
        let use_model = learned && self.models.can_rank();
        let score = if use_model {
            self.models.ordering_eval(b)
        } else {
            0
        };
        moves.sort_by_cached_key(|&m| {
            if Some(m) == best {
                i32::MIN
            } else if use_model {
                -self.models.move_score(b, m, score)
            } else {
                -tactical_score(b, m)
            }
        });
    }
    fn cached_move(&self, b: &Board) -> Option<ChessMove> {
        (!self.table.is_empty())
            .then(|| {
                let e = self.table[(b.get_hash() as usize) % self.table.len()];
                (e.key == b.get_hash()).then_some(e.best).flatten()
            })
            .flatten()
    }
    fn remember(&mut self, b: &Board, depth: u8, best: ChessMove) {
        if self.table.is_empty() {
            return;
        }
        let idx = (b.get_hash() as usize) % self.table.len();
        if self.table[idx].key != b.get_hash() || depth >= self.table[idx].depth {
            self.table[idx] = Entry {
                key: b.get_hash(),
                depth,
                best: Some(best),
            };
        }
    }
    fn root(
        &mut self,
        b: &Board,
        clock: u16,
        depth: u8,
        prev: ChessMove,
        tactical: Option<&[(ChessMove, bool)]>,
    ) -> Result<(i32, ChessMove), ()> {
        self.visit()?;
        let moves: Vec<_> = match tactical {
            Some(ranked) => {
                let mut ranked = ranked.to_vec();
                if depth > 1 {
                    if let Some(i) = ranked.iter().position(|&(m, _)| m == prev) {
                        ranked[..=i].rotate_right(1);
                    }
                }
                ranked
            }
            None => {
                let mut legal: Vec<_> = MoveGen::new_legal(b).collect();
                self.ordering(b, &mut legal, (depth > 1).then_some(prev), true);
                legal.into_iter().map(|m| (m, false)).collect()
            }
        };
        let mut best = prev;
        let mut alpha = -INF;
        for (m, danger) in moves {
            let child = b.make_move_new(m);
            let next = next_clock(b, m, clock);
            self.history.push(child.get_hash());
            let result = (|| {
                let score = -self.negamax(&child, next, depth - 1, 1, -INF, -alpha)?;
                if self.config.tactical_verify
                    && danger
                    && depth >= 3
                    && score > alpha
                    && score.abs() < MATE - 100
                {
                    return Ok(-self.negamax(&child, next, depth, 1, -INF, -alpha)?);
                }
                Ok(score)
            })();
            self.history.pop();
            let score: i32 = result?;
            if score > alpha {
                alpha = score;
                best = m;
            }
        }
        Ok((alpha, best))
    }

    fn negamax(
        &mut self,
        b: &Board,
        clock: u16,
        depth: u8,
        ply: u8,
        mut alpha: i32,
        beta: i32,
    ) -> Score {
        if depth == 0 {
            return self.quiet(b, clock, self.config.qdepth, ply, alpha, beta);
        }
        self.visit()?;
        let mut moves: Vec<_> = MoveGen::new_legal(b).collect();
        let checked = b.checkers().popcnt() != 0;
        if moves.is_empty() {
            return Ok(if checked { -MATE + i32::from(ply) } else { 0 });
        }
        if drawn(b, clock, &self.history) {
            return Ok(0);
        }
        self.ordering(b, &mut moves, self.cached_move(b), depth >= 3);
        let mut best_score = -INF;
        let mut best = moves[0];
        for (i, m) in moves.into_iter().enumerate() {
            let child = b.make_move_new(m);
            let next = next_clock(b, m, clock);
            self.history.push(child.get_hash());
            let reduce = self.config.late_move_reduction
                && self.models.can_rank()
                && depth >= 3
                && i >= 5
                && !checked
                && !is_tactical(b, m)
                && child.checkers().popcnt() == 0
                && alpha.abs() < MATE - 100;
            let result = (|| {
                if reduce {
                    let trial =
                        -self.negamax(&child, next, depth - 2, ply + 1, -alpha - 1, -alpha)?;
                    if trial <= alpha {
                        return Ok(trial);
                    }
                }
                Ok(-self.negamax(&child, next, depth - 1, ply + 1, -beta, -alpha)?)
            })();
            self.history.pop();
            let score: i32 = result?;
            if score > best_score {
                best_score = score;
                best = m;
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        self.remember(b, depth, best);
        Ok(best_score)
    }
    fn quiet(
        &mut self,
        b: &Board,
        clock: u16,
        remaining: u8,
        ply: u8,
        mut alpha: i32,
        beta: i32,
    ) -> Score {
        self.visit()?;
        let checked = b.checkers().popcnt() != 0;
        let mut legal = MoveGen::new_legal(b).peekable();
        if legal.peek().is_none() {
            return Ok(if checked { -MATE + i32::from(ply) } else { 0 });
        }
        if drawn(b, clock, &self.history) {
            return Ok(0);
        }
        let static_score = self.models.evaluate(b).clamp(-MATE + 100, MATE - 100);
        if remaining == 0 {
            return Ok(static_score);
        }
        let mut best = if checked { -INF } else { static_score };
        if best >= beta {
            return Ok(best);
        }
        alpha = alpha.max(best);
        let mut moves: Vec<_> = legal.filter(|&m| checked || is_tactical(b, m)).collect();
        self.ordering(b, &mut moves, None, false);
        for m in moves {
            let child = b.make_move_new(m);
            self.history.push(child.get_hash());
            let ret = self.quiet(
                &child,
                next_clock(b, m, clock),
                remaining - 1,
                ply + 1,
                -beta,
                -alpha,
            );
            self.history.pop();
            best = best.max(-ret?);
            alpha = alpha.max(best);
            if alpha >= beta {
                break;
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;
    fn pick(fen: &str) -> Option<ChessMove> {
        let b = Board::from_str(fen).unwrap();
        let m = Models::new(None, None, true).unwrap();
        let c = Config::default();
        let stop = AtomicBool::new(false);
        let mut s = Search::new(
            &m,
            &c,
            &stop,
            Limits {
                depth: 3,
                deadline: None,
                nodes: None,
            },
        );
        s.best_move(&Game::new(b, 0), |_, _, _, _| {})
    }
    #[test]
    fn mating_move() {
        let fen = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1";
        let b = Board::from_str(fen).unwrap();
        assert_eq!(
            b.make_move_new(pick(fen).unwrap()).status(),
            chess::BoardStatus::Checkmate
        );
    }
    #[test]
    fn stalemate() {
        assert!(pick("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").is_none());
    }
    #[test]
    fn repeated_position_claim() {
        let mut g = Game::new(Board::default(), 0);
        for mv in ["g1f3", "g8f6", "f3g1", "f6g8"].repeat(2) {
            g.play(mv.parse().unwrap());
        }
        assert!(drawn(&g.board, g.halfmove, &g.history));
    }
}
