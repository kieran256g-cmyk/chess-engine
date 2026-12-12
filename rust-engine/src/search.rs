use crate::{
    config::Config,
    models::{is_tactical, tactical_score, victim, Models},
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
    pub ply: u32,
    pub history: Vec<u64>,
}
impl Game {
    pub fn new(board: Board, halfmove: u16) -> Self {
        Self {
            board,
            halfmove,
            ply: 0,
            history: vec![board.get_hash()],
        }
    }
    pub fn play(&mut self, m: ChessMove) {
        self.ply = self.ply.saturating_add(1);
        self.halfmove = next_clock(&self.board, m, self.halfmove);
        self.board = self.board.make_move_new(m);
        self.history.push(self.board.get_hash());
    }
}
// An opt-in search priority, not an evaluation bonus. A sacrifice
// still has to survive normal minimax, including the opponent's reply.
fn initiative(b: &Board, m: ChessMove) -> i32 {
    let after = b.make_move_new(m);
    let piece = b.piece_on(m.get_source()).unwrap();
    let checking = after.checkers().popcnt() != 0;
    let mut score = if checking { 24 } else { 0 };
    if is_tactical(b, m) {
        score += 8;
    }
    let file = m.get_dest().get_file().to_index();
    if piece == Piece::Pawn && (2..=5).contains(&file) {
        score += 7;
    }
    let offered = piece != Piece::Pawn
        && piece != Piece::King
        && MoveGen::new_legal(&after)
            .any(|reply| reply.get_dest() == m.get_dest() && victim(&after, reply).is_some());
    if offered && (checking || is_tactical(b, m)) {
        score += 11;
    }
    score
}

pub(crate) fn next_clock(b: &Board, m: ChessMove, clock: u16) -> u16 {
    if b.piece_on(m.get_source()) == Some(Piece::Pawn) || is_tactical(b, m) {
        0
    } else {
        clock.saturating_add(1)
    }
}
pub(crate) fn drawn(b: &Board, clock: u16, history: &[u64]) -> bool {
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

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ScoreKey {
    board: u64,
    reversible: u64,
    halfmove: u16,
    ply: u8,
    depth: u8,
    mode: u8,
}
#[derive(Clone, Copy, Default)]
enum Bound {
    #[default]
    Exact,
    Lower,
    Upper,
}
#[derive(Clone, Copy, Default)]
struct ScoreEntry {
    key: ScoreKey,
    score: i32,
    bound: Bound,
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

// Quiet moves that cut off another branch can be useful search hints.
struct CutoffOrdering {
    killer: [[Option<ChessMove>; 2]; 64],
    history: Box<[[i16; 4096]; 2]>,
}
impl CutoffOrdering {
    fn new() -> Self {
        Self {
            killer: [[None; 2]; 64],
            history: Box::new([[0; 4096]; 2]),
        }
    }
    fn idx(m: ChessMove) -> usize {
        m.get_source().to_index() * 64 + m.get_dest().to_index()
    }
    fn priority(&self, b: &Board, m: ChessMove, ply: u8, learned: bool) -> i32 {
        if is_tactical(b, m) {
            return if learned { 0 } else { 3_000 };
        }
        let pair = self
            .killer
            .get(usize::from(ply))
            .copied()
            .unwrap_or_default();
        let recent = if pair[0] == Some(m) {
            970
        } else if pair[1] == Some(m) {
            720
        } else {
            0
        };
        recent + i32::from(self.history[b.side_to_move().to_index()][Self::idx(m)]) / 16
    }
    fn remember(&mut self, b: &Board, m: ChessMove, ply: u8, depth: u8) {
        if is_tactical(b, m) {
            return;
        }
        if let Some(pair) = self.killer.get_mut(usize::from(ply)) {
            if pair[0] != Some(m) {
                *pair = [Some(m), pair[0]];
            }
        }
        let old = &mut self.history[b.side_to_move().to_index()][Self::idx(m)];
        let effect = (24 * i32::from(depth).pow(2)).min(1000);
        *old = (i32::from(*old) + effect * (8192 - i32::from(*old)) / 8192) as i16;
    }
}

#[derive(Clone, Copy)]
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
    verifying: bool,
    null_active: bool,
    history: Vec<u64>,
    table: Vec<Entry>,
    score_table: Vec<ScoreEntry>,
    reversible: Vec<u64>,
    score_hits: u64,
    score_stores: u64,
    cutoff_order: Option<CutoffOrdering>,
    partial_root: Option<ChessMove>,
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
            verifying: false,
            null_active: false,
            history: Vec::new(),
            table: if config.transposition_table && config.move_ordering {
                vec![Entry::default(); config.transposition_entries]
            } else {
                Vec::new()
            },
            score_table: if config.transposition_table && config.score_cache {
                vec![
                    ScoreEntry::default();
                    if config.compact_score_cache {
                        config.transposition_entries.min(32768)
                    } else {
                        config.transposition_entries
                    }
                ]
            } else {
                Vec::new()
            },
            reversible: Vec::new(),
            score_hits: 0,
            score_stores: 0,
            cutoff_order: config.deep_ordering.then(CutoffOrdering::new),
            partial_root: None,
        }
    }
    pub fn best_move(
        &mut self,
        g: &Game,
        mut info: impl FnMut(u8, i32, u64, ChessMove),
    ) -> Option<ChessMove> {
        self.history.clone_from(&g.history);
        if !self.score_table.is_empty() {
            self.reversible.clear();
            self.reversible.push(
                g.history
                    .iter()
                    .rev()
                    .take(usize::from(g.halfmove) + 1)
                    .fold(0_u64, |sig, &k| sig.wrapping_add(mix(k))),
            );
        }
        let b = &g.board;
        let mut best = MoveGen::new_legal(b).next()?;
        if drawn(b, g.halfmove, &self.history) {
            return Some(best);
        }
        let tactical = self
            .models
            .tactical_roots(b, self.config.quiet_threat_verify);
        let first_depth = if self.config.iterative_deepening {
            1
        } else {
            self.limits.depth
        };
        for d in first_depth..=self.limits.depth {
            match self.root(b, g.halfmove, d, best, tactical.as_deref()) {
                Ok((s, m)) => {
                    best = m;
                    info(d, s, self.nodes, m);
                    if s.abs() >= MATE - i32::from(d) {
                        break;
                    }
                }
                Err(()) => {
                    if !self.config.iterative_deepening {
                        best = self.partial_root.unwrap_or(best);
                    }
                    break;
                }
            }
        }
        Some(best)
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.score_hits, self.score_stores)
    }

    fn push_path(&mut self, key: u64, clock: u16) {
        self.history.push(key);
        if !self.score_table.is_empty() {
            let prefix = if clock == 0 {
                0
            } else {
                self.reversible.last().copied().unwrap_or(0)
            };
            self.reversible.push(prefix.wrapping_add(mix(key)));
        }
    }
    fn pop_path(&mut self) {
        self.history.pop();
        if !self.score_table.is_empty() {
            self.reversible.pop();
        }
    }
    fn score_key(
        &self,
        b: &Board,
        clock: u16,
        depth: u8,
        ply: u8,
        quiet: bool,
    ) -> Option<ScoreKey> {
        if self.score_table.is_empty() || depth == 0 || self.null_active {
            return None;
        }
        // Selective cutoffs may depend on the window and move ordering.
        if !quiet && (self.config.selective_pruning || self.config.null_move_pruning) {
            return None;
        }
        // Skip cheap quiet nodes and contexts unlikely to share a score
        // in the compact profile. Non-quiet cached scores retain full checks.
        if self.config.compact_score_cache && quiet && (clock != 0 || depth < 2) {
            return None;
        }
        // With LMR active, only subtrees where its depth threshold cannot
        // be reached supply provable full-depth bounds.
        if !quiet && depth >= 3 && self.config.late_move_reduction && self.models.can_rank() {
            return None;
        }
        Some(ScoreKey {
            board: b.get_hash(),
            reversible: *self.reversible.last()?,
            halfmove: clock,
            ply,
            depth,
            mode: u8::from(quiet) + 2 * u8::from(self.verifying),
        })
    }
    fn score_slot(&self, k: ScoreKey) -> usize {
        let dims = (u64::from(k.halfmove) << 24)
            | (u64::from(k.ply) << 16)
            | (u64::from(k.depth) << 8)
            | u64::from(k.mode);
        let n = self.score_table.len();
        let h = if self.config.compact_score_cache {
            (k.board ^ k.reversible.rotate_left(21) ^ dims.wrapping_mul(0x9e3779b97f4a7c15))
                as usize
        } else {
            (mix(k.board) ^ mix(k.reversible) ^ mix(dims)) as usize
        };
        if n.is_power_of_two() {
            h & (n - 1)
        } else {
            h % n
        }
    }
    fn probe_score(&mut self, key: Option<ScoreKey>, alpha: i32, beta: i32) -> Option<i32> {
        let key = key?;
        let e = self.score_table[self.score_slot(key)];
        if e.key != key {
            return None;
        }
        let valid = match e.bound {
            Bound::Exact => true,
            Bound::Lower => e.score >= beta,
            Bound::Upper => e.score <= alpha,
        };
        if valid {
            self.score_hits += 1;
            Some(e.score)
        } else {
            None
        }
    }
    fn store_score(&mut self, key: Option<ScoreKey>, score: i32, alpha: i32, beta: i32) {
        let Some(key) = key else {
            return;
        };
        let bound = if score <= alpha {
            Bound::Upper
        } else if score >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        let idx = self.score_slot(key);
        self.score_table[idx] = ScoreEntry { key, score, bound };
        self.score_stores += 1;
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
        if !self.config.move_ordering {
            return;
        }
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
    fn deeper_ordering(&self, b: &Board, moves: &mut [ChessMove], depth: u8, ply: u8) {
        let Some(cutoff) = &self.cutoff_order else {
            return self.ordering(b, moves, None, depth >= 3);
        };
        let learned = depth >= 3 && self.models.can_rank();
        let score = if learned {
            self.models.ordering_eval(b)
        } else {
            0
        };
        moves.sort_by_cached_key(|&m| {
            let starting = if learned {
                self.models.move_score(b, m, score)
            } else {
                tactical_score(b, m)
            };
            -(starting + cutoff.priority(b, m, ply, learned))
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
        tactical: Option<&[(ChessMove, u8)]>,
    ) -> Result<(i32, ChessMove), ()> {
        self.partial_root = None;
        self.visit()?;
        let has_previous = self.config.iterative_deepening && depth > 1;
        let mut moves: Vec<_> = match tactical {
            Some(ranked) => {
                let mut ranked = ranked.to_vec();
                if has_previous {
                    if let Some(i) = ranked.iter().position(|&(m, _)| m == prev) {
                        ranked[..=i].rotate_right(1);
                    }
                }
                ranked
            }
            None => {
                let mut legal: Vec<_> = MoveGen::new_legal(b).collect();
                self.ordering(b, &mut legal, has_previous.then_some(prev), true);
                legal.into_iter().map(|m| (m, 0)).collect()
            }
        };
        if self.config.aggressive {
            let ranked = std::mem::take(&mut moves);
            let mut tagged: Vec<_> = ranked
                .into_iter()
                .enumerate()
                .map(|(i, (m, danger))| {
                    let priority = if has_previous && m == prev {
                        i32::MIN
                    } else {
                        i as i32 * 4 - initiative(b, m)
                    };
                    (priority, m, danger)
                })
                .collect();
            tagged.sort_by_key(|r| r.0);
            moves = tagged.into_iter().map(|(_, m, d)| (m, d)).collect();
        }
        let mut best = prev;
        let mut alpha = -INF;
        for (index, (m, geometric_extension)) in moves.into_iter().enumerate() {
            let child = b.make_move_new(m);
            let next = next_clock(b, m, clock);
            self.push_path(child.get_hash(), next);
            let result = (|| {
                if self.config.root_probe
                    && depth >= 4
                    && alpha.abs() < MATE - 100
                    && !self.config.tactical_verify
                    && self.config.eval_probe_min_drop == 0
                {
                    // Establish cheaply whether this move can beat the incumbent.
                    // Anything that might improve it gets a full-width retry.
                    // Keep forcing moves and sparse endings at full depth.
                    let reduce = self.config.root_reduction
                        && index >= 6
                        && b.combined().popcnt() > 7
                        && b.checkers().0 == 0
                        && child.checkers().0 == 0
                        && !is_tactical(b, m);
                    let probe_depth = depth - 1 - u8::from(reduce);
                    let trial = -self.negamax(&child, next, probe_depth, 1, -alpha - 1, -alpha)?;
                    if trial <= alpha {
                        return Ok(trial);
                    }
                }
                let beta = if self.config.alpha_beta { -alpha } else { INF };
                let score = -self.negamax(&child, next, depth - 1, 1, -INF, beta)?;
                let mut extension = if self.config.tactical_verify {
                    geometric_extension
                } else {
                    0
                };
                if score > alpha && depth >= 3 && self.config.eval_probe_min_drop > 0 {
                    let threshold = self.config.eval_probe_min_drop;
                    let deterioration = self.models.tactical_change(b, &child);
                    if deterioration >= threshold {
                        extension =
                            extension.max(if deterioration >= threshold * 2 { 2 } else { 1 });
                    }
                }
                if extension > 0 && depth >= 3 && score > alpha && score.abs() < MATE - 100 {
                    let saved = self.verifying;
                    self.verifying = true;
                    let checked = self.negamax(&child, next, depth + extension - 1, 1, -INF, beta);
                    self.verifying = saved;
                    return checked.map(|v| -v);
                }
                Ok(score)
            })();
            self.pop_path();
            let score: i32 = result?;
            if score > alpha {
                alpha = score;
                best = m;
                self.partial_root = Some(m);
            }
        }
        Ok((alpha, best))
    }

    fn null_probe(&mut self, b: &Board, depth: u8, ply: u8, beta: i32) -> Score {
        // No game history crosses a synthetic pass. Never try two passes in
        // the same probe or store a score from its artificial position.
        let passed = b.null_move().expect("null probes exclude check");
        self.null_active = true;
        self.push_path(passed.get_hash(), 0);
        let reduced = depth.saturating_sub(3 + depth / 5);
        let result = self.negamax(&passed, 0, reduced, ply + 1, -beta, 1 - beta);
        self.pop_path();
        self.null_active = false;
        result.map(|score| -score)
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
        // No win can beat mate on our next move, or loss precede this ply.
        let beta = if self.config.mate_distance_pruning && self.config.alpha_beta {
            let limit = MATE - i32::from(ply);
            alpha = alpha.max(-limit);
            let upper = beta.min(limit - 1);
            if alpha >= upper {
                return Ok(alpha);
            }
            upper
        } else {
            beta
        };
        if depth == 0 {
            let remaining = if self.config.quiescence {
                self.config.qdepth
            } else {
                0
            };
            return self.quiet(b, clock, remaining, ply, alpha, beta);
        }
        self.visit()?;
        let key = self.score_key(b, clock, depth, ply, false);
        let alpha_initial = alpha;
        if let Some(value) = self.probe_score(key, alpha, beta) {
            return Ok(value);
        }
        let mut moves: Vec<_> = MoveGen::new_legal(b).collect();
        let checked = b.checkers().popcnt() != 0;
        if moves.is_empty() {
            return Ok(if checked { -MATE + i32::from(ply) } else { 0 });
        }
        if drawn(b, clock, &self.history) {
            return Ok(0);
        }
        let narrow = beta == alpha + 1 && beta.abs() < MATE - 100;
        let selective = narrow
            && !checked
            && !self.verifying
            && self.config.alpha_beta
            && clock < 90
            && moves.len() > 1;
        let can_pass = self.config.null_move_pruning && !self.null_active && depth >= 3;
        let shallow = self.config.selective_pruning && depth <= 3;
        let mut skip_late_quiets = false;
        if selective && (can_pass || shallow) {
            let ours = b.color_combined(b.side_to_move()).0;
            let pieces = ours & !(b.pieces(Piece::King).0 | b.pieces(Piece::Pawn).0);
            // A forced move can lose a pawn ending even when the static score is high.
            if pieces.count_ones() >= 2 {
                let stand = self.models.evaluate(b);
                if shallow && stand >= beta + 100 * i32::from(depth) {
                    return Ok(beta);
                }
                if can_pass && stand >= beta && self.null_probe(b, depth, ply, beta)? >= beta {
                    return Ok(beta);
                }
                skip_late_quiets = shallow && depth <= 2 && stand + 100 * i32::from(depth) <= alpha;
            }
        }
        let hint = self
            .cached_move(b)
            .and_then(|m| moves.iter().position(|&candidate| candidate == m));
        if let Some(index) = hint {
            // Old ordering always put this move first. Delay scoring the
            // others until it fails to cut off; preserve their tie order.
            moves[..=index].rotate_right(1);
        } else {
            self.deeper_ordering(b, &mut moves, depth, ply);
        }
        let mut best_score = -INF;
        let mut best = moves[0];
        for i in 0..moves.len() {
            if i == 1 && hint.is_some() {
                self.deeper_ordering(b, &mut moves[1..], depth, ply);
            }
            let m = moves[i];
            let child = b.make_move_new(m);
            let quiet = !is_tactical(b, m) && child.checkers().0 == 0;
            if skip_late_quiets
                && i >= 4
                && quiet
                && best_score > -MATE + 100
                && b.piece_on(m.get_source()) != Some(Piece::Pawn)
            {
                continue;
            }
            let next = next_clock(b, m, clock);
            self.push_path(child.get_hash(), next);
            let reduce = self.config.late_move_reduction
                && self.models.can_rank()
                && depth >= 3
                && i >= 5
                && !checked
                && quiet
                && alpha.abs() < MATE - 100;
            let result = (|| {
                if reduce {
                    let extra =
                        u8::from(self.config.selective_pruning && narrow && depth >= 4 && i >= 10);
                    let trial = -self.negamax(
                        &child,
                        next,
                        depth - 2 - extra,
                        ply + 1,
                        -alpha - 1,
                        -alpha,
                    )?;
                    if trial <= alpha {
                        return Ok(trial);
                    }
                }
                if self.config.pvs && i > 0 && depth >= 2 && alpha + 1 < beta {
                    // Most later moves are worse than the current best. A
                    // one-point window can establish that with less work.
                    let trial =
                        -self.negamax(&child, next, depth - 1, ply + 1, -alpha - 1, -alpha)?;
                    if trial <= alpha || trial >= beta {
                        return Ok(trial);
                    }
                }
                Ok(-self.negamax(&child, next, depth - 1, ply + 1, -beta, -alpha)?)
            })();
            self.pop_path();
            let score: i32 = result?;
            if score > best_score {
                best_score = score;
                best = m;
            }
            if !self.config.alpha_beta {
                continue;
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                if let Some(cutoff) = &mut self.cutoff_order {
                    cutoff.remember(b, m, ply, depth);
                }
                break;
            }
        }
        self.remember(b, depth, best);
        self.store_score(key, best_score, alpha_initial, beta);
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
        // Extra evasions have no cache entry, just like the normal depth-zero leaf.
        let key = self.score_key(b, clock, remaining, ply, true);
        let alpha_initial = alpha;
        if !self.config.compact_score_cache {
            if let Some(value) = self.probe_score(key, alpha, beta) {
                return Ok(value);
            }
        }
        let checked = b.checkers().popcnt() != 0;
        let mut legal = MoveGen::new_legal(b).peekable();
        if legal.peek().is_none() {
            return Ok(if checked { -MATE + i32::from(ply) } else { 0 });
        }
        if drawn(b, clock, &self.history) {
            return Ok(0);
        }
        // Follow counterchecks until the side to move is safe. The capture
        // budget stays at zero throughout the extension.
        let extend = checked && self.config.quiescence && self.config.check_evasions;
        if remaining == 0 && !extend {
            return Ok(self.models.evaluate(b).clamp(-MATE + 100, MATE - 100));
        }
        // Static stand pat is illegal in check and the old result was discarded.
        let mut best = if checked {
            -INF
        } else {
            self.models.evaluate(b).clamp(-MATE + 100, MATE - 100)
        };
        if best >= beta {
            if !self.config.compact_score_cache {
                self.store_score(key, best, alpha_initial, beta);
            }
            return Ok(best);
        }
        if self.config.compact_score_cache {
            if let Some(value) = self.probe_score(key, alpha, beta) {
                return Ok(value);
            }
        }
        if self.config.alpha_beta {
            alpha = alpha.max(best);
        }
        // Avoid one piece lookup per legal quiet move. The en-passant square
        // in Board is the pawn's square, not the capture's landing square.
        let ep = b.en_passant().and_then(|sq| sq.forward(b.side_to_move()));
        let enemies = b.color_combined(!b.side_to_move()).0;
        let mut moves: Vec<_> = legal
            .filter(|&m| {
                checked
                    || m.get_promotion().is_some()
                    || (enemies >> m.get_dest().to_index()) & 1 != 0
                    || (ep == Some(m.get_dest()) && is_tactical(b, m))
            })
            .collect();
        // Look one non-capturing check farther only at the first quiet
        // frontier. Cap the added branching and leave the regular DFS intact.
        let ending = self.config.endgame_mate_scan && b.combined().popcnt() <= 5;
        let probe = self.config.horizon_checks
            && (!self.config.horizon_checks_probe_only || self.verifying);
        if (ending || probe) && !checked && remaining == self.config.qdepth && remaining >= 2 {
            let mut added = 0;
            for m in MoveGen::new_legal(b).filter(|&m| !is_tactical(b, m)) {
                let child = b.make_move_new(m);
                if child.checkers().0 == 0 {
                    continue;
                }
                if ending && MoveGen::new_legal(&child).next().is_none() {
                    return Ok(MATE - i32::from(ply) - 1);
                }
                if probe && added < 2 {
                    moves.push(m);
                    added += 1;
                    if !ending && added == 2 {
                        break;
                    }
                }
            }
        }
        self.ordering(b, &mut moves, None, false);
        for m in moves {
            let child = b.make_move_new(m);
            let next = next_clock(b, m, clock);
            self.push_path(child.get_hash(), next);
            let ret = self.quiet(
                &child,
                next,
                remaining.saturating_sub(1),
                ply.saturating_add(1),
                -beta,
                -alpha,
            );
            self.pop_path();
            best = best.max(-ret?);
            if !self.config.alpha_beta {
                continue;
            }
            alpha = alpha.max(best);
            if alpha >= beta {
                break;
            }
        }
        self.store_score(key, best, alpha_initial, beta);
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
    fn follows_counterchecks_until_safe() {
        // Rxe4+ Rxe4+ leaves White in check again. All five replies,
        // including Bxe4, must be searched even with no capture depth left.
        let board = Board::from_str("4r3/8/8/8/k3r2R/8/6B1/4K3 w - - 0 1").unwrap();
        let models = Models::new(None, None, true).unwrap();
        let stop = AtomicBool::new(false);
        let config = Config {
            alpha_beta: false,
            check_evasions: true,
            qdepth: 0,
            ..Config::default()
        };
        let limits = Limits {
            depth: 1,
            deadline: None,
            nodes: None,
        };
        let mut search = Search::new(&models, &config, &stop, limits);
        search.negamax(&board, 0, 0, 1, -INF, INF).unwrap();
        assert_eq!(search.nodes, 1 + 6 + 5 + 5);
        assert!(search.history.is_empty());
    }
    #[test]
    fn hanging_checking_queen_is_taken_at_the_horizon() {
        let board = Board::from_str("6k1/5Q2/8/8/8/8/8/K7 b - - 0 1").unwrap();
        let models = Models::new(None, None, true).unwrap();
        let stop = AtomicBool::new(false);
        for (quiescence, check_evasions) in [(true, true), (true, false), (false, true)] {
            let config = Config {
                quiescence,
                check_evasions,
                qdepth: 0,
                ..Config::default()
            };
            let limits = Limits {
                depth: 1,
                deadline: None,
                nodes: None,
            };
            let mut search = Search::new(&models, &config, &stop, limits);
            let score = search.negamax(&board, 0, 0, 1, -INF, INF).unwrap();
            if quiescence && check_evasions {
                assert_eq!(score, 0); // Kxf7 leaves bare kings.
            } else {
                assert!(score < -400);
            }
            assert!(search.history.is_empty());
        }
    }
    #[test]
    fn depth_four_sees_the_final_quiet_check() {
        let models = Models::new(None, None, true).unwrap();
        let stop = AtomicBool::new(false);
        for fen in [
            "8/8/8/8/8/2QK4/8/1k6 w - - 0 1",
            "8/k7/2Q5/2K5/8/8/8/8 w - - 0 1",
        ] {
            for enabled in [false, true] {
                let config = Config {
                    endgame_mate_scan: enabled,
                    mate_distance_pruning: true,
                    ..Config::default()
                };
                let limits = Limits {
                    depth: 4,
                    deadline: None,
                    nodes: None,
                };
                let mut search = Search::new(&models, &config, &stop, limits);
                let game = Game::new(Board::from_str(fen).unwrap(), 0);
                let mut score = 0;
                search.best_move(&game, |_, value, _, _| score = value);
                assert_eq!(score == MATE - 5, enabled, "{fen}: {score}");
            }
        }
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
    fn aggression_does_not_change_mate_or_draw_scores() {
        let model = Models::new(None, None, true).unwrap();
        let config = Config {
            aggressive: true,
            ..Config::default()
        };
        let halt = AtomicBool::new(false);
        let limits = Limits {
            depth: 3,
            deadline: None,
            nodes: None,
        };
        let mut search = Search::new(&model, &config, &halt, limits);
        let mate = Board::from_str("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let draw = Board::from_str("7k/8/8/8/8/8/8/K7 w - - 0 1").unwrap();
        assert_eq!(search.negamax(&mate, 0, 2, 1, -INF, INF), Ok(-MATE + 1));
        assert_eq!(search.negamax(&draw, 0, 2, 1, -INF, INF), Ok(0));
    }
    #[test]
    fn score_cache_keeps_history_clock_depth_and_mode_separate() {
        let m = Models::new(None, None, true).unwrap();
        let c = Config {
            score_cache: true,
            ..Config::default()
        };
        let halt = AtomicBool::new(false);
        let mut search = Search::new(
            &m,
            &c,
            &halt,
            Limits {
                depth: 3,
                deadline: None,
                nodes: None,
            },
        );
        search.reversible.push(42);
        let b = Board::default();
        let k = search.score_key(&b, 5, 2, 3, false).unwrap();
        search.store_score(Some(k), 25, 0, 100);
        assert_eq!(search.probe_score(Some(k), 0, 100), Some(25));
        for key in [
            search.score_key(&b, 6, 2, 3, false),
            search.score_key(&b, 5, 1, 3, false),
            search.score_key(&b, 5, 2, 4, false),
            search.score_key(&b, 5, 2, 3, true),
        ] {
            assert_eq!(search.probe_score(key, 0, 100), None);
        }
        search.reversible[0] = 43;
        let changed = search.score_key(&b, 5, 2, 3, false);
        assert_eq!(search.probe_score(changed, 0, 100), None);
        assert!(search.score_key(&b, 5, 3, 3, false).is_none());
    }
    #[test]
    fn interrupted_null_probe_restores_search_history() {
        let models = Models::new(None, None, true).unwrap();
        let config = Config {
            null_move_pruning: true,
            score_cache: true,
            ..Config::default()
        };
        let stop = AtomicBool::new(true);
        let limits = Limits {
            depth: 4,
            deadline: None,
            nodes: None,
        };
        let mut search = Search::new(&models, &config, &stop, limits);
        let board = Board::default();
        search.push_path(board.get_hash(), 0);
        let original = search.reversible.clone();
        assert!(search.null_probe(&board, 4, 1, 0).is_err());
        assert_eq!(search.history, vec![board.get_hash()]);
        assert_eq!(search.reversible, original);
        assert!(!search.null_active);
    }

    #[test]
    fn selective_search_preserves_terminal_scores_at_narrow_windows() {
        let models = Models::new(None, None, true).unwrap();
        let config = Config {
            selective_pruning: true,
            null_move_pruning: true,
            ..Config::default()
        };
        let stop = AtomicBool::new(false);
        let limits = Limits {
            depth: 4,
            deadline: None,
            nodes: None,
        };
        let mut search = Search::new(&models, &config, &stop, limits);
        let mate = Board::from_str("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let stalemate = Board::from_str("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        assert_eq!(search.negamax(&mate, 0, 3, 1, -501, -500), Ok(-MATE + 1));
        assert_eq!(search.negamax(&stalemate, 0, 3, 1, -501, -500), Ok(0));
        assert_eq!(
            search.negamax(&Board::default(), 100, 3, 1, -501, -500),
            Ok(0)
        );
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
