use crate::activity_eval::ActivityHead;
use crate::config::{Config, Evaluation};
use crate::nnue::{self, Network};
use crate::threat_eval::ThreatHead;
use crate::value_head::{ValueHead, INPUTS};
use chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard,
    Board, ChessMove, Color, MoveGen, Piece, Square, ALL_PIECES,
};
use serde::Deserialize;
use std::{fs, path::Path, sync::Arc};

pub mod training;

pub const VALUES: [i32; 6] = [100, 320, 330, 500, 900, 0];
const N: usize = 385;
const EXTRA: usize = 10;
const ATTACK: usize = 14;
const KING_DISTANCE: usize = 10;
const TERMS: usize = EXTRA + ATTACK + 3;
type Table = [[i16; N]; 25];

#[cfg(feature = "teacher-default")]
const DEFAULT_POSITION: &str = include_str!("../model/teacher-quiet.json");
#[cfg(not(feature = "teacher-default"))]
const DEFAULT_POSITION: &str = include_str!("../model/position.json");

#[derive(Deserialize)]
struct PositionFile {
    version: u32,
    middle: Vec<f64>,
    end: Vec<f64>,
    #[serde(default)]
    extra_middle: Vec<f64>,
    #[serde(default)]
    extra_end: Vec<f64>,
    #[serde(default)]
    selfplay_terms: Option<[[f64; TERMS]; 2]>,
    #[serde(default)]
    selfplay_nnue: Option<Network>,
}
#[derive(Deserialize)]
struct MoveFile {
    version: u32,
    weights: [f64; 9],
}
#[derive(Deserialize)]
struct TacticFile {
    version: u32,
    weights: [f64; 13],
}
pub struct Models {
    network: Option<Arc<Network>>,
    terms: Option<[[f64; TERMS]; 25]>,
    options: Evaluation,
    manual_structure: bool,
    manual_attacks: bool,
    table: Table,
    rank_table: Table,
    extra: Option<[[f64; EXTRA]; 25]>,
    attack: Option<[[f64; ATTACK]; 25]>,
    king_distance: Option<[[f64; KING_DISTANCE]; 25]>,
    rank: Option<[f64; 9]>,
    tactics: Option<[f64; 13]>,
    threat_head: Option<ThreatHead>,
    activity_head: Option<ActivityHead>,
    value_head: Option<ValueHead>,
}
fn source(path: Option<&Path>, embedded: &str) -> Result<String, String> {
    match path {
        Some(p) => fs::read_to_string(p).map_err(|err| format!("{}: {err}", p.display())),
        None => Ok(embedded.to_string()),
    }
}
impl Models {
    pub fn configured(c: &Config, position: &str) -> Result<Self, String> {
        Ok(
            Self::from_json(position, c.move_model.as_deref(), c.learned_ordering)?
                .with_tactics(c.tactical_model.as_deref())?
                .with_threat_eval(c.threat_eval.as_deref())?
                .with_activity_eval(c.activity_eval.as_deref())?
                .with_value_head(c.value_head.as_deref())?
                .with_evaluation(c.evaluation),
        )
    }

    pub fn position_source(c: &Config) -> Result<String, String> {
        source(c.position_model.as_deref(), DEFAULT_POSITION)
    }

    #[cfg(test)]
    pub fn new(position: Option<&Path>, moves: Option<&Path>, rank: bool) -> Result<Self, String> {
        Self::from_json(&source(position, DEFAULT_POSITION)?, moves, rank)
    }

    fn from_json(text: &str, moves: Option<&Path>, rank: bool) -> Result<Self, String> {
        let pos: PositionFile = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if let Some(net) = &pos.selfplay_nnue {
            net.validate()?;
        }
        if pos
            .selfplay_terms
            .iter()
            .flatten()
            .flatten()
            .any(|w| !w.is_finite() || w.abs() > 400.)
        {
            return Err("invalid self-play feature weights".into());
        }
        let terms = pos.selfplay_terms.map(|[middle, end]| {
            std::array::from_fn(|p| {
                std::array::from_fn(|i| (middle[i] * p as f64 + end[i] * (24 - p) as f64) / 24.)
            })
        });
        if !matches!(pos.version, 1..=4)
            || pos.middle.len() != N
            || pos.end.len() != N
            || pos
                .middle
                .iter()
                .chain(&pos.end)
                .any(|w| !w.is_finite() || w.abs() > 2000.)
        {
            return Err("invalid position model schema or weights".into());
        }
        let extra = if pos.version >= 2 {
            let expected = EXTRA
                + match pos.version {
                    3 => ATTACK,
                    4 => KING_DISTANCE,
                    _ => 0,
                };
            if pos.extra_middle.len() != expected
                || pos.extra_end.len() != expected
                || pos
                    .extra_middle
                    .iter()
                    .chain(&pos.extra_end)
                    .any(|w| !w.is_finite() || w.abs() > 400.)
            {
                return Err("invalid position features".into());
            }
            Some(std::array::from_fn(|p| {
                std::array::from_fn(|i| {
                    (pos.extra_middle[i] * p as f64 + pos.extra_end[i] * (24 - p) as f64) / 24.
                })
            }))
        } else {
            None
        };
        let attack = if pos.version == 3 {
            Some(std::array::from_fn(|p| {
                std::array::from_fn(|i| {
                    (pos.extra_middle[EXTRA + i] * p as f64
                        + pos.extra_end[EXTRA + i] * (24 - p) as f64)
                        / 24.
                })
            }))
        } else {
            None
        };
        let king_distance = (pos.version == 4).then(|| {
            std::array::from_fn(|p| {
                std::array::from_fn(|i| {
                    (pos.extra_middle[EXTRA + i] * p as f64
                        + pos.extra_end[EXTRA + i] * (24 - p) as f64)
                        / 24.
                })
            })
        });
        let rank = if rank {
            let m: MoveFile =
                serde_json::from_str(&source(moves, include_str!("../model/move_order.json"))?)
                    .map_err(|e| e.to_string())?;
            if m.version != 1 || m.weights.iter().any(|w| !w.is_finite() || w.abs() > 100.) {
                return Err("invalid move model schema or weights".into());
            }
            Some(m.weights)
        } else {
            None
        };
        let v1: PositionFile = serde_json::from_str(include_str!("../model/position.json"))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            options: Evaluation::default(),
            manual_structure: false,
            manual_attacks: false,
            table: make_table(&pos),
            network: pos.selfplay_nnue.map(Arc::new),
            terms,
            rank_table: make_table(&v1),
            rank,
            extra,
            tactics: None,
            threat_head: None,
            activity_head: None,
            value_head: None,
            attack,
            king_distance,
        })
    }

    pub fn with_threat_eval(mut self, path: Option<&Path>) -> Result<Self, String> {
        self.threat_head = path.map(ThreatHead::load).transpose()?;
        Ok(self)
    }
    pub fn with_activity_eval(mut self, path: Option<&Path>) -> Result<Self, String> {
        self.activity_head = path.map(ActivityHead::load).transpose()?;
        Ok(self)
    }
    pub fn with_value_head(mut self, path: Option<&Path>) -> Result<Self, String> {
        self.value_head = path.map(ValueHead::load).transpose()?;
        if self.value_head.is_some() && self.extra.is_some() {
            return Err("value_head requires a version 1 base position model".into());
        }
        Ok(self)
    }

    pub fn with_evaluation(mut self, options: Option<Evaluation>) -> Self {
        let Some(options) = options else { return self };
        self.options = options;
        // Keep the move ranker's separate training table intact.
        for (phase, row) in self.table.iter_mut().enumerate() {
            configure_table(row, phase, options);
        }
        if !options.tuned_weights {
            self.terms = None;
            self.extra = None;
            self.attack = None;
            self.king_distance = None;
        }
        if !options.king_safety {
            self.king_distance = None;
        }
        self.manual_structure = self.extra.is_none() && self.value_head.is_none();
        self.manual_attacks =
            self.attack.is_none() && !self.value_head.as_ref().is_some_and(|h| h.rich);
        self
    }

    pub fn evaluate(&self, board: &Board) -> i32 {
        let p = if self.options.tapered_evaluation {
            phase(board)
        } else {
            24
        };
        let base = self.evaluate_base(board, p);
        let us = board.side_to_move();
        let inputs = (self.value_head.is_some() || self.terms.is_some()).then(|| {
            position_terms(
                board,
                us,
                self.options,
                self.terms.is_some() || self.value_head.as_ref().is_some_and(|h| h.rich),
                self.terms.is_some(),
            )
        });
        let residual = self.value_head.as_ref().map_or(0, |h| {
            let mut x = [0.; INPUTS];
            // Express every signed input relative to the side to move.
            x[0] = base as f32;
            x[1] = f32::from(self.options.tempo);
            x[2] = (p as f32 - 12.) / 12.;
            for (slot, value) in x[3..27].iter_mut().zip(inputs.as_ref().unwrap()) {
                *slot = *value as f32;
            }
            if self.options.material {
                for piece in [
                    Piece::Pawn,
                    Piece::Knight,
                    Piece::Bishop,
                    Piece::Rook,
                    Piece::Queen,
                ] {
                    let mask = *board.pieces(piece);
                    x[27 + piece.to_index()] = ((mask & *board.color_combined(us)).popcnt() as i32
                        - (mask & *board.color_combined(!us)).popcnt() as i32)
                        as f32;
                }
            }
            h.score(x)
        });
        let mut score = base
            + residual
            + self.threat_score(board, p)
            + self
                .activity_head
                .as_ref()
                .map_or(0, |a| a.adjustment(board, p));
        if self.options.nnue {
            score += nnue::score(board, self.network.as_ref().unwrap_or_else(|| &nnue::MODEL));
        }
        if let (Some(weights), Some(values)) = (&self.terms, inputs) {
            score += values
                .into_iter()
                .zip(weights[p])
                .map(|(x, w)| x as f64 * w)
                .sum::<f64>()
                .round() as i32;
        }
        if self.manual_structure
            || self.manual_attacks
            || self.options.center_control
            || self.options.knight_outposts
        {
            let us = board.side_to_move();
            score += self.manual_bonus(board, us, p) - self.manual_bonus(board, !us, p);
        }
        if self.options.endgame_conversion && self.options.material && p <= 10 {
            score = conversion_score(board, score, self.options);
        }
        score
    }

    fn manual_bonus(&self, b: &Board, color: Color, phase: usize) -> i32 {
        let mut bonus = 0;
        if self.manual_structure {
            let [isolated, doubled, passed, advancement, supported, semi, open, shield, exposed, undeveloped] =
                structure(b, color, self.options);
            bonus += -12 * isolated - 15 * doubled + 10 * passed + 5 * advancement;
            bonus += 6 * supported + 8 * semi + 12 * open;
            bonus += (12 * shield - 10 * exposed - 8 * undeveloped) * phase as i32 / 24;
        }
        if self.manual_attacks || self.options.center_control {
            let data = attacks(b, color);
            if self.options.center_control {
                const CENTER: u64 = 0x0000_0018_1800_0000;
                bonus += 12 * (data.all & CENTER).count_ones() as i32;
            }
            if self.manual_attacks && self.options.mobility {
                bonus += 3 * (data.features[4] + data.features[5]);
            }
            if self.manual_attacks && self.options.king_safety {
                bonus += 10 * data.features[6] * phase as i32 / 24;
            }
        }
        if self.options.knight_outposts {
            bonus += 25 * knight_outposts(b, color);
        }
        bonus
    }
    fn threat_score(&self, board: &Board, p: usize) -> i32 {
        self.threat_head
            .as_ref()
            .map_or(0, |h| h.adjustment(board, p))
    }
    pub fn tactical_change(&self, before: &Board, after: &Board) -> i32 {
        // The side to move changes, so add the two opposite-perspective values.
        self.threat_score(before, phase(before)) + self.threat_score(after, phase(after))
    }
    fn evaluate_base(&self, board: &Board, p: usize) -> i32 {
        let basic = piece_score(board, &self.table[p]);
        let Some(weights) = &self.extra else {
            return basic;
        };
        let white = structure(board, Color::White, self.options);
        let black = structure(board, Color::Black, self.options);
        let structure_score = white
            .into_iter()
            .zip(black)
            .zip(weights[p])
            .map(|((a, b), w)| f64::from(a - b) * w)
            .sum::<f64>();
        let mut positional = structure_score.round() as i32;
        if let Some(distance) = &self.king_distance {
            let w = king_distances(board, Color::White);
            let b = king_distances(board, Color::Black);
            // Round the sum with the structure block, matching the training model.
            positional = (structure_score
                + w.into_iter()
                    .zip(b)
                    .zip(distance[p])
                    .map(|((a, b), w)| f64::from(a - b) * w)
                    .sum::<f64>())
            .round() as i32;
        }
        if let Some(attack) = &self.attack {
            let (xs, ys, _) = relative_attacks(board, Color::White, self.options);
            positional += xs
                .into_iter()
                .zip(ys)
                .zip(attack[p])
                .map(|((x, y), weight)| f64::from(x - y) * weight)
                .sum::<f64>()
                .round() as i32;
        }
        basic
            + if board.side_to_move() == Color::White {
                positional
            } else {
                -positional
            }
    }

    pub fn ordering_eval(&self, board: &Board) -> i32 {
        // The ranker was trained with this original evaluator.
        piece_score(board, &self.rank_table[phase(board)])
    }

    pub fn with_tactics(mut self, path: Option<&Path>) -> Result<Self, String> {
        if let Some(p) = path {
            let model: TacticFile =
                serde_json::from_str(&source(Some(p), "")?).map_err(|e| e.to_string())?;
            if model.version != 2
                || model
                    .weights
                    .iter()
                    .any(|w| !w.is_finite() || w.abs() > 100.)
            {
                return Err("invalid tactics model schema or weights".into());
            }
            self.tactics = Some(model.weights);
        }
        Ok(self)
    }

    pub fn tactical_roots(&self, b: &Board, quiet_extra: u8) -> Option<Vec<(ChessMove, u8)>> {
        let w = self.tactics?;
        let old = self.ordering_eval(b);
        let mut items = Vec::new();
        for m in MoveGen::new_legal(b) {
            let after = b.make_move_new(m);
            let base = self.move_features(b, m, old, &after);
            let (features, dangerous, quiet) = reply_features(&after, quiet_extra > 0);
            let verify = if quiet {
                quiet_extra
            } else if dangerous {
                1
            } else {
                0
            };
            let score = base
                .into_iter()
                .chain(features)
                .zip(w)
                .map(|(x, y)| x * y)
                .sum::<f64>();
            items.push((m, verify, score));
        }
        items.sort_by(|a, b| b.2.total_cmp(&a.2));
        Some(items.into_iter().map(|(m, d, _)| (m, d)).collect())
    }

    pub fn can_rank(&self) -> bool {
        self.rank.is_some()
    }

    pub fn move_score(&self, b: &Board, m: ChessMove, previous: i32) -> i32 {
        let Some(w) = self.rank else {
            return tactical_score(b, m);
        };
        let after = b.make_move_new(m);
        (self
            .move_features(b, m, previous, &after)
            .into_iter()
            .zip(w)
            .map(|(x, y)| x * y)
            .sum::<f64>()
            * 1000.) as i32
    }

    fn move_features(&self, b: &Board, m: ChessMove, previous: i32, after: &Board) -> [f64; 9] {
        let p = b.piece_on(m.get_source()).expect("legal source");
        let f = m.get_source();
        let t = m.get_dest();
        let victim = victim(b, m);
        let home = if b.side_to_move() == Color::White {
            0
        } else {
            7
        };
        let capture = victim.map_or(0, |v| VALUES[v.to_index()]);
        let castle =
            p == Piece::King && f.get_file().to_index().abs_diff(t.get_file().to_index()) == 2;
        let delta = if !castle && victim.is_none() && m.get_promotion().is_none() {
            // Same material phase and bishop pair, only one piece changes squares.
            let row = &self.rank_table[phase(b)];
            let base = p.to_index() * 64;
            let orient = if b.side_to_move() == Color::White {
                0
            } else {
                56
            };
            i32::from(row[base + (t.to_index() ^ orient)])
                - i32::from(row[base + (f.to_index() ^ orient)])
        } else {
            -self.ordering_eval(after) - previous
        };
        [
            f64::from(delta) / 200.,
            f64::from(capture) / 900.,
            if victim.is_some() {
                f64::from(VALUES[p.to_index()]) / 900.
            } else {
                0.
            },
            f64::from(m.get_promotion().map_or(0, |r| VALUES[r.to_index()])) / 900.,
            flag(after.checkers().popcnt() != 0),
            flag(castle),
            f64::from(center(t) - center(f)) / 14.,
            flag(matches!(p, Piece::Knight | Piece::Bishop) && f.get_rank().to_index() == home),
            flag(p == Piece::Pawn && t.to_index().abs_diff(f.to_index()) == 16),
        ]
    }
}

// When one army can force the other king back with a rook or queen,
// make progress toward the edge worth more than shuffling the heavy piece.
fn conversion_score(board: &Board, normal: i32, options: Evaluation) -> i32 {
    let us = board.side_to_move();
    let heavy = *board.pieces(Piece::Queen) | *board.pieces(Piece::Rook);
    if heavy.0 == 0 {
        return normal;
    }
    let material = |color| {
        let ours = *board.color_combined(color);
        ALL_PIECES
            .iter()
            .map(|&piece| (*board.pieces(piece) & ours).popcnt() as i32 * VALUES[piece.to_index()])
            .sum::<i32>()
    };
    let margin = material(us) - material(!us);
    let winner = if margin > 0 { us } else { !us };
    let defending = *board.color_combined(!winner);
    if margin.abs() < 350
        || (heavy & *board.color_combined(winner)).0 == 0
        || (defending & *board.pieces(Piece::Queen)).0 != 0
    {
        return normal;
    }
    let king = board.king_square(winner);
    let target = board.king_square(!winner);
    let ranks = king
        .get_rank()
        .to_index()
        .abs_diff(target.get_rank().to_index());
    let files = king
        .get_file()
        .to_index()
        .abs_diff(target.get_file().to_index());
    let distance = (ranks + files + ranks.max(files)) as i32;
    let edge = 12 - center(target);
    let mut bonus = 12 * edge + 8 * (21 - distance);
    if defending.popcnt() == 1 && options.mobility {
        let escapes = get_king_moves(target).0 & !attacks(board, winner).all;
        bonus += 10 * (8 - escapes.count_ones() as i32);
    }
    if options.passed_pawns {
        let own = *board.pieces(Piece::Pawn) & *board.color_combined(winner);
        let enemy = *board.pieces(Piece::Pawn) & defending;
        for (pawns, blockers, color, sign) in [(own, enemy, winner, 1), (enemy, own, !winner, -1)] {
            for sq in pawns {
                let rank = sq.get_rank().to_index() as i32;
                let progress = if color == Color::White {
                    rank
                } else {
                    7 - rank
                };
                let file = sq.get_file().to_index();
                let ahead = if color == Color::White {
                    u64::MAX.checked_shl(8 * (rank as u32 + 1)).unwrap_or(0)
                } else {
                    (1_u64 << (8 * rank)) - 1
                };
                if ahead & (adjacent(file) | (FILE << file)) & blockers.0 == 0 {
                    bonus += sign * 4 * progress.pow(2);
                }
            }
        }
    }
    let conversion = margin + margin.signum() * bonus;
    if defending.popcnt() == 1 {
        conversion
    } else {
        (normal + 3 * conversion) / 4
    }
}

fn phase(b: &Board) -> usize {
    (((*b.pieces(Piece::Knight) | *b.pieces(Piece::Bishop)).popcnt()
        + 2 * b.pieces(Piece::Rook).popcnt()
        + 4 * b.pieces(Piece::Queen).popcnt()) as usize)
        .min(24)
}
fn make_table(pos: &PositionFile) -> Table {
    std::array::from_fn(|p| {
        std::array::from_fn(|i| {
            ((pos.middle[i] * p as f64 + pos.end[i] * (24 - p) as f64) / 24.).round() as i16
        })
    })
}
fn configure_table(row: &mut [i16; N], phase: usize, options: Evaluation) {
    for piece in ALL_PIECES {
        let start = piece.to_index() * 64;
        let squares = &mut row[start..start + 64];
        // The fitted file combines material and placement. Split off the
        // piece's mean over playable squares so both switches are independent.
        let playable = if piece == Piece::Pawn {
            &squares[8..56]
        } else {
            &squares[..]
        };
        let material = if !options.tuned_weights {
            VALUES[piece.to_index()]
        } else if piece == Piece::King {
            0
        } else {
            playable.iter().map(|&v| i32::from(v)).sum::<i32>() / playable.len() as i32
        };
        for (square, value) in squares.iter_mut().enumerate() {
            let placement = if !options.piece_square_tables {
                0
            } else if options.tuned_weights {
                i32::from(*value) - material
            } else {
                manual_placement(piece, square as i32, phase as i32)
            };
            *value = (placement + if options.material { material } else { 0 }) as i16;
        }
    }
    if !options.bishop_pair {
        row[N - 1] = 0;
    } else if !options.tuned_weights {
        row[N - 1] = 30;
    }
}

fn manual_placement(piece: Piece, square: i32, phase: i32) -> i32 {
    let (middle, end) = placement_values(piece, square);
    (middle * phase + end * (24 - phase)) / 24
}

fn placement_values(piece: Piece, square: i32) -> (i32, i32) {
    let (file, rank) = (square % 8, square / 8);
    let center = 8 - (2 * file - 7).abs() - (2 * rank - 7).abs();
    let home = i32::from(rank == 0);
    match piece {
        Piece::Pawn => (4 * (rank - 1) + center, 8 * (rank - 1)),
        Piece::Knight => (5 * center - 12 * home, 4 * center),
        Piece::Bishop => (3 * center - 10 * home, 2 * center),
        Piece::Rook => (15 * i32::from(rank == 6), 10 * i32::from(rank == 6)),
        Piece::Queen => (center, center),
        Piece::King => (
            18 * home * i32::from(matches!(file, 1 | 2 | 6)) - 8 * rank,
            6 * center,
        ),
    }
}

fn piece_score(board: &Board, t: &[i16; N]) -> i32 {
    let mut score = 0;
    for color in [Color::White, Color::Black] {
        let ours = *board.color_combined(color);
        let mut s = 0;
        for p in ALL_PIECES {
            let bb = *board.pieces(p) & ours;
            for sq in bb {
                let i = sq.to_index() ^ if color == Color::White { 0 } else { 56 };
                s += i32::from(t[p.to_index() * 64 + i]);
            }
            if p == Piece::Bishop && bb.popcnt() >= 2 {
                s += i32::from(t[N - 1]);
            }
        }
        score += if color == Color::White { s } else { -s };
    }
    if board.side_to_move() == Color::White {
        score
    } else {
        -score
    }
}

fn knight_outposts(b: &Board, color: Color) -> i32 {
    let mut count = 0;
    let ours = *b.color_combined(color);
    let pawns = *b.pieces(Piece::Pawn);
    for sq in *b.pieces(Piece::Knight) & ours {
        let rank = sq.get_rank().to_index();
        let relative_rank = if color == Color::White {
            rank
        } else {
            7 - rank
        };
        if !(3..=5).contains(&relative_rank) || get_pawn_attacks(sq, !color, pawns & ours).0 == 0 {
            continue;
        }
        let ahead = if color == Color::White {
            u64::MAX << (8 * (rank + 1))
        } else {
            (1 << (8 * rank)) - 1
        };
        if ahead & adjacent(sq.get_file().to_index()) & pawns.0 & !ours.0 == 0 {
            count += 1;
        }
    }
    count
}

// Signed structure, activity, centre, outpost and tempo inputs. The neural
// value head and self-play fitter share the exact same switch masks.
fn position_terms(
    b: &Board,
    us: Color,
    options: Evaluation,
    rich: bool,
    extended: bool,
) -> [i32; TERMS] {
    let mut terms = [0; TERMS];
    let a = structure(b, us, options);
    let other = structure(b, !us, options);
    for i in 0..EXTRA {
        terms[i] = a[i] - other[i];
    }
    if rich {
        let (a, other, center) = relative_attacks(b, us, options);
        for i in 0..ATTACK {
            terms[EXTRA + i] = a[i] - other[i];
        }
        if options.center_control {
            terms[24] = center;
        }
    }
    if extended && options.knight_outposts {
        terms[25] = knight_outposts(b, us) - knight_outposts(b, !us);
    }
    if options.tempo {
        terms[26] = if us == b.side_to_move() { 1 } else { -1 };
    }
    terms
}

struct AttackData {
    all: u64,
    ring: u64,
    features: [i32; ATTACK],
}

fn relative_attacks(
    board: &Board,
    us: Color,
    options: Evaluation,
) -> ([i32; ATTACK], [i32; ATTACK], i32) {
    let a = attacks(board, us);
    let b = attacks(board, !us);
    let mut xs = a.features;
    let mut ys = b.features;
    hanging(board, !us, a.all, b.all, &mut xs);
    hanging(board, us, b.all, a.all, &mut ys);
    xs[7] = (a.all & !b.all & a.ring).count_ones() as i32;
    ys[7] = (b.all & !a.all & b.ring).count_ones() as i32;
    for features in [&mut xs, &mut ys] {
        if !options.threats {
            features[..4].fill(0);
        }
        if !options.mobility {
            features[4..6].fill(0);
        }
        if !options.king_safety {
            features[6..].fill(0);
        }
    }
    const CENTER: u64 = 0x0000_0018_1800_0000;
    let center = (a.all & CENTER).count_ones() as i32 - (b.all & CENTER).count_ones() as i32;
    (xs, ys, center)
}

fn attacks(b: &Board, color: Color) -> AttackData {
    let mine = *b.color_combined(color);
    let their = *b.color_combined(!color);
    let enemy_king = b.king_square(!color);
    let ring = get_king_moves(enemy_king).0;
    let occ = *b.combined();
    let mut all = 0_u64;
    let mut x = [0; ATTACK];
    let (mut minors, mut heavy, mut knight, mut diagonal) = (0, 0, 0, 0);
    let pawn_targets = their.0 & !b.pieces(Piece::Pawn).0 & !b.pieces(Piece::King).0;
    for piece in ALL_PIECES {
        for sq in *b.pieces(piece) & mine {
            let mask = match piece {
                Piece::Pawn => get_pawn_attacks(sq, color, BitBoard(!0)),
                Piece::Knight => get_knight_moves(sq),
                Piece::Bishop => get_bishop_moves(sq, occ),
                Piece::Rook => get_rook_moves(sq, occ),
                Piece::Queen => get_rook_moves(sq, occ) | get_bishop_moves(sq, occ),
                Piece::King => get_king_moves(sq),
            }
            .0;
            all |= mask;
            if piece == Piece::Pawn {
                x[3] += (mask & pawn_targets).count_ones() as i32;
            }
            if matches!(piece, Piece::Knight | Piece::Bishop) {
                x[4] += (mask & !mine.0).count_ones() as i32;
            }
            if matches!(piece, Piece::Rook | Piece::Queen) {
                x[5] += (mask & !mine.0).count_ones() as i32;
            }
            if mask & ring != 0 && piece != Piece::King {
                x[8] += 1;
                minors += i32::from(matches!(piece, Piece::Knight | Piece::Bishop));
                heavy += i32::from(matches!(piece, Piece::Rook | Piece::Queen));
                knight += i32::from(piece == Piece::Knight);
                diagonal += i32::from(matches!(piece, Piece::Bishop | Piece::Queen));
                x[11] += i32::from(piece == Piece::Queen);
            }
        }
    }
    x[6] = (all & ring).count_ones() as i32;
    x[9] = minors * heavy;
    x[10] = knight * diagonal;
    x[12] = i32::from(all & (1_u64 << enemy_king.to_index()) != 0);
    x[13] = (all & ring & !occ.0).count_ones() as i32;
    AttackData {
        all,
        ring,
        features: x,
    }
}
fn hanging(b: &Board, target: Color, ours: u64, defence: u64, x: &mut [i32; ATTACK]) {
    let attacked = b.color_combined(target).0 & ours & !defence;
    for p in ALL_PIECES {
        if p == Piece::King {
            continue;
        }
        let c = (b.pieces(p).0 & attacked).count_ones() as i32;
        x[0] += c;
        x[1] += c * [1, 3, 3, 5, 9, 0][p.to_index()];
        if matches!(p, Piece::Rook | Piece::Queen) {
            x[2] += c;
        }
    }
}

const FILE: u64 = 0x0101_0101_0101_0101;
fn adjacent(f: usize) -> u64 {
    (if f > 0 { FILE << (f - 1) } else { 0 }) | (if f < 7 { FILE << (f + 1) } else { 0 })
}
fn structure(b: &Board, color: Color, options: Evaluation) -> [i32; EXTRA] {
    let white = color == Color::White;
    let ours = *b.color_combined(color);
    let pawns = *b.pieces(Piece::Pawn) & ours;
    let enemy = (*b.pieces(Piece::Pawn) & *b.color_combined(!color)).0;
    let mut x = [0; EXTRA];
    let mut seen = 0_u8;
    for s in pawns {
        let f = s.get_file().to_index();
        let r = s.get_rank().to_index();
        let adj = adjacent(f);
        x[0] += i32::from(adj & pawns.0 == 0);
        x[1] += i32::from(seen & (1 << f) != 0);
        seen |= 1 << f;
        let forward = if white {
            u64::MAX.checked_shl(8 * (r as u32 + 1)).unwrap_or(0)
        } else {
            (1_u64 << (8 * r)) - 1
        };
        if enemy & forward & (adj | (FILE << f)) == 0 {
            x[2] += 1;
            let distance = if white { r } else { 7 - r };
            x[3] += distance.saturating_sub(2).pow(2) as i32;
        }
        let behind = if white {
            r.checked_sub(1)
        } else {
            r.checked_add(1).filter(|j| *j < 8)
        };
        if let Some(j) = behind {
            x[4] += i32::from(pawns.0 & adj & (0xff_u64 << (8 * j)) != 0);
        }
    }
    for s in *b.pieces(Piece::Rook) & ours {
        let file = FILE << s.get_file().to_index();
        if file & pawns.0 == 0 {
            x[5] += 1;
            x[6] += i32::from(file & enemy == 0);
        }
    }
    let k = b.king_square(color);
    let f = k.get_file().to_index();
    let r = k.get_rank().to_index();
    let home = if white { 0 } else { 7 };
    let ahead = if white {
        r.checked_add(1).filter(|j| *j < 8)
    } else {
        r.checked_sub(1)
    };
    if let Some(j) = ahead {
        x[7] = (pawns.0 & (adjacent(f) | (FILE << f)) & (0xff_u64 << (8 * j))).count_ones() as i32;
    }
    x[8] = i32::from(r == home && matches!(f, 3 | 4));
    let minors = (*b.pieces(Piece::Knight) | *b.pieces(Piece::Bishop)) & ours;
    x[9] = (minors.0 & (0xff_u64 << (8 * home))).count_ones() as i32;
    if !options.isolated_pawns {
        x[0] = 0;
    }
    if !options.doubled_pawns {
        x[1] = 0;
    }
    if !options.passed_pawns {
        x[2..4].fill(0);
    }
    if !options.supported_pawns {
        x[4] = 0;
    }
    if !options.open_file_rooks {
        x[5..7].fill(0);
    }
    if !options.king_safety {
        x[7..9].fill(0);
    }
    if !options.development {
        x[9] = 0;
    }
    x
}

// HalfKP-inspired king-relative inputs, heavily shared across squares.
// This is an additive learned residual, not Stockfish's NNUE architecture.
fn king_distances(b: &Board, color: Color) -> [i32; KING_DISTANCE] {
    let ours = *b.color_combined(color);
    let ours_king = b.king_square(color);
    let enemy_king = b.king_square(!color);
    let mut out = [0; KING_DISTANCE];
    for p in [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
    ] {
        for s in *b.pieces(p) & ours {
            let near = |k: Square| {
                let d = s
                    .get_file()
                    .to_index()
                    .abs_diff(k.get_file().to_index())
                    .max(s.get_rank().to_index().abs_diff(k.get_rank().to_index()));
                5_i32.saturating_sub(d as i32).max(0)
            };
            out[p.to_index()] += near(enemy_king);
            out[5 + p.to_index()] += near(ours_king);
        }
    }
    out
}

fn flag(x: bool) -> f64 {
    if x {
        1.
    } else {
        0.
    }
}
fn center(s: Square) -> i32 {
    let (f, r) = (
        s.get_file().to_index() as i32,
        s.get_rank().to_index() as i32,
    );
    14 - (2 * f - 7).abs() - (2 * r - 7).abs()
}
pub fn victim(b: &Board, m: ChessMove) -> Option<Piece> {
    b.piece_on(m.get_dest()).or_else(|| {
        (b.piece_on(m.get_source()) == Some(Piece::Pawn)
            && m.get_source().get_file() != m.get_dest().get_file())
        .then_some(Piece::Pawn)
    })
}
pub fn tactical_score(b: &Board, m: ChessMove) -> i32 {
    let take = victim(b, m).map_or(0, |p| {
        16 * VALUES[p.to_index()] - VALUES[b.piece_on(m.get_source()).unwrap().to_index()]
    });
    take + m.get_promotion().map_or(0, |p| VALUES[p.to_index()] + 3000)
}
pub fn is_tactical(b: &Board, m: ChessMove) -> bool {
    m.get_promotion().is_some() || victim(b, m).is_some()
}

fn quiet_pin(after: &Board, slider: Square) -> bool {
    let Some(piece) = after.piece_on(slider) else {
        return false;
    };
    if !matches!(piece, Piece::Bishop | Piece::Rook | Piece::Queen) {
        return false;
    }
    let target_color = after.side_to_move();
    let targets = (*after.pieces(Piece::King) | *after.pieces(Piece::Queen))
        & *after.color_combined(target_color);
    for target in targets {
        let diagonal = slider
            .get_file()
            .to_index()
            .abs_diff(target.get_file().to_index())
            == slider
                .get_rank()
                .to_index()
                .abs_diff(target.get_rank().to_index());
        let straight =
            slider.get_file() == target.get_file() || slider.get_rank() == target.get_rank();
        if !((diagonal && piece != Piece::Rook) || (straight && piece != Piece::Bishop)) {
            continue;
        }
        let intervening = chess::between(slider, target) & *after.combined();
        if intervening.popcnt() == 1
            && (intervening & *after.color_combined(target_color)).popcnt() == 1
        {
            return true;
        }
    }
    false
}

fn reply_features(b: &Board, scan_quiet: bool) -> ([f64; 4], bool, bool) {
    let mut checks = 0;
    let mut gross = 0;
    let mut net = 0;
    let mut mate = false;
    let mut quiet = false;
    for reply in MoveGen::new_legal(b) {
        if let Some(c) = victim(b, reply) {
            let taken = VALUES[c.to_index()];
            let attacker = VALUES[b.piece_on(reply.get_source()).unwrap().to_index()];
            gross = gross.max(taken);
            net = net.max(taken - attacker);
        }
        let next = b.make_move_new(reply);
        if scan_quiet && !quiet && !is_tactical(b, reply) {
            quiet = quiet_pin(&next, reply.get_dest());
        }
        if next.checkers().popcnt() != 0 {
            checks += 1;
            if !mate {
                mate = MoveGen::new_legal(&next).next().is_none();
            }
        }
    }
    let features = [
        f64::from(checks.min(8)) / 8.,
        f64::from(gross) / 900.,
        f64::from(net) / 900.,
        flag(mate),
    ];
    (features, checks > 0 || net >= 270 || mate, quiet)
}

#[cfg(test)]
mod tactic_tests {
    use super::*;
    use std::str::FromStr;
    #[test]
    fn conversion_rewards_king_approach_and_preserves_perspective() {
        let far = Board::from_str("7k/8/8/8/8/8/8/K2R4 w - - 0 1").unwrap();
        let near = Board::from_str("7k/8/5K2/8/8/8/8/3R4 w - - 0 1").unwrap();
        let options = Evaluation::default();
        let score = conversion_score(&near, 500, options);
        assert!(score > conversion_score(&far, 500, options));
        assert_eq!(
            conversion_score(&near.null_move().unwrap(), -500, options),
            -score
        );
        assert_eq!(conversion_score(&Board::default(), 12, options), 12);
    }

    #[test]
    fn table_switches_separate_material_from_placement() {
        let mut row = [0; N];
        let options = Evaluation {
            tuned_weights: false,
            piece_square_tables: false,
            bishop_pair: false,
            ..Evaluation::default()
        };
        configure_table(&mut row, 24, options);
        let b = Board::from_str("4k3/8/8/3N4/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(piece_score(&b, &row), 320);
        configure_table(
            &mut row,
            24,
            Evaluation {
                material: false,
                ..options
            },
        );
        assert_eq!(piece_score(&b, &row), 0);
    }

    #[test]
    fn independent_center_and_neural_corrections() {
        let start = Board::default();
        let b = start.make_move_new("e2e4".parse().unwrap());
        let make = |options| {
            Models::new(None, None, false)
                .unwrap()
                .with_evaluation(Some(options))
        };
        let baseline = make(Evaluation::default()).evaluate(&b);
        let center = make(Evaluation {
            center_control: true,
            ..Evaluation::default()
        });
        assert_eq!(center.evaluate(&b), baseline - 12);
        let neural = make(Evaluation {
            nnue: true,
            ..Evaluation::default()
        });
        assert_eq!(
            neural.evaluate(&b),
            baseline + nnue::score(&b, &nnue::MODEL)
        );
        assert_eq!(nnue::score(&start, &nnue::MODEL), 0);
        assert_eq!(
            neural.evaluate(&b),
            baseline + nnue::score(&b, &nnue::MODEL)
        );
    }
    #[test]
    fn detects_quiet_queen_pin_behind_knight() {
        let b = Board::from_str("4k3/8/8/q7/8/2N5/3Q4/4K3 w - - 0 1").unwrap();
        assert!(quiet_pin(&b, Square::A5));
        let c = Board::from_str("4k3/8/q7/8/8/2N5/3Q4/4K3 w - - 0 1").unwrap();
        assert!(!quiet_pin(&c, Square::A6));
    }
    #[test]
    fn detects_opponent_mate_in_one() {
        let b = Board::from_str("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1").unwrap();
        let (features, danger, _) = reply_features(&b, false);
        assert!(danger);
        assert_eq!(features[3], 1.);
    }
}
