use chess::{Board, ChessMove, Color, Piece, Square, ALL_PIECES};
use serde::Deserialize;
use std::{fs, path::Path};

pub const VALUES: [i32; 6] = [100, 320, 330, 500, 900, 0];
const PHASE: [usize; 6] = [0, 1, 1, 2, 4, 0];
const N: usize = 385;

#[derive(Deserialize)]
struct PositionFile {
    version: u32,
    middle: Vec<f64>,
    end: Vec<f64>,
}
#[derive(Deserialize)]
struct MoveFile {
    version: u32,
    weights: [f64; 9],
}
pub struct Models {
    table: [[i16; N]; 25],
    rank: Option<[f64; 9]>,
}
fn source(path: Option<&Path>, embedded: &str) -> Result<String, String> {
    match path {
        Some(p) => fs::read_to_string(p).map_err(|err| format!("{}: {err}", p.display())),
        None => Ok(embedded.to_string()),
    }
}
impl Models {
    pub fn new(position: Option<&Path>, moves: Option<&Path>, rank: bool) -> Result<Self, String> {
        let pos: PositionFile =
            serde_json::from_str(&source(position, include_str!("../model/position.json"))?)
                .map_err(|e| e.to_string())?;
        if pos.version != 1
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
        let table = std::array::from_fn(|p| {
            std::array::from_fn(|i| {
                ((pos.middle[i] * p as f64 + pos.end[i] * (24 - p) as f64) / 24.).round() as i16
            })
        });
        Ok(Self { table, rank })
    }

    pub fn evaluate(&self, board: &Board) -> i32 {
        let phase = ALL_PIECES
            .iter()
            .map(|&p| PHASE[p.to_index()] * board.pieces(p).popcnt() as usize)
            .sum::<usize>()
            .min(24);
        let t = &self.table[phase];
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

    pub fn can_rank(&self) -> bool {
        self.rank.is_some()
    }

    pub fn move_score(&self, b: &Board, m: ChessMove, previous: i32) -> i32 {
        let Some(w) = self.rank else {
            return tactical_score(b, m);
        };
        let p = b.piece_on(m.get_source()).expect("legal source");
        let f = m.get_source();
        let t = m.get_dest();
        let victim = victim(b, m);
        let after = b.make_move_new(m);
        let home = if b.side_to_move() == Color::White {
            0
        } else {
            7
        };
        let capture = victim.map_or(0, |v| VALUES[v.to_index()]);
        let a = [
            f64::from(-self.evaluate(&after) - previous) / 200.,
            f64::from(capture) / 900.,
            if victim.is_some() {
                f64::from(VALUES[p.to_index()]) / 900.
            } else {
                0.
            },
            f64::from(m.get_promotion().map_or(0, |r| VALUES[r.to_index()])) / 900.,
            flag(after.checkers().popcnt() != 0),
            flag(
                p == Piece::King && f.get_file().to_index().abs_diff(t.get_file().to_index()) == 2,
            ),
            f64::from(center(t) - center(f)) / 14.,
            flag(matches!(p, Piece::Knight | Piece::Bishop) && f.get_rank().to_index() == home),
            flag(p == Piece::Pawn && t.to_index().abs_diff(f.to_index()) == 16),
        ];
        (a.into_iter().zip(w).map(|(x, y)| x * y).sum::<f64>() * 1000.) as i32
    }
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
