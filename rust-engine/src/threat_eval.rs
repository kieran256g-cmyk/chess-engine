use chess::{
    between, get_bishop_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard, Board,
    Color, Piece, Square,
};
use serde::Deserialize;
use std::{fs, path::Path};

const N: usize = 9;
#[derive(Deserialize)]
struct Weights {
    version: u8,
    cap: i32,
    middle: [f64; N],
    end: [f64; N],
}
pub struct ThreatHead {
    cap: i32,
    by_phase: [[f64; N]; 25],
}
impl ThreatHead {
    pub fn load(p: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let w: Weights = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if w.version != 1
            || !(1..=250).contains(&w.cap)
            || w.middle
                .iter()
                .chain(&w.end)
                .any(|v| !v.is_finite() || v.abs() > 200.)
        {
            return Err("invalid tactical evaluation weights".into());
        }
        let by_phase = std::array::from_fn(|i| {
            std::array::from_fn(|j| (w.middle[j] * i as f64 + w.end[j] * (24 - i) as f64) / 24.)
        });
        Ok(Self {
            cap: w.cap,
            by_phase,
        })
    }
    pub fn adjustment(&self, b: &Board, phase: usize) -> i32 {
        let w = exposure(b, Color::White);
        let z = exposure(b, Color::Black);
        let cp = w
            .into_iter()
            .zip(z)
            .zip(self.by_phase[phase])
            .map(|((a, b), k)| f64::from(a - b) * k)
            .sum::<f64>()
            .round() as i32;
        let cp = cp.clamp(-self.cap, self.cap);
        if b.side_to_move() == Color::White {
            cp
        } else {
            -cp
        }
    }
}
fn pin_stats(
    b: &Board,
    target: Square,
    us: BitBoard,
    occ: BitBoard,
    bishop: BitBoard,
    rook: BitBoard,
) -> (i32, i32) {
    let xs = (get_bishop_moves(target, BitBoard(0)) & bishop)
        | (get_rook_moves(target, BitBoard(0)) & rook);
    let mut pinned = BitBoard(0);
    for a in xs {
        let front = between(a, target) & occ;
        if front.popcnt() == 1 && (front & us).popcnt() == 1 {
            pinned = pinned | front;
        }
    }
    let n = pinned.popcnt() as i32;
    let v = [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
    ]
    .into_iter()
    .zip([1, 3, 3, 5, 9])
    .map(|(p, w)| w * (*b.pieces(p) & pinned).popcnt() as i32)
    .sum();
    (n, v)
}
fn latent_pin(target: Square, us: BitBoard, occ: BitBoard, queen_reach: BitBoard) -> u64 {
    let mut setup = 0;
    for bishop in [true, false] {
        let ray = if bishop {
            get_bishop_moves
        } else {
            get_rook_moves
        };
        let first = ray(target, occ);
        for blocker in first & us {
            let after = ray(target, occ ^ BitBoard::from_square(blocker));
            setup |= (after & !first & !occ & queen_reach).0;
        }
    }
    setup
}
pub fn exposure(b: &Board, color: Color) -> [i32; N] {
    let us = *b.color_combined(color);
    let them = *b.color_combined(!color);
    let occ = *b.combined();
    let q = *b.pieces(Piece::Queen) & us;
    let eq = *b.pieces(Piece::Queen) & them;
    let eb = (*b.pieces(Piece::Bishop) & them) | eq;
    let er = (*b.pieces(Piece::Rook) & them) | eq;
    let en = *b.pieces(Piece::Knight) & them;
    let ep = *b.pieces(Piece::Pawn) & them;
    let king = b.king_square(color);
    let king_diagonal = get_bishop_moves(king, occ);
    let king_straight = get_rook_moves(king, occ);
    let mut a = [0; N];
    (a[0], a[1]) = pin_stats(b, king, us, occ, eb, er);
    let q_reach = eq.fold(BitBoard(0), |u, x| {
        u | get_bishop_moves(x, occ) | get_rook_moves(x, occ)
    });
    let mut fork_targets = BitBoard(0);
    let mut potential = 0;
    for target in q {
        let (n, value) = pin_stats(b, target, us, occ, eb, er);
        a[2] += n;
        a[3] += value;
        let attackers = (get_bishop_moves(target, occ) & eb)
            | (get_rook_moves(target, occ) & er)
            | (get_knight_moves(target) & en)
            | (get_pawn_attacks(target, color, BitBoard(!0)) & ep);
        a[4] += attackers.popcnt() as i32;
        if (king_diagonal & BitBoard::from_square(target)).popcnt() > 0 && eb.popcnt() > 0
            || (king_straight & BitBoard::from_square(target)).popcnt() > 0 && er.popcnt() > 0
        {
            a[6] += 1;
        }
        if q_reach.popcnt() > 0 {
            potential |= latent_pin(target, us, occ, q_reach);
        }
        fork_targets = fork_targets | get_knight_moves(target);
    }
    for target in *b.pieces(Piece::Rook) & us {
        fork_targets = fork_targets | get_knight_moves(target);
    }
    if en.popcnt() > 0 {
        let reach = en.fold(BitBoard(0), |u, z| u | get_knight_moves(z));
        a[5] = (reach & get_knight_moves(king) & fork_targets & !them).popcnt() as i32;
    }
    if q_reach.popcnt() > 0 {
        potential |= latent_pin(king, us, occ, q_reach);
    }
    a[7] = potential.count_ones().min(6) as i32;
    a[8] = ((king_diagonal & eb)
        | (king_straight & er)
        | (get_knight_moves(king) & en)
        | (get_pawn_attacks(king, color, BitBoard(!0)) & ep))
        .popcnt() as i32;
    a
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;
    #[test]
    fn queen_pin_is_an_evaluation_feature() {
        let b = Board::from_str("4k3/8/8/q7/8/2N5/3Q4/4K3 w - - 0 1").unwrap();
        let w = exposure(&b, Color::White);
        assert_eq!(w[2], 1);
        assert_eq!(w[3], 3);
    }
}
