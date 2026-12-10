use chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard,
    Board, Color, Piece,
};
use serde::Deserialize;
use std::{fs, path::Path};
const N: usize = 14;
const A: u64 = 0x0101010101010101;
const H: u64 = 0x8080808080808080;
#[derive(Deserialize)]
struct FileWeights {
    version: u8,
    cap: i32,
    middle: [f64; N],
    end: [f64; N],
}
pub struct ActivityHead {
    table: [[f64; N]; 25],
    cap: i32,
    net: bool,
}
impl ActivityHead {
    pub fn load(path: &Path) -> Result<Self, String> {
        let s = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let data: FileWeights = serde_json::from_str(&s).map_err(|e| e.to_string())?;
        if data.version != 1
            || !(1..=220).contains(&data.cap)
            || data
                .middle
                .iter()
                .chain(&data.end)
                .any(|x| !x.is_finite() || x.abs() > 100.)
        {
            return Err("invalid activity model".into());
        }
        let table = std::array::from_fn(|p| {
            std::array::from_fn(|i| {
                (data.middle[i] * p as f64 + data.end[i] * (24 - p) as f64) / 24.
            })
        });
        let net = data.middle[8..]
            .iter()
            .chain(&data.end[8..])
            .any(|&w| w != 0.);
        Ok(Self {
            table,
            cap: data.cap,
            net,
        })
    }
    // Reuse the learned king-pressure weights only as a search trigger.
    // The middle-game row avoids all-zero net weights in the late endgame.
    pub fn suspects_mate(&self, b: &Board, attacker: Color) -> bool {
        let v = activity(b, attacker, true);
        let pressure = v[8..]
            .iter()
            .zip(&self.table[24][8..])
            .map(|(&x, &w)| f64::from(x) * w)
            .sum::<f64>();
        v[10] >= 2 && pressure >= 48.0
    }

    pub fn adjustment(&self, b: &Board, phase: usize) -> i32 {
        let w = activity(b, Color::White, self.net);
        let z = activity(b, Color::Black, self.net);
        let val = w
            .into_iter()
            .zip(z)
            .zip(self.table[phase])
            .map(|((a, b), k)| f64::from(a - b) * k)
            .sum::<f64>()
            .round() as i32;
        val.clamp(-self.cap, self.cap)
            * if b.side_to_move() == Color::White {
                1
            } else {
                -1
            }
    }
}
fn pawn_map(p: u64, color: Color) -> u64 {
    if color == Color::White {
        ((p & !A) << 7) | ((p & !H) << 9)
    } else {
        ((p & !A) >> 9) | ((p & !H) >> 7)
    }
}
// An estimated pressure pattern, not a claim of a forced mate.
pub fn activity(b: &Board, c: Color, net: bool) -> [i32; N] {
    let ours = *b.color_combined(c);
    let theirs = *b.color_combined(!c);
    let occ = *b.combined();
    let own_pawns = (*b.pieces(Piece::Pawn) & ours).0;
    let hostile = pawn_map((*b.pieces(Piece::Pawn) & theirs).0, !c);
    let mut v = [0; N];
    let mut union = 0_u64;
    let mut double = 0_u64;
    let mut checking = 0_u64;
    let mut ring = 0_u64;
    let mut king_bit = 0_u64;
    let (mut minors, mut heavy, mut participants) = (0, 0, 0);
    if net {
        let k = b.king_square(!c);
        king_bit = 1_u64 << k.to_index();
        ring = get_king_moves(k).0;
        let pawns = pawn_map(own_pawns, c);
        let king = get_king_moves(b.king_square(c)).0;
        union = pawns | king;
        double = pawns & king;
        checking = (get_pawn_attacks(k, !c, BitBoard(!0)).0) & own_pawns;
        participants = i32::from(pawns & ring != 0);
    }
    for (j, p) in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen]
        .into_iter()
        .enumerate()
    {
        for s in *b.pieces(p) & ours {
            let mask = match p {
                Piece::Knight => get_knight_moves(s),
                Piece::Bishop => get_bishop_moves(s, occ),
                Piece::Rook => get_rook_moves(s, occ),
                _ => get_bishop_moves(s, occ) | get_rook_moves(s, occ),
            }
            .0;
            let safe = (mask & !ours.0 & !hostile).count_ones() as i32;
            v[j] += safe;
            v[j + 4] += i32::from(safe < [3, 3, 4, 5][j]);
            if net {
                double |= union & mask;
                union |= mask;
                if mask & king_bit != 0 {
                    checking |= 1_u64 << s.to_index();
                }
                if mask & ring != 0 {
                    participants += 1;
                    if j < 2 {
                        minors += 1;
                    } else {
                        heavy += 1;
                    }
                }
            }
        }
    }
    if net {
        let escapes = (ring & !theirs.0 & !union).count_ones() as i32;
        v[8] = (ring & union).count_ones() as i32;
        v[9] = participants;
        v[10] = (3 - escapes).max(0) * (participants - 1).max(0).min(5);
        v[11] = minors * heavy;
        v[12] = (ring & double & !theirs.0).count_ones() as i32;
        v[13] = (checking & union).count_ones() as i32;
    }
    v
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;
    #[test]
    fn active_knight_has_more_safe_mobility() {
        let center = Board::from_str("7k/8/8/8/3N4/8/8/K7 w - - 0 1").unwrap();
        let corner = Board::from_str("7k/8/8/8/8/8/8/K6N w - - 0 1").unwrap();
        assert!(
            activity(&center, Color::White, false)[0] > activity(&corner, Color::White, false)[0]
        );
    }
    #[test]
    fn working_together_makes_a_net() {
        let near = Board::from_str("7k/5Q2/5KR1/8/8/8/8/8 w - - 0 1").unwrap();
        let far = Board::from_str("7k/8/8/8/8/8/2Q5/KR6 w - - 0 1").unwrap();
        assert!(activity(&near, Color::White, true)[10] > activity(&far, Color::White, true)[10]);
    }
}
