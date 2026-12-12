//! Incremental inference for the shared, quantized piece-square network.
use chess::{BitBoard, Board, Color, ALL_PIECES};
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    sync::{Arc, LazyLock},
};

pub const WIDTH: usize = 16;
pub const SCALE: i32 = 1024;

#[derive(Deserialize, Serialize)]
pub struct Network {
    pub weights: Vec<[i32; WIDTH]>,
    pub output: [i32; WIDTH],
}

impl Network {
    pub fn validate(&self) -> Result<(), String> {
        if self.weights.len() != 384
            || self
                .weights
                .iter()
                .flatten()
                .any(|w| w.unsigned_abs() > 32768)
            || self.output.iter().any(|w| w.unsigned_abs() > 2_000_000)
        {
            return Err("invalid NNUE dimensions or weights".into());
        }
        Ok(())
    }
}

pub static MODEL: LazyLock<Arc<Network>> = LazyLock::new(|| {
    let model: Network = serde_json::from_str(include_str!("../../nnue.json"))
        .expect("invalid bundled NNUE weights");
    model.validate().expect("invalid bundled NNUE");
    Arc::new(model)
});

#[derive(Default)]
struct Accumulator {
    network: Option<Arc<Network>>,
    previous: [[u64; 6]; 2],
    hidden: [i32; WIDTH],
}

impl Accumulator {
    fn score(&mut self, board: &Board, model: &Arc<Network>) -> i32 {
        // A training worker can evaluate several different candidates in sequence.
        if !self.network.as_ref().is_some_and(|n| Arc::ptr_eq(n, model)) {
            *self = Self {
                network: Some(Arc::clone(model)),
                ..Self::default()
            };
        }
        // Diff the last evaluated position, including captures, promotions and undo.
        for color in [Color::White, Color::Black] {
            let (sign, flip) = if color == Color::White {
                (1, 0)
            } else {
                (-1, 56)
            };
            for piece in ALL_PIECES {
                let mask = (*board.color_combined(color) & *board.pieces(piece)).0;
                let previous = &mut self.previous[color.to_index()][piece.to_index()];
                for sq in BitBoard(mask ^ *previous) {
                    let direction = if mask & BitBoard::from_square(sq).0 != 0 {
                        sign
                    } else {
                        -sign
                    };
                    let index = piece.to_index() * 64 + (sq.to_index() ^ flip);
                    for (value, weight) in self.hidden.iter_mut().zip(&model.weights[index]) {
                        *value += direction * weight;
                    }
                }
                *previous = mask;
            }
        }
        let total: i64 = self
            .hidden
            .iter()
            .zip(model.output)
            .map(|(&v, w)| i64::from(v.clamp(-SCALE, SCALE)) * i64::from(w))
            .sum();
        let white = (total as f64 / f64::from(SCALE * SCALE)).round_ties_even() as i32;
        if board.side_to_move() == Color::White {
            white
        } else {
            -white
        }
    }
}

pub fn score(board: &Board, network: &Arc<Network>) -> i32 {
    thread_local! {
        static STATE: RefCell<Accumulator> = RefCell::default();
    }
    STATE.with(|state| state.borrow_mut().score(board, network))
}
