//! Incremental inference for the shared, quantized piece-square network.
use chess::{BitBoard, Board, Color, ALL_PIECES};
use serde::Deserialize;
use std::{cell::RefCell, sync::LazyLock};

const WIDTH: usize = 16;
const SCALE: i32 = 1024;

#[derive(Deserialize)]
struct Network {
    weights: Vec<[i32; WIDTH]>,
    output: [i32; WIDTH],
}

static MODEL: LazyLock<Network> = LazyLock::new(|| {
    let model: Network = serde_json::from_str(include_str!("../../nnue.json"))
        .expect("invalid bundled NNUE weights");
    assert_eq!(model.weights.len(), 384);
    model
});

#[derive(Default)]
struct Accumulator {
    previous: [[u64; 6]; 2],
    hidden: [i32; WIDTH],
}

impl Accumulator {
    fn score(&mut self, board: &Board) -> i32 {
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
                    for (value, weight) in self.hidden.iter_mut().zip(&MODEL.weights[index]) {
                        *value += direction * weight;
                    }
                }
                *previous = mask;
            }
        }
        let total: i64 = self
            .hidden
            .iter()
            .zip(MODEL.output)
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

pub fn score(board: &Board) -> i32 {
    thread_local! {
        static STATE: RefCell<Accumulator> = RefCell::default();
    }
    STATE.with(|state| state.borrow_mut().score(board))
}
