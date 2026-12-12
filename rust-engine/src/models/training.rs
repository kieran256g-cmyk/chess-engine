//! Native fitting. The controller supplies decompressed JSON and persists the result.
use super::*;
use nnue::{SCALE, WIDTH};
use serde_json::{json, Value};
use std::{collections::HashSet, io, str::FromStr};

mod offline;
pub use offline::fit_weights;

fn read_input<T: serde::de::DeserializeOwned>() -> Result<T, String> {
    serde_json::from_reader(io::stdin().lock()).map_err(|e| format!("training input: {e}"))
}

fn parse_board(fen: &str) -> Result<Board, String> {
    Board::from_str(fen).map_err(|e| format!("invalid training position {fen}: {e}"))
}

// One sparse vector shared by the linear and neural fits. Black squares
// mirror vertically and have the opposite sign, exactly as in inference.
type Pieces = Vec<(usize, f64)>;
fn pieces(board: &Board) -> Pieces {
    let mut active = Vec::with_capacity(32);
    for piece in ALL_PIECES {
        let mine = *board.pieces(piece) & *board.color_combined(Color::White);
        let theirs = *board.pieces(piece) & *board.color_combined(Color::Black);
        let black = theirs.0.swap_bytes();
        for sq in BitBoard(mine.0 ^ black) {
            let sign = if mine.0 & BitBoard::from_square(sq).0 != 0 {
                1.
            } else {
                -1.
            };
            active.push((piece.to_index() * 64 + sq.to_index(), sign));
        }
    }
    active
}

fn network_fit(rows: &[(&Pieces, f64)], initial: Option<&Network>, epochs: usize) -> Network {
    // Full-batch gradient descent on the clipped activation. Use sparse gather
    // and scatter so each position touches at most 32 of the 384 inputs.
    let mut seed = 342_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as f64 / u32::MAX as f64 - 0.5) * 0.16
    };
    let scale = f64::from(SCALE);
    let mut weights: Vec<[f64; WIDTH]> = (0..384)
        .map(|i| {
            std::array::from_fn(|j| {
                initial.map_or_else(&mut random, |net| f64::from(net.weights[i][j]) / scale)
            })
        })
        .collect();
    let mut output: [f64; WIDTH] = std::array::from_fn(|j| {
        initial.map_or_else(&mut random, |net| f64::from(net.output[j]) / (100. * scale))
    });
    let mut gradients = vec![[0.; WIDTH]; 384];
    let rate = if initial.is_some() { 0.04 } else { 0.25 };
    for _ in 0..epochs {
        gradients.fill([0.; WIDTH]);
        let mut output_gradient = [0.; WIDTH];
        for &(active, target) in rows {
            let mut hidden = [0_f64; WIDTH];
            for &(index, sign) in active {
                for j in 0..WIDTH {
                    hidden[j] += sign * weights[index][j];
                }
            }
            let activation = hidden.map(|v| v.clamp(-1., 1.));
            let prediction = activation
                .iter()
                .zip(output)
                .map(|(x, w)| x * w)
                .sum::<f64>();
            let error = (prediction - target.clamp(-300., 300.) / 100.).clamp(-1.5, 1.5);
            let mut delta = [0.; WIDTH];
            for j in 0..WIDTH {
                output_gradient[j] += activation[j] * error;
                if hidden[j].abs() < 1. {
                    delta[j] = output[j] * error;
                }
            }
            for &(index, sign) in active {
                for j in 0..WIDTH {
                    gradients[index][j] += sign * delta[j];
                }
            }
        }
        for (row, gradient) in weights.iter_mut().zip(&gradients) {
            for j in 0..WIDTH {
                row[j] -= rate * (gradient[j] / rows.len() as f64 + 0.008 * row[j]);
            }
        }
        for j in 0..WIDTH {
            output[j] -= rate * (output_gradient[j] / rows.len() as f64 + 0.02 * output[j]);
        }
    }
    Network {
        weights: weights
            .into_iter()
            .map(|row| row.map(|v| (v * scale).round_ties_even() as i32))
            .collect(),
        output: output.map(|v| (v * 100. * scale).round_ties_even() as i32),
    }
}

#[derive(Deserialize)]
struct Games {
    seed: u64,
    depth: u8,
    games: Vec<Game>,
}

#[derive(Deserialize)]
struct Game {
    result: Option<i8>,
    plies: u32,
    samples: Vec<(String, i32, u32)>,
}

struct Sample {
    board: Board,
    active: Pieces,
    score: f64,
    result: Option<i8>,
    remaining: u32,
    parent: f64,
}

impl Sample {
    fn target(&self, mix: f64) -> f64 {
        let Some(result) = self.result else {
            return self.score;
        };
        let share = mix * (0.55 + 0.45 * (-f64::from(self.remaining) / 45.).exp());
        self.score * (1. - share) + f64::from(result) * 530. * share
    }
}

fn white_score(models: &Models, b: &Board) -> f64 {
    let score = f64::from(models.evaluate(b));
    if b.side_to_move() == Color::White {
        score
    } else {
        -score
    }
}

fn partition(
    games: &[Game],
    seen: &mut HashSet<u64>,
    models: &Models,
) -> Result<Vec<Sample>, String> {
    let mut local = HashSet::new();
    let mut rows = Vec::new();
    for game in games {
        if game.result.is_some_and(|r| !(-1..=1).contains(&r)) {
            return Err("invalid self-play game result".into());
        }
        for (fen, score, ply) in &game.samples {
            let board = parse_board(fen)?;
            if seen.contains(&board.get_hash()) {
                continue;
            }
            local.insert(board.get_hash());
            rows.push(Sample {
                active: pieces(&board),
                score: f64::from(*score),
                result: game.result,
                remaining: game.plies.saturating_sub(*ply),
                parent: white_score(models, &board),
                board,
            });
        }
    }
    seen.extend(local);
    if rows.len() < 100 {
        return Err(format!(
            "only {} disjoint samples in a split, need at least 100. Increase --games.",
            rows.len()
        ));
    }
    Ok(rows)
}

const SIDE: usize = N + TERMS;
type Columns = Vec<Vec<(usize, f64)>>;

fn columns(train: &[Sample], options: Evaluation) -> Columns {
    let mut columns = vec![Vec::new(); 2 * SIDE];
    for (row, sample) in train.iter().enumerate() {
        let b = &sample.board;
        let mut features = [0.; SIDE];
        if options.piece_square_tables {
            for &(index, sign) in &sample.active {
                features[index] = sign;
            }
        } else if options.material {
            for &(index, sign) in &sample.active {
                if index < 5 * 64 {
                    features[index / 64 * 64] += sign;
                }
            }
        }
        if options.bishop_pair {
            let pair = |color| {
                i32::from((*b.pieces(Piece::Bishop) & *b.color_combined(color)).popcnt() >= 2)
            };
            features[N - 1] = f64::from(pair(Color::White) - pair(Color::Black));
        }
        let terms = position_terms(b, Color::White, options, true, true);
        for (slot, value) in features[N..].iter_mut().zip(terms) {
            *slot = f64::from(value);
        }
        let middle = if options.tapered_evaluation {
            phase(b) as f64 / 24.
        } else {
            1.
        };
        for (i, value) in features.into_iter().enumerate() {
            if value == 0. {
                continue;
            }
            if middle > 0. {
                columns[i].push((row, value * middle));
            }
            if middle < 1. {
                columns[SIDE + i].push((row, value * (1. - middle)));
            }
        }
    }
    columns
}

// Solve a ridge regression on deltas from the current champion. Sparse
// coordinate descent avoids constructing or inverting a dense normal matrix.
fn ridge(columns: &Columns, mut residual: Vec<f64>, penalty: f64) -> Vec<f64> {
    let mut weights = vec![0.; columns.len()];
    for _ in 0..16 {
        for (weight, entries) in weights.iter_mut().zip(columns) {
            let mut norm = 0.;
            let mut dot = 0.;
            for &(row, value) in entries {
                norm += value * value;
                dot += value * residual[row];
            }
            let change = (dot - penalty * *weight) / (norm + penalty);
            *weight += change;
            for &(row, value) in entries {
                residual[row] -= change * value;
            }
        }
    }
    weights
}

fn apply_delta(parent: &Value, delta: &[f64], options: Evaluation) -> Value {
    let mut candidate = parent.clone();
    for (side, key) in ["middle", "end"].iter().enumerate() {
        let change = &delta[side * SIDE..];
        for i in 0..N {
            let index = if !options.piece_square_tables && i < N - 1 {
                i / 64 * 64
            } else {
                i
            };
            let value = parent[*key][i].as_f64().unwrap() + change[index];
            candidate[*key][i] = json!(value.clamp(-2000., 2000.));
        }
    }
    let mut terms = [[0.; TERMS]; 2];
    for (side, row) in terms.iter_mut().enumerate() {
        for (i, w) in row.iter_mut().enumerate() {
            let old = parent["selfplay_terms"][side][i].as_f64().unwrap_or(0.);
            *w = (old + delta[side * SIDE + N + i]).clamp(-400., 400.);
        }
    }
    candidate["selfplay_terms"] = json!(terms);
    candidate
}

#[derive(Clone, Copy)]
struct Metrics {
    mae: f64,
    brier: Option<f64>,
}

impl Metrics {
    fn loss(self, baseline: Metrics) -> f64 {
        0.62 * self.mae / baseline.mae.max(1.)
            + 0.38 * self.brier.unwrap_or(0.) / baseline.brier.unwrap_or(1.).max(0.001)
    }
}

fn metrics(rows: &[Sample], model: Option<&Models>) -> Metrics {
    let mut absolute = 0.;
    let mut squared = 0.;
    let mut completed = 0;
    for sample in rows {
        let score = model.map_or(sample.parent, |m| white_score(m, &sample.board));
        absolute += (score.clamp(-750., 750.) - sample.score).abs();
        if let Some(result) = sample.result {
            let probability = 1. / (1. + (-score / 220.).exp());
            squared += (probability - (f64::from(result) + 1.) / 2.).powi(2);
            completed += 1;
        }
    }
    Metrics {
        mae: absolute / rows.len() as f64,
        brier: (completed > 0).then(|| squared / f64::from(completed)),
    }
}

fn select_linear(
    config: &Config,
    parent: &Value,
    train: &[Sample],
    validation: &[Sample],
) -> Result<(Value, f64, f64, f64), String> {
    let options = config.evaluation.unwrap_or_default();
    if !options.tuned_weights {
        return Ok((parent.clone(), 0.35, 0., 0.));
    }
    let features = columns(train, options);
    let base = metrics(validation, None);
    let mut best = f64::INFINITY;
    let mut selected = None;
    for mix in [0.15, 0.35, 0.50] {
        for penalty in [24., 64., 144.] {
            let errors = train.iter().map(|s| s.target(mix) - s.parent).collect();
            let delta = ridge(&features, errors, penalty);
            for fraction in [0.125, 0.5, 1.] {
                let scaled = delta.iter().map(|x| x * fraction).collect::<Vec<_>>();
                let candidate = apply_delta(parent, &scaled, options);
                let model = Models::configured(config, &candidate.to_string())?;
                let loss = metrics(validation, Some(&model)).loss(base);
                if loss < best {
                    best = loss;
                    selected = Some((candidate, mix, penalty, fraction));
                }
            }
        }
    }
    selected.ok_or_else(|| "no valid linear fit".into())
}

pub fn fit_selfplay(config: &Config, models: &Models, position: &str) -> Result<(), String> {
    let options = config.evaluation.unwrap_or_default();
    if !options.tuned_weights && !options.nnue {
        return Err("enable tuned_weights or nnue for self-play training".into());
    }
    let mut data: Games = read_input()?;
    let count = data.games.len();
    let mut seed = 7817_u64;
    for i in (1..count).rev() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        data.games.swap(i, (seed >> 32) as usize % (i + 1));
    }
    let mut seen = HashSet::new();
    let (a, b) = (count * 70 / 100, count * 85 / 100);
    let train = partition(&data.games[..a], &mut seen, models)?;
    let validation = partition(&data.games[a..b], &mut seen, models)?;
    let test = partition(&data.games[b..], &mut seen, models)?;
    let parent: Value = serde_json::from_str(position).map_err(|e| e.to_string())?;
    let (mut candidate, mix, penalty, fraction) =
        select_linear(config, &parent, &train, &validation)?;
    let mut selected_epochs = 0;
    if options.nnue {
        let mut linear = Models::configured(config, &candidate.to_string())?;
        linear.options.nnue = false;
        let targets = train
            .iter()
            .map(|s| (&s.active, s.target(mix) - white_score(&linear, &s.board)))
            .collect::<Vec<_>>();
        linear.options.nnue = true;
        let baseline = metrics(&validation, None);
        let mut best = f64::INFINITY;
        let mut previous = 0;
        // Evaluate quantized checkpoints using the same inference code as the arena.
        for epoch in [1, 4, 12, 24, 48] {
            let initial = linear.network.as_deref().unwrap_or_else(|| &nnue::MODEL);
            let network = network_fit(&targets, Some(initial), epoch - previous);
            network.validate()?;
            linear.network = Some(Arc::new(network));
            previous = epoch;
            let loss = metrics(&validation, Some(&linear)).loss(baseline);
            if loss < best {
                best = loss;
                candidate["selfplay_nnue"] = json!(linear.network.as_deref());
                selected_epochs = epoch;
            }
        }
    }
    let challenger = Models::configured(config, &candidate.to_string())?;
    let before = metrics(&test, None);
    let after = metrics(&test, Some(&challenger));
    candidate["training"] = json!({
        "method": "Rust self-play search and outcomes",
        "generated_games": count, "finished_games": data.games.iter().filter(|g| g.result.is_some()).count(),
        "generated_positions": data.games.iter().map(|g| g.samples.len()).sum::<usize>(),
        "train_positions": train.len(), "validation_positions": validation.len(), "test_positions": test.len(),
        "parent_mae": before.mae, "challenger_mae": after.mae,
        "parent_brier": before.brier, "challenger_brier": after.brier,
        "result_mix": mix, "ridge": penalty, "training_depth": data.depth, "seed": data.seed,
        "trained_linear": options.tuned_weights, "trained_nnue": options.nnue,
        "linear_step": fraction, "nnue_epochs": selected_epochs
    });
    println!("{candidate}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_respects_disabled_terms_and_ignores_missing_results() {
        let board = Board::default().make_move_new("e2e4".parse().unwrap());
        let sample = Sample {
            board,
            active: pieces(&board),
            score: 82.,
            result: None,
            remaining: 1,
            parent: 0.,
        };
        assert_eq!(sample.target(0.5), 82.);
        let options = Evaluation {
            piece_square_tables: false,
            mobility: false,
            tempo: false,
            center_control: true,
            tapered_evaluation: false,
            ..Evaluation::default()
        };
        let x = columns(&[sample], options);
        assert!(x[..N].iter().all(Vec::is_empty));
        assert!(x[N + EXTRA + 4..N + EXTRA + 6].iter().all(Vec::is_empty));
        assert_eq!(x[N + 24], vec![(0, 1.)]);
        assert!(x[N + 26].is_empty());
        assert!(x[SIDE..].iter().all(Vec::is_empty));
    }

    #[test]
    fn network_switch_invalidates_incremental_state() {
        let board = Board::default().make_move_new("e2e4".parse().unwrap());
        let mut network = Network {
            weights: vec![[0; WIDTH]; 384],
            output: [0; WIDTH],
        };
        network.weights[Square::E4.to_index()][0] = SCALE;
        network.output[0] = 25 * SCALE;
        let first = Arc::new(network);
        let second = Arc::new(Network {
            weights: vec![[0; WIDTH]; 384],
            output: first.output,
        });
        assert_eq!(nnue::score(&board, &first), -25);
        assert_eq!(nnue::score(&board, &second), 0);
        assert_eq!(nnue::score(&board, &first), -25);
    }

    #[test]
    fn sparse_training_inputs_match_quantized_inference() {
        let b = parse_board("r3k2r/pp3p2/4b1p1/3N4/2P5/2P5/4BP1P/R3KB2 w Qkq - 0 1").unwrap();
        let net = &nnue::MODEL;
        let mut hidden = [0; WIDTH];
        for (index, sign) in pieces(&b) {
            for (value, weight) in hidden.iter_mut().zip(net.weights[index]) {
                *value += sign as i32 * weight;
            }
        }
        let raw = hidden
            .iter()
            .zip(net.output)
            .map(|(&x, w)| f64::from(x.clamp(-SCALE, SCALE)) * f64::from(w))
            .sum::<f64>();
        let expected = (raw / f64::from(SCALE * SCALE)).round_ties_even() as i32;
        assert_eq!(nnue::score(&b, net), expected);
    }
}
