//! Reproduce the eleven named Python evaluation terms from raw FEN labels.
use super::*;

const NAMES: [&str; 11] = [
    "material",
    "center_control",
    "piece_square_tables",
    "bishop_pair",
    "mobility",
    "doubled_pawns",
    "isolated_pawns",
    "passed_pawns",
    "open_file_rooks",
    "knight_outposts",
    "king_safety",
];
type Scores = [f64; NAMES.len()];

#[derive(Deserialize)]
struct Label {
    fen: String,
    cp: f64,
}
#[derive(Deserialize)]
struct Dataset {
    training: Vec<Label>,
    validation: Vec<Label>,
}

struct Row {
    board: Board,
    active: Pieces,
    features: Scores,
    target: f64,
}

fn side(board: &Board, color: Color, middle: i32) -> Scores {
    let ours = *board.color_combined(color);
    let pawns = (*board.pieces(Piece::Pawn) & ours).0;
    let enemy = board.pieces(Piece::Pawn).0 & !ours.0;
    let mut material = 0;
    let mut placement = 0;
    let mut passed = 0.;
    for piece in ALL_PIECES {
        for sq in *board.pieces(piece) & ours {
            let index = sq.to_index() ^ if color == Color::White { 0 } else { 56 };
            let (mg, eg) = placement_values(piece, index as i32);
            placement += mg * middle + eg * (24 - middle);
            material += VALUES[piece.to_index()];
            if piece == Piece::Pawn {
                let file = sq.get_file().to_index();
                let rank = sq.get_rank().to_index();
                let ahead = if color == Color::White {
                    u64::MAX.checked_shl((8 * (rank + 1)) as u32).unwrap_or(0)
                } else {
                    (1_u64 << (8 * rank)) - 1
                };
                let blockers = ((FILE << file) & (pawns | enemy)) | (adjacent(file) & enemy);
                if blockers & ahead == 0 {
                    let bonus = [0., 10., 15., 25., 40., 65., 100., 0.][index / 8];
                    passed += (bonus * f64::from(48 - middle) / 48.).round_ties_even();
                }
            }
        }
    }
    let x = structure(board, color, Evaluation::default());
    let attacks_us = attacks(board, color);
    let attacks_them = attacks(board, !color);
    let pressure = (attacks_them.all & attacks_them.ring).count_ones() as i32;
    let pair = (*board.pieces(Piece::Bishop) & ours).popcnt() >= 2;
    [
        f64::from(material),
        12. * f64::from((attacks_us.all & 0x0000_0018_1800_0000).count_ones()),
        (f64::from(placement) / 24.).round_ties_even(),
        if pair { 30. } else { 0. },
        3. * f64::from(attacks_us.features[4] + attacks_us.features[5]),
        -15. * f64::from(x[1]),
        -12. * f64::from(x[0]),
        passed,
        20. * f64::from(x[6]),
        25. * f64::from(knight_outposts(board, color)),
        (f64::from((12 * x[7] - 10 * pressure) * middle) / 24.).round_ties_even(),
    ]
}

fn rows(labels: &[Label]) -> Result<Vec<Row>, String> {
    if labels.is_empty() {
        return Err("empty training or validation set".into());
    }
    labels
        .iter()
        .map(|label| {
            let board = parse_board(&label.fen)?;
            let middle = phase(&board) as i32;
            let white = side(&board, Color::White, middle);
            let black = side(&board, Color::Black, middle);
            Ok(Row {
                board,
                active: pieces(&board),
                features: std::array::from_fn(|i| white[i] - black[i]),
                target: label.cp,
            })
        })
        .collect()
}

fn predict(row: &Row, weights: &Scores) -> f64 {
    row.features
        .iter()
        .zip(weights)
        .map(|(x, w)| (x * w).round_ties_even())
        .sum()
}

fn robust_fit(train: &[Row]) -> Scores {
    let mut weights = [1.; NAMES.len()];
    for _ in 0..8 {
        let mut columns = vec![Vec::with_capacity(train.len()); NAMES.len()];
        let mut errors = Vec::with_capacity(train.len());
        for (i, row) in train.iter().enumerate() {
            let score = row
                .features
                .iter()
                .zip(weights)
                .map(|(x, w)| x * w)
                .sum::<f64>();
            let scale = (150. / (score - row.target).abs().max(150.)).sqrt();
            for (column, value) in columns.iter_mut().zip(row.features) {
                column.push((i, value * scale));
            }
            errors.push((row.target - row.features.iter().sum::<f64>()) * scale);
        }
        let delta = ridge(&columns, errors, 500_000.);
        weights = std::array::from_fn(|i| (1. + delta[i]).clamp(0.05, 2.5));
    }
    weights.map(|w| (w * 100_000.).round() / 100_000.)
}

pub fn fit_weights() -> Result<(), String> {
    let data: Dataset = read_input()?;
    let train = rows(&data.training)?;
    let validation = rows(&data.validation)?;
    let weights = robust_fit(&train);
    let inputs = train
        .iter()
        .map(|r| (&r.active, r.target - predict(r, &weights)))
        .collect::<Vec<_>>();
    let network = Arc::new(network_fit(&inputs, None, 160));
    network.validate()?;
    let mut errors = [0.; 3];
    for row in &validation {
        let tuned = predict(row, &weights);
        let sign = if row.board.side_to_move() == Color::White {
            1.
        } else {
            -1.
        };
        let correction = sign * f64::from(nnue::score(&row.board, &network));
        for (error, score) in
            errors
                .iter_mut()
                .zip([row.features.iter().sum(), tuned, tuned + correction])
        {
            *error += (row.target - score).abs();
        }
    }
    let named: Value = NAMES
        .iter()
        .zip(weights)
        .map(|(k, w)| (k.to_string(), json!(w)))
        .collect();
    println!(
        "{}",
        json!({
            "weights": named, "network": *network,
            "validation": validation.len(), "mae": errors.map(|e| e / validation.len() as f64),
        })
    );
    Ok(())
}
