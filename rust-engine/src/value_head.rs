// A small colour-symmetric neural residual on top of the incumbent value.
use serde::Deserialize;
use std::{fs, path::Path};

pub const INPUTS: usize = 32;
pub const SCALES: [f32; INPUTS] = [
    400., 1., 1., 4., 3., 4., 40., 4., 2., 2., 3., 1., 3., 3., 12., 2., 3., 15., 15., 6., 6., 4.,
    4., 4., 2., 1., 6., 4., 3., 3., 2., 1.,
];

#[derive(Deserialize)]
pub struct ValueHead {
    version: u8,
    pub rich: bool,
    weights: Vec<[f32; INPUTS]>,
    bias: Vec<f32>,
    output: Vec<f32>,
    gain: f32,
    #[serde(default)]
    calibration: Option<[f32; 10]>,
    #[serde(default)]
    calibration_gate: Option<f32>,
    #[serde(skip)]
    packed: Vec<Packed>,
}

// Keep four independent neurons adjacent so the compiler can use portable SIMD.
struct Packed {
    weights: [[f32; 4]; INPUTS],
    bias: [f32; 4],
    output: [f32; 4],
}

impl ValueHead {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut head: Self = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if head.version != 1
            || !(1..=24).contains(&head.weights.len())
            || head.weights.len() != head.bias.len()
            || head.weights.len() != head.output.len()
            || !(0.0..=1.0).contains(&head.gain)
            || head
                .weights
                .iter()
                .flatten()
                .chain(&head.bias)
                .chain(&head.output)
                .any(|&w| !w.is_finite() || w.abs() > 30.)
            || head
                .calibration
                .iter()
                .flatten()
                .any(|&w| !w.is_finite() || w.abs() > 350.)
            || head
                .calibration_gate
                .is_some_and(|w| !(100.0..=1000.0).contains(&w))
            || (!head.rich
                && head
                    .weights
                    .iter()
                    .any(|w| w[13..27].iter().any(|&x| x != 0.)))
        {
            return Err("invalid neural position evaluator weights".into());
        }
        head.prepare();
        Ok(head)
    }

    fn prepare(&mut self) {
        self.packed = self
            .weights
            .chunks(4)
            .enumerate()
            .map(|(group, weights)| Packed {
                weights: std::array::from_fn(|i| {
                    std::array::from_fn(|j| weights.get(j).map_or(0., |w| w[i]))
                }),
                bias: std::array::from_fn(|j| self.bias.get(group * 4 + j).copied().unwrap_or(0.)),
                output: std::array::from_fn(|j| {
                    self.output.get(group * 4 + j).copied().unwrap_or(0.)
                }),
            })
            .collect();
    }

    pub fn score(&self, raw: [f32; INPUTS]) -> i32 {
        let x = std::array::from_fn::<_, INPUTS, _>(|i| (raw[i] / SCALES[i]).clamp(-4., 4.));
        let mut residual = 0.;
        for group in &self.packed {
            let w = &group.weights;
            let mut dot = [-0.; 4];
            for i in 3..INPUTS {
                for j in 0..4 {
                    dot[j] += w[i][j] * x[i];
                }
            }
            for j in 0..4 {
                // Preserve the scalar rounding order within each neuron and
                // when accumulating the final residual.
                let fixed = group.bias[j] + w[2][j] * x[2];
                let term = (w[0][j] * x[0] + w[1][j] * x[1]) + dot[j];
                residual +=
                    group.output[j] * ((fixed + term).clamp(0., 3.) - (fixed - term).clamp(0., 3.));
            }
        }
        let neural = (self.gain * residual * 300.).round().clamp(-360., 360.) as i32;
        let Some(w) = self.calibration else {
            return neural;
        };
        let score = raw[0] + neural as f32;
        let phase = ((raw[2] + 1.) * 0.5).clamp(0., 1.);
        let mut end = w[8] * raw[1];
        let mut middle = w[9] * raw[1];
        for (i, (low, high)) in [(0., 100.), (100., 300.), (300., 650.), (650., 1000.)]
            .into_iter()
            .enumerate()
        {
            let segment = score.signum() * ((score.abs() - low) / (high - low)).clamp(0., 1.);
            end += segment * w[i];
            middle += segment * w[i + 4];
        }
        let gate = self.calibration_gate.map_or(1., |cut| {
            let material = x[27..]
                .iter()
                .zip([400., 960., 990., 1000., 900.])
                .map(|(&v, w)| v * w)
                .sum::<f32>()
                .abs();
            ((cut - score.abs()) / (cut * 0.75)).clamp(0., 1.)
                * (1. - material / (cut * 1.6)).clamp(0., 1.)
        });
        neural
            + (gate * ((1. - phase) * end + phase * middle))
                .round()
                .clamp(-160., 160.) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_score(head: &ValueHead, raw: [f32; INPUTS]) -> i32 {
        let x = std::array::from_fn::<_, INPUTS, _>(|i| (raw[i] / SCALES[i]).clamp(-4., 4.));
        let mut residual = 0.;
        for ((w, &bias), &out) in head.weights.iter().zip(&head.bias).zip(&head.output) {
            let fixed = bias + w[2] * x[2];
            let term = w[0] * x[0]
                + w[1] * x[1]
                + w[3..]
                    .iter()
                    .zip(&x[3..])
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>();
            residual += out * ((fixed + term).clamp(0., 3.) - (fixed - term).clamp(0., 3.));
        }
        (head.gain * residual * 300.).round().clamp(-360., 360.) as i32
    }

    #[test]
    fn packed_network_matches_scalar_including_partial_groups() {
        let mut state = 0x840aac61_u32;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (i32::from((state & 65535) as u16) - 32768) as f32 / 32768.
        };
        for width in [1, 3, 4, 7, 15, 16, 24] {
            let mut head = ValueHead {
                version: 1,
                rich: true,
                weights: (0..width)
                    .map(|_| std::array::from_fn(|_| rand() * 0.5))
                    .collect(),
                bias: (0..width).map(|_| rand()).collect(),
                output: (0..width).map(|_| rand() * 0.12).collect(),
                gain: 0.9,
                calibration: None,
                calibration_gate: None,
                packed: Vec::new(),
            };
            head.prepare();
            for _ in 0..2000 {
                let raw = std::array::from_fn(|i| rand() * 5. * SCALES[i]);
                assert_eq!(head.score(raw), scalar_score(&head, raw));
            }
        }
    }

    #[test]
    fn flips_signed_features_but_not_game_phase() {
        let w = std::array::from_fn(|i| if i % 2 == 0 { 0.7 } else { -0.35 });
        let mut head = ValueHead {
            version: 1,
            rich: true,
            weights: vec![w],
            bias: vec![0.4],
            output: vec![1.],
            gain: 1.,
            calibration: Some([8., -4., 7., 10., -3., 15., 25., 31., 7., -6.]),
            calibration_gate: None,
            packed: Vec::new(),
        };
        head.prepare();
        let mut x = [0.; INPUTS];
        x[0] = 800.;
        x[2] = 0.9;
        x[15] = 2.;
        let flipped = std::array::from_fn(|i| if i == 2 { x[i] } else { -x[i] });
        let value = head.score(x);
        assert_ne!(value, 0);
        assert_eq!(value, -head.score(flipped));
        assert!(value.abs() <= 520);
    }
}
