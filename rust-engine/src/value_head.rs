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
}

impl ValueHead {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let head: Self = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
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
            || (!head.rich
                && head
                    .weights
                    .iter()
                    .any(|w| w[13..27].iter().any(|&x| x != 0.)))
        {
            return Err("invalid neural position evaluator weights".into());
        }
        Ok(head)
    }

    pub fn score(&self, raw: [f32; INPUTS]) -> i32 {
        let x = std::array::from_fn::<_, INPUTS, _>(|i| (raw[i] / SCALES[i]).clamp(-4., 4.));
        let mut residual = 0.;
        for ((w, &bias), &out) in self.weights.iter().zip(&self.bias).zip(&self.output) {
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
        (self.gain * residual * 300.).round().clamp(-360., 360.) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flips_signed_features_but_not_game_phase() {
        let w = std::array::from_fn(|i| if i % 2 == 0 { 0.7 } else { -0.35 });
        let head = ValueHead {
            version: 1,
            rich: true,
            weights: vec![w],
            bias: vec![0.4],
            output: vec![1.],
            gain: 1.,
        };
        let mut x = [0.; INPUTS];
        x[0] = 800.;
        x[2] = 0.9;
        x[15] = 2.;
        let flipped = std::array::from_fn(|i| if i == 2 { x[i] } else { -x[i] });
        let value = head.score(x);
        assert_ne!(value, 0);
        assert_eq!(value, -head.score(flipped));
        assert!(value.abs() <= 360);
    }
}
