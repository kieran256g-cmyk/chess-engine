use std::time::Duration;

pub fn parse(s: &str) -> Result<u8, String> {
    s.parse::<u8>()
        .ok()
        .filter(|n| (1..=32).contains(n))
        .ok_or_else(|| "depth must be an integer from 1 to 32".into())
}

// Measured on portable-build Linux, no opening book/checkmate solver.
pub const RECOMMENDED: [u8; 6] = [1, 2, 3, 5, 6, 7];

pub fn next(depth: u8) -> Option<u8> {
    RECOMMENDED.into_iter().find(|&n| n > depth)
}

const REFERENCE: [(f64, f64); 7] = [
    (2.46, 7.03),
    (3.22, 7.12),
    (5.70, 10.31),
    (17.13, 30.03),
    (36.07, 61.78),
    (132.44, 240.74),
    (402.11, 966.96),
];

fn time(ms: f64) -> String {
    if ms < 1000. {
        format!("{} ms", ms.ceil())
    } else if ms < 60000. {
        format!("{:.1} s", ms / 1000.)
    } else {
        format!("{:.1} min", ms / 60000.)
    }
}

pub fn expectation(depth: u8, last: Option<Duration>) -> String {
    if let Some(seen) = last {
        return format!(
            "Depth {depth}: last move at this depth took {}. The next position may differ.",
            time(seen.as_secs_f64() * 1000.)
        );
    }
    if let Some(&(median, p90)) = REFERENCE.get(usize::from(depth - 1)) {
        return format!("Depth {depth}: about {} on the reference computer (90% within {}). Time varies by position and computer.",
                       time(median), time(p90));
    }
    if depth <= 10 {
        let factor = f64::from(depth - 7);
        let (median, p90) = REFERENCE[6];
        return format!(
            "Depth {depth}: rough extrapolation {} to {} per move; not measured.",
            time(median * 2.3_f64.powf(factor)),
            time(p90 * 3.5_f64.powf(factor))
        );
    }
    format!("Depth {depth}: no reliable time estimate. Search may take a long time; use a clock limit if needed.")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_depths() {
        for s in ["0", "33", "-1", "a"] {
            assert!(parse(s).is_err());
        }
        assert_eq!(parse("32"), Ok(32));
        assert_eq!(next(3), Some(5));
        assert_eq!(next(7), None);
        assert!(expectation(4, None).contains("90%"));
        assert!(expectation(32, None).contains("no reliable"));
    }
}
