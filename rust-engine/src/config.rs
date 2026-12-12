use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Evaluation {
    pub material: bool,
    pub center_control: bool,
    pub piece_square_tables: bool,
    pub tapered_evaluation: bool,
    pub endgame_conversion: bool,
    pub bishop_pair: bool,
    pub mobility: bool,
    pub doubled_pawns: bool,
    pub isolated_pawns: bool,
    pub passed_pawns: bool,
    pub supported_pawns: bool,
    pub king_safety: bool,
    pub open_file_rooks: bool,
    pub knight_outposts: bool,
    pub development: bool,
    pub threats: bool,
    pub tempo: bool,
    pub tuned_weights: bool,
    pub nnue: bool,
}

impl Default for Evaluation {
    fn default() -> Self {
        Self {
            material: true,
            center_control: false,
            piece_square_tables: true,
            tapered_evaluation: true,
            endgame_conversion: false,
            bishop_pair: true,
            mobility: true,
            doubled_pawns: true,
            isolated_pawns: true,
            passed_pawns: true,
            supported_pawns: true,
            king_safety: true,
            open_file_rooks: true,
            knight_outposts: false,
            development: true,
            threats: true,
            tempo: true,
            tuned_weights: true,
            nnue: false,
        }
    }
}

#[derive(Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub evaluation: Option<Evaluation>,
    pub iterative_deepening: bool,
    pub quiescence: bool,
    pub check_evasions: bool,
    pub transposition_table: bool,
    pub alpha_beta: bool,
    pub move_ordering: bool,
    pub use_opening_book: bool,
    pub use_value_head: bool,
    pub use_tactical_model: bool,
    pub use_threat_eval: bool,
    pub use_activity_eval: bool,
    pub use_mate_detector: bool,
    pub depth: u8,
    pub qdepth: u8,
    pub learned_ordering: bool,
    pub late_move_reduction: bool,
    pub null_move_pruning: bool,
    pub selective_pruning: bool,
    pub pvs: bool,
    pub deep_ordering: bool,
    pub root_probe: bool,
    pub root_reduction: bool,
    pub mate_distance_pruning: bool,
    pub endgame_mate_scan: bool,
    pub transposition_entries: usize,
    pub score_cache: bool,
    pub compact_score_cache: bool,
    pub position_model: Option<PathBuf>,
    pub move_model: Option<PathBuf>,
    pub tactical_model: Option<PathBuf>,
    pub tactical_verify: bool,
    pub opening_book: Option<PathBuf>,
    pub opening_max_plies: u32,
    pub aggressive: bool,
    pub quiet_threat_verify: u8,
    pub horizon_checks: bool,
    pub horizon_checks_probe_only: bool,
    pub threat_eval: Option<PathBuf>,
    pub activity_eval: Option<PathBuf>,
    pub value_head: Option<PathBuf>,
    pub mate_detector: Option<PathBuf>,
    pub mate_time_ms: u64,
    pub eval_probe_min_drop: i32,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            evaluation: None,
            iterative_deepening: true,
            quiescence: true,
            check_evasions: false,
            transposition_table: true,
            alpha_beta: true,
            move_ordering: true,
            use_opening_book: true,
            use_value_head: true,
            use_tactical_model: true,
            use_threat_eval: true,
            use_activity_eval: true,
            use_mate_detector: true,
            depth: 6,
            qdepth: 5,
            learned_ordering: true,
            late_move_reduction: true,
            null_move_pruning: false,
            selective_pruning: false,
            pvs: false,
            deep_ordering: false,
            root_probe: false,
            root_reduction: false,
            mate_distance_pruning: false,
            endgame_mate_scan: false,
            transposition_entries: 131_072,
            score_cache: false,
            compact_score_cache: false,
            position_model: None,
            move_model: None,
            tactical_model: None,
            tactical_verify: false,
            opening_book: None,
            opening_max_plies: 24,
            aggressive: false,
            quiet_threat_verify: 0,
            horizon_checks: false,
            horizon_checks_probe_only: false,
            threat_eval: None,
            activity_eval: None,
            value_head: None,
            mate_detector: None,
            mate_time_ms: 5000,
            eval_probe_min_drop: 0,
        }
    }
}
impl Config {
    pub fn load(path: Option<&Path>) -> Result<Self, String> {
        let Some(p) = path else {
            return Ok(Self::default());
        };
        let data = fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut c: Self = serde_json::from_str(&data).map_err(|e| e.to_string())?;
        if c.evaluation.is_some_and(|e| !e.tuned_weights && !e.nnue) {
            c.position_model = None;
        }
        if !c.use_opening_book {
            c.opening_book = None;
        }
        if !c.use_value_head {
            c.value_head = None;
        }
        if !c.use_tactical_model || !c.move_ordering {
            c.tactical_model = None;
            c.tactical_verify = false;
            c.quiet_threat_verify = 0;
            c.horizon_checks_probe_only = false;
        }
        if !c.use_threat_eval {
            c.threat_eval = None;
            c.eval_probe_min_drop = 0;
        }
        if !c.use_activity_eval {
            c.activity_eval = None;
        }
        if !c.use_mate_detector {
            c.mate_detector = None;
        }
        if !c.move_ordering {
            c.learned_ordering = false;
            c.aggressive = false;
            c.deep_ordering = false;
        }
        if !c.alpha_beta {
            c.late_move_reduction = false;
            c.null_move_pruning = false;
            c.selective_pruning = false;
            c.root_probe = false;
            c.pvs = false;
        }
        if !(1..=32).contains(&c.depth) || c.qdepth > 16 || c.transposition_entries > 4_194_304 {
            return Err("depth must be 1–32, qdepth 0–16, transposition_entries 0–4194304".into());
        }
        let root = p.parent().unwrap_or_else(|| Path::new("."));
        c.position_model = c.position_model.map(|v| root.join(v));
        c.move_model = c.move_model.map(|v| root.join(v));
        c.tactical_model = c.tactical_model.map(|v| root.join(v));
        c.threat_eval = c.threat_eval.map(|v| root.join(v));
        c.activity_eval = c.activity_eval.map(|v| root.join(v));
        c.value_head = c.value_head.map(|v| root.join(v));
        c.mate_detector = c.mate_detector.map(|v| root.join(v));
        if c.mate_time_ms > 5000 {
            return Err("mate_time_ms must be 0 (unlimited) or 1–5000".into());
        }
        if !(0..=250).contains(&c.eval_probe_min_drop)
            || (c.eval_probe_min_drop > 0 && c.threat_eval.is_none())
        {
            return Err(
                "eval_probe_min_drop must be 0–250 and requires threat_eval when enabled".into(),
            );
        }
        c.opening_book = c.opening_book.map(|v| root.join(v));
        if c.opening_max_plies > 80 {
            return Err("opening_max_plies must be 0–80".into());
        }
        if c.horizon_checks_probe_only && !(c.horizon_checks && c.tactical_verify) {
            return Err(
                "horizon_checks_probe_only requires horizon_checks and tactical_verify".into(),
            );
        }
        if c.quiet_threat_verify > 2 || (c.quiet_threat_verify > 0 && !c.tactical_verify) {
            return Err("quiet_threat_verify must be 0–2 and requires tactical_verify".into());
        }
        if c.tactical_verify && c.tactical_model.is_none() {
            return Err("tactical_verify requires tactical_model".into());
        }
        Ok(c)
    }
}
