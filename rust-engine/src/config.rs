use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub depth: u8,
    pub qdepth: u8,
    pub learned_ordering: bool,
    pub late_move_reduction: bool,
    pub transposition_entries: usize,
    pub position_model: Option<PathBuf>,
    pub move_model: Option<PathBuf>,
    pub tactical_model: Option<PathBuf>,
    pub tactical_verify: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            depth: 6,
            qdepth: 5,
            learned_ordering: true,
            late_move_reduction: true,
            transposition_entries: 131_072,
            position_model: None,
            move_model: None,
            tactical_model: None,
            tactical_verify: false,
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
        if !(1..=32).contains(&c.depth) || c.qdepth > 16 || c.transposition_entries > 4_194_304 {
            return Err("depth must be 1–32, qdepth 0–16, transposition_entries 0–4194304".into());
        }
        let root = p.parent().unwrap_or_else(|| Path::new("."));
        c.position_model = c.position_model.map(|v| root.join(v));
        c.move_model = c.move_model.map(|v| root.join(v));
        c.tactical_model = c.tactical_model.map(|v| root.join(v));
        if c.tactical_verify && c.tactical_model.is_none() {
            return Err("tactical_verify requires tactical_model".into());
        }
        Ok(c)
    }
}
