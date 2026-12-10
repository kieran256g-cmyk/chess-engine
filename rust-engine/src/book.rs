use chess::{Board, ChessMove, MoveGen};
use serde::Deserialize;
use std::{collections::HashMap, fs, path::Path, str::FromStr};

#[derive(Deserialize)]
struct BookFile {
    version: u8,
    max_plies: u32,
    entries: Vec<Entry>,
}
#[derive(Deserialize)]
struct Entry {
    fen: String,
    #[serde(rename = "move")]
    normal: String,
    sharp_move: Option<String>,
}

pub struct Book {
    rows: HashMap<u64, Vec<(Board, ChessMove, ChessMove)>>,
    max: u32,
}
impl Book {
    pub fn load(path: &Path, cap: u32) -> Result<Self, String> {
        let data = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&data, cap)
    }
    fn parse(data: &str, cap: u32) -> Result<Self, String> {
        let file: BookFile = serde_json::from_str(data).map_err(|e| e.to_string())?;
        if file.version != 1 || file.max_plies == 0 || file.entries.is_empty() {
            return Err("invalid opening book".into());
        }
        let mut rows: HashMap<u64, Vec<(Board, ChessMove, ChessMove)>> = HashMap::new();
        for e in file.entries {
            let b = Board::from_str(&e.fen).map_err(|err| format!("book {}: {err}", e.fen))?;
            let checked = |s: &str| {
                let m = ChessMove::from_str(s).map_err(|e| e.to_string())?;
                if MoveGen::new_legal(&b).any(|x| x == m) {
                    Ok(m)
                } else {
                    Err(format!("illegal book move {s} in {}", e.fen))
                }
            };
            let normal = checked(&e.normal)?;
            let sharp = e
                .sharp_move
                .as_deref()
                .map(checked)
                .transpose()?
                .unwrap_or(normal);
            let candidates = rows.entry(b.get_hash()).or_default();
            // Equivalent FENs can share a key after transposition and normalisation.
            if !candidates.iter().any(|r| r.0 == b) {
                candidates.push((b, normal, sharp));
            }
        }
        Ok(Self {
            rows,
            max: cap.min(file.max_plies),
        })
    }
    pub fn pick(&self, b: &Board, ply: u32, aggressive: bool) -> Option<ChessMove> {
        if ply >= self.max {
            return None;
        }
        self.rows
            .get(&b.get_hash())?
            .iter()
            .find(|r| r.0 == *b)
            .map(|r| if aggressive { r.2 } else { r.1 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn respects_cap_and_style() {
        let fen = Board::default().to_string();
        let j = serde_json::json!({"version":1,"max_plies":24,"entries":[{"fen":fen,"move":"d2d4","sharp_move":"e2e4"}]});
        let b = Book::parse(&j.to_string(), 2).unwrap();
        assert_eq!(
            b.pick(&Board::default(), 0, false).unwrap().to_string(),
            "d2d4"
        );
        assert_eq!(
            b.pick(&Board::default(), 0, true).unwrap().to_string(),
            "e2e4"
        );
        assert!(b.pick(&Board::default(), 2, true).is_none());
        let after = Board::default().make_move_new("a2a4".parse().unwrap());
        assert!(b.pick(&after, 1, true).is_none());
    }
}
