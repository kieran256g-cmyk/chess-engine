mod config;
mod models;
mod search;

use chess::{Board, ChessMove, Color, MoveGen};
use config::Config;
use models::Models;
use search::{Game, Limits, Search};
use std::{
    env,
    io::{self, BufRead, Write},
    path::PathBuf,
    str::FromStr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

fn position(args: &[&str]) -> Result<Game, String> {
    let (b, clock, rem) = match args.first().copied() {
        Some("startpos") => (Board::default(), 0, &args[1..]),
        Some("fen") if args.len() >= 7 => {
            let b = Board::from_str(&args[1..7].join(" ")).map_err(|e| e.to_string())?;
            (
                b,
                args[5].parse().map_err(|_| "invalid halfmove clock")?,
                &args[7..],
            )
        }
        _ => return Err("expected startpos or a six-field FEN".into()),
    };
    let mut g = Game::new(b, clock);
    if !rem.is_empty() {
        if rem[0] != "moves" {
            return Err("expected moves".into());
        }
        for notation in &rem[1..] {
            let mv = ChessMove::from_str(notation).map_err(|e| e.to_string())?;
            if !MoveGen::new_legal(&g.board).any(|m| m == mv) {
                return Err(format!("illegal move: {notation}"));
            }
            g.play(mv);
        }
    }
    Ok(g)
}

fn limits(args: &[&str], c: &Config, side: Color) -> Result<Limits, String> {
    let value = |key| -> Result<Option<u64>, String> {
        args.iter()
            .position(|a| *a == key)
            .map(|i| {
                args.get(i + 1)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| format!("invalid {key}"))
            })
            .transpose()
    };
    let times = if side == Color::White {
        ("wtime", "winc")
    } else {
        ("btime", "binc")
    };
    let move_time = value("movetime")?;
    let left = value(times.0)?;
    let inc = value(times.1)?.unwrap_or(0);
    let mtg = value("movestogo")?.unwrap_or(28).clamp(1, 80);
    let allocated = move_time.or_else(|| {
        left.map(|t| {
            (t / mtg)
                .saturating_add(inc / 2)
                .min(t / 4)
                .saturating_sub(8)
                .max(1)
        })
    });
    let infinite = args.contains(&"infinite");
    let nodes = value("nodes")?;
    let d = value("depth")?.unwrap_or(if infinite || allocated.is_some() || nodes.is_some() {
        32
    } else {
        u64::from(c.depth)
    });
    if !(1..=32).contains(&d) {
        return Err("depth must be 1–32".into());
    }
    Ok(Limits {
        depth: d as u8,
        deadline: allocated
            .map(|ms| Instant::now() + Duration::from_millis(ms.clamp(1, 86_400_000))),
        nodes,
    })
}

fn uci(c: Arc<Config>, models: Arc<Models>) -> io::Result<()> {
    let mut g = Game::new(Board::default(), 0);
    let mut worker: Option<(Arc<AtomicBool>, thread::JoinHandle<()>)> = None;
    let stop = |w: &mut Option<(Arc<AtomicBool>, thread::JoinHandle<()>)>| {
        if let Some((halt, handle)) = w.take() {
            halt.store(true, Ordering::Relaxed);
            let _ = handle.join();
        }
    };
    for line in io::stdin().lock().lines() {
        let line = line?;
        let args: Vec<_> = line.split_whitespace().collect();
        let Some((&command, tail)) = args.split_first() else {
            continue;
        };
        if matches!(command, "position" | "go" | "stop" | "quit" | "ucinewgame") {
            stop(&mut worker);
        }
        match command {
            "uci" => println!("id name Kieran Chess Rust\nid author Kieran Greensmith\nuciok"),
            "isready" => println!("readyok"),
            "eval" => println!("info string static_eval_cp {}", models.evaluate(&g.board)),
            "ucinewgame" => g = Game::new(Board::default(), 0),
            "position" => match position(tail) {
                Ok(p) => g = p,
                Err(e) => println!("info string {e}"),
            },
            "go" => match limits(tail, &c, g.board.side_to_move()) {
                Ok(limits) => {
                    let (config, models, game) = (c.clone(), models.clone(), g.clone());
                    let halt = Arc::new(AtomicBool::new(false));
                    let signal = halt.clone();
                    let t = thread::spawn(move || {
                        let mut s = Search::new(&models, &config, &signal, limits);
                        let best = s.best_move(&game, |d, score, n, m| {
                            let value = if score.abs() >= 29_900 {
                                format!(
                                    "mate {}",
                                    score.signum() * ((30_000 - score.abs() + 1) / 2)
                                )
                            } else {
                                format!("cp {score}")
                            };
                            println!("info depth {d} score {value} nodes {n} pv {m}");
                        });
                        println!("bestmove {}", best.map_or("0000".into(), |m| m.to_string()));
                        let _ = io::stdout().flush();
                    });
                    worker = Some((halt, t));
                }
                Err(e) => println!("info string {e}\nbestmove 0000"),
            },
            "quit" => break,
            _ => {}
        }
        io::stdout().flush()?;
    }
    stop(&mut worker);
    Ok(())
}

fn terminal(c: &Config, models: &Models) -> io::Result<()> {
    let mut g = Game::new(Board::default(), 0);
    let stop = AtomicBool::new(false);
    println!("You play White. Enter e4 or e2e4, or quit.");
    loop {
        println!("{}", g.board);
        if MoveGen::new_legal(&g.board).next().is_none() {
            break;
        }
        print!("Your move: ");
        io::stdout().flush()?;
        let mut s = String::new();
        if io::stdin().read_line(&mut s)? == 0 || s.trim() == "quit" {
            break;
        }
        let m = ChessMove::from_san(&g.board, s.trim()).or_else(|_| ChessMove::from_str(s.trim()));
        match m {
            Ok(m) if MoveGen::new_legal(&g.board).any(|x| x == m) => g.play(m),
            _ => {
                println!("Enter a legal move.");
                continue;
            }
        }
        let limits = Limits {
            depth: c.depth,
            deadline: None,
            nodes: None,
        };
        if let Some(reply) = Search::new(models, c, &stop, limits).best_move(&g, |_, _, _, _| {}) {
            println!("Engine: {reply}");
            g.play(reply);
        } else {
            println!("Game over: {:?}", g.board.status());
            break;
        }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let mut path: Option<PathBuf> = None;
    let mut play = false;
    let mut args = env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--config" => path = Some(args.next().ok_or("expected a config path")?.into()),
            "--play" => play = true,
            "-h" | "--help" => {
                println!("kieran-chess [--config config.json] [--play]");
                return Ok(());
            }
            _ => return Err(format!("unknown argument: {a}")),
        }
    }
    let c = Config::load(path.as_deref())?;
    let m = Models::new(
        c.position_model.as_deref(),
        c.move_model.as_deref(),
        c.learned_ordering,
    )?
    .with_tactics(c.tactical_model.as_deref())?;
    if play {
        terminal(&c, &m)
    } else {
        uci(Arc::new(c), Arc::new(m))
    }
    .map_err(|e| e.to_string())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_fen_clock() {
        assert_eq!(
            position(&["fen", "7k/5Q2/6K1/8/8/8/8/8", "w", "-", "-", "20", "25"])
                .unwrap()
                .halfmove,
            20
        );
    }
    #[test]
    fn rejects_illegal_move() {
        assert!(position(&["startpos", "moves", "e2e5"]).is_err());
    }
    #[test]
    fn position_history() {
        let g = position(&["startpos", "moves", "e2e4", "g8f6"]).unwrap();
        assert_eq!(g.history.len(), 3);
        assert_eq!(g.halfmove, 1);
    }
}
