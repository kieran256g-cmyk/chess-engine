mod activity_eval;
mod book;
mod config;
mod cpu;
mod depth;
mod mate;
mod models;
mod nnue;
mod search;
mod threat_eval;
mod value_head;

use book::Book;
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
    let (b, clock, start_ply, rem) = match args.first().copied() {
        Some("startpos") => (Board::default(), 0, 0, &args[1..]),
        Some("fen") if args.len() >= 7 => {
            let b = Board::from_str(&args[1..7].join(" ")).map_err(|e| e.to_string())?;
            let full = args[6]
                .parse::<u32>()
                .map_err(|_| "invalid fullmove number")?;
            if full == 0 {
                return Err("fullmove number must be positive".into());
            }
            let ply = (full - 1)
                .saturating_mul(2)
                .saturating_add(u32::from(b.side_to_move() == Color::Black));
            (
                b,
                args[5].parse().map_err(|_| "invalid halfmove clock")?,
                ply,
                &args[7..],
            )
        }
        _ => return Err("expected startpos or a six-field FEN".into()),
    };
    let mut g = Game::new(b, clock);
    g.ply = start_ply;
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

fn limits(args: &[&str], c: &Config, side: Color, selected: Option<u8>) -> Result<Limits, String> {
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
    let d = value("depth")?.unwrap_or(if infinite {
        32
    } else if let Some(depth) = selected {
        u64::from(depth)
    } else if c.iterative_deepening && (allocated.is_some() || nodes.is_some()) {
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

fn mate_depth(args: &[&str]) -> Result<Option<Option<usize>>, String> {
    let Some(i) = args.iter().position(|&x| x == "mate") else {
        return Ok(None);
    };
    let Some(n) = args.get(i + 1) else {
        return Ok(Some(None));
    };
    let plies = n
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .and_then(|n| n.checked_mul(2))
        .map(|n| n - 1)
        .ok_or("expected go mate or go mate <positive number>")?;
    Ok(Some(Some(plies)))
}

fn mate_deadline(c: &Config, external: Option<Instant>) -> Option<Instant> {
    let proof =
        (c.mate_time_ms > 0).then(|| Instant::now() + Duration::from_millis(c.mate_time_ms));
    match (proof, external) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn think(
    mut limits: Limits,
    c: &Config,
    models: &Models,
    detector: Option<&activity_eval::ActivityHead>,
    g: &Game,
    halt: &AtomicBool,
    mut info: impl FnMut(u8, i32, u64, ChessMove),
    mut proof_info: impl FnMut(&mate::Proof),
) -> (Option<ChessMove>, (u64, u64)) {
    let proof_deadline = mate_deadline(c, limits.deadline);
    let suspected = detector.is_some_and(|d| d.suspects_mate(&g.board, g.board.side_to_move()));
    let original_deadline = limits.deadline;
    if suspected {
        // Bank a cheap fallback first. Give the proof the rest of the budget.
        let now = Instant::now();
        let slice = Duration::from_millis(70)
            .min(proof_deadline.map_or(Duration::MAX, |d| d.saturating_duration_since(now) / 4));
        limits.deadline = Some(now + slice);
    } else if detector.is_some() {
        limits.deadline = proof_deadline;
    }
    let mut search = Search::new(models, c, halt, limits);
    let mut found_mate = false;
    let best = search.best_move(g, |d, score, n, m| {
        found_mate = score >= 29_900;
        if detector.is_none() || !found_mate {
            info(d, score, n, m);
        }
    });
    let stats = search.cache_stats();
    if let Some(mv) = best {
        if suspected
            || detector.is_some_and(|d| {
                found_mate || d.suspects_mate(&g.board.make_move_new(mv), g.board.side_to_move())
            })
        {
            if let Some(proof) = mate::Solver::new(g, halt, proof_deadline).solve(g, None) {
                proof_info(&proof);
                return (Some(proof.first), stats);
            }
        }
    }
    // A quickly refuted root suspicion shouldn't cut normal search short.
    if suspected
        && !halt.load(Ordering::Relaxed)
        && proof_deadline.is_none_or(|t| Instant::now() < t)
        && !found_mate
    {
        let remaining = Limits {
            deadline: proof_deadline.or(original_deadline),
            ..limits
        };
        let mut retry = Search::new(models, c, halt, remaining);
        let best = retry.best_move(g, |d, score, n, m| {
            if score < 29_900 {
                info(d, score, n, m);
            }
        });
        return (best, retry.cache_stats());
    }
    (best, stats)
}

fn uci(
    c: Arc<Config>,
    models: Arc<Models>,
    book: Option<&Book>,
    detector: Option<Arc<activity_eval::ActivityHead>>,
    mut selected_depth: Option<u8>,
) -> io::Result<()> {
    let mut g = Game::new(Board::default(), 0);
    let mut worker: Option<(Arc<AtomicBool>, thread::JoinHandle<()>)> = None;
    let mut left_book = false;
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
            "uci" => println!("id name Kieran Chess Rust\nid author Kieran Greensmith\noption name Search Depth type spin default {} min 0 max 32\nuciok", selected_depth.unwrap_or(0)),
            "setoption" if tail.starts_with(&["name", "Search", "Depth", "value"]) => {
                match tail.get(4).copied() {
                    Some("0") => selected_depth = None,
                    Some(s) => match depth::parse(s) {
                        Ok(n) => selected_depth = Some(n),
                        Err(e) => println!("info string {e}; use 0 for automatic"),
                    },
                    None => println!("info string missing search depth"),
                }
            }
            "estimate" => match tail.first().map(|s| depth::parse(s)).transpose() {
                Ok(n) => println!("info string {}", depth::expectation(n.or(selected_depth).unwrap_or(c.depth), None)),
                Err(e) => println!("info string {e}"),
            },
            "isready" => println!("readyok"),
            "eval" => println!("info string static_eval_cp {}", models.evaluate(&g.board)),
            "ucinewgame" => {
                g = Game::new(Board::default(), 0);
                left_book = false;
            }
            "position" => match position(tail) {
                Ok(p) => {
                    if p.ply < g.ply || p.ply == 0 {
                        left_book = false;
                    }
                    g = p;
                }
                Err(e) => println!("info string {e}"),
            },
            "go" => {
                let explicit = match mate_depth(tail) {
                    Ok(mode) => mode,
                    Err(e) => {
                        println!("info string {e}\nbestmove 0000");
                        continue;
                    }
                };
                if explicit.is_some()
                    && tail
                        .iter()
                        .any(|t| matches!(*t, "nodes" | "depth" | "searchmoves"))
                {
                    println!("info string go mate does not support nodes, depth or searchmoves; use go mate N or movetime\nbestmove 0000");
                    continue;
                }
                let ordinary_go = !tail
                    .iter()
                    .any(|arg| matches!(*arg, "nodes" | "depth" | "infinite" | "searchmoves"));
                match limits(tail, &c, g.board.side_to_move(), selected_depth) {
                    Ok(limits) => {
                        if let Some(book) = book.filter(|_| {
                            explicit.is_none()
                                && !left_book
                                && !tail.contains(&"infinite")
                                && !tail.contains(&"searchmoves")
                        }) {
                            if let Some(m) = book.pick(&g.board, g.ply, c.aggressive) {
                                println!("info string opening-book {}\nbestmove {m}", g.ply);
                                io::stdout().flush()?;
                                continue;
                            }
                            left_book = true;
                        }
                        let (config, models, game) = (c.clone(), models.clone(), g.clone());
                        let halt = Arc::new(AtomicBool::new(false));
                        let signal = halt.clone();
                        let detector = ordinary_go.then(|| detector.clone()).flatten();
                        let t = thread::spawn(move || {
                            let started = Instant::now();
                            let report = |proof: &mate::Proof| {
                                println!("info string forced mate proven");
                                println!(
                                    "info depth {} score mate {} nodes {} pv {}",
                                    proof.distance,
                                    proof.distance.div_ceil(2),
                                    proof.nodes,
                                    proof.first
                                );
                            };
                            let (best, (hits, stores)) = if let Some(max_plies) = explicit {
                                let deadline = mate_deadline(&config, limits.deadline);
                                let now = Instant::now();
                                let slice = Duration::from_millis(70).min(
                                    deadline.map_or(Duration::MAX, |d| {
                                        d.saturating_duration_since(now) / 4
                                    }),
                                );
                                let fallback = Search::new(
                                    &models,
                                    &config,
                                    &signal,
                                    Limits {
                                        depth: 2,
                                        deadline: Some(now + slice),
                                        nodes: limits.nodes,
                                    },
                                )
                                .best_move(&game, |_, _, _, _| {});
                                match mate::Solver::new(&game, &signal, deadline)
                                    .solve(&game, max_plies)
                                {
                                    Some(proof) => {
                                        report(&proof);
                                        (Some(proof.first), (0, 0))
                                    }
                                    None => {
                                        println!("info string no forced mate proven");
                                        (fallback, (0, 0))
                                    }
                                }
                            } else {
                                think(
                                    limits,
                                    &config,
                                    &models,
                                    detector.as_deref(),
                                    &game,
                                    &signal,
                                    |d, score, n, m| {
                                        let value = if score.abs() >= 29_900 {
                                            format!(
                                                "mate {}",
                                                score.signum() * ((30_000 - score.abs() + 1) / 2)
                                            )
                                        } else {
                                            format!("cp {score}")
                                        };
                                        let ms = started.elapsed().as_millis();
                                        println!("info depth {d} score {value} nodes {n} time {ms} pv {m}");
                                    },
                                    report,
                                )
                            };
                            if config.score_cache {
                                println!("info string score-cache hits {hits} stores {stores}");
                            }
                            println!("bestmove {}", best.map_or("0000".into(), |m| m.to_string()));
                            let _ = io::stdout().flush();
                        });
                        worker = Some((halt, t));
                    }
                    Err(e) => println!("info string {e}\nbestmove 0000"),
                }
            }
            "quit" => break,
            _ => {}
        }
        io::stdout().flush()?;
    }
    stop(&mut worker);
    Ok(())
}

fn terminal(
    c: &Config,
    models: &Models,
    book: Option<&Book>,
    detector: Option<&activity_eval::ActivityHead>,
) -> io::Result<()> {
    let mut g = Game::new(Board::default(), 0);
    let stop = AtomicBool::new(false);
    let mut left_book = false;
    let mut chosen_depth = c.depth;
    let mut last_times = [None; 32];
    println!(
        "You play White. Enter e4, depth 5 to choose a depth, depths to see tested tiers, or quit."
    );
    println!("{}", depth::expectation(chosen_depth, None));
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
        let parts: Vec<_> = s.split_whitespace().collect();
        if parts.first() == Some(&"depths") {
            println!("Tested depth tiers: 1, 2, 3, 5, 6, 7. Depth 4 is available, but was slightly worse than 3 on the test set.");
            for n in depth::RECOMMENDED {
                println!("{}", depth::expectation(n, last_times[usize::from(n - 1)]));
            }
            continue;
        }
        if parts.first() == Some(&"depth") {
            let requested = if parts.get(1) == Some(&"next") {
                Ok(depth::next(chosen_depth))
            } else {
                parts.get(1).map(|value| depth::parse(value)).transpose()
            };
            if parts.get(1) == Some(&"next") && requested == Ok(None) {
                println!("You're at or above the highest tested tier.");
            }
            match requested {
                Ok(Some(n)) => chosen_depth = n,
                Ok(None) => {}
                Err(e) => {
                    println!("{e}");
                    continue;
                }
            }
            println!(
                "{}",
                depth::expectation(chosen_depth, last_times[usize::from(chosen_depth - 1)])
            );
            continue;
        }
        let m = ChessMove::from_san(&g.board, s.trim()).or_else(|_| ChessMove::from_str(s.trim()));
        match m {
            Ok(m) if MoveGen::new_legal(&g.board).any(|x| x == m) => g.play(m),
            _ => {
                println!("Enter a legal move.");
                continue;
            }
        }
        if let Some(book) = book.filter(|_| !left_book) {
            if let Some(m) = book.pick(&g.board, g.ply, c.aggressive) {
                println!("Engine: {m} (book)");
                g.play(m);
                continue;
            }
            left_book = true;
        }
        let limits = Limits {
            depth: chosen_depth,
            deadline: None,
            nodes: None,
        };
        let started = Instant::now();
        let mut completed = 0;
        let mut proof_found = false;
        let (best, _) = think(
            limits,
            c,
            models,
            detector,
            &g,
            &stop,
            |d, _, _, _| {
                completed = d;
                last_times[usize::from(d - 1)] = Some(started.elapsed());
            },
            |proof| {
                proof_found = true;
                println!("Forced mate in {}.", proof.distance.div_ceil(2));
            },
        );
        if let Some(reply) = best {
            println!(
                "Engine: {reply} (depth {completed}/{chosen_depth}, {:.3} s{})",
                started.elapsed().as_secs_f64(),
                if proof_found { ", mate verified" } else { "" }
            );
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
    let mut selected_depth = None;
    let mut fit_selfplay = false;
    let mut args = env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--config" => path = Some(args.next().ok_or("expected a config path")?.into()),
            "--play" => play = true,
            "--fit-selfplay" => fit_selfplay = true,
            "--fit-weights" => return models::training::fit_weights(),
            "--depth" => {
                selected_depth = Some(depth::parse(
                    &args.next().ok_or("expected a search depth")?,
                )?)
            }
            "-h" | "--help" => {
                println!("kieran-chess [--config config.json] [--depth 1–32] [--play]");
                println!("Training from JSON on stdin: --fit-selfplay --config config.json | --fit-weights");
                return Ok(());
            }
            _ => return Err(format!("unknown argument: {a}")),
        }
    }
    let mut c = Config::load(path.as_deref())?;
    if let Some(n) = selected_depth {
        c.depth = n;
    }
    let position = Models::position_source(&c)?;
    let m = Models::configured(&c, &position)?;
    if fit_selfplay {
        return models::training::fit_selfplay(&c, &m, &position);
    }
    let book = c
        .opening_book
        .as_deref()
        .map(|p| Book::load(p, c.opening_max_plies))
        .transpose()?;
    let detector = c
        .mate_detector
        .as_deref()
        .map(activity_eval::ActivityHead::load)
        .transpose()?;
    if play {
        terminal(&c, &m, book.as_ref(), detector.as_ref())
    } else {
        uci(
            Arc::new(c),
            Arc::new(m),
            book.as_ref(),
            detector.map(Arc::new),
            selected_depth,
        )
    }
    .map_err(|e| e.to_string())
}
fn main() {
    cpu::limit();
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
        assert_eq!(g.ply, 2);
    }
}
