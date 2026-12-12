"""Play in a terminal or run the engine over UCI."""

import argparse
import sys
from pathlib import Path
from threading import Event, Thread

import chess

from evaluation import breakdown
from features import DEFAULT_CONFIG, LABELS, ORIGINAL, Features
from search import find_best_move


DEFAULT_DEPTH = 3


def parse_position(arguments: list[str]) -> chess.Board:
    if arguments[:1] == ["startpos"]:
        board = chess.Board()
        remaining = arguments[1:]
    elif arguments[:1] == ["fen"] and len(arguments) >= 7:
        board = chess.Board(" ".join(arguments[1:7]))
        remaining = arguments[7:]
        if not board.is_valid():
            raise ValueError("invalid chess position")
    else:
        raise ValueError("expected startpos or a six-field FEN")

    if remaining and remaining[0] != "moves":
        raise ValueError("expected moves after the position")
    for notation in remaining[1:]:
        move = board.parse_uci(notation)
        if not move:
            raise ValueError("null moves are invalid in a position")
        board.push(move)
    return board


def explain(board: chess.Board, options: Features, *, uci: bool = False) -> None:
    scores = breakdown(board, options)
    prefix = "info string " if uci else ""
    for name, score in scores.items():
        print(f"{prefix}{LABELS[name]:22} {score:+5} cp")
    side = "White" if board.turn else "Black"
    print(f"{prefix}Total for {side} to move {sum(scores.values()):+5} cp", flush=True)


def report_best_move(board: chess.Board, depth: int, stop: Event, options: Features = ORIGINAL) -> None:
    move = find_best_move(board, depth, should_stop=stop.is_set, options=options)
    notation = move.uci() if move is not None else "0000"
    print(f"bestmove {notation}", flush=True)


def run_uci(options: Features = ORIGINAL) -> None:
    board = chess.Board()
    stop = Event()
    worker: Thread | None = None

    try:
        for line in sys.stdin:
            tokens = line.split()
            if not tokens:
                continue
            command, *arguments = tokens

            # Let the current search finish reporting before changing its position.
            if worker is not None and command in {
                "stop", "go", "position", "ucinewgame", "quit", "setoption"
            }:
                stop.set()
                worker.join()
                worker = None

            try:
                if command == "uci":
                    print("id name Chess Engine Starter\nid author Project contributors")
                    for name, label in LABELS.items():
                        enabled = str(getattr(options, name)).lower()
                        print(f"option name {label} type check default {enabled}")
                    print("uciok", flush=True)
                elif command == "setoption":
                    options = options.set_option(arguments)
                elif command == "eval":
                    explain(board, options, uci=True)
                elif command == "isready":
                    print("readyok", flush=True)
                elif command == "position":
                    board = parse_position(arguments)
                elif command == "ucinewgame":
                    board = chess.Board()
                elif command == "go":
                    depth = DEFAULT_DEPTH
                    if "depth" in arguments:
                        index = arguments.index("depth") + 1
                        if index == len(arguments):
                            raise ValueError("expected a number after depth")
                        depth = int(arguments[index])
                    if depth < 1:
                        raise ValueError("depth must be at least 1")

                    stop.clear()
                    worker = Thread(target=report_best_move, args=(board, depth, stop, options))
                    worker.start()
                elif command == "quit":
                    return
            except ValueError as error:
                print(f"info string {command}: {error}", flush=True)
    finally:
        if worker is not None:
            stop.set()
            worker.join()


def play_in_terminal(options: Features = ORIGINAL) -> None:
    board = chess.Board()
    print("You play White. Enter a move like e4 or e2e4, eval for scores, or quit.")
    print("Type features to list switches. Try 'off king safety' or 'on nnue'.")

    while not board.is_game_over():
        print(f"\n{board}\n")
        try:
            notation = input("Your move: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if notation.lower() == "quit":
            return
        if notation.lower() == "eval":
            explain(board, options)
            continue
        if notation.lower() == "features":
            for name, label in LABELS.items():
                state = "ON" if getattr(options, name) else "OFF"
                print(f"{label:22} {state}")
            continue
        command, _, name = notation.lower().partition(" ")
        if command in ("on", "off"):
            try:
                options = options.set_option(["name", *name.split(), "value", command])
                print(f"{LABELS['_'.join(name.split())]} is {command}.")
            except ValueError:
                print("Type features for the switch names.")
            continue

        try:
            # python-chess accepts algebraic notation and long coordinate moves.
            move = board.parse_san(notation)
            if not move:
                raise ValueError("enter a legal chess move")
        except ValueError as error:
            print(error)
            continue
        board.push(move)

        reply = find_best_move(board, DEFAULT_DEPTH, options=options)
        if reply is not None:
            print(f"Engine: {board.san(reply)}")
            board.push(reply)

    print(f"\n{board}\nResult: {board.result()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true", help="play as White in the terminal")
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="feature JSON file")
    preset.add_argument("--original", action="store_true", help="use the original Python engine settings")
    args = parser.parse_args()
    try:
        options = ORIGINAL if args.original else Features.load(args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.play:
        play_in_terminal(options)
    else:
        run_uci(options)
