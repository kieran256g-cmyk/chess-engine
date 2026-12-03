"""Play in a terminal or run the engine over UCI."""

import argparse
import sys
from threading import Event, Thread

import chess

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


def report_best_move(board: chess.Board, depth: int, stop: Event) -> None:
    move = find_best_move(board, depth, should_stop=stop.is_set)
    notation = move.uci() if move is not None else "0000"
    print(f"bestmove {notation}", flush=True)


def run_uci() -> None:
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
                "stop", "go", "position", "ucinewgame", "quit"
            }:
                stop.set()
                worker.join()
                worker = None

            try:
                if command == "uci":
                    print("id name Chess Engine Starter\nid author Project contributors\nuciok", flush=True)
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
                    worker = Thread(target=report_best_move, args=(board, depth, stop))
                    worker.start()
                elif command == "quit":
                    return
            except ValueError as error:
                print(f"info string {command}: {error}", flush=True)
    finally:
        if worker is not None:
            stop.set()
            worker.join()


def play_in_terminal() -> None:
    board = chess.Board()
    print("You play White. Enter a move like e4 or e2e4, or type quit.")

    while not board.is_game_over():
        print(f"\n{board}\n")
        try:
            notation = input("Your move: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if notation.lower() == "quit":
            return

        try:
            # python-chess accepts algebraic notation and long coordinate moves.
            move = board.parse_san(notation)
            if not move:
                raise ValueError("enter a legal chess move")
        except ValueError as error:
            print(error)
            continue
        board.push(move)

        reply = find_best_move(board, DEFAULT_DEPTH)
        if reply is not None:
            print(f"Engine: {board.san(reply)}")
            board.push(reply)

    print(f"\n{board}\nResult: {board.result()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true", help="play as White in the terminal")
    if parser.parse_args().play:
        play_in_terminal()
    else:
        run_uci()
