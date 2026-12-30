#!/usr/bin/env python3
"""Local backtest harness for Dots and Boxes bots.

Runs Python and C++ bots as subprocesses using the UI's launch commands,
board encoding and turn protocol. Prints per-turn scores, board state, timing
and bot logs.

Examples:
    python3 backtest.py py_ag py_rand --rows 6 --cols 6 --seed 1 -v
    python3 backtest.py py_ag py_rand --rows 8 --cols 8 --games 10 --swap
    python3 backtest.py py_ag dotsandboxes --rows 6 --cols 6 --json out.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ui  # noqa: E402
from py_ag.board import Board, GridOwner, PlayerSide  # noqa: E402
from py_ag.move import Move  # noqa: E402


# ---------------------------------------------------------------------------
# Board helpers
# ---------------------------------------------------------------------------


def make_empty_board(rows: int, cols: int) -> Board:
    horizontal = [[0] * (cols - 1) for _ in range(rows)]
    vertical = [[0] * cols for _ in range(rows - 1)]
    owners = [[0] * (cols - 1) for _ in range(rows - 1)]
    return Board(rows, cols, horizontal, vertical, owners)


def _would_complete_square_h(board: Board, r: int, c: int) -> bool:
    def drawn(line: int) -> bool:
        return line != 0

    if r > 0:
        if (
            drawn(board.horizontal_lines[r - 1][c])
            and drawn(board.vertical_lines[r - 1][c])
            and drawn(board.vertical_lines[r - 1][c + 1])
        ):
            return True
    if r < board.rows - 1:
        if (
            drawn(board.horizontal_lines[r + 1][c])
            and drawn(board.vertical_lines[r][c])
            and drawn(board.vertical_lines[r][c + 1])
        ):
            return True
    return False


def _would_complete_square_v(board: Board, r: int, c: int) -> bool:
    def drawn(line: int) -> bool:
        return line != 0

    if c > 0:
        if (
            drawn(board.vertical_lines[r][c - 1])
            and drawn(board.horizontal_lines[r][c - 1])
            and drawn(board.horizontal_lines[r + 1][c - 1])
        ):
            return True
    if c < board.cols - 1:
        if (
            drawn(board.vertical_lines[r][c + 1])
            and drawn(board.horizontal_lines[r][c])
            and drawn(board.horizontal_lines[r + 1][c])
        ):
            return True
    return False


def fill_random_initial_lines(board: Board, fraction: float, rng: random.Random) -> None:
    """Mirror static/index.html's fillRandomLines: pre-draw lines without closing boxes."""
    if fraction <= 0:
        return
    total_lines = board.rows * (board.cols - 1) + (board.rows - 1) * board.cols
    lines_to_fill = int(total_lines * fraction)
    if lines_to_fill <= 0:
        return
    filled = 0
    attempts = 0
    max_attempts = max(lines_to_fill * 100, 100)
    while filled < lines_to_fill and attempts < max_attempts:
        attempts += 1
        if rng.random() < 0.5:
            r = rng.randrange(board.rows)
            c = rng.randrange(board.cols - 1)
            if board.horizontal_lines[r][c] != 0:
                continue
            if _would_complete_square_h(board, r, c):
                continue
            board.horizontal_lines[r][c] = GridOwner.PRE_FILLED.value
        else:
            r = rng.randrange(board.rows - 1)
            c = rng.randrange(board.cols)
            if board.vertical_lines[r][c] != 0:
                continue
            if _would_complete_square_v(board, r, c):
                continue
            board.vertical_lines[r][c] = GridOwner.PRE_FILLED.value
        filled += 1
    board._recompute_metadata()


def board_to_protocol(board: Board) -> str:
    protocol_board = ui.Board(
        rows=board.rows,
        cols=board.cols,
        horizontalLines=board.horizontal_lines,
        verticalLines=board.vertical_lines,
        gridOwner=board.grid_owner,
    )
    protocol_board.normalize_edges()
    return str(protocol_board)


def render_board(board: Board) -> str:
    out: List[str] = []
    for r in range(board.rows):
        row_cells: List[str] = []
        for c in range(board.cols - 1):
            row_cells.append("+")
            row_cells.append("---" if board.horizontal_lines[r][c] != 0 else "   ")
        row_cells.append("+")
        out.append("".join(row_cells))
        if r < board.rows - 1:
            line: List[str] = []
            for c in range(board.cols):
                line.append("|" if board.vertical_lines[r][c] != 0 else " ")
                if c < board.cols - 1:
                    owner = board.grid_owner[r][c]
                    line.append(f" {owner.value if owner != 0 else ' '} ")
            out.append("".join(line))
    return "\n".join(out)


def move_label(move: Move) -> str:
    return f"{move.row} {move.col} {'H' if move.is_horizontal else 'V'}"


def format_ms(value: float) -> str:
    if value >= 1000:
        return f"{value / 1000:.2f}s"
    if value >= 10:
        return f"{value:.1f}ms"
    return f"{value:.2f}ms"


# ---------------------------------------------------------------------------
# Bot adapters
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RawMove:
    move: Move
    decision_ms: Optional[float]
    logs: List[str]


@dataclasses.dataclass
class TurnOutcome:
    raw_moves: List[RawMove]
    elapsed_ms: float
    turn_logs: List[str]
    error: Optional[str] = None


class _LineReader:
    def __init__(self, stream) -> None:
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, args=(stream,), daemon=True)
        self._thread.start()

    def _run(self, stream) -> None:
        try:
            for line in stream:
                self._queue.put(line.rstrip("\r\n"))
        except Exception:  # noqa: BLE001 - pipe closed during shutdown
            pass
        finally:
            self._queue.put(None)

    def readline(self, timeout: float) -> str:
        try:
            line = self._queue.get(timeout=max(timeout, 0.01))
        except queue.Empty as exc:
            raise TimeoutError("timed out waiting for bot output") from exc
        if line is None:
            raise EOFError("bot closed stdout (process exited)")
        return line

    def drain(self) -> List[str]:
        lines: List[str] = []
        while True:
            try:
                line = self._queue.get_nowait()
            except queue.Empty:
                break
            if line is None:
                continue
            lines.append(line.rstrip())
        return lines


class ProtocolBotAdapter:
    def __init__(self, name: str, command: Sequence[str], side: int, cfg: "Config", root: Path) -> None:
        self.name = name
        self.command = command
        self.root = root
        self.side = side
        self.cfg = cfg
        self.proc: Optional[subprocess.Popen] = None
        self._stdout: Optional[_LineReader] = None
        self._stderr: Optional[_LineReader] = None
        self._first_turn = True

    def _read_line(self) -> str:
        assert self._stdout is not None
        return self._stdout.readline(self.cfg.turn_timeout)

    def _write(self, text: str) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        try:
            self.proc.stdin.write(text + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"failed writing to bot stdin: {exc}") from exc

    def _send_moves(self, moves: Sequence[Move]) -> None:
        lines = [str(len(moves))]
        for move in moves:
            lines.append(f"{move.row} {move.col} {1 if move.is_horizontal else 0}")
        self._write("\n".join(lines))

    def start(self) -> None:
        self.proc = subprocess.Popen(
            self.command,
            cwd=self.root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stderr is not None
        self._stdout = _LineReader(self.proc.stdout)
        self._stderr = _LineReader(self.proc.stderr)
        line = self._read_line().strip()
        if line != "!REQ_PLAYER_NUM":
            raise RuntimeError(f"expected !REQ_PLAYER_NUM handshake, got {line!r}")
        self._write(str(self.side))
        line = self._read_line().strip()
        if line != "!REQ_BOARD":
            raise RuntimeError(f"expected !REQ_BOARD handshake, got {line!r}")

    def play_turn(
        self, board: Board, remaining_ms: float, opponent_moves: Sequence[Move]
    ) -> TurnOutcome:
        started_reading_moves = None
        turn_logs: List[str] = []
        raw_moves: List[RawMove] = []
        error: Optional[str] = None
        try:
            if self._first_turn:
                self._write(board_to_protocol(board))
                self._first_turn = False
            else:
                line = self._read_line().strip()
                if line != "!REQ_MOVES":
                    raise RuntimeError(f"expected !REQ_MOVES, got {line!r}")
                self._send_moves(opponent_moves)

            started_reading_moves = time.perf_counter()
            while True:
                line = self._read_line().strip()
                if line == "!SENDING_MOVES":
                    break
                if line == "!REQ_TIME":
                    elapsed_ms = (time.perf_counter() - started_reading_moves) * 1000.0
                    self._write(str(int(remaining_ms - elapsed_ms)))
                    continue
                if line == "!REQ_MOVES":
                    raise RuntimeError("unexpected !REQ_MOVES while waiting for moves")
                raise RuntimeError(f"unexpected protocol line: {line!r}")

            count_line = self._read_line().strip()
            try:
                count = int(count_line)
            except ValueError as exc:
                raise RuntimeError(
                    f"invalid move count from bot: {count_line!r}"
                ) from exc
            undrawn_edges = board.num_horizontal_lines_left + board.num_vertical_lines_left
            if not 0 <= count <= undrawn_edges:
                raise RuntimeError(f"invalid move count from bot: {count}")
            for _ in range(count):
                parts = self._read_line().split()
                if len(parts) != 3:
                    raise RuntimeError(f"invalid move line from bot: {' '.join(parts)!r}")
                try:
                    row, col, horizontal = (int(p) for p in parts)
                except ValueError as exc:
                    raise RuntimeError(
                        f"non-integer move from bot: {' '.join(parts)!r}"
                    ) from exc
                if horizontal not in (0, 1):
                    raise RuntimeError(f"invalid move orientation: {horizontal}")
                raw_moves.append(
                    RawMove(Move(row, col, bool(horizontal)), None, [])
                )
        except BaseException as exc:  # noqa: BLE001 - report protocol/bot failures
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, (TimeoutError, EOFError, RuntimeError)):
                error = str(exc)
        elapsed_ms = 0.0
        if started_reading_moves is not None:
            elapsed_ms = (time.perf_counter() - started_reading_moves) * 1000.0
        if self._stderr is not None:
            turn_logs.extend(self._stderr.drain())
        if error == "timed out waiting for bot output":
            error = f"timed out after {self.cfg.turn_timeout:g}s waiting for a bot protocol line"
        elif error and error.startswith("bot closed stdout"):
            tail = f" (last log: {turn_logs[-1]})" if turn_logs else ""
            error = error + tail
        return TurnOutcome(raw_moves, elapsed_ms, turn_logs, error)

    def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
        self.proc = None


# ---------------------------------------------------------------------------
# Loading bots and building C++ bots
# ---------------------------------------------------------------------------


def detect_bot_kind(root: Path, name: str) -> str:
    bot_dir = root / name
    if bot_dir.parent == root and ui.is_cpp_agent(bot_dir):
        return "cpp"
    if bot_dir.parent == root and ui.is_python_agent(bot_dir):
        return "python"
    raise SystemExit(f"Unknown bot {name!r}: expected an agent directory under {root}")


def list_available_bots(root: Path) -> List[tuple[str, str]]:
    cpp_bots, python_bots = ui.get_all_agents(root)
    bots = {name: "python" for name in python_bots}
    bots.update({name: "cpp" for name in cpp_bots})
    return sorted(bots.items())


def create_adapter(root: Path, name: str, side: int, cfg: "Config") -> ProtocolBotAdapter:
    if detect_bot_kind(root, name) == "cpp":
        command = ui.build_cpp_agent(root / name, rebuild=cfg.rebuild)
    else:
        command = ui.get_python_agent(name)
    return ProtocolBotAdapter(name, command, side, cfg, root)


# ---------------------------------------------------------------------------
# Referee
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class MoveEntry:
    move: Move
    captured: int
    requires_more: bool
    decision_ms: Optional[float]
    logs: List[str]


@dataclasses.dataclass
class TurnRecord:
    turn: int
    player: int
    bot: str
    moves: List[MoveEntry]
    elapsed_ms: float
    turn_logs: List[str]
    remaining_ms_after: Optional[float]
    score_after: tuple[int, int]
    error: Optional[str]
    board_after: Board


@dataclasses.dataclass
class PlayerStats:
    name: str
    side: int
    score: int
    turns: int = 0
    moves: int = 0
    forfeited: bool = False
    total_time_ms: float = 0.0
    max_turn_ms: float = 0.0
    decision_count: int = 0
    total_decision_ms: float = 0.0
    max_decision_ms: float = 0.0
    decisions_available: bool = False


@dataclasses.dataclass
class GameResult:
    game_index: int
    seed: int
    rows: int
    cols: int
    initial_lines: float
    bot_names: tuple[str, str]
    side_bots: tuple[str, str]
    turns: List[TurnRecord]
    final_board: Board
    scores: tuple[int, int]
    winner_side: Optional[int]
    forfeit_side: Optional[int]
    error: Optional[str]
    total_elapsed_ms: float
    over_budget_side: Optional[int]
    player_stats: List[PlayerStats]
    stats_by_name: dict


@dataclasses.dataclass
class Config:
    rows: int
    cols: int
    games: int
    seed: int
    initial_lines: float
    time_limit: float
    turn_timeout: float
    swap: bool
    verbose: bool
    board_mode: str
    rebuild: bool
    json_path: Optional[str]

    @property
    def time_limit_ms(self) -> Optional[float]:
        return None if self.time_limit <= 0 else self.time_limit * 1000.0


def _sum_scores(board: Board) -> tuple[int, int]:
    scores = board.get_scores()
    return (
        int(scores.get(PlayerSide.FIRST_PLAYER, 0)),
        int(scores.get(PlayerSide.SECOND_PLAYER, 0)),
    )


def _format_remaining(remaining_ms: Optional[float]) -> str:
    if remaining_ms is None:
        return "unlimited"
    return f"{remaining_ms / 1000:.2f}s"


def _print_turn(record: TurnRecord, verbose: bool) -> None:
    moves_summary = ", ".join(
        f"{move_label(entry.move)}"
        + (f"(+{entry.captured})" if entry.captured else "")
        + ("" if entry.requires_more else "")
        for entry in record.moves
    )
    captured = sum(entry.captured for entry in record.moves)
    count_label = "move" if len(record.moves) == 1 else "moves"
    print(
        f"T{record.turn:02d} P{record.player} {record.bot:<14} "
        f"{len(record.moves)} {count_label}  cap={captured}  "
        f"turn={format_ms(record.elapsed_ms)}  "
        f"rem={_format_remaining(record.remaining_ms_after)}  "
        f"score={record.score_after[0]}-{record.score_after[1]}  "
        f"moves=[{moves_summary}]"
    )
    if record.error:
        print(f"  ERROR: {record.error}")
    if verbose:
        if record.error is None:
            for index, entry in enumerate(record.moves, start=1):
                timing = (
                    f"decision={format_ms(entry.decision_ms)}"
                    if entry.decision_ms is not None
                    else "decision=included-in-turn"
                )
                print(
                    f"  move {index}: {move_label(entry.move)}  "
                    f"captured={entry.captured}  "
                    f"continue={entry.requires_more}  {timing}"
                )
                for log_line in entry.logs:
                    print(f"    {log_line}")
        for log_line in record.turn_logs:
            print(f"  log: {log_line}")
    if not verbose and record.error:
        for log_line in record.turn_logs:
            print(f"  log: {log_line}")


def play_game(
    root: Path,
    bot1_name: str,
    bot2_name: str,
    cfg: Config,
    game_index: int,
    print_turns: bool,
) -> GameResult:
    seed = cfg.seed + game_index
    rng = random.Random(seed)

    swap = cfg.swap and (game_index % 2 == 1)
    if swap:
        side_bot = {1: bot2_name, 2: bot1_name}
    else:
        side_bot = {1: bot1_name, 2: bot2_name}
    sides_of_bot: dict = {}
    for side, name in side_bot.items():
        sides_of_bot.setdefault(name, []).append(side)

    board = make_empty_board(cfg.rows, cfg.cols)
    fill_random_initial_lines(board, cfg.initial_lines, rng)

    adapters = {}
    setup_error: Optional[str] = None
    for side in (1, 2):
        name = side_bot[side]
        adapter = None
        try:
            adapter = create_adapter(root, name, side, cfg)
            adapter.start()
            adapters[side] = adapter
        except BaseException as exc:  # noqa: BLE001
            if adapter is not None:
                adapter.close()
            setup_error = f"failed to start {name} (P{side}): {exc}"
            break

    if cfg.verbose or print_turns:
        print(
            f"Game {game_index + 1}: {side_bot[1]} (P1) vs {side_bot[2]} (P2) | "
            f"{cfg.rows}x{cfg.cols} dots | initial {cfg.initial_lines:.0%} | seed {seed}"
        )

    turns: List[TurnRecord] = []
    pending_opponent_moves: dict = {1: [], 2: []}
    used_ms = {1: 0.0, 2: 0.0}
    over_budget_side: Optional[int] = None
    forfeit_side: Optional[int] = None
    game_error: Optional[str] = setup_error
    if setup_error:
        for side in (1, 2):
            if side not in adapters:
                forfeit_side = side
                break
        game_error = setup_error

    total_start = time.perf_counter()
    current_player = 1
    turn_number = 0

    if game_error is None:
        while not board.is_completed():
            turn_number += 1
            adapter = adapters[current_player]
            limit = cfg.time_limit_ms
            if limit is None:
                remaining_ms = 1e9
                remaining_after: Optional[float] = None
            else:
                remaining_ms = limit - used_ms[current_player]
                remaining_after = None

            opponent_moves = pending_opponent_moves[current_player]
            pending_opponent_moves[current_player] = []

            outcome = adapter.play_turn(board, remaining_ms, opponent_moves)
            used_ms[current_player] += outcome.elapsed_ms
            if limit is not None:
                remaining_after = limit - used_ms[current_player]
                if remaining_after < 0 and over_budget_side is None:
                    over_budget_side = current_player

            if outcome.error:
                game_error = f"P{current_player} ({adapter.name}): {outcome.error}"
                forfeit_side = current_player
                record = TurnRecord(
                    turn=turn_number,
                    player=current_player,
                    bot=adapter.name,
                    moves=[],
                    elapsed_ms=outcome.elapsed_ms,
                    turn_logs=outcome.turn_logs,
                    remaining_ms_after=remaining_after,
                    score_after=_sum_scores(board),
                    error=outcome.error,
                    board_after=board.clone(),
                )
                turns.append(record)
                if print_turns:
                    _print_turn(record, cfg.verbose)
                    if cfg.board_mode == "every":
                        print(render_board(record.board_after))
                break

            if not outcome.raw_moves:
                game_error = (
                    f"P{current_player} ({adapter.name}): bot sent no moves"
                )
                forfeit_side = current_player
                record = TurnRecord(
                    turn=turn_number,
                    player=current_player,
                    bot=adapter.name,
                    moves=[],
                    elapsed_ms=outcome.elapsed_ms,
                    turn_logs=outcome.turn_logs,
                    remaining_ms_after=remaining_after,
                    score_after=_sum_scores(board),
                    error=outcome.error or "bot sent no moves",
                    board_after=board.clone(),
                )
                turns.append(record)
                if print_turns:
                    _print_turn(record, cfg.verbose)
                    if cfg.board_mode == "every":
                        print(render_board(record.board_after))
                break

            working_board = board.clone()
            entries: List[MoveEntry] = []
            apply_error: Optional[str] = None
            for index, raw in enumerate(outcome.raw_moves):
                move = raw.move
                if working_board.is_completed():
                    apply_error = (
                        f"bot sent extra move after board completion: "
                        f"{move_label(move)}"
                    )
                    break
                if not working_board.is_valid_move(move):
                    apply_error = f"illegal move {move_label(move)}"
                    break
                before_scores = _sum_scores(working_board)
                requires_more = working_board.requires_continuation(move)
                working_board.make_move(move, PlayerSide(current_player))
                after_scores = _sum_scores(working_board)
                captured = sum(after_scores) - sum(before_scores)
                more_in_batch = index + 1 < len(outcome.raw_moves)
                if more_in_batch and not requires_more:
                    apply_error = f"bot sent extra moves after its turn ended at {move_label(move)}"
                    break
                if requires_more and not more_in_batch:
                    apply_error = f"bot ended its batch after a capture that requires another move: {move_label(move)}"
                    break
                entries.append(
                    MoveEntry(
                        move=move,
                        captured=captured,
                        requires_more=requires_more,
                        decision_ms=raw.decision_ms,
                        logs=raw.logs,
                    )
                )
            if apply_error is not None:
                game_error = f"P{current_player} ({adapter.name}): {apply_error}"
                forfeit_side = current_player
                record = TurnRecord(
                    turn=turn_number,
                    player=current_player,
                    bot=adapter.name,
                    moves=[],
                    elapsed_ms=outcome.elapsed_ms,
                    turn_logs=outcome.turn_logs,
                    remaining_ms_after=remaining_after,
                    score_after=_sum_scores(board),
                    error=apply_error,
                    board_after=board.clone(),
                )
                turns.append(record)
                if print_turns:
                    _print_turn(record, cfg.verbose)
                    if cfg.board_mode == "every":
                        print(render_board(record.board_after))
                break

            board = working_board
            record = TurnRecord(
                turn=turn_number,
                player=current_player,
                bot=adapter.name,
                moves=entries,
                elapsed_ms=outcome.elapsed_ms,
                turn_logs=outcome.turn_logs,
                remaining_ms_after=remaining_after,
                score_after=_sum_scores(board),
                error=None,
                board_after=board.clone(),
            )
            turns.append(record)
            if print_turns:
                _print_turn(record, cfg.verbose)
                if cfg.board_mode == "every":
                    print(render_board(record.board_after))

            # queue these moves as the opponent's pending moves
            other = 3 - current_player
            pending_opponent_moves[other].extend(e.move for e in entries)

            if board.is_completed():
                break
            current_player = other
    for adapter in adapters.values():
        try:
            adapter.close()
        except Exception:  # noqa: BLE001
            pass

    total_elapsed_ms = (time.perf_counter() - total_start) * 1000.0
    final_board = board.clone()
    scores = _sum_scores(final_board)

    if forfeit_side is not None:
        winner_side: Optional[int] = 3 - forfeit_side
    elif scores[0] > scores[1]:
        winner_side = 1
    elif scores[1] > scores[0]:
        winner_side = 2
    else:
        winner_side = None

    stats: List[PlayerStats] = []
    for side in (1, 2):
        name = side_bot[side]
        player_stat = PlayerStats(
            name=name,
            side=side,
            score=scores[side - 1],
            forfeited=(forfeit_side == side),
        )
        for record in turns:
            if record.player != side:
                continue
            player_stat.turns += 1
            player_stat.total_time_ms += record.elapsed_ms
            player_stat.max_turn_ms = max(player_stat.max_turn_ms, record.elapsed_ms)
            for entry in record.moves:
                player_stat.moves += 1
                if entry.decision_ms is not None:
                    player_stat.decisions_available = True
                    player_stat.decision_count += 1
                    player_stat.total_decision_ms += entry.decision_ms
                    player_stat.max_decision_ms = max(
                        player_stat.max_decision_ms, entry.decision_ms
                    )
        stats.append(player_stat)

    stats_by_name: dict = {}
    for player_stat in stats:
        stats_by_name.setdefault(player_stat.name, []).append(player_stat)

    return GameResult(
        game_index=game_index,
        seed=seed,
        rows=cfg.rows,
        cols=cfg.cols,
        initial_lines=cfg.initial_lines,
        bot_names=(bot1_name, bot2_name),
        side_bots=(side_bot[1], side_bot[2]),
        turns=turns,
        final_board=final_board,
        scores=scores,
        winner_side=winner_side,
        forfeit_side=forfeit_side,
        error=game_error,
        total_elapsed_ms=total_elapsed_ms,
        over_budget_side=over_budget_side,
        player_stats=stats,
        stats_by_name=stats_by_name,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_game_result(result: GameResult) -> None:
    if result.forfeit_side is not None:
        winner_text = (
            f"forfeit by P{result.forfeit_side} "
            f"({result.side_bots[result.forfeit_side - 1]})"
        )
    elif result.winner_side is None:
        winner_text = "draw"
    else:
        winner_text = (
            f"winner {result.side_bots[result.winner_side - 1]} (P{result.winner_side})"
        )
    print(
        f"Result: P1 {result.side_bots[0]} {result.scores[0]} - "
        f"{result.scores[1]} P2 {result.side_bots[1]} -> {winner_text}"
    )
    if result.error:
        print(f"  Error: {result.error}")
    if result.over_budget_side is not None:
        print(f"  Warning: P{result.over_budget_side} exceeded the time budget")
    for player_stat in result.player_stats:
        decisions = ""
        if player_stat.decisions_available:
            avg_dec = (
                player_stat.total_decision_ms / player_stat.decision_count
                if player_stat.decision_count
                else 0.0
            )
            decisions = (
                f", decisions {player_stat.decision_count} "
                f"(avg {format_ms(avg_dec)}, max {format_ms(player_stat.max_decision_ms)})"
            )
        print(
            f"  {player_stat.name} (P{player_stat.side}): score {player_stat.score}, "
            f"turns {player_stat.turns}, moves {player_stat.moves}, "
            f"time {format_ms(player_stat.total_time_ms)} "
            f"(avg {format_ms(player_stat.total_time_ms / player_stat.moves if player_stat.moves else 0.0)}/move, "
            f"max {format_ms(player_stat.max_turn_ms)}/turn)"
            f"{decisions}"
            + (" [FORFEIT]" if player_stat.forfeited else "")
        )


def print_series_summary(
    results: Sequence[GameResult], bot1_name: str, bot2_name: str
) -> None:
    self_play = bot1_name == bot2_name

    def label_for(player_stat: PlayerStats) -> str:
        if self_play:
            return f"{player_stat.name} (P{player_stat.side})"
        return player_stat.name

    aggregate: dict = {}

    def ensure(label: str) -> dict:
        if label not in aggregate:
            aggregate[label] = {
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "forfeits": 0,
                "scores": [],
                "moves": 0,
                "turns": 0,
                "time_ms": 0.0,
                "max_turn_ms": 0.0,
                "decision_count": 0,
                "decision_ms": 0.0,
                "max_decision_ms": 0.0,
                "decisions_available": False,
            }
        return aggregate[label]

    for result in results:
        for player_stat in result.player_stats:
            agg = ensure(label_for(player_stat))
            agg["scores"].append(player_stat.score)
            agg["moves"] += player_stat.moves
            agg["turns"] += player_stat.turns
            agg["time_ms"] += player_stat.total_time_ms
            agg["max_turn_ms"] = max(agg["max_turn_ms"], player_stat.max_turn_ms)
            if player_stat.decisions_available:
                agg["decisions_available"] = True
                agg["decision_count"] += player_stat.decision_count
                agg["decision_ms"] += player_stat.total_decision_ms
                agg["max_decision_ms"] = max(
                    agg["max_decision_ms"], player_stat.max_decision_ms
                )
            if result.forfeit_side == player_stat.side:
                agg["forfeits"] += 1
                agg["losses"] += 1
            elif result.winner_side == player_stat.side:
                agg["wins"] += 1
            elif result.winner_side is None:
                agg["draws"] += 1
            else:
                agg["losses"] += 1

    print(
        f"=== Series summary: {bot1_name} vs {bot2_name} "
        f"({len(results)} game{'s' if len(results) != 1 else ''}) ==="
    )
    for label, agg in aggregate.items():
        avg_score = sum(agg["scores"]) / len(agg["scores"]) if agg["scores"] else 0.0
        avg_move = agg["time_ms"] / agg["moves"] if agg["moves"] else 0.0
        decision_text = ""
        if agg["decisions_available"] and agg["decision_count"]:
            decision_text = (
                f", decisions {agg['decision_count']} "
                f"(avg {format_ms(agg['decision_ms'] / agg['decision_count'])}, "
                f"max {format_ms(agg['max_decision_ms'])})"
            )
        print(
            f"  {label}: W{agg['wins']} L{agg['losses']} D{agg['draws']} "
            f"(forfeits {agg['forfeits']}) | avg score {avg_score:.2f} | "
            f"moves {agg['moves']} | time {format_ms(agg['time_ms'])} "
            f"(avg {format_ms(avg_move)}/move, max {format_ms(agg['max_turn_ms'])}/turn)"
            f"{decision_text}"
        )


def serialize_game(result: GameResult) -> dict:
    def move_dict(move_entry: MoveEntry) -> dict:
        return {
            "row": move_entry.move.row,
            "col": move_entry.move.col,
            "horizontal": move_entry.move.is_horizontal,
            "captured": move_entry.captured,
            "requires_more": move_entry.requires_more,
            "decision_ms": round(move_entry.decision_ms, 3)
            if move_entry.decision_ms is not None
            else None,
            "logs": move_entry.logs,
        }

    return {
        "game": result.game_index + 1,
        "seed": result.seed,
        "rows": result.rows,
        "cols": result.cols,
        "initial_lines": result.initial_lines,
        "bot1": result.bot_names[0],
        "bot2": result.bot_names[1],
        "p1_bot": result.side_bots[0],
        "p2_bot": result.side_bots[1],
        "turns": [
            {
                "turn": record.turn,
                "player": record.player,
                "bot": record.bot,
                "moves": [move_dict(entry) for entry in record.moves],
                "elapsed_ms": round(record.elapsed_ms, 3),
                "remaining_ms_after": round(record.remaining_ms_after, 3)
                if record.remaining_ms_after is not None
                else None,
                "score_after": list(record.score_after),
                "logs": record.turn_logs,
                "error": record.error,
            }
            for record in result.turns
        ],
        "scores": list(result.scores),
        "winner_side": result.winner_side,
        "forfeit_side": result.forfeit_side,
        "error": result.error,
        "over_budget_side": result.over_budget_side,
        "total_elapsed_ms": round(result.total_elapsed_ms, 3),
        "player_stats": [
            {
                "name": player_stat.name,
                "side": player_stat.side,
                "score": player_stat.score,
                "turns": player_stat.turns,
                "moves": player_stat.moves,
                "forfeited": player_stat.forfeited,
                "total_time_ms": round(player_stat.total_time_ms, 3),
                "max_turn_ms": round(player_stat.max_turn_ms, 3),
                "decision_count": player_stat.decision_count,
                "total_decision_ms": round(player_stat.total_decision_ms, 3),
                "max_decision_ms": round(player_stat.max_decision_ms, 3),
            }
            for player_stat in result.player_stats
        ],
        "final_board_ascii": render_board(result.final_board),
        "final_board": {
            "rows": result.final_board.rows,
            "cols": result.final_board.cols,
            "horizontalLines": result.final_board.horizontal_lines,
            "verticalLines": result.final_board.vertical_lines,
            "gridOwner": [
                [int(owner) for owner in row]
                for row in result.final_board.grid_owner
            ],
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> tuple[argparse.Namespace, Config]:
    parser = argparse.ArgumentParser(
        description="Run local Dots and Boxes bot backtests with score, board and decision logs."
    )
    parser.add_argument(
        "bot1", nargs="?", help="First bot directory (e.g. py_ag, py_rand, cpp_agent)"
    )
    parser.add_argument("bot2", nargs="?", help="Second bot directory")
    parser.add_argument("--rows", type=int, default=6, help="Dots per row (default: 6)")
    parser.add_argument("--cols", type=int, default=6, help="Dots per column (default: 6)")
    parser.add_argument("--games", type=int, default=1, help="Number of games (default: 1)")
    parser.add_argument(
        "--seed", type=int, default=0, help="Base seed for starting boards; game i uses seed+i (default: 0)"
    )
    parser.add_argument(
        "--initial-lines",
        type=float,
        default=0.0,
        help="Fraction of lines pre-drawn without closing boxes, e.g. 0.1 (default: 0)",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=ui.TIME_LIMIT_SECS,
        help="Per-player cumulative time budget in seconds; 0 disables (default: %(default)s)",
    )
    parser.add_argument(
        "--turn-timeout",
        type=float,
        default=ui.TIME_LIMIT_SECS,
        help="Seconds to wait for each bot protocol line (default: %(default)s)",
    )
    parser.add_argument(
        "--swap",
        action="store_true",
        help="Swap bot sides on odd-numbered games",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show every turn and captured bot logs",
    )
    parser.add_argument(
        "--board",
        choices=["final", "every", "none"],
        default="final",
        help="When to print the ASCII board (default: final)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of C++ bots in the UI build cache",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="Write full structured results (including logs) to this JSON file",
    )
    parser.add_argument(
        "--list-bots",
        action="store_true",
        help="List discoverable bot directories and exit",
    )
    args = parser.parse_args(argv)

    cfg = Config(
        rows=args.rows,
        cols=args.cols,
        games=args.games,
        seed=args.seed,
        initial_lines=args.initial_lines,
        time_limit=args.time_limit,
        turn_timeout=args.turn_timeout,
        swap=args.swap,
        verbose=args.verbose,
        board_mode=args.board,
        rebuild=args.rebuild,
        json_path=args.json_path,
    )
    return args, cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    args, cfg = parse_args(argv)

    if args.list_bots:
        for name, kind in list_available_bots(ROOT):
            print(f"{name:<18} {kind}")
        return 0
    if not args.bot1 or not args.bot2:
        raise SystemExit("Provide two bot directories (or use --list-bots)")

    if cfg.rows < 2 or cfg.cols < 2:
        raise SystemExit("Board rows/cols must both be at least 2 (dots)")
    if cfg.games < 1:
        raise SystemExit("--games must be at least 1")
    if cfg.initial_lines < 0 or cfg.initial_lines >= 1:
        raise SystemExit("--initial-lines must be in [0, 1)")
    if cfg.turn_timeout <= 0:
        raise SystemExit("--turn-timeout must be positive")

    # Validate bots up front so batch runs fail fast.
    detect_bot_kind(ROOT, args.bot1)
    detect_bot_kind(ROOT, args.bot2)

    results: List[GameResult] = []
    for game_index in range(cfg.games):
        print_turns = cfg.verbose or cfg.games == 1
        result = play_game(
            ROOT,
            args.bot1,
            args.bot2,
            cfg,
            game_index,
            print_turns=print_turns,
        )
        results.append(result)
        print_game_result(result)
        if cfg.board_mode == "final" or (
            cfg.board_mode == "every" and (not result.turns or not print_turns)
        ):
            print(render_board(result.final_board))
        if cfg.games > 1 and not cfg.verbose:
            print()
        elif cfg.verbose:
            print()

    if cfg.games > 1:
        print_series_summary(results, args.bot1, args.bot2)

    if cfg.json_path:
        payload = {
            "config": {
                "bot1": args.bot1,
                "bot2": args.bot2,
                "rows": cfg.rows,
                "cols": cfg.cols,
                "games": cfg.games,
                "seed": cfg.seed,
                "initial_lines": cfg.initial_lines,
                "time_limit": cfg.time_limit,
                "turn_timeout": cfg.turn_timeout,
                "swap": cfg.swap,
            },
            "games": [serialize_game(result) for result in results],
        }
        Path(cfg.json_path).write_text(json.dumps(payload, indent=2))
        print(f"Wrote JSON results to {cfg.json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
