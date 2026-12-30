# Dots and Boxes

## Usage

Run from the repo root with Python 3.10+. Building `dots_rollout` requires CMake and a C++23 compiler.

### Web

```sh
python3 -m pip install fastapi uvicorn pydantic
python3 ui.py
```

Open [localhost:8000](http://localhost:8000), pick two players, and start a game. Enter the board size in boxes.

### Backtest

```sh
python3 backtest.py dots_rollout py_rand --rows 6 --cols 6 --games 12 --swap --board none
```

`--rows` and `--cols` count dots, so this runs 12 games on a 5×5 grid of boxes. `--swap` alternates who goes first.

## `dots_rollout` working

Start at `makeMove` in [agent.cpp](dots_rollout/src/submission/agent.cpp).

### 1. Loading the board and setting a deadline

`makeMove` gets `legalMoves` and subtracts `gameTimeUsedMs` from `kGameBudgetMs`. It sets a `deadline` using the smaller of the remaining budget and 850 ms. If there’s only one legal edge, `chooseMove` returns it immediately.

`buildFastState` makes a compact copy of the board called `root`. `drawn` tracks which edges are filled, `sides` counts the drawn sides per box, and `edgeBox` maps each edge to its neighbors. During a simulation, `applyEdge` updates the affected boxes and edge lists. A capture adds to `scores[turn]` and keeps the same player. Otherwise `applyEdge` switches `turn`.

### 2. Checking for chains and loops

`buildLoonyBoard` follows open edges between boxes. It accepts positions where every unclaimed box has two drawn sides and belongs to a chain of at least three boxes or an even loop of at least four. It stores the lengths in `pos.chains` and `pos.loops`.

`loonyChooseComponent` opens the shortest chain if only chains remain. On mixed boards it can use `loonyValue` and `loonyControlledValue` to decide what to open. The player taking a chain can leave two boxes for their opponent, who then has to open the next component. For a loop, the handout is four boxes. Once the solver picks a component, `chooseSimpleLoonyMove` finds an edge that opens it.

### 3. Trying exact search

If the chain and loop solver has no move, `shouldSearchExactly` checks `remainingEdges`. On the 6×6-dot board, it tries exact search with 24 to 36 open edges. With fewer than 24, it requires a capture. `chooseExactMove` checks the time left and budgets at most 200 ms for the search.

`EndgameSearch::solve` starts with a bitmask called `remaining`, with one bit per open edge. To try a move, `search` clears that edge’s bit to get `child`. If the move captures boxes, it adds them to the score and recurses for the same player. Otherwise the turn passes and `search` negates the child score. Alpha-beta pruning skips branches that can’t change the result. Cached bounds save work when another move order reaches the same mask. If the search times out, `solve` returns no move.

### 4. Simulating safe moves

`chooseRolloutMove` calls `collectCandidates` to find edges that won’t add a third side to any box. It saves the board after each candidate edge. If a capture is available, `collectCandidates` returns an empty list and the bot falls back to the heuristic.

`sampleCandidates` copies a candidate’s board into `scratch` before each `playout`. `pickPolicyEdge` looks for captures first, then safe edges. If it has to give boxes away, it favors smaller groups. It can use `doubleCrossEdge` to leave two boxes for the opponent and keep control. If the rest of the board is a clean chain and loop position, `simpleLoonyRootMargin` gives the score difference without playing out those edges.

Each playout adds its score difference to `totalMargin` and increments `samples`. Once the first candidate has 64 samples, `pruneCandidates` starts dropping the lower half each round, keeping at least two candidates. When time runs out, `chooseRolloutMove` picks the edge with the highest `meanMargin()` (`totalMargin / samples`).

### 5. Falling back to the heuristic

`chooseHeuristicMove` calls `findChains` and `rankOpeningMoves`. If there are chains and no safe edges, it calls `chooseHeuristicEndgame`. Otherwise `chooseOpeningMove` takes a capture if one exists, then tries a safe edge, then a sacrifice or the first free edge.

`chooseMove` uses the first legal edge if `board.isValidMove` rejects the pick. `controller.makeMove` draws the edge and returns whether the bot should play again.

## Benchmark

From the 12-game backtest above. Average time per move is the time charged to each bot divided by the number of edges it drew.

| Bot | Moves | Average time per move |
| --- | ---: | ---: |
| `dots_rollout` | 360 | 280.3 ms |
| `py_rand` | 360 | 0.76 ms |
