#include "../src/submission/agent.cpp"

#include <functional>
#include <map>
#include <set>
#include <sstream>

using namespace lab;

static int bruteLoonyValue(const LoonyPosition& pos) {
    static map<pair<vector<int>, vector<int>>, int> memo;
    vector<int> chains = pos.chains;
    vector<int> loops = pos.loops;
    sort(chains.begin(), chains.end());
    sort(loops.begin(), loops.end());
    if (chains.empty() && loops.empty()) return 0;
    const auto key = make_pair(chains, loops);
    auto it = memo.find(key);
    if (it != memo.end()) return it->second;

    auto openValue = [&](LoonyPosition rest, bool chain, int size) {
        const int vH = bruteLoonyValue(rest);
        if (chain) return max(size - vH, size - 4 + vH);
        return max(size - vH, size - 8 + vH);
    };

    int best = 1 << 20;
    for (size_t i = 0; i < chains.size(); ++i) {
        if (i > 0 && chains[i] == chains[i - 1]) continue;
        LoonyPosition rest = pos;
        rest.chains.erase(rest.chains.begin() + static_cast<long>(i));
        best = min(best, openValue(rest, true, chains[i]));
    }
    for (size_t i = 0; i < loops.size(); ++i) {
        if (i > 0 && loops[i] == loops[i - 1]) continue;
        LoonyPosition rest = pos;
        rest.loops.erase(rest.loops.begin() + static_cast<long>(i));
        best = min(best, openValue(rest, false, loops[i]));
    }
    memo[key] = best;
    return best;
}

static void generateMultisets(const vector<int>& options, int maxCount,
                              vector<vector<int>>& out) {
    out.clear();
    vector<int> current;
    function<void(int, int)> rec = [&](int start, int left) {
        out.push_back(current);
        if (left == 0) return;
        for (int i = start; i < static_cast<int>(options.size()); ++i) {
            current.push_back(options[i]);
            rec(i, left - 1);
            current.pop_back();
        }
    };
    rec(0, maxCount);
}

static bool testValueAndChoice() {
    vector<vector<int>> chainSets;
    vector<vector<int>> loopSets;
    generateMultisets({3, 4, 5, 6, 7}, 3, chainSets);
    generateMultisets({4, 6, 8, 10}, 2, loopSets);
    int checked = 0;
    for (const auto& chains : chainSets) {
        for (const auto& loops : loopSets) {
            if (chains.empty() && loops.empty()) continue;
            LoonyPosition pos;
            pos.chains = chains;
            pos.loops = loops;
            const int expected = bruteLoonyValue(pos);
            const int got = loonyValue(pos);
            if (expected != got) {
                cerr << "value mismatch chains=" << chains.size()
                     << " loops=" << loops.size()
                     << " expected=" << expected << " got=" << got << "\n";
                return false;
            }
            const LoonyChoice choice = loonyChooseComponent(pos);
            LoonyPosition rest = pos;
            if (choice.loop) {
                eraseOne(rest.loops, choice.size);
            } else {
                eraseOne(rest.chains, choice.size);
            }
            const int vH = bruteLoonyValue(rest);
            const int moveValue = choice.loop
                ? max(choice.size - vH, choice.size - 8 + vH)
                : max(choice.size - vH, choice.size - 4 + vH);
            const int best = bruteLoonyValue(pos);
            if (moveValue != best) {
                cerr << "choice mismatch loops=" << loops.size()
                     << " chains=" << chains.size()
                     << " moveValue=" << moveValue << " best=" << best << "\n";
                return false;
            }
            ++checked;
        }
    }
    cerr << "checked " << checked << " loony multisets\n";
    return true;
}

static Board makeBoard(int rows, int cols,
                       const vector<array<int, 3>>& drawnEdges) {
    vector<vector<int>> h(rows, vector<int>(cols - 1, 0));
    vector<vector<int>> v(rows - 1, vector<int>(cols, 0));
    vector<vector<GridOwner>> owner(
        rows - 1, vector<GridOwner>(cols - 1, GridOwner::UNSPECIFIED));
    for (const auto& e : drawnEdges) {
        const int r = e[0];
        const int c = e[1];
        if (e[2]) h[r][c] = 1;
        else v[r][c] = 1;
    }
    return Board(rows, cols, h, v, owner);
}

static bool testThreeChains() {
    vector<array<int, 3>> edges;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 3; ++c) edges.push_back({r, c, 1});
    }
    Board board = makeBoard(4, 4, edges);
    FastState state = buildFastState(board, PlayerSide::FIRST_PLAYER);
    const auto loony = buildLoonyBoard(state);
    if (!loony || loony->pos.chains.size() != 3 || !loony->pos.loops.empty()) {
        cerr << "three-chain decomposition failed\n";
        return false;
    }
    for (int c : loony->pos.chains) {
        if (c != 3) return false;
    }
    if (loonyValue(loony->pos) != 1) {
        cerr << "three-chain value expected 1\n";
        return false;
    }
    if (simpleLoonyRootMargin(state) != -1) {
        cerr << "three-chain root margin expected -1\n";
        return false;
    }
    state.turn = 1;
    if (simpleLoonyRootMargin(state) != 1) {
        cerr << "three-chain root margin expected +1 for second player\n";
        return false;
    }
    const auto move = chooseSimpleLoonyMove(state);
    if (!move || !board.isValidMove(*move) || board.isCapturingMove(*move)) {
        cerr << "three-chain move invalid\n";
        return false;
    }
    const auto legal = board.getValidMoves();
    EndgameSearch solver(board, legal, EndgameSearch::Clock::now() + std::chrono::seconds(5));
    const auto exact = solver.solve(false);
    if (!exact || exact->second != -loonyValue(loony->pos)) {
        cerr << "three-chain exact oracle mismatch\n";
        return false;
    }
    return true;
}

static bool testFourLoop() {
    vector<array<int, 3>> edges;
    for (int c = 0; c < 2; ++c) {
        edges.push_back({0, c, 1});
        edges.push_back({2, c, 1});
    }
    for (int r = 0; r < 2; ++r) {
        edges.push_back({r, 0, 0});
        edges.push_back({r, 2, 0});
    }
    Board board = makeBoard(3, 3, edges);
    FastState state = buildFastState(board, PlayerSide::FIRST_PLAYER);
    const auto loony = buildLoonyBoard(state);
    if (!loony || !loony->pos.chains.empty() ||
        loony->pos.loops.size() != 1 || loony->pos.loops[0] != 4) {
        cerr << "four-loop decomposition failed\n";
        return false;
    }
    if (loonyValue(loony->pos) != 4) {
        cerr << "four-loop value expected 4\n";
        return false;
    }
    const auto move = chooseSimpleLoonyMove(state);
    if (!move || !board.isValidMove(*move) || board.isCapturingMove(*move)) {
        cerr << "four-loop move invalid\n";
        return false;
    }
    return true;
}

static bool testFourChains5x5() {
    vector<array<int, 3>> edges;
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 4; ++c) edges.push_back({r, c, 1});
    }
    Board board = makeBoard(5, 5, edges);
    FastState state = buildFastState(board, PlayerSide::FIRST_PLAYER);
    const auto loony = buildLoonyBoard(state);
    if (!loony || loony->pos.chains.size() != 4 || !loony->pos.loops.empty()) {
        cerr << "four-chain decomposition failed\n";
        return false;
    }
    const int expectedMargin = -loonyValue(loony->pos);
    if (expectedMargin != -4) {
        cerr << "four-chain value expected -4, got " << expectedMargin << "\n";
        return false;
    }
    const auto legal = board.getValidMoves();
    EndgameSearch solver(board, legal, EndgameSearch::Clock::now() + std::chrono::seconds(5));
    const auto exact = solver.solve(false);
    if (!exact || exact->second != expectedMargin) {
        cerr << "four-chain exact oracle mismatch: " << (exact ? exact->second : 999) << "\n";
        return false;
    }
    const auto move = chooseSimpleLoonyMove(state);
    if (!move || !board.isValidMove(*move) || board.isCapturingMove(*move)) {
        cerr << "four-chain move invalid\n";
        return false;
    }
    Board next = board;
    next.makeMove(*move, PlayerSide::FIRST_PLAYER);
    const auto nextLegal = next.getValidMoves();
    EndgameSearch nextSolver(next, nextLegal, EndgameSearch::Clock::now() + std::chrono::seconds(5));
    const auto nextExact = nextSolver.solve(false);
    if (!nextExact || -nextExact->second != expectedMargin) {
        cerr << "four-chain chosen move is not optimal\n";
        return false;
    }
    return true;
}

static bool testSixChainsSparse() {
    vector<array<int, 3>> edges;
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 5; ++c) edges.push_back({r, c, 1});
    }
    Board board = makeBoard(6, 6, edges);
    FastState state = buildFastState(board, PlayerSide::FIRST_PLAYER);
    const auto loony = buildLoonyBoard(state);
    if (!loony || loony->pos.chains.size() != 5 || !loony->pos.loops.empty()) {
        cerr << "six-chain decomposition failed\n";
        return false;
    }
    const int expectedMargin = -loonyValue(loony->pos);
    const auto legal = board.getValidMoves();
    if (legal.size() != 30) return false;
    EndgameSearch solver(board, legal, EndgameSearch::Clock::now() + std::chrono::seconds(2));
    const auto exact = solver.solve();
    if (!exact || exact->second != expectedMargin) {
        cerr << "sparse oracle mismatch\n";
        return false;
    }
    return true;
}

int main() {
    bool ok = true;
    ok = testValueAndChoice() && ok;
    ok = testThreeChains() && ok;
    ok = testFourLoop() && ok;
    ok = testFourChains5x5() && ok;
    ok = testSixChainsSparse() && ok;
    if (!ok) return 1;
    cerr << "loony_test passed\n";
    return 0;
}
