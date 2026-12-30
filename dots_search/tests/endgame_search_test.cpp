#include "../src/submission/agent.cpp"

#include <stdexcept>

namespace {
constexpr auto first = PlayerSide::FIRST_PLAYER;
constexpr auto second = PlayerSide::SECOND_PLAYER;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int score(const Board& board, PlayerSide side) {
    const auto& scores = board.getScores();
    const auto entry = scores.find(side);
    return entry == scores.end() ? 0 : entry->second;
}

class Oracle {
public:
    explicit Oracle(const Board& root) : edges(root.getValidMoves()), values(size_t{1} << edges.size(), 100) {
        values[0] = 0;
    }

    int afterMove(const Board& board, Move move, PlayerSide side) {
        Board child = board;
        const bool continued = board.requiresContinuation(move);
        child.makeMove(move, side);
        const int captured = score(child, side) - score(board, side);
        require(continued == (captured > 0 && !child.getValidMoves().empty()), "board continuation mismatch");
        return continued ? captured + value(child, side)
                         : captured - value(child, side == first ? second : first);
    }

    int value(const Board& board, PlayerSide side) {
        size_t mask = 0;
        for (size_t index = 0; index < edges.size(); ++index) {
            if (board.isValidMove(edges[index])) mask |= size_t{1} << index;
        }
        int& cached = values[mask];
        if (cached != 100) return cached;
        cached = -100;
        for (const Move& move : board.getValidMoves()) {
            cached = std::max(cached, afterMove(board, move, side));
        }
        return cached;
    }

private:
    vector<Move> edges;
    vector<int> values;
};

PlayerSide applyMove(Board& board, Move move, PlayerSide side) {
    const bool continued = board.requiresContinuation(move);
    board.makeMove(move, side);
    return continued ? side : side == first ? second : first;
}

void check(const Board& board, Oracle& oracle, PlayerSide side, bool useCache) {
    const auto moves = board.getValidMoves();
    EndgameSearch search(board, moves, EndgameSearch::Clock::time_point::max());
    const auto result = search.solve(useCache);
    require(result.has_value(), "nonterminal position did not solve");
    const auto [index, margin] = *result;
    require(margin == oracle.value(board, side), "incorrect exact margin");
    require(oracle.afterMove(board, moves.at(index), side) == margin, "suboptimal move");
}
}

int main() {
    const Board empty(3, 3, 0);
    const auto edges = empty.getValidMoves();
    Oracle oracle(empty);
    for (unsigned drawn = 0; drawn + 1 < (1u << edges.size()); ++drawn) {
        Board board = empty;
        auto side = first;
        for (size_t index = 0; index < edges.size(); ++index) {
            if (drawn & (1u << index)) side = applyMove(board, edges[index], side);
        }
        check(board, oracle, side, true);
        if (board.getValidMoves().size() <= 8) check(board, oracle, side, false);
    }

    std::mt19937 rng(42);
    for (const auto& [rows, cols] : {std::pair{4, 7}, std::pair{8, 6}}) {
        for (int trial = 0; trial < 32; ++trial) {
            Board board(rows, cols, 0);
            auto moves = board.getValidMoves();
            std::shuffle(moves.begin(), moves.end(), rng);
            auto side = first;
            for (size_t index = 10; index < moves.size(); ++index) {
                side = applyMove(board, moves[index], side);
            }
            Oracle rectangularOracle(board);
            check(board, rectangularOracle, side, true);
        }
    }

    EndgameSearch expired(empty, edges, EndgameSearch::Clock::time_point::min());
    require(!expired.solve(), "expired deadline returned a move");
    std::cout << "Passed 4095 exhaustive positions, 64 rectangular positions, and deadline check.\n";
}
