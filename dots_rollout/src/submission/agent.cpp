#include "agent.h"
#include "customLogger.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <tuple>
#include <utility>
#include <vector>
#include <chrono>
#include <climits>
#include <bit>
#include <cstdint>

// Cross-platform force inline macro
#ifdef _MSC_VER
#define FORCE_INLINE __forceinline
#else
#define FORCE_INLINE __attribute__((always_inline)) inline
#endif

using namespace std;

static uint64_t matchSeed = 0;

// Internal time limit in addition to the engine's clock.
static constexpr long long kGameBudgetMs = 28500;
static long long gameTimeUsedMs = 0;

// Custom hash for pair<int, int> for unordered_map
struct PairHash {
    size_t operator()(const pair<int, int>& p) const {
        return hash<long long>()((long long)p.first << 32 | p.second);
    }
};

// Global zobrist hashing
struct ZobristTable {
    vector<vector<uint64_t>> h; // horizontal lines
    vector<vector<uint64_t>> v; // vertical lines
    uint64_t side;
};

map<pair<int, int>, ZobristTable> ZOBRIST_TABLES;
uint64_t _CURRENT_ZOBRIST = 0;
uint64_t _CURRENT_ZOBRIST_SIDE = 0;
pair<int, int> _CURRENT_ZOBRIST_SIZE = {0, 0};
uint64_t _CURRENT_ZOBRIST_BOARD = 0; // Board-only key for the chain cache

// Cached completion check
bool _BOARD_IS_COMPLETED = false;

// Global transposition table for memoization
struct TranspositionEntry {
    double scoreDiff;
    Move bestMove;
    int ourAbsoluteScore;
    bool hasMove;
};
unordered_map<uint64_t, TranspositionEntry> _transposition_table;

// Global chain cache
struct ChainsCacheEntry {
    map<int, vector<pair<int, int>>> chains; // Use map for deterministic iteration order
    set<int> twoSidedBoxes;                  // Use set for deterministic iteration order
    vector<int> dsuParent;                   // Store DSU state
    vector<int> dsuRank;
};
unordered_map<uint64_t, ChainsCacheEntry> _chains_cache;

unordered_map<uint64_t, vector<Move>> _validMovesCache;

// Global random number generator for seeded randomness in Phase 1
static mt19937 _phase1_rng;

static size_t _validMovesCacheHits = 0;
static size_t _validMovesCacheMisses = 0;
static size_t _bitContextCacheHits = 0;
static size_t _bitContextCacheMisses = 0;

// Lightweight fixed-size history table (linear probing) to avoid dynamic hashing overhead
static constexpr size_t MOVE_HISTORY_SIZE = 1 << 12; // 4096 entries
static const uint64_t MOVE_HISTORY_EMPTY = 0xFFFFFFFFFFFFFFFFULL;
static uint64_t MOVE_HISTORY_KEYS[MOVE_HISTORY_SIZE];
static int MOVE_HISTORY_VALS[MOVE_HISTORY_SIZE];
static bool MOVE_HISTORY_INITIALIZED = false;

static inline void MOVE_HISTORY_ensure_init() {
    if (!MOVE_HISTORY_INITIALIZED) {
        for (size_t i = 0; i < MOVE_HISTORY_SIZE; ++i)
            MOVE_HISTORY_KEYS[i] = MOVE_HISTORY_EMPTY, MOVE_HISTORY_VALS[i] = 0;
        MOVE_HISTORY_INITIALIZED = true;
    }
}

static inline int histGet(uint64_t key) {
    MOVE_HISTORY_ensure_init();
    size_t mask = MOVE_HISTORY_SIZE - 1;
    size_t idx = (size_t)key & mask;
    while (true) {
        uint64_t k = MOVE_HISTORY_KEYS[idx];
        if (k == MOVE_HISTORY_EMPTY) return 0;
        if (k == key) return MOVE_HISTORY_VALS[idx];
        idx = (idx + 1) & mask;
    }
}

static inline void histInc(uint64_t key) {
    MOVE_HISTORY_ensure_init();
    size_t mask = MOVE_HISTORY_SIZE - 1;
    size_t idx = (size_t)key & mask;
    while (true) {
        uint64_t k = MOVE_HISTORY_KEYS[idx];
        if (k == MOVE_HISTORY_EMPTY) {
            MOVE_HISTORY_KEYS[idx] = key;
            MOVE_HISTORY_VALS[idx] = 1;
            return;
        }
        if (k == key) {
            ++MOVE_HISTORY_VALS[idx];
            return;
        }
        idx = (idx + 1) & mask;
    }
}

static uint64_t encodeMoveKey(const Move& m, int rows, int cols) {
    // pack row (16 bits), col (16 bits), isHorizontal (1 bit), rows (8 bits), cols (8 bits)
    uint64_t k = 0;
    k |= (uint64_t)(m.row & 0xFFFF);
    k |= ((uint64_t)(m.col & 0xFFFF)) << 16;
    k |= ((uint64_t)(m.isHorizontal ? 1 : 0)) << 32;
    k |= ((uint64_t)(rows & 0xFF)) << 40;
    k |= ((uint64_t)(cols & 0xFF)) << 48;
    return k;
}

// Disjoint set union (dsu)
class DSU {
  public:
    vector<int> parent;
    vector<int> rank;

    DSU(int n) : parent(n), rank(n, 0) {
        for (int i = 0; i < n; ++i) {
            parent[i] = i;
        }
    }
    int findConst(int x) const {
        while (parent[x] != x)
            x = parent[x];
        return x;
    }

    int find(int x) {
        if (parent[x] != x) {
            parent[x] = find(parent[x]); // Path compression
        }
        return parent[x];
    }

    void unite(int x, int y) {
        int rootX = find(x);
        int rootY = find(y);
        if (rootX == rootY) return;

        // Union by rank
        if (rank[rootX] < rank[rootY]) {
            parent[rootX] = rootY;
        } else if (rank[rootX] > rank[rootY]) {
            parent[rootY] = rootX;
        } else {
            parent[rootY] = rootX;
            rank[rootX]++;
        }
    }
};

// Bit board context
struct BitBoardContext {
    int rows;
    int cols;
    vector<uint64_t> horizontalMasks;
    vector<uint64_t> verticalMasks;
    vector<vector<int>> boxSideCounts;
};

// Global BitBoardContext cache - declared after struct definition
unordered_map<uint64_t, BitBoardContext> _bitContextCache;

uint64_t rowToMask(const vector<int>& values) {
    uint64_t mask = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i]) {
            mask |= (1ULL << i);
        }
    }
    return mask;
}

BitBoardContext buildBitContext(const Board& board) {
    BitBoardContext ctx;
    ctx.rows = board.rows;
    ctx.cols = board.cols;

    for (const auto& row : board.horizontalLines) {
        ctx.horizontalMasks.push_back(rowToMask(row));
    }
    for (const auto& row : board.verticalLines) {
        ctx.verticalMasks.push_back(rowToMask(row));
    }

    if (board.rows <= 1 || board.cols <= 1) {
        return ctx;
    }

    ctx.boxSideCounts.resize(board.rows - 1);
    for (int r = 0; r < board.rows - 1; ++r) {
        ctx.boxSideCounts[r].resize(board.cols - 1);
        for (int c = 0; c < board.cols - 1; ++c) {
            int count = ((ctx.horizontalMasks[r] >> c) & 1) +
                        ((ctx.horizontalMasks[r + 1] >> c) & 1) +
                        ((ctx.verticalMasks[r] >> c) & 1) + ((ctx.verticalMasks[r] >> (c + 1)) & 1);
            ctx.boxSideCounts[r][c] = count;
        }
    }

    return ctx;
}

// Force inline for hot path
FORCE_INLINE int boxSideCount(const BitBoardContext& ctx, int gridRow, int gridCol) {
    if (gridRow < 0 || gridRow >= (int)ctx.boxSideCounts.size()) return 0;
    if (gridCol < 0 || gridCol >= (int)ctx.boxSideCounts[gridRow].size()) return 0;
    return ctx.boxSideCounts[gridRow][gridCol];
}

// Zobrist hashing
void zobristInit(int rows, int cols) {
    auto key = make_pair(rows, cols);
    if (ZOBRIST_TABLES.find(key) != ZOBRIST_TABLES.end()) {
        return;
    }

    // Use deterministic seed based on board size
    mt19937_64 rnd((rows << 16) ^ cols);

    ZobristTable table;
    table.h.resize(rows);
    for (int r = 0; r < rows; ++r) {
        table.h[r].resize(cols - 1);
        for (int c = 0; c < cols - 1; ++c) {
            table.h[r][c] = rnd();
        }
    }

    table.v.resize(rows - 1);
    for (int r = 0; r < rows - 1; ++r) {
        table.v[r].resize(cols);
        for (int c = 0; c < cols; ++c) {
            table.v[r][c] = rnd();
        }
    }

    table.side = rnd();
    ZOBRIST_TABLES[key] = table;
}

uint64_t computeFullZobrist(const Board& board) {
    int rows = board.rows;
    int cols = board.cols;
    zobristInit(rows, cols);

    auto& table = ZOBRIST_TABLES[make_pair(rows, cols)];
    uint64_t z = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            if (board.horizontalLines[r][c] != 0) {
                z ^= table.h[r][c];
            }
        }
    }

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (board.verticalLines[r][c] != 0) {
                z ^= table.v[r][c];
            }
        }
    }

    return z;
}

uint64_t zobristKey(bool isOurTurn, int myScore, int oppScore) {
    uint64_t key = _CURRENT_ZOBRIST;
    if (isOurTurn) {
        key ^= _CURRENT_ZOBRIST_SIDE;
    }
    key ^= (static_cast<uint64_t>(myScore) << 32) ^ static_cast<uint64_t>(oppScore);
    return key;
}

uint64_t boardHashSimple(const Board& board) {
    // Mimic Python's hash((h_masks, v_masks)) for consistent caching
    // Use a proper hash combination method
    size_t seed = 0;
    hash<uint64_t> hasher;

    // Hash horizontal lines
    for (const auto& row : board.horizontalLines) {
        uint64_t mask = rowToMask(row);
        // Combine hashes using boost-style hash_combine
        seed ^= hasher(mask) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }

    // Hash vertical lines with different seed modifier
    seed ^= 0x123456789abcdef0ULL;
    for (const auto& row : board.verticalLines) {
        uint64_t mask = rowToMask(row);
        seed ^= hasher(mask) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }

    return seed;
}

// Wrapper for board.isCompleted() with global cache
inline bool boardIsCompleted(const Board& board) {
    if (_BOARD_IS_COMPLETED) {
        return true; // Once completed, stays completed
    }
    bool completed = board.isCompleted();
    if (completed) {
        _BOARD_IS_COMPLETED = true;
    }
    return completed;
}

// Check if board has any valid moves without allocating vector
inline bool hasValidMoves(const Board& board) {
    // Check horizontal lines
    for (int r = 0; r < board.rows; ++r) {
        for (int c = 0; c < board.cols - 1; ++c) {
            if (board.horizontalLines[r][c] == 0) {
                return true; // Found a valid move, return immediately
            }
        }
    }
    // Check vertical lines
    for (int r = 0; r < board.rows - 1; ++r) {
        for (int c = 0; c < board.cols; ++c) {
            if (board.verticalLines[r][c] == 0) {
                return true; // Found a valid move, return immediately
            }
        }
    }
    return false; // No valid moves found
}

// Get valid moves with caching
inline vector<Move> getCachedValidMoves(const Board& board) {
    uint64_t key = _CURRENT_ZOBRIST_BOARD;
    auto it = _validMovesCache.find(key);
    if (it != _validMovesCache.end()) {
        _validMovesCacheHits++; // Track cache hits
        return it->second;      // Cache hit
    }
    // Cache miss - compute and store
    _validMovesCacheMisses++; // Track cache misses
    vector<Move> moves = board.getValidMoves();
    _validMovesCache[key] = moves;
    return moves;
}

// Get BitBoardContext with caching
inline BitBoardContext getCachedBitContext(const Board& board) {
    uint64_t key = _CURRENT_ZOBRIST_BOARD;
    auto it = _bitContextCache.find(key);
    if (it != _bitContextCache.end()) {
        _bitContextCacheHits++; // Track cache hits
        return it->second;      // Cache hit
    }
    // Cache miss - compute and store
    _bitContextCacheMisses++; // Track cache misses
    BitBoardContext ctx = buildBitContext(board);
    _bitContextCache[key] = ctx;
    return ctx;
}

// Helper functions
// Deterministic move ordering comparator (row, col, isHorizontal)
static bool moveLess(const Move& a, const Move& b) {
    if (a.row != b.row) return a.row < b.row;
    if (a.col != b.col) return a.col < b.col;
    return static_cast<int>(a.isHorizontal) < static_cast<int>(b.isHorizontal);
}

// Stack-allocated version - returns count, writes to array
inline int adjacentBoxes(const Move& move, int rows, int cols, array<pair<int, int>, 2>& boxes) {
    int count = 0;
    if (move.isHorizontal) {
        if (move.row > 0) boxes[count++] = {move.row - 1, move.col};
        if (move.row < rows - 1) boxes[count++] = {move.row, move.col};
    } else {
        if (move.col > 0) boxes[count++] = {move.row, move.col - 1};
        if (move.col < cols - 1) boxes[count++] = {move.row, move.col};
    }
    return count;
}

// Keep old vector version for compatibility where needed
vector<pair<int, int>> adjacentBoxesVec(const Move& move, int rows, int cols) {
    array<pair<int, int>, 2> boxes;
    int count = adjacentBoxes(move, rows, cols, boxes);
    return vector<pair<int, int>>(boxes.begin(), boxes.begin() + count);
}

int boxId(int gridRow, int gridCol, int cols) { return gridRow * (cols - 1) + gridCol; }

int countBoxSides(const Board& board, int gridRow, int gridCol) {
    int count = 0;
    if (board.horizontalLines[gridRow][gridCol] != 0) count++;
    if (board.horizontalLines[gridRow + 1][gridCol] != 0) count++;
    if (board.verticalLines[gridRow][gridCol] != 0) count++;
    if (board.verticalLines[gridRow][gridCol + 1] != 0) count++;
    return count;
}

// Helper to extract capturing moves from a move list (avoids repeated getValidMoves calls)
inline vector<Move> getCapturingMoves(const Board& board, const vector<Move>& moves) {
    vector<Move> capturing;
    for (const auto& m : moves) {
        if (board.isCapturingMove(m)) capturing.push_back(m);
    }
    return capturing;
}

// Chain detection
struct ChainInfo {
    map<int, vector<pair<int, int>>> chains; // Use map for deterministic iteration order
    DSU dsu;
    set<int> twoSidedBoxes; // Use set for deterministic iteration order

    ChainInfo(int n) : dsu(n) {}
};

ChainInfo findChains(const Board& board, const BitBoardContext& bitCtx, bool useCache = true) {
    // Check cache first
    uint64_t boardHash = 0;
    if (useCache) {
        boardHash = _CURRENT_ZOBRIST_BOARD;
        auto it = _chains_cache.find(boardHash);
        if (it != _chains_cache.end()) {
            int numBoxes = (board.rows - 1) * (board.cols - 1);
            ChainInfo info(numBoxes);
            info.chains = it->second.chains;
            info.twoSidedBoxes = it->second.twoSidedBoxes;
            // Restore DSU state directly - O(N) instead of O(N²)
            info.dsu.parent = it->second.dsuParent;
            info.dsu.rank = it->second.dsuRank;
            return info;
        }
    }

    int numBoxes = (board.rows - 1) * (board.cols - 1);
    if (numBoxes <= 0) numBoxes = 1;

    ChainInfo info(numBoxes);

    // Find all 2-sided boxes
    for (int gridRow = 0; gridRow < board.rows - 1; ++gridRow) {
        for (int gridCol = 0; gridCol < board.cols - 1; ++gridCol) {
            if (boxSideCount(bitCtx, gridRow, gridCol) == 2) {
                int idx = boxId(gridRow, gridCol, board.cols);
                info.twoSidedBoxes.insert(idx);
            }
        }
    }

    // Connect adjacent 2-sided boxes
    for (int gridRow = 0; gridRow < board.rows - 1; ++gridRow) {
        for (int gridCol = 0; gridCol < board.cols - 1; ++gridCol) {
            int currentId = boxId(gridRow, gridCol, board.cols);
            if (info.twoSidedBoxes.find(currentId) == info.twoSidedBoxes.end()) continue;

            // Check right neighbor
            if (gridCol + 1 < board.cols - 1) {
                int neighborId = boxId(gridRow, gridCol + 1, board.cols);
                if (info.twoSidedBoxes.find(neighborId) != info.twoSidedBoxes.end() &&
                    ((bitCtx.verticalMasks[gridRow] >> (gridCol + 1)) & 1) == 0) {
                    info.dsu.unite(currentId, neighborId);
                }
            }

            // Check bottom neighbor
            if (gridRow + 1 < board.rows - 1) {
                int neighborId = boxId(gridRow + 1, gridCol, board.cols);
                if (info.twoSidedBoxes.find(neighborId) != info.twoSidedBoxes.end() &&
                    ((bitCtx.horizontalMasks[gridRow + 1] >> gridCol) & 1) == 0) {
                    info.dsu.unite(currentId, neighborId);
                }
            }
        }
    }

    // Group boxes by their chain root
    for (int boxIdx : info.twoSidedBoxes) {
        int root = info.dsu.find(boxIdx);
        int row = boxIdx / (board.cols - 1);
        int col = boxIdx % (board.cols - 1);
        info.chains[root].push_back({row, col});
    }

    // Store in cache with DSU state
    if (useCache && boardHash != 0) {
        ChainsCacheEntry entry;
        entry.chains = info.chains;
        entry.twoSidedBoxes = info.twoSidedBoxes;
        entry.dsuParent = info.dsu.parent;
        entry.dsuRank = info.dsu.rank;
        _chains_cache[boardHash] = entry;
    }

    return info;
}

// Undo info for incremental moves
struct UndoInfo {
    Move move;
    PlayerSide side;
    vector<tuple<int, int, GridOwner>> captured; // (row, col, previous_owner)
    map<PlayerSide, int> prevScores;
    int prevNumEmptyGrids;
    int prevNumHorizontalLinesLeft;
    int prevNumVerticalLinesLeft;
    bool requiresMore;
};

vector<pair<int, int>> getCapturingGrids(const Board& board, const Move& move) {
    vector<pair<int, int>> grids;
    auto boxes = adjacentBoxesVec(move, board.rows, board.cols);

    for (auto [gridRow, gridCol] : boxes) {
        int sidesCount = countBoxSides(board, gridRow, gridCol);
        if (sidesCount == 3) {
            grids.push_back({gridRow, gridCol});
        }
    }
    return grids;
}

UndoInfo makeMoveInc(Board& board, const Move& move, PlayerSide side) {
    UndoInfo undo;
    undo.move = move;
    undo.side = side;
    undo.prevScores = board.scores;
    undo.prevNumEmptyGrids = board.numEmptyGrids;
    undo.prevNumHorizontalLinesLeft = board.numHorizontalLinesLeft;
    undo.prevNumVerticalLinesLeft = board.numVerticalLinesLeft;

    auto capturingGrids = getCapturingGrids(board, move);
    bool isCompleting = board.isCompletingMove(move);

    for (auto [gridRow, gridCol] : capturingGrids) {
        GridOwner previousOwner = board.gridOwner[gridRow][gridCol];
        undo.captured.push_back({gridRow, gridCol, previousOwner});

        if (previousOwner == GridOwner::UNSPECIFIED) {
            board.numEmptyGrids--;
        } else if (previousOwner == GridOwner::FIRST_PLAYER ||
                   previousOwner == GridOwner::SECOND_PLAYER) {
            PlayerSide prevSide = static_cast<PlayerSide>(static_cast<int>(previousOwner));
            board.scores[prevSide]--;
        }

        board.gridOwner[gridRow][gridCol] = static_cast<GridOwner>(static_cast<int>(side));
        board.scores[side]++;
    }

    if (move.isHorizontal) {
        board.horizontalLines[move.row][move.col] = 1;
        board.numHorizontalLinesLeft--;
    } else {
        board.verticalLines[move.row][move.col] = 1;
        board.numVerticalLinesLeft--;
    }

    // Invalidate isCompleted cache when last line is placed
    if (board.numHorizontalLinesLeft == 0 && board.numVerticalLinesLeft == 0) {
        _BOARD_IS_COMPLETED = true;
    }

    undo.requiresMore = !capturingGrids.empty() && !isCompleting;

    // Update Zobrist hash
    int rows = board.rows;
    int cols = board.cols;
    zobristInit(rows, cols);
    auto& tbl = ZOBRIST_TABLES[make_pair(rows, cols)];

    if (move.isHorizontal) {
        _CURRENT_ZOBRIST ^= tbl.h[move.row][move.col];
        _CURRENT_ZOBRIST_BOARD ^= tbl.h[move.row][move.col]; // Update board-only hash
    } else {
        _CURRENT_ZOBRIST ^= tbl.v[move.row][move.col];
        _CURRENT_ZOBRIST_BOARD ^= tbl.v[move.row][move.col]; // Update board-only hash
    }
    _CURRENT_ZOBRIST ^= tbl.side;
    _CURRENT_ZOBRIST_SIDE = tbl.side;
    _CURRENT_ZOBRIST_SIZE = make_pair(rows, cols);

    return undo;
}

void unmakeMoveInc(Board& board, const UndoInfo& undo) {
    // Revert Zobrist hash
    int rows = board.rows;
    int cols = board.cols;
    auto it = ZOBRIST_TABLES.find(make_pair(rows, cols));
    if (it != ZOBRIST_TABLES.end()) {
        auto& tbl = it->second;
        if (undo.move.isHorizontal) {
            _CURRENT_ZOBRIST ^= tbl.h[undo.move.row][undo.move.col];
            _CURRENT_ZOBRIST_BOARD ^= tbl.h[undo.move.row][undo.move.col]; // Revert board-only hash
        } else {
            _CURRENT_ZOBRIST ^= tbl.v[undo.move.row][undo.move.col];
            _CURRENT_ZOBRIST_BOARD ^= tbl.v[undo.move.row][undo.move.col]; // Revert board-only hash
        }
        _CURRENT_ZOBRIST ^= tbl.side;
        _CURRENT_ZOBRIST_SIDE = tbl.side;
        _CURRENT_ZOBRIST_SIZE = make_pair(rows, cols);
    }

    if (undo.move.isHorizontal) {
        board.horizontalLines[undo.move.row][undo.move.col] = 0;
        board.numHorizontalLinesLeft = undo.prevNumHorizontalLinesLeft;
    } else {
        board.verticalLines[undo.move.row][undo.move.col] = 0;
        board.numVerticalLinesLeft = undo.prevNumVerticalLinesLeft;
    }

    for (auto [gridRow, gridCol, prevOwner] : undo.captured) {
        board.gridOwner[gridRow][gridCol] = prevOwner;
    }
    board.scores = undo.prevScores;
    board.numEmptyGrids = undo.prevNumEmptyGrids;
}

// Nim-sum calculation
int calculateNimSum(const map<int, vector<pair<int, int>>>& chains) {
    int nimSum = 0;
    for (const auto& [root, boxes] : chains) {
        nimSum ^= boxes.size();
    }
    return nimSum;
}

// Chain size lookup
// Optimized: Use unordered_map for O(1) lookup instead of O(log n) map
unordered_map<pair<int, int>, int, PairHash>
buildChainLookup(const map<int, vector<pair<int, int>>>& chains) {
    unordered_map<pair<int, int>, int, PairHash> lookup;
    // Pre-calculate total size to reserve
    size_t totalBoxes = 0;
    for (const auto& [root, boxes] : chains) {
        totalBoxes += boxes.size();
    }
    lookup.reserve(totalBoxes); // Pre-allocate to avoid rehashing

    for (const auto& [root, boxes] : chains) {
        int chainSize = boxes.size(); // Cache size to avoid repeated .size() calls
        for (const auto& box : boxes) {
            lookup[box] = chainSize;
        }
    }
    return lookup;
}

// Static/thread-local cache for chain lookup to avoid rebuilding it repeatedly
static unordered_map<pair<int, int>, int, PairHash> _cached_chain_lookup;
static const map<int, vector<pair<int, int>>>* _cached_chains_ptr = nullptr;

int getChainSizeIfOpened(const Board& board, const Move& move,
                         const map<int, vector<pair<int, int>>>& chains,
                         const BitBoardContext* bitCtx = nullptr) {
    BitBoardContext ctx = bitCtx ? *bitCtx : buildBitContext(board);

    // Use stack-allocated array instead of vector for small, fixed-size data
    array<pair<int, int>, 2> boxes;
    int boxCount = adjacentBoxes(move, ctx.rows, ctx.cols, boxes);

    int openedCount = 0;
    array<pair<int, int>, 2> openedBoxes;
    for (int i = 0; i < boxCount; ++i) {
        auto box = boxes[i];
        if (boxSideCount(ctx, box.first, box.second) == 2) {
            openedBoxes[openedCount++] = box;
        }
    }

    if (openedCount == 0) return 1;

    // Cache chain lookup to avoid rebuilding it on every call
    if (_cached_chains_ptr != &chains) {
        _cached_chain_lookup = buildChainLookup(chains);
        _cached_chains_ptr = &chains;
    }

    int maxChainSize = 1;
    for (int i = 0; i < openedCount; ++i) {
        auto box = openedBoxes[i];
        auto it = _cached_chain_lookup.find(box);
        if (it != _cached_chain_lookup.end()) {
            maxChainSize = max(maxChainSize, it->second);
        }
    }
    return maxChainSize;
}

bool isSafeMove(const Board& board, const Move& move, const BitBoardContext* bitCtx = nullptr) {
    BitBoardContext ctx = bitCtx ? *bitCtx : buildBitContext(board);
    array<pair<int, int>, 2> boxes;
    int count = adjacentBoxes(move, ctx.rows, ctx.cols, boxes);
    for (int i = 0; i < count; ++i) {
        auto [gridRow, gridCol] = boxes[i];
        if (boxSideCount(ctx, gridRow, gridCol) == 2) {
            return false;
        }
    }
    return true;
}

// Chain end detection
// Check if a chain of exactly 2 two-sided boxes has the structure: 3-sided, 2-sided, 2-sided,
// 3-sided NOTE: findChains only includes 2-sided boxes, so a 4-box pattern will show as 2 boxes in
// the chain Returns the move that is the shared edge between the two 2-sided boxes
struct ChainEndInfo {
    bool isValid;
    Move doubleCrossMove; // The move between the two 2-sided middle boxes
};

// NEW: Check if the last captured boxes include a connected 4-chain in 3-2-2-3 configuration
// This is called AFTER greedy capture to detect the pattern dynamically
struct FourChainDoubleCrossInfo {
    bool isValid;
    Move doubleCrossMove;
    int undoCount;   // Number of capture moves to undo
    int boxesToUndo; // Total boxes we give back when undoing
};

FourChainDoubleCrossInfo checkLast4CapturesFor323Pattern(const Board& currentBoard,
                                                         const vector<UndoInfo>& greedyUndos) {
    FourChainDoubleCrossInfo info{false, Move{-1, -1, true}, 0, 0};

    if (greedyUndos.empty()) {
        Log("[4-Chain Dynamic] No captures to analyze");
        return info;
    }

    // Gather total boxes captured in this greedy sequence
    int totalBoxesCaptured = 0;
    for (const auto& undo : greedyUndos)
        totalBoxesCaptured += (int)undo.captured.size();
    if (totalBoxesCaptured < 4) {
        Log("[4-Chain Dynamic] Only " + to_string(totalBoxesCaptured) +
            " boxes captured, need >= 4");
        return info;
    }

    struct CapturedBox {
        int row;
        int col;
    };

    // Collect the last boxes captured (latest first) until we have at least 4 unique boxes
    vector<CapturedBox> recentBoxes;
    unordered_set<long long> seen;

    auto encodeBox = [](int r, int c) -> long long {
        return (static_cast<long long>(r) << 32) ^ static_cast<unsigned long long>(c & 0xFFFFFFFF);
    };

    int boxesCollected = 0;
    int undoMovesNeeded = 0;
    int boxesToUndo = 0;

    for (int idx = (int)greedyUndos.size() - 1; idx >= 0 && boxesCollected < 4; --idx) {
        const UndoInfo& undo = greedyUndos[idx];
        undoMovesNeeded++;
        boxesToUndo += (int)undo.captured.size();

        for (auto it = undo.captured.rbegin(); it != undo.captured.rend() && boxesCollected < 4;
             ++it) {
            const auto& [gridRow, gridCol, prevOwner] = *it;
            long long key = encodeBox(gridRow, gridCol);
            if (!seen.count(key)) {
                recentBoxes.push_back({gridRow, gridCol});
                seen.insert(key);
                boxesCollected++;
            }
        }
    }

    if (boxesCollected < 4) {
        Log("[4-Chain Dynamic] Could not gather 4 unique boxes, got " + to_string(boxesCollected));
        return info;
    }

    if ((int)recentBoxes.size() > 4) recentBoxes.resize(4);

    info.undoCount = undoMovesNeeded;
    info.boxesToUndo = boxesToUndo;

    Log("[4-Chain Dynamic] Undo moves needed: " + to_string(undoMovesNeeded) +
        ", boxes to undo: " + to_string(boxesToUndo));

    // Build a temporary board state prior to these captures
    Board tempBoard = currentBoard;
    int undoneBoxes = 0;
    for (int i = 0; i < undoMovesNeeded; ++i) {
        int undoIndex = (int)greedyUndos.size() - 1 - i;
        unmakeMoveInc(tempBoard, greedyUndos[undoIndex]);
        undoneBoxes += (int)greedyUndos[undoIndex].captured.size();
    }

    if (undoneBoxes < 4) {
        Log("[4-Chain Dynamic] Unexpected: only " + to_string(undoneBoxes) + " boxes undone");
        return info;
    }

    BitBoardContext tempCtx = buildBitContext(tempBoard);

    auto boxSides = [&](const CapturedBox& b) { return boxSideCount(tempCtx, b.row, b.col); };

    // Classify boxes by side count
    vector<CapturedBox> twoSided, threeSided;
    for (const auto& b : recentBoxes) {
        int sides = boxSides(b);
        Log("[4-Chain Dynamic] Box (" + to_string(b.row) + "," + to_string(b.col) + ") has " +
            to_string(sides) + " sides after undo");
        if (sides == 2)
            twoSided.push_back(b);
        else if (sides == 3)
            threeSided.push_back(b);
        else {
            Log("[4-Chain Dynamic] Box not in expected state (" + to_string(sides) + " sides)");
            return info;
        }
    }

    if (twoSided.size() != 2 || threeSided.size() != 2) {
        Log("[4-Chain Dynamic] Need exactly two 2-sided and two 3-sided boxes");
        return info;
    }

    auto isAdjacent = [](const CapturedBox& a, const CapturedBox& b) -> bool {
        int dr = abs(a.row - b.row);
        int dc = abs(a.col - b.col);
        return (dr + dc) == 1;
    };

    auto isOpenEdgeBetween = [&](const CapturedBox& a, const CapturedBox& b) -> bool {
        if (!isAdjacent(a, b)) return false;
        if (a.row == b.row) {
            int r = a.row;
            int col = max(a.col, b.col);
            if (r < 0 || r >= tempBoard.rows - 1) return false;
            if (col < 0 || col >= tempBoard.cols) return false;
            return tempBoard.verticalLines[r][col] == 0;
        }
        int row = max(a.row, b.row);
        int c = a.col;
        if (c < 0 || c >= tempBoard.cols - 1) return false;
        if (row < 0 || row >= tempBoard.rows) return false;
        return tempBoard.horizontalLines[row][c] == 0;
    };

    // Build adjacency graph among the four boxes
    const int N = (int)recentBoxes.size();
    vector<vector<int>> adj(N);
    vector<int> degree(N, 0);

    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (isOpenEdgeBetween(recentBoxes[i], recentBoxes[j])) {
                adj[i].push_back(j);
                adj[j].push_back(i);
                degree[i]++;
                degree[j]++;
            }
        }
    }

    // Validate chain structure: degrees must be {1,1,2,2}
    int countDeg1 = 0, countDeg2 = 0;
    for (int d : degree) {
        if (d == 1)
            countDeg1++;
        else if (d == 2)
            countDeg2++;
        else {
            Log("[4-Chain Dynamic] Invalid degree " + to_string(d));
            return info;
        }
    }

    if (countDeg1 != 2 || countDeg2 != 2) {
        Log("[4-Chain Dynamic] Degree pattern not 1,1,2,2 (got " + to_string(countDeg1) +
            " deg1 and " + to_string(countDeg2) + " deg2)");
        return info;
    }

    // Ensure nodes with degree 2 correspond to 2-sided boxes
    auto matchesBox = [&](const CapturedBox& box, const vector<CapturedBox>& list) -> bool {
        for (const auto& b : list)
            if (b.row == box.row && b.col == box.col) return true;
        return false;
    };

    for (int i = 0; i < N; ++i) {
        bool isTwoSidedNode = matchesBox(recentBoxes[i], twoSided);
        if (degree[i] == 2 && !isTwoSidedNode) {
            Log("[4-Chain Dynamic] Degree-2 node is not 2-sided");
            return info;
        }
        if (degree[i] == 1 && isTwoSidedNode) {
            Log("[4-Chain Dynamic] Degree-1 node should not be 2-sided");
            return info;
        }
    }

    // Verify connectivity (single chain)
    vector<int> visited(N, 0);
    queue<int> q;
    visited[0] = 1;
    q.push(0);
    int visitedCount = 0;
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        visitedCount++;
        for (int v : adj[u])
            if (!visited[v]) {
                visited[v] = 1;
                q.push(v);
            }
    }

    if (visitedCount != N) {
        Log("[4-Chain Dynamic] Boxes are not fully connected");
        return info;
    }

    // Identify the two 2-sided boxes (they have degree 2)
    CapturedBox middle1 = {-1, -1};
    CapturedBox middle2 = {-1, -1};
    for (int i = 0; i < N; ++i) {
        if (degree[i] == 2) {
            if (middle1.row == -1)
                middle1 = recentBoxes[i];
            else
                middle2 = recentBoxes[i];
        }
    }

    // Determine the shared edge move
    Move candidateMove{-1, -1, true};
    if (middle1.row == middle2.row) {
        int r = middle1.row;
        int minCol = min(middle1.col, middle2.col);
        candidateMove = Move{r, minCol + 1, false};
    } else if (middle1.col == middle2.col) {
        int c = middle1.col;
        int minRow = min(middle1.row, middle2.row);
        candidateMove = Move{minRow + 1, c, true};
    } else {
        Log("[4-Chain Dynamic] Middle boxes not aligned");
        return info;
    }

    // Validate that the move is available and non-capturing on the temporary board
    bool moveAvailable = false;
    if (candidateMove.isHorizontal) {
        if (candidateMove.row >= 0 && candidateMove.row < tempBoard.rows &&
            candidateMove.col >= 0 && candidateMove.col < tempBoard.cols - 1 &&
            tempBoard.horizontalLines[candidateMove.row][candidateMove.col] == 0) {
            moveAvailable = !tempBoard.isCapturingMove(candidateMove);
        }
    } else {
        if (candidateMove.row >= 0 && candidateMove.row < tempBoard.rows - 1 &&
            candidateMove.col >= 0 && candidateMove.col < tempBoard.cols &&
            tempBoard.verticalLines[candidateMove.row][candidateMove.col] == 0) {
            moveAvailable = !tempBoard.isCapturingMove(candidateMove);
        }
    }

    if (!moveAvailable) {
        Log("[4-Chain Dynamic] Candidate double-cross move is not available or captures");
        return info;
    }

    info.isValid = true;
    info.doubleCrossMove = candidateMove;
    Log("[4-Chain Dynamic] 3-2-2-3 pattern confirmed. Double-cross move: (" +
        to_string(candidateMove.row) + "," + to_string(candidateMove.col) + "," +
        (candidateMove.isHorizontal ? "H" : "V") + ")");

    return info;
}

ChainEndInfo analyze4LengthChain(const Board& board, const vector<pair<int, int>>& chainBoxes,
                                 const BitBoardContext& bitCtx) {
    ChainEndInfo info;
    info.isValid = false;
    info.doubleCrossMove = Move{-1, -1, true}; // Invalid move as default

    Log("[4-Chain Analysis] Analyzing chain with " + to_string(chainBoxes.size()) +
        " 2-sided boxes");

    // The chain should have exactly 2 two-sided boxes (the middle of the 4-pattern)
    if (chainBoxes.size() != 2) {
        Log("[4-Chain Analysis] Chain size != 2, skipping");
        return info;
    }

    // These should be the two 2-sided boxes
    vector<pair<int, int>> twoSidedBoxes = chainBoxes;

    // Verify they are indeed 2-sided
    for (const auto& box : twoSidedBoxes) {
        int sides = boxSideCount(bitCtx, box.first, box.second);
        Log("[4-Chain Analysis] Box (" + to_string(box.first) + "," + to_string(box.second) +
            ") has " + to_string(sides) + " sides");
        if (sides != 2) {
            Log("[4-Chain Analysis] Box is not 2-sided, skipping");
            return info; // Not actually 2-sided
        }
    }

    auto isAdjacent = [&](const pair<int, int>& box1, const pair<int, int>& box2) -> bool {
        int r1 = box1.first, c1 = box1.second;
        int r2 = box2.first, c2 = box2.second;

        // Check if they're adjacent (differ by 1 in exactly one dimension)
        if (r1 == r2 && abs(c1 - c2) == 1) {
            // Horizontally adjacent - check if vertical edge between them is empty
            int minCol = min(c1, c2);
            return ((bitCtx.verticalMasks[r1] >> (minCol + 1)) & 1) == 0;
        } else if (c1 == c2 && abs(r1 - r2) == 1) {
            // Vertically adjacent - check if horizontal edge between them is empty
            int minRow = min(r1, r2);
            return ((bitCtx.horizontalMasks[minRow + 1] >> c1) & 1) == 0;
        }
        return false;
    };

    // Verify the two 2-sided boxes are adjacent to each other
    if (!isAdjacent(twoSidedBoxes[0], twoSidedBoxes[1])) {
        Log("[4-Chain Analysis] The two 2-sided boxes are not adjacent, skipping");
        return info; // Not a valid chain structure
    }
    Log("[4-Chain Analysis] The two 2-sided boxes are adjacent");

    // Now find the 3-sided boxes at the ends of this chain
    // Each 2-sided box should have exactly one 3-sided neighbor (not shared)
    auto findThreeSidedNeighbor = [&](const pair<int, int>& box) -> pair<int, int> {
        int r = box.first, c = box.second;
        vector<pair<int, int>> neighbors = {{r - 1, c}, {r + 1, c}, {r, c - 1}, {r, c + 1}};

        for (const auto& neighbor : neighbors) {
            if (neighbor.first >= 0 && neighbor.first < board.rows - 1 && neighbor.second >= 0 &&
                neighbor.second < board.cols - 1) {
                // Check if this neighbor is 3-sided and adjacent
                int neighborSides = boxSideCount(bitCtx, neighbor.first, neighbor.second);
                if (neighborSides == 3 && isAdjacent(box, neighbor)) {
                    Log("[4-Chain Analysis] Found 3-sided neighbor at (" +
                        to_string(neighbor.first) + "," + to_string(neighbor.second) + ")");
                    return neighbor;
                }
            }
        }
        return {-1, -1}; // No 3-sided neighbor found
    };

    pair<int, int> end1 = findThreeSidedNeighbor(twoSidedBoxes[0]);
    pair<int, int> end2 = findThreeSidedNeighbor(twoSidedBoxes[1]);

    // Both ends must have 3-sided neighbors
    if (end1.first < 0 || end2.first < 0) {
        Log("[4-Chain Analysis] Missing 3-sided end boxes (end1: " + to_string(end1.first) + "," +
            to_string(end1.second) + ", end2: " + to_string(end2.first) + "," +
            to_string(end2.second) + ")");
        return info; // Missing 3-sided end boxes
    }
    Log("[4-Chain Analysis] Found both 3-sided end boxes");

    // The two end boxes should be different (not the same box)
    if (end1 == end2) {
        Log("[4-Chain Analysis] Both 2-sided boxes point to same 3-sided box, invalid structure");
        return info; // Invalid structure - both 2-sided boxes point to same 3-sided box
    }

    // Find the shared edge between the two 2-sided boxes
    int r1 = twoSidedBoxes[0].first, c1 = twoSidedBoxes[0].second;
    int r2 = twoSidedBoxes[1].first, c2 = twoSidedBoxes[1].second;

    Move sharedEdge{-1, -1, true};

    if (r1 == r2 && abs(c1 - c2) == 1) {
        // Horizontally adjacent - the shared edge is the vertical line between them
        int minCol = min(c1, c2);
        sharedEdge = Move{r1, minCol + 1, false}; // Vertical line
    } else if (c1 == c2 && abs(r1 - r2) == 1) {
        // Vertically adjacent - the shared edge is the horizontal line between them
        int minRow = min(r1, r2);
        sharedEdge = Move{minRow + 1, c1, true}; // Horizontal line
    }

    // Verify this move is valid and not capturing
    if (sharedEdge.row >= 0) {
        bool isValidMove = false;
        if (sharedEdge.isHorizontal) {
            if (sharedEdge.row >= 0 && sharedEdge.row < board.rows && sharedEdge.col >= 0 &&
                sharedEdge.col < board.cols - 1 &&
                board.horizontalLines[sharedEdge.row][sharedEdge.col] == 0) {
                isValidMove = true;
            }
        } else {
            if (sharedEdge.row >= 0 && sharedEdge.row < board.rows - 1 && sharedEdge.col >= 0 &&
                sharedEdge.col < board.cols &&
                board.verticalLines[sharedEdge.row][sharedEdge.col] == 0) {
                isValidMove = true;
            }
        }

        if (isValidMove && !board.isCapturingMove(sharedEdge)) {
            Log("[4-Chain Analysis] Valid double-cross move found!");
            info.isValid = true;
            info.doubleCrossMove = sharedEdge;
        } else {
            Log("[4-Chain Analysis] Shared edge is not a valid non-capturing move");
        }
    } else {
        Log("[4-Chain Analysis] Could not determine shared edge");
    }

    return info;
}

// First capturing move finder
// Returns the first capturing move found, or Move{-1, -1, true} if none exist
// This avoids allocating a vector of all valid moves when we only need the first one
// Fast capturing move finder using BitBoardContext (avoids repeated isCapturingMove calls)
inline Move findFirstCapturingMove(const Board& board, const BitBoardContext& ctx) {
    // Scan horizontal lines
    for (int r = 0; r < board.rows; ++r) {
        for (int c = 0; c < board.cols - 1; ++c) {
            if (board.horizontalLines[r][c] == 0) { // Is valid move
                // Check adjacent boxes using pre-computed side counts
                if (r > 0 && boxSideCount(ctx, r - 1, c) == 3) return Move{r, c, true};
                if (r < board.rows - 1 && boxSideCount(ctx, r, c) == 3) return Move{r, c, true};
            }
        }
    }
    // Scan vertical lines
    for (int r = 0; r < board.rows - 1; ++r) {
        for (int c = 0; c < board.cols; ++c) {
            if (board.verticalLines[r][c] == 0) { // Is valid move
                // Check adjacent boxes using pre-computed side counts
                if (c > 0 && boxSideCount(ctx, r, c - 1) == 3) return Move{r, c, false};
                if (c < board.cols - 1 && boxSideCount(ctx, r, c) == 3) return Move{r, c, false};
            }
        }
    }
    return Move{-1, -1, true}; // Sentinel: no capturing move found
}

// Fallback version without context (for compatibility)
inline Move findFirstCapturingMove(const Board& board) {
    BitBoardContext ctx = buildBitContext(board);
    return findFirstCapturingMove(board, ctx);
}

// Move ordering
vector<Move> orderMoves(const Board& board, const vector<Move>& moves,
                        const map<int, vector<pair<int, int>>>& chains,
                        const BitBoardContext* bitCtx = nullptr) {
    if (moves.empty()) return moves;

    vector<Move> capturing, nonCapturing;
    capturing.reserve(moves.size());
    nonCapturing.reserve(moves.size());
    for (const auto& move : moves) {
        if (board.isCapturingMove(move)) {
            capturing.push_back(move);
        } else {
            nonCapturing.push_back(move);
        }
    }

    if (!capturing.empty()) {
        // Find capturable boxes (3-sided) - use unordered_set for O(1) operations
        unordered_set<pair<int, int>, PairHash> capturableBoxes;
        capturableBoxes.reserve(capturing.size() * 2); // Pre-allocate
        for (const auto& move : capturing) {
            if (move.isHorizontal) {
                if (move.row > 0 && countBoxSides(board, move.row - 1, move.col) == 3) {
                    capturableBoxes.insert({move.row - 1, move.col});
                }
                if (move.row < board.rows - 1 && countBoxSides(board, move.row, move.col) == 3) {
                    capturableBoxes.insert({move.row, move.col});
                }
            } else {
                if (move.col > 0 && countBoxSides(board, move.row, move.col - 1) == 3) {
                    capturableBoxes.insert({move.row, move.col - 1});
                }
                if (move.col < board.cols - 1 && countBoxSides(board, move.row, move.col) == 3) {
                    capturableBoxes.insert({move.row, move.col});
                }
            }
        }

        // Build complete chain structure using BFS - use unordered_set for O(1) operations
        unordered_set<pair<int, int>, PairHash> chainBoxes = capturableBoxes;
        vector<pair<int, int>> toExplore(capturableBoxes.begin(), capturableBoxes.end());
        unordered_set<pair<int, int>, PairHash> explored = capturableBoxes;

        while (!toExplore.empty()) {
            auto [gridRow, gridCol] = toExplore.back();
            toExplore.pop_back();

            vector<pair<int, int>> neighbors;
            neighbors.reserve(4);
            if (gridRow > 0) neighbors.push_back({gridRow - 1, gridCol});
            if (gridRow < board.rows - 2) neighbors.push_back({gridRow + 1, gridCol});
            if (gridCol > 0) neighbors.push_back({gridRow, gridCol - 1});
            if (gridCol < board.cols - 2) neighbors.push_back({gridRow, gridCol + 1});

            for (auto [nRow, nCol] : neighbors) {
                if (explored.count({nRow, nCol})) continue;
                if (countBoxSides(board, nRow, nCol) == 2) {
                    bool connected = false;
                    if (nRow < gridRow && board.horizontalLines[gridRow][gridCol] == 0)
                        connected = true;
                    else if (nRow > gridRow && board.horizontalLines[nRow][nCol] == 0)
                        connected = true;
                    else if (nCol < gridCol && board.verticalLines[gridRow][gridCol] == 0)
                        connected = true;
                    else if (nCol > gridCol && board.verticalLines[gridRow][nCol] == 0)
                        connected = true;

                    if (connected) {
                        chainBoxes.insert({nRow, nCol});
                        toExplore.push_back({nRow, nCol});
                        explored.insert({nRow, nCol});
                    }
                }
            }
        }

        int totalChainSize = chainBoxes.size();
        BitBoardContext localBitCtx = bitCtx ? *bitCtx : buildBitContext(board);
        const BitBoardContext& useBitCtx = bitCtx ? *bitCtx : localBitCtx;

        // PRIORITY 1: Double-cross for 2-box chains with other chains available (ORIGINAL LOGIC)
        if (totalChainSize == 2 && chains.size() > 1) {
            vector<Move> sameChainMoves;

            for (const auto& move : nonCapturing) {
                vector<pair<int, int>> new3SidedBoxes;
                array<pair<int, int>, 2> adjacent;
                int adjCount = adjacentBoxes(move, board.rows, board.cols, adjacent);
                for (int i = 0; i < adjCount; ++i) {
                    auto [br, bc] = adjacent[i];
                    if (boxSideCount(useBitCtx, br, bc) + 1 == 3) {
                        new3SidedBoxes.push_back({br, bc});
                    }
                }

                bool allInChain = !new3SidedBoxes.empty();
                for (auto box : new3SidedBoxes) {
                    if (chainBoxes.find(box) == chainBoxes.end()) {
                        allInChain = false;
                        break;
                    }
                }

                if (allInChain) {
                    sameChainMoves.push_back(move);
                }
            }

            vector<Move> result = capturing;
            result.reserve(capturing.size() + sameChainMoves.size());
            result.insert(result.end(), sameChainMoves.begin(), sameChainMoves.end());
            return result;
        }

        // PRIORITY 2: Check for 4-length chain with structure: 3-sided, 2-sided, 2-sided, 3-sided
        // (NEW LOGIC) Only executes if the original 2-box logic above didn't trigger (didn't find
        // valid moves) NOTE: totalChainSize is the count of 2-sided boxes in the chain For a
        // 3-2-2-3 pattern, we expect totalChainSize == 2
        if (totalChainSize == 2 && chains.size() > 1) {
            ChainEndInfo chainEndInfo = analyze4LengthChain(
                board, vector<pair<int, int>>(chainBoxes.begin(), chainBoxes.end()), useBitCtx);

            if (chainEndInfo.isValid) {
                Log("[4-Chain Double-Cross] Detected 4-chain (3-2-2-3 pattern). Double-cross move: "
                    "(" +
                    to_string(chainEndInfo.doubleCrossMove.row) + "," +
                    to_string(chainEndInfo.doubleCrossMove.col) + "," +
                    (chainEndInfo.doubleCrossMove.isHorizontal ? "H" : "V") + ")");
                vector<Move> result = capturing;
                result.reserve(capturing.size() + 1);
                result.push_back(chainEndInfo.doubleCrossMove);
                return result;
            }
        }

        // No double-cross opportunities found, return just the capturing moves
        return capturing;
    }

    // No capturing moves - order by chain size
    if (moves.size() > 20) {
        // Deterministic top-K selection by chain-opening heuristic (prefer smaller chains)
        int sampleSize = min(15, (int)moves.size());
        vector<pair<Move, int>> moveScores;
        moveScores.reserve(moves.size());
        for (const auto& move : moves) {
            int chainSize = getChainSizeIfOpened(board, move, chains);
            moveScores.push_back({move, -chainSize});
        }
        sort(moveScores.begin(), moveScores.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return moveLess(a.first, b.first);
        });

        vector<Move> result;
        result.reserve(sampleSize);
        for (int i = 0; i < sampleSize; ++i)
            result.push_back(moveScores[i].first);
        return result;
    }

    vector<pair<Move, int>> moveScores;
    moveScores.reserve(moves.size());
    for (const auto& move : moves) {
        int chainSize = getChainSizeIfOpened(board, move, chains);
        moveScores.push_back({move, -chainSize});
    }

    sort(moveScores.begin(), moveScores.end(),
         [](const auto& a, const auto& b) { return a.second > b.second; });

    vector<Move> result;
    result.reserve(moves.size());
    for (const auto& [move, score] : moveScores) {
        result.push_back(move);
    }
    return result;
}

// Phase 2 chain analysis
// Analyze the chain connected to the box that will be captured
struct ChainAnalysis {
    int totalBoxes = 0;              // Total boxes in the chain (including the one to be captured)
    vector<pair<int, int>> allBoxes; // All boxes in the chain
    bool valid = false;
};

// BFS to find all connected 2-sided and 3-sided boxes through unplayed edges
static ChainAnalysis analyzeChainFromCapture(const Board& board, const Move& captureMove,
                                             const BitBoardContext& bitCtx) {
    ChainAnalysis result;

    // Find which box will be captured
    array<pair<int, int>, 2> adjacentToMove;
    int adjCount = adjacentBoxes(captureMove, board.rows, board.cols, adjacentToMove);

    pair<int, int> startBox{-1, -1};
    for (int i = 0; i < adjCount; ++i) {
        int sides = boxSideCount(bitCtx, adjacentToMove[i].first, adjacentToMove[i].second);
        if (sides == 3) {
            startBox = adjacentToMove[i];
            break;
        }
    }

    if (startBox.first == -1) {
        return result; // No 3-sided box found
    }

    // BFS to find all connected 2-sided and 3-sided boxes
    unordered_set<int> visited;
    queue<pair<int, int>> toExplore;
    toExplore.push(startBox);
    visited.insert(boxId(startBox.first, startBox.second, board.cols));

    while (!toExplore.empty()) {
        auto current = toExplore.front();
        toExplore.pop();
        result.allBoxes.push_back(current);

        int r = current.first;
        int c = current.second;

        // Check all 4 neighbors
        vector<pair<pair<int, int>, bool>> neighbors; // (box, edgeExists)

        // Top neighbor
        if (r > 0) {
            bool edgePlayed = (board.horizontalLines[r][c] != 0);
            neighbors.push_back({{r - 1, c}, edgePlayed});
        }
        // Bottom neighbor
        if (r + 1 < board.rows - 1) {
            bool edgePlayed = (board.horizontalLines[r + 1][c] != 0);
            neighbors.push_back({{r + 1, c}, edgePlayed});
        }
        // Left neighbor
        if (c > 0) {
            bool edgePlayed = (board.verticalLines[r][c] != 0);
            neighbors.push_back({{r, c - 1}, edgePlayed});
        }
        // Right neighbor
        if (c + 1 < board.cols - 1) {
            bool edgePlayed = (board.verticalLines[r][c + 1] != 0);
            neighbors.push_back({{r, c + 1}, edgePlayed});
        }

        for (const auto& [neighborBox, edgeExists] : neighbors) {
            int neighborId = boxId(neighborBox.first, neighborBox.second, board.cols);
            if (visited.count(neighborId)) continue;

            int neighborSides = boxSideCount(bitCtx, neighborBox.first, neighborBox.second);

            // Only follow if edge is unplayed and neighbor is 2-sided or 3-sided
            if (!edgeExists && (neighborSides == 2 || neighborSides == 3)) {
                visited.insert(neighborId);
                toExplore.push(neighborBox);
            }
        }
    }

    result.totalBoxes = static_cast<int>(result.allBoxes.size());
    result.valid = true;

    return result;
}

// Find the move that makes a 2-sided box into 3-sided, avoiding the captured box
static std::optional<Move> findDoubleCrossMoveForTwo(const Board& board,
                                                     const BitBoardContext& bitCtx,
                                                     pair<int, int> twoSided,
                                                     pair<int, int> threeSided) {
    int r = twoSided.first;
    int c = twoSided.second;

    vector<Move> candidates;
    candidates.reserve(4);

    // Check all 4 sides of the 2-sided box
    // Top
    if (board.horizontalLines[r][c] == 0) {
        Move m{r, c, true};
        if (!board.isCapturingMove(m) && !(threeSided.first == r - 1 && threeSided.second == c)) {
            candidates.push_back(m);
        }
    }
    // Bottom
    if (board.horizontalLines[r + 1][c] == 0) {
        Move m{r + 1, c, true};
        if (!board.isCapturingMove(m) && !(threeSided.first == r + 1 && threeSided.second == c)) {
            candidates.push_back(m);
        }
    }
    // Left
    if (board.verticalLines[r][c] == 0) {
        Move m{r, c, false};
        if (!board.isCapturingMove(m) && !(threeSided.first == r && threeSided.second == c - 1)) {
            candidates.push_back(m);
        }
    }
    // Right
    if (board.verticalLines[r][c + 1] == 0) {
        Move m{r, c + 1, false};
        if (!board.isCapturingMove(m) && !(threeSided.first == r && threeSided.second == c + 1)) {
            candidates.push_back(m);
        }
    }

    if (candidates.empty()) return std::nullopt;
    sort(candidates.begin(), candidates.end(), moveLess);
    return candidates.front();
}

// Find the common edge between two 2-sided boxes
static std::optional<Move> findCommonEdgeForFour(const Board& board, pair<int, int> box1,
                                                 pair<int, int> box2) {
    int r1 = box1.first, c1 = box1.second;
    int r2 = box2.first, c2 = box2.second;

    // Check if boxes are horizontally adjacent
    if (r1 == r2 && abs(c1 - c2) == 1) {
        int col = max(c1, c2);
        Move m{r1, col, false};
        if (board.verticalLines[m.row][m.col] == 0 && !board.isCapturingMove(m)) {
            return m;
        }
    }

    // Check if boxes are vertically adjacent
    if (c1 == c2 && abs(r1 - r2) == 1) {
        int row = max(r1, r2);
        Move m{row, c1, true};
        if (board.horizontalLines[m.row][m.col] == 0 && !board.isCapturingMove(m)) {
            return m;
        }
    }

    return std::nullopt;
}

// Open the smallest chain
// Helper to check if a component is a loop (all boxes have degree >= 2)
static bool isComponentLoop(const vector<pair<int, int>>& component, const Board& board) {
    if (component.empty()) return false;

    unordered_set<int> membership;
    for (const auto& cell : component) {
        membership.insert(boxId(cell.first, cell.second, board.cols));
    }

    int minDegree = 999;
    // Check each box in the component
    for (const auto& cell : component) {
        int r = cell.first, c = cell.second;
        int degree = 0;

        // Count neighbors that are also in this component
        // Top neighbor
        if (r > 0) {
            int neighborId = boxId(r - 1, c, board.cols);
            if (membership.count(neighborId)) degree++;
        }
        // Bottom neighbor
        if (r + 1 < board.rows - 1) {
            int neighborId = boxId(r + 1, c, board.cols);
            if (membership.count(neighborId)) degree++;
        }
        // Left neighbor
        if (c > 0) {
            int neighborId = boxId(r, c - 1, board.cols);
            if (membership.count(neighborId)) degree++;
        }
        // Right neighbor
        if (c + 1 < board.cols - 1) {
            int neighborId = boxId(r, c + 1, board.cols);
            if (membership.count(neighborId)) degree++;
        }

        if (degree < minDegree) minDegree = degree;

        // If any box has degree <= 1, it's a chain (has endpoints)
        if (degree <= 1) {
            Log("[DEBUG] Component is CHAIN - found endpoint at (" + to_string(r) + "," +
                to_string(c) + ") with degree=" + to_string(degree));
            return false;
        }
    }

    // All boxes have degree >= 2, it's a loop
    Log("[DEBUG] Component is LOOP - minimum degree=" + to_string(minDegree));
    return true;
}

// Calculate the size of the chain AND return the actual boxes in the chain
// Uses BFS similar to analyzeChainFromCapture to count connected boxes
static pair<int, vector<pair<int, int>>>
calculateResultingChainWithBoxes(const Board& board, const Move& move,
                                 const BitBoardContext& bitCtx) {
    // Find which boxes are adjacent to this move
    array<pair<int, int>, 2> adjacentToMove;
    int adjCount = adjacentBoxes(move, board.rows, board.cols, adjacentToMove);

    // Find boxes that will become 3-sided after playing this move
    vector<pair<int, int>> threeSidedBoxes;
    for (int i = 0; i < adjCount; ++i) {
        int currentSides = boxSideCount(bitCtx, adjacentToMove[i].first, adjacentToMove[i].second);
        // If currently 2-sided, will become 3-sided after the move
        if (currentSides == 2) {
            threeSidedBoxes.push_back(adjacentToMove[i]);
        }
    }

    // If no 3-sided box created, this move gives away 0 boxes
    if (threeSidedBoxes.empty()) {
        return {0, {}};
    }

    // BFS from each 3-sided box to count total connected boxes
    set<pair<int, int>> visited;
    vector<pair<int, int>> allBoxesInChain;
    int totalBoxes = 0;

    for (const auto& startBox : threeSidedBoxes) {
        if (visited.count(startBox)) continue;

        queue<pair<int, int>> q;
        q.push(startBox);
        visited.insert(startBox);

        while (!q.empty()) {
            auto [r, c] = q.front();
            q.pop();

            int sides = boxSideCount(bitCtx, r, c);

            // Check if this box is adjacent to the candidate move
            // If so, it gains a side from the move
            pair<int, int> currentBox = {r, c};
            for (int i = 0; i < adjCount; ++i) {
                if (adjacentToMove[i] == currentBox) {
                    sides++; // This box gains a side from the candidate move
                    break;
                }
            }

            // Count boxes that are 2-sided or 3-sided (will become capturable chain)
            bool willBecomeCapturable = (sides >= 2 && sides <= 3);

            if (willBecomeCapturable) {
                totalBoxes++;
                allBoxesInChain.push_back({r, c});

                // Explore neighbors through unplayed edges (checking board state directly)
                vector<pair<pair<int, int>, bool>> neighbors; // (box, edgeIsPlayed)

                // Top neighbor
                if (r > 0) {
                    bool edgePlayed = (board.horizontalLines[r][c] != 0);
                    // If this is the move we're simulating, treat it as played
                    if (move.isHorizontal && move.row == r && move.col == c) {
                        edgePlayed = true;
                    }
                    neighbors.push_back({{r - 1, c}, edgePlayed});
                }

                // Bottom neighbor
                if (r + 1 < board.rows - 1) {
                    bool edgePlayed = (board.horizontalLines[r + 1][c] != 0);
                    // If this is the move we're simulating, treat it as played
                    if (move.isHorizontal && move.row == r + 1 && move.col == c) {
                        edgePlayed = true;
                    }
                    neighbors.push_back({{r + 1, c}, edgePlayed});
                }

                // Left neighbor
                if (c > 0) {
                    bool edgePlayed = (board.verticalLines[r][c] != 0);
                    // If this is the move we're simulating, treat it as played
                    if (!move.isHorizontal && move.row == r && move.col == c) {
                        edgePlayed = true;
                    }
                    neighbors.push_back({{r, c - 1}, edgePlayed});
                }

                // Right neighbor
                if (c + 1 < board.cols - 1) {
                    bool edgePlayed = (board.verticalLines[r][c + 1] != 0);
                    // If this is the move we're simulating, treat it as played
                    if (!move.isHorizontal && move.row == r && move.col == c + 1) {
                        edgePlayed = true;
                    }
                    neighbors.push_back({{r, c + 1}, edgePlayed});
                }

                // Process neighbors
                for (const auto& [neighborBox, edgeIsPlayed] : neighbors) {
                    if (!visited.count(neighborBox)) {
                        int neighborSides =
                            boxSideCount(bitCtx, neighborBox.first, neighborBox.second);

                        // Check if this neighbor is adjacent to the candidate move
                        // If so, it gains a side from the move
                        array<pair<int, int>, 2> neighborAdjacent;
                        int neighborAdjCount =
                            adjacentBoxes(move, board.rows, board.cols, neighborAdjacent);
                        for (int i = 0; i < neighborAdjCount; ++i) {
                            if (neighborAdjacent[i] == neighborBox) {
                                neighborSides++; // This neighbor gains a side from the candidate
                                                 // move
                                break;
                            }
                        }

                        // Only follow if edge is unplayed and neighbor is 2-sided or 3-sided
                        if (!edgeIsPlayed && (neighborSides == 2 || neighborSides == 3)) {
                            visited.insert(neighborBox);
                            q.push(neighborBox);
                        }
                    }
                }
            }
        }
    }

    return {totalBoxes, allBoxesInChain};
}

// Calculate the size of the chain that would be given to opponent if we play this move
// Uses BFS similar to analyzeChainFromCapture to count connected boxes
static int calculateResultingChainSize(const Board& board, const Move& move,
                                       const BitBoardContext& bitCtx) {
    // Find which boxes are adjacent to this move
    array<pair<int, int>, 2> adjacentToMove;
    int adjCount = adjacentBoxes(move, board.rows, board.cols, adjacentToMove);

    // Find boxes that will become 3-sided after playing this move
    vector<pair<int, int>> threeSidedBoxes;
    for (int i = 0; i < adjCount; ++i) {
        int currentSides = boxSideCount(bitCtx, adjacentToMove[i].first, adjacentToMove[i].second);
        // If currently 2-sided, will become 3-sided after the move
        if (currentSides == 2) {
            threeSidedBoxes.push_back(adjacentToMove[i]);
        }
    }

    // If no 3-sided box created, this move gives away 0 boxes
    if (threeSidedBoxes.empty()) {
        return 0;
    }

    // BFS from each 3-sided box to count total connected boxes
    set<pair<int, int>> visited;
    int totalBoxes = 0;

    for (const auto& startBox : threeSidedBoxes) {
        if (visited.count(startBox)) continue;

        queue<pair<int, int>> q;
        q.push(startBox);
        visited.insert(startBox);

        while (!q.empty()) {
            auto [r, c] = q.front();
            q.pop();

            int sides = boxSideCount(bitCtx, r, c);

            // Check if this box is adjacent to the candidate move
            // If so, it gains a side from the move
            pair<int, int> currentBox = {r, c};
            for (int i = 0; i < adjCount; ++i) {
                if (adjacentToMove[i] == currentBox) {
                    sides++; // This box gains a side from the candidate move
                    break;
                }
            }

            // Count boxes that are 2-sided or 3-sided (will become capturable chain)
            bool willBecomeCapturable = (sides >= 2 && sides <= 3);

            if (willBecomeCapturable) {
                totalBoxes++;

                // Explore neighbors through unplayed edges (checking board state directly)
                vector<pair<pair<int, int>, bool>> neighbors; // (box, edgeIsPlayed)

                // Top neighbor
                if (r > 0) {
                    bool edgePlayed = (board.horizontalLines[r][c] != 0);
                    // If this is the move we're simulating, treat it as played
                    if (move.isHorizontal && move.row == r && move.col == c) {
                        edgePlayed = true;
                    }
                    neighbors.push_back({{r - 1, c}, edgePlayed});
                }

                // Bottom neighbor
                if (r + 1 < board.rows - 1) {
                    bool edgePlayed = (board.horizontalLines[r + 1][c] != 0);
                    // If this is the move we're simulating, treat it as played
                    if (move.isHorizontal && move.row == r + 1 && move.col == c) {
                        edgePlayed = true;
                    }
                    neighbors.push_back({{r + 1, c}, edgePlayed});
                }

                // Left neighbor
                if (c > 0) {
                    bool edgePlayed = (board.verticalLines[r][c] != 0);
                    // If this is the move we're simulating, treat it as played
                    if (!move.isHorizontal && move.row == r && move.col == c) {
                        edgePlayed = true;
                    }
                    neighbors.push_back({{r, c - 1}, edgePlayed});
                }

                // Right neighbor
                if (c + 1 < board.cols - 1) {
                    bool edgePlayed = (board.verticalLines[r][c + 1] != 0);
                    // If this is the move we're simulating, treat it as played
                    if (!move.isHorizontal && move.row == r && move.col == c + 1) {
                        edgePlayed = true;
                    }
                    neighbors.push_back({{r, c + 1}, edgePlayed});
                }

                // Process neighbors
                for (const auto& [neighborBox, edgeIsPlayed] : neighbors) {
                    if (!visited.count(neighborBox)) {
                        int neighborSides =
                            boxSideCount(bitCtx, neighborBox.first, neighborBox.second);

                        // Check if this neighbor is adjacent to the candidate move
                        // If so, it gains a side from the move
                        array<pair<int, int>, 2> neighborAdjacent;
                        int neighborAdjCount =
                            adjacentBoxes(move, board.rows, board.cols, neighborAdjacent);
                        for (int i = 0; i < neighborAdjCount; ++i) {
                            if (neighborAdjacent[i] == neighborBox) {
                                neighborSides++; // This neighbor gains a side from the candidate
                                                 // move
                                break;
                            }
                        }

                        // Only follow if edge is unplayed and neighbor is 2-sided or 3-sided
                        if (!edgeIsPlayed && (neighborSides == 2 || neighborSides == 3)) {
                            visited.insert(neighborBox);
                            q.push(neighborBox);
                        }
                    }
                }
            }
        }
    }

    return totalBoxes;
}

optional<Move> findCommonEdgeForTwo(const Board& board, pair<int, int> boxA, pair<int, int> boxB);
optional<Move> findNeutralEdgeForTwoTwo(const Board& board, pair<int, int> boxA,
                                        pair<int, int> boxB);
// Counts "effective" 2-chains: only exact 2-box, both 2-sided, merges through
// 1-sided bridge boxes. Returns 0 when no valid 2-chains remain.
int countEffectiveTwoChains(const Board& board, const BitBoardContext& ctx,
                            const ChainInfo& chainInfo) {
    // 1) Identify all current valid 2-chains
    vector<int> chainRoots;                    // root id for each valid 2-chain
    unordered_map<int, int> rootToIndex;       // root -> index in chainRoots
    unordered_map<int, int> boxIdToChainIndex; // boxId -> chainIndex

    int idx = 0;
    for (const auto& entry : chainInfo.chains) {
        const auto& boxes = entry.second;
        if ((int)boxes.size() != 2) continue; // must have exactly two boxes

        // Verify both boxes are currently 2-sided
        bool bothTwoSided = true;
        for (const auto& b : boxes) {
            if (boxSideCount(ctx, b.first, b.second) != 2) {
                bothTwoSided = false;
                break;
            }
        }
        if (!bothTwoSided) continue;

        // Accept this component as a true 2-chain
        int root = entry.first;
        chainRoots.push_back(root);
        rootToIndex[root] = idx;
        for (const auto& b : boxes) {
            int id = boxId(b.first, b.second, board.cols);
            boxIdToChainIndex[id] = idx;
        }
        ++idx;
    }

    if (chainRoots.empty()) return 0; // no valid 2-chains

    // 2) Merge linked 2-chains through 1-sided bridge boxes
    DSU dsu((int)chainRoots.size());

    vector<pair<int, int>> oneSidedBoxes;
    for (int r = 0; r < board.rows - 1; ++r) {
        for (int c = 0; c < board.cols - 1; ++c) {
            if (boxSideCount(ctx, r, c) == 1) oneSidedBoxes.emplace_back(r, c);
        }
    }

    for (auto [r, c] : oneSidedBoxes) {
        array<pair<int, int>, 4> nbrs = {{{r - 1, c}, {r + 1, c}, {r, c - 1}, {r, c + 1}}};
        vector<int> found;
        found.reserve(4);
        for (auto [nr, nc] : nbrs) {
            if (nr < 0 || nr >= board.rows - 1 || nc < 0 || nc >= board.cols - 1) continue;
            int nid = boxId(nr, nc, board.cols);
            auto it = boxIdToChainIndex.find(nid);
            if (it != boxIdToChainIndex.end()) found.push_back(it->second);
        }

        // If the bridge touches two distinct chain indices, merge them
        if (found.size() >= 2) {
            sort(found.begin(), found.end());
            found.erase(unique(found.begin(), found.end()), found.end());
            if (found.size() >= 2) {
                for (size_t i = 1; i < found.size(); ++i)
                    dsu.unite(found[0], found[i]);
            }
        }
    }

    // 3) Count unique merged components
    unordered_set<int> uniq;
    for (int i = 0; i < (int)chainRoots.size(); ++i)
        uniq.insert(dsu.find(i));

    int effectiveCount = (int)uniq.size();
    if (effectiveCount <= 0 || chainRoots.empty()) return 0;
    return effectiveCount;
}

static Move openSmallestChain(const Board& board, const ChainInfo& chainInfo,
                              PlayerSide playerSide) {
    // Pre-compute BitBoardContext once and reuse it for all candidates
    BitBoardContext bitCtx = getCachedBitContext(board);

    Log("[DEBUG] Total components detected: " + to_string(chainInfo.chains.size()));

    // Log all components
    for (const auto& entry : chainInfo.chains) {
        bool isLoop = isComponentLoop(entry.second, board);
        Log("[DEBUG] Component root=" + to_string(entry.first) + ", type=" +
            string(isLoop ? "LOOP" : "CHAIN") + ", size=" + to_string(entry.second.size()));
    }

    // Collect ALL possible non-capturing sacrifice moves from ALL components
    vector<pair<Move, int>> candidateMoves; // (move, resulting chain size)

    for (const auto& entry : chainInfo.chains) {
        const vector<pair<int, int>>& component = entry.second;
        bool isLoop = isComponentLoop(component, board);

        if (isLoop) {
            // For loops, consider any non-capturing move from any box
            for (const auto& cell : component) {
                int r = cell.first, c = cell.second;

                if (board.horizontalLines[r][c] == 0) {
                    Move m{r, c, true};
                    if (!board.isCapturingMove(m)) {
                        int resultSize = calculateResultingChainSize(board, m, bitCtx);
                        candidateMoves.push_back({m, resultSize});
                    }
                }
                if (board.horizontalLines[r + 1][c] == 0) {
                    Move m{r + 1, c, true};
                    if (!board.isCapturingMove(m)) {
                        int resultSize = calculateResultingChainSize(board, m, bitCtx);
                        candidateMoves.push_back({m, resultSize});
                    }
                }
                if (board.verticalLines[r][c] == 0) {
                    Move m{r, c, false};
                    if (!board.isCapturingMove(m)) {
                        int resultSize = calculateResultingChainSize(board, m, bitCtx);
                        candidateMoves.push_back({m, resultSize});
                    }
                }
                if (board.verticalLines[r][c + 1] == 0) {
                    Move m{r, c + 1, false};
                    if (!board.isCapturingMove(m)) {
                        int resultSize = calculateResultingChainSize(board, m, bitCtx);
                        candidateMoves.push_back({m, resultSize});
                    }
                }
            }
        } else {
            // For chains, build membership set
            unordered_set<int> membership;
            for (const auto& cell : component) {
                membership.insert(boxId(cell.first, cell.second, board.cols));
            }

            // Special case: 2-box chain - consider common edge
            // Special case: 2-box chain (sacrifice with parity awareness)
            if (component.size() == 2) {
                auto box1 = component[0];
                auto box2 = component[1];

                // Count how many other 2-length chains remain on the board
                int twoLengthChainsCount = 0;
                for (const auto& entry2 : chainInfo.chains) {
                    const auto& boxes2 = entry2.second;
                    if ((int)boxes2.size() == 2) {
                        bool bothTwoSided = true;
                        for (auto& b : boxes2) {
                            int sides = boxSideCount(bitCtx, b.first, b.second);
                            if (sides != 2) {
                                bothTwoSided = false;
                                break;
                            }
                        }
                        if (bothTwoSided) ++twoLengthChainsCount;
                    }
                }
                Log("[Phase 2] 2-box chain detected. Total 2-length chains on board: " +
                    to_string(twoLengthChainsCount));

                // Identify potential edges
                auto neutralOpt = findNeutralEdgeForTwoTwo(board, box1, box2);
                auto commonOpt = findCommonEdgeForTwo(board, box1, box2);

                // Parity-based decision (opposite of capture logic)
                // When sacrificing:
                //  Even -> NEUTRAL,  Odd -> COMMON
                if ((twoLengthChainsCount) == 2) {
                    if (neutralOpt.has_value() && !board.isCapturingMove(neutralOpt.value())) {
                        int resultSize =
                            calculateResultingChainSize(board, neutralOpt.value(), bitCtx);
                        Log("[Phase 2] Sacrifice 2-chain: even parity -> NEUTRAL edge");
                        candidateMoves.push_back({neutralOpt.value(), resultSize});
                    } else if (commonOpt.has_value() && !board.isCapturingMove(commonOpt.value())) {
                        int resultSize =
                            calculateResultingChainSize(board, commonOpt.value(), bitCtx);
                        Log("[Phase 2] Sacrifice 2-chain: neutral unavailable, fallback to COMMON "
                            "edge");
                        candidateMoves.push_back({commonOpt.value(), resultSize});
                    }
                } else {
                    if (commonOpt.has_value() && !board.isCapturingMove(commonOpt.value())) {
                        int resultSize =
                            calculateResultingChainSize(board, commonOpt.value(), bitCtx);
                        Log("[Phase 2] Sacrifice 2-chain: odd parity -> COMMON edge");
                        candidateMoves.push_back({commonOpt.value(), resultSize});
                    } else if (neutralOpt.has_value() &&
                               !board.isCapturingMove(neutralOpt.value())) {
                        int resultSize =
                            calculateResultingChainSize(board, neutralOpt.value(), bitCtx);
                        Log("[Phase 2] Sacrifice 2-chain: common unavailable, fallback to NEUTRAL "
                            "edge");
                        candidateMoves.push_back({neutralOpt.value(), resultSize});
                    }
                }
            }

            // Find endpoints
            vector<pair<int, int>> endpoints;
            for (const auto& cell : component) {
                int r = cell.first, c = cell.second;
                int degree = 0;
                if (r > 0 && membership.count(boxId(r - 1, c, board.cols))) degree++;
                if (r + 1 < board.rows - 1 && membership.count(boxId(r + 1, c, board.cols)))
                    degree++;
                if (c > 0 && membership.count(boxId(r, c - 1, board.cols))) degree++;
                if (c + 1 < board.cols - 1 && membership.count(boxId(r, c + 1, board.cols)))
                    degree++;
                if (degree <= 1) endpoints.push_back(cell);
            }

            // Get endpoint edges (edges that exit the chain)
            for (const auto& cell : endpoints) {
                int r = cell.first, c = cell.second;

                if (board.horizontalLines[r][c] == 0) {
                    Move m{r, c, true};
                    bool isEdge = !(r > 0 && membership.count(boxId(r - 1, c, board.cols)));
                    if (!board.isCapturingMove(m) && isEdge) {
                        int resultSize = calculateResultingChainSize(board, m, bitCtx);
                        candidateMoves.push_back({m, resultSize});
                    }
                }
                if (board.horizontalLines[r + 1][c] == 0) {
                    Move m{r + 1, c, true};
                    bool isEdge =
                        !(r + 1 < board.rows - 1 && membership.count(boxId(r + 1, c, board.cols)));
                    if (!board.isCapturingMove(m) && isEdge) {
                        int resultSize = calculateResultingChainSize(board, m, bitCtx);
                        candidateMoves.push_back({m, resultSize});
                    }
                }
                if (board.verticalLines[r][c] == 0) {
                    Move m{r, c, false};
                    bool isEdge = !(c > 0 && membership.count(boxId(r, c - 1, board.cols)));
                    if (!board.isCapturingMove(m) && isEdge) {
                        int resultSize = calculateResultingChainSize(board, m, bitCtx);
                        candidateMoves.push_back({m, resultSize});
                    }
                }
                if (board.verticalLines[r][c + 1] == 0) {
                    Move m{r, c + 1, false};
                    bool isEdge =
                        !(c + 1 < board.cols - 1 && membership.count(boxId(r, c + 1, board.cols)));
                    if (!board.isCapturingMove(m) && isEdge) {
                        int resultSize = calculateResultingChainSize(board, m, bitCtx);
                        candidateMoves.push_back({m, resultSize});
                    }
                }
            }
        }
    }

    // Log all candidates
    for (size_t i = 0; i < candidateMoves.size(); i++) {
        const auto& candidate = candidateMoves[i];
        Log("[DEBUG] Candidate " + to_string(i + 1) + ": (" + to_string(candidate.first.row) + "," +
            to_string(candidate.first.col) + "," +
            string(candidate.first.isHorizontal ? "H" : "V") + ") -> gives away " +
            to_string(candidate.second) + " boxes");
    }

    if (candidateMoves.empty()) {
        const auto legalMoves = board.getValidMoves();
        return legalMoves.empty() ? Move{0, 0, true} : legalMoves.front();
    }
    Move bestMove = candidateMoves[0].first;
    int smallestResultSize = candidateMoves[0].second;

    for (const auto& candidate : candidateMoves) {
        if (candidate.second < smallestResultSize ||
            (candidate.second == smallestResultSize && moveLess(candidate.first, bestMove))) {
            bestMove = candidate.first;
            smallestResultSize = candidate.second;
        }
    }

    Log("[Phase 2] SELECTED MOVE: (" + to_string(bestMove.row) + "," + to_string(bestMove.col) +
        "," + string(bestMove.isHorizontal ? "H" : "V") + ") gives away " +
        to_string(smallestResultSize) + " boxes");
    return bestMove;
}
// Detect the shared (common) undrawn edge between two adjacent boxes in a 2–3 pattern
// Works safely with your existing Board and Move definitions
// Detect the shared (common) undrawn edge between two adjacent boxes in a 2–3 pattern
// Uses direct access to board.horizontalLines / board.verticalLines
optional<Move> findCommonEdgeForTwo(const Board& board, pair<int, int> boxA, pair<int, int> boxB) {
    int r1 = boxA.first, c1 = boxA.second;
    int r2 = boxB.first, c2 = boxB.second;

    // Boxes must be adjacent either horizontally or vertically
    if (abs(r1 - r2) + abs(c1 - c2) != 1) return std::nullopt;

    // Case 1: horizontally adjacent boxes → shared vertical edge
    if (r1 == r2) {
        int row = r1;
        int col = std::min(c1, c2) + 1;

        // Bounds check
        if (row >= 0 && row < board.rows && col >= 0 && col < (int)board.verticalLines[0].size()) {
            if (board.verticalLines[row][col] == 0) { // not drawn yet
                Move shared(row, col, /*isHorizontal=*/false);
                return shared;
            }
        }
    }
    // Case 2: vertically adjacent boxes → shared horizontal edge
    else if (c1 == c2) {
        int row = std::min(r1, r2) + 1;
        int col = c1;

        // Bounds check
        if (row >= 0 && row < (int)board.horizontalLines.size() && col >= 0 && col < board.cols) {
            if (board.horizontalLines[row][col] == 0) { // not drawn yet
                Move shared(row, col, /*isHorizontal=*/true);
                return shared;
            }
        }
    }

    return std::nullopt;
}

// Finds a neutral (non-capturing) outer edge for a 2–2 chain before sacrifice.
optional<Move> findNeutralEdgeForTwoTwo(const Board& board, pair<int, int> boxA,
                                        pair<int, int> boxB) {
    int r1 = boxA.first, c1 = boxA.second;
    int r2 = boxB.first, c2 = boxB.second;

    // Must be adjacent boxes
    if (abs(r1 - r2) + abs(c1 - c2) != 1) return std::nullopt;

    // Horizontal chain (side-by-side)
    if (r1 == r2) {
        int row = r1;
        int leftCol = min(c1, c2);
        int rightCol = max(c1, c2);

        // Leftmost outer vertical edge
        if (board.verticalLines[row][leftCol] == 0) return Move{row, leftCol, false};

        // Rightmost outer vertical edge
        if (board.verticalLines[row][rightCol + 1] == 0) return Move{row, rightCol + 1, false};

        // Top horizontal edges
        if (board.horizontalLines[row][leftCol] == 0) return Move{row, leftCol, true};
        if (board.horizontalLines[row][rightCol] == 0) return Move{row, rightCol, true};

        // Bottom horizontal edges
        if (board.horizontalLines[row + 1][leftCol] == 0) return Move{row + 1, leftCol, true};
        if (board.horizontalLines[row + 1][rightCol] == 0) return Move{row + 1, rightCol, true};
    }

    // Vertical chain (stacked)
    else if (c1 == c2) {
        int col = c1;
        int topRow = min(r1, r2);
        int botRow = max(r1, r2);

        // Top outer horizontal edge
        if (board.horizontalLines[topRow][col] == 0) return Move{topRow, col, true};

        // Bottom outer horizontal edge
        if (board.horizontalLines[botRow + 1][col] == 0) return Move{botRow + 1, col, true};

        // Left vertical edges
        if (board.verticalLines[topRow][col] == 0) return Move{topRow, col, false};
        if (board.verticalLines[botRow][col] == 0) return Move{botRow, col, false};

        // Right vertical edges
        if (board.verticalLines[topRow][col + 1] == 0) return Move{topRow, col + 1, false};
        if (board.verticalLines[botRow][col + 1] == 0) return Move{botRow, col + 1, false};
    }

    return std::nullopt;
}

Move solveEndgame(Board& board, PlayerSide playerSide) {
    // Reuse cached bit context and chain detection
    BitBoardContext bitCtx = getCachedBitContext(board);
    ChainInfo chainInfo = findChains(board, bitCtx);
    vector<Move> validMoves = getCachedValidMoves(board);

    if (validMoves.empty()) {
        return Move{-1, -1, true};
    }

    int numChains = static_cast<int>(chainInfo.chains.size());

    // Count how many 2-length chains exist (for parity decisions)
    // Count true, live 2-length chains (both boxes still exactly 2-sided)
    int twoLengthChainsCount = 0;
    for (const auto& entry : chainInfo.chains) {
        const auto& boxes = entry.second;
        if ((int)boxes.size() == 2) {
            bool bothTwoSided = true;
            for (auto& box : boxes) {
                int sides = boxSideCount(bitCtx, box.first, box.second);
                if (sides != 2) {
                    bothTwoSided = false;
                    break;
                }
            }
            if (bothTwoSided) ++twoLengthChainsCount;
        }
    }

    // Collect capturing moves
    vector<Move> capturingMoves;
    for (const auto& move : validMoves) {
        if (board.isCapturingMove(move)) capturingMoves.push_back(move);
    }

    // If there are capturing moves, decide how to handle them
    if (!capturingMoves.empty()) {
        // Special case: Exactly 2 capturing moves - try 4-box double-cross or pick smaller chain
        if (capturingMoves.size() == 2 && numChains > 1) {
            ChainAnalysis analysis = analyzeChainFromCapture(board, capturingMoves[0], bitCtx);

            if (analysis.valid && analysis.totalBoxes == 4) {
                // Count 2-sided and 3-sided boxes in the chain
                vector<pair<int, int>> twoSidedBoxes, threeSidedBoxes;
                for (const auto& box : analysis.allBoxes) {
                    int sides = boxSideCount(bitCtx, box.first, box.second);
                    if (sides == 2)
                        twoSidedBoxes.push_back(box);
                    else if (sides == 3)
                        threeSidedBoxes.push_back(box);
                }

                if (twoSidedBoxes.size() == 2 && threeSidedBoxes.size() == 2) {
                    auto dcMove = findCommonEdgeForFour(board, twoSidedBoxes[0], twoSidedBoxes[1]);
                    if (dcMove.has_value()) {
                        Log("[Phase 2] 4-box double-cross detected (3-2-2-3 pattern)");
                        return dcMove.value();
                    }
                }
            }

            // Fallback: choose the capture with smallest chain
            ChainAnalysis analysis1 = analyzeChainFromCapture(board, capturingMoves[0], bitCtx);
            ChainAnalysis analysis2 = analyzeChainFromCapture(board, capturingMoves[1], bitCtx);

            if (analysis1.valid && analysis2.valid) {
                if (analysis1.totalBoxes <= analysis2.totalBoxes) {
                    Log("[Phase 2] 2 captures, choosing smaller chain (size=" +
                        to_string(analysis1.totalBoxes) + ")");
                    return capturingMoves[0];
                } else {
                    Log("[Phase 2] 2 captures, choosing smaller chain (size=" +
                        to_string(analysis2.totalBoxes) + ")");
                    return capturingMoves[1];
                }
            }

            Log("[Phase 2] 2 captures but no 4-box double-cross, playing first capture");
            return capturingMoves[0];
        }

        // If more than 2 capturing moves, choose one with smallest resulting chain
        if (capturingMoves.size() > 2) {
            Move bestCapture = capturingMoves[0];
            int smallestChain = INT_MAX;
            for (const auto& cap : capturingMoves) {
                ChainAnalysis analysis = analyzeChainFromCapture(board, cap, bitCtx);
                if (analysis.valid && analysis.totalBoxes < smallestChain) {
                    smallestChain = analysis.totalBoxes;
                    bestCapture = cap;
                }
            }
            Log("[Phase 2] Multiple captures available, choosing smallest chain (size=" +
                to_string(smallestChain) + ")");
            return bestCapture;
        }

        // Only one capturing move: analyze it
        Move firstCapture = capturingMoves[0];
        ChainAnalysis analysis = analyzeChainFromCapture(board, firstCapture, bitCtx);

        if (analysis.valid) {
            // If chain > 2, simply capture
            if (analysis.totalBoxes > 2) {
                Log("[Phase 2] Chain > 2 boxes, capturing greedily");
                return firstCapture;
            }

            // Modified 2-box (2-3) logic with parity awareness
            else if (analysis.totalBoxes == 2 && numChains > 1) {
                // Identify the 2–3 pattern
                pair<int, int> twoSided{-1, -1}, threeSided{-1, -1};
                for (const auto& box : analysis.allBoxes) {
                    int sides = boxSideCount(bitCtx, box.first, box.second);
                    if (sides == 2 && twoSided.first == -1)
                        twoSided = box;
                    else if (sides == 3 && threeSided.first == -1)
                        threeSided = box;
                }

                if (twoSided.first != -1 && threeSided.first != -1) {
                    auto neutralOpt =
                        findDoubleCrossMoveForTwo(board, bitCtx, twoSided, threeSided);
                    auto commonOpt = findCommonEdgeForTwo(board, twoSided, threeSided);

                    // Simulate once: after we capture both boxes
                    auto simulateAfterCapture = [&](const Move& m) -> int {
                        Board temp = board;
                        makeMoveInc(temp, m, playerSide);

                        // Continue capturing greedily (we keep control)
                        BitBoardContext tempCtx = buildBitContext(temp);
                        Move cap = findFirstCapturingMove(temp, tempCtx);
                        while (cap.row != -1) {
                            makeMoveInc(temp, cap, playerSide);
                            tempCtx = buildBitContext(temp);
                            cap = findFirstCapturingMove(temp, tempCtx);
                        }

                        tempCtx = buildBitContext(temp);
                        ChainInfo futureChains = findChains(temp, tempCtx);

                        int effectiveTwoChains =
                            countEffectiveTwoChains(temp, tempCtx, futureChains);
                        return effectiveTwoChains;
                    };

                    int futureTwoChainCount = -1;
                    if (neutralOpt.has_value() || commonOpt.has_value()) {
                        Move simMove =
                            neutralOpt.has_value() ? neutralOpt.value() : commonOpt.value();
                        futureTwoChainCount = simulateAfterCapture(simMove);
                    }

                    // Parity rule (we're still in control): Even → NEUTRAL, Odd → COMMON
                    Move chosen = firstCapture;
                    if ((futureTwoChainCount) == 1) {
                        // Odd parity → COMMON
                        if (commonOpt.has_value()) {
                            chosen = commonOpt.value();
                            Log("[Phase 2] Predictive capture parity (odd) → COMMON edge " +
                                to_string(futureTwoChainCount) + " two-chains remain");
                        } else if (neutralOpt.has_value()) {
                            chosen = neutralOpt.value();
                            Log("[Phase 2] Predictive capture parity (odd) → fallback NEUTRAL "
                                "edge");
                        }

                    } else {
                        // Even parity → NEUTRAL
                        if (neutralOpt.has_value()) {
                            chosen = neutralOpt.value();
                            Log("[Phase 2] Predictive capture parity (even) → NEUTRAL edge " +
                                to_string(futureTwoChainCount) + " two-chains remain");
                        } else if (commonOpt.has_value()) {
                            chosen = commonOpt.value();
                            Log("[Phase 2] Predictive capture parity (even) → fallback COMMON "
                                "edge");
                        }
                    }

                    return chosen;
                }

                // Default fallback
                Log("[Phase 2] 2–3 pattern detected but no valid double-cross edges");
                return firstCapture;
            }

            // Default capture when analysis valid and no special cases
            else {
                Log("[Phase 2] Capturing (chain analysis valid but no special case)");
                Log("Number of chains on board: " + to_string(numChains));
                Log("Total Boxes in chain: " + to_string(analysis.totalBoxes));
                return firstCapture;
            }
        } else {
            // Chain analysis failed, but we still have capture — take it
            Log("[Phase 2] Chain analysis failed but capturing move available - capturing anyway");
            return firstCapture;
        }
    }

    // No capturing moves: sacrifice smallest chain if chains exist
    if (!chainInfo.chains.empty()) {
        Move sacrifice = openSmallestChain(board, chainInfo, playerSide);
        if (sacrifice.row != -1) {
            Log("[Phase 2] Sacrificing smallest chain");
            return sacrifice;
        }
    }

    // Fallback: return first valid move
    return validMoves.front();
}

// Safe move scoring
int scoreSafeMove(const vector<pair<int, int>>& adjacentBoxes, const set<int>& twoSidedBoxes,
                  DSU& dsu, int cols) {
    if (adjacentBoxes.empty()) return 0;

    vector<int> chainRoots;
    for (auto [gridRow, gridCol] : adjacentBoxes) {
        int idx = boxId(gridRow, gridCol, cols);
        if (twoSidedBoxes.count(idx)) {
            chainRoots.push_back(dsu.find(idx));
        }
    }

    int twoSidedCount = chainRoots.size();
    if (twoSidedCount == 0) return 0;
    if (twoSidedCount == 1) return 1;
    if (chainRoots.size() >= 2 && chainRoots[0] == chainRoots[1]) return 2;
    return 3;
}

void Agent::init() { matchSeed = chrono::steady_clock::now().time_since_epoch().count(); }

namespace {
class EndgameSearch {
  public:
    using Clock = std::chrono::steady_clock;
    static constexpr int maxEdges = 36;

    EndgameSearch(const Board& board, const vector<Move>& moves, Clock::time_point deadline)
        : deadline(deadline), moveCount(static_cast<int>(moves.size())) {
        if (moveCount <= denseMaxEdges) {
            bounds.resize(std::size_t{1} << moveCount);
        } else {
            sparse = true;
            keys.assign(kSparseSize, 0);
            lower.assign(kSparseSize, 0);
            upper.assign(kSparseSize, 0);
        }
        vector<array<int, 2>> edgeIds;
        for (int index = 0; index < moveCount; ++index) {
            const Move& move = moves[index];
            const int below = move.row < board.rows - 1 && move.col < board.cols - 1
                                  ? move.row * (board.cols - 1) + move.col
                                  : -1;
            const int other =
                move.isHorizontal
                    ? (move.row > 0 ? (move.row - 1) * (board.cols - 1) + move.col : -1)
                    : (move.col > 0 ? move.row * (board.cols - 1) + move.col - 1 : -1);
            edgeIds.push_back({below, other});
        }
        vector<uint64_t> boxMasks((board.rows - 1) * (board.cols - 1));
        for (int index = 0; index < moveCount; ++index) {
            for (int box : edgeIds[index]) {
                if (box >= 0) boxMasks[box] |= uint64_t{1} << index;
            }
        }
        for (int index = 0; index < moveCount; ++index) {
            for (int side = 0; side < 2; ++side) {
                const int box = edgeIds[index][side];
                adjacent[index][side] = box >= 0 ? boxMasks[box] : 0;
            }
        }
    }

    std::optional<std::pair<int, int>> solve(bool useCache = true) {
        int bestEdge = -1;
        const uint64_t remaining = (uint64_t{1} << moveCount) - 1;
        const int value = search(remaining, -infinity, infinity, useCache, &bestEdge);
        if (interrupted || bestEdge < 0) return std::nullopt;
        return std::pair{bestEdge, value};
    }

  private:
    static constexpr int denseMaxEdges = 22;
    static constexpr int infinity = 2 * maxEdges + 1;
    static constexpr int sparseBits = 22;
    static constexpr uint32_t kSparseSize = uint32_t{1} << sparseBits;
    struct Bounds {
        int8_t lower = -infinity;
        int8_t upper = infinity;
    };
    struct Candidate {
        int edge;
        int captures;
        int priority;
    };

    uint32_t sparseIndex(uint64_t remaining) const {
        return static_cast<uint32_t>((remaining * 11400714819323198485ull) >> (64 - sparseBits));
    }

    bool readSparse(uint64_t remaining, int8_t& lowerBound, int8_t& upperBound) const {
        const uint32_t idx = sparseIndex(remaining);
        if (keys[idx] != remaining) return false;
        lowerBound = lower[idx];
        upperBound = upper[idx];
        return true;
    }

    void updateSparse(uint64_t remaining, int best, int originalAlpha, int beta) {
        const uint32_t idx = sparseIndex(remaining);
        if (keys[idx] != remaining) {
            keys[idx] = remaining;
            lower[idx] = -infinity;
            upper[idx] = infinity;
        }
        if (best > originalAlpha) lower[idx] = max(lower[idx], static_cast<int8_t>(best));
        if (best < beta) upper[idx] = min(upper[idx], static_cast<int8_t>(best));
    }

    int search(uint64_t remaining, int alpha, int beta, bool useCache, int* bestEdge = nullptr) {
        if ((nodes++ & 255u) == 0 && Clock::now() >= deadline) interrupted = true;
        if (interrupted || !remaining) return 0;

        if (useCache && !bestEdge) {
            if (sparse) {
                int8_t lowerBound = -infinity, upperBound = infinity;
                if (readSparse(remaining, lowerBound, upperBound)) {
                    if (lowerBound == upperBound || lowerBound >= beta) return lowerBound;
                    if (upperBound <= alpha) return upperBound;
                }
            } else {
                auto& entry = bounds[static_cast<size_t>(remaining)];
                if (entry.lower == entry.upper || entry.lower >= beta) return entry.lower;
                if (entry.upper <= alpha) return entry.upper;
            }
        }
        const int originalAlpha = alpha;
        array<Candidate, maxEdges> candidates;
        int count = 0;
        for (uint64_t pending = remaining; pending; pending &= pending - 1) {
            const int edge = std::countr_zero(pending);
            const uint64_t edgeBit = uint64_t{1} << edge;
            int captures = 0;
            int gifts = 0;
            for (uint64_t box : adjacent[edge]) {
                const uint64_t missing = remaining & box;
                captures += missing == edgeBit;
                gifts += std::popcount(missing) == 2;
            }
            candidates[count++] = {edge, captures, 3 * captures - gifts};
        }
        std::sort(candidates.begin(), candidates.begin() + count,
                  [](const Candidate& lhs, const Candidate& rhs) {
                      if (lhs.priority != rhs.priority) return lhs.priority > rhs.priority;
                      return lhs.edge < rhs.edge;
                  });
        int best = -infinity;
        for (int index = 0; index < count; ++index) {
            const auto [edge, captures, priority] = candidates[index];
            const uint64_t child = remaining ^ (uint64_t{1} << edge);
            const int value =
                captures ? captures + search(child, alpha - captures, beta - captures, useCache)
                         : -search(child, -beta, -alpha, useCache);
            if (interrupted) return 0;
            if (value > best) {
                best = value;
                if (bestEdge) *bestEdge = edge;
            }
            alpha = std::max(alpha, value);
            if (alpha >= beta) break;
        }
        if (useCache) {
            if (sparse) {
                updateSparse(remaining, best, originalAlpha, beta);
            } else {
                auto& entry = bounds[static_cast<size_t>(remaining)];
                if (best > originalAlpha)
                    entry.lower = std::max(entry.lower, static_cast<int8_t>(best));
                if (best < beta) entry.upper = std::min(entry.upper, static_cast<int8_t>(best));
            }
        }
        return best;
    }

    Clock::time_point deadline;
    vector<Bounds> bounds;
    vector<uint64_t> keys;
    vector<int8_t> lower;
    vector<int8_t> upper;
    bool sparse = false;
    int moveCount = 0;
    array<array<uint64_t, 2>, maxEdges> adjacent{};
    unsigned nodes = 0;
    bool interrupted = false;
};
} // namespace

struct OpeningMoves {
    Move capture{0, 0, true};
    bool hasCapture = false;
    vector<Move> safe;
    Move sacrifice{0, 0, true};
    bool hasSacrifice = false;
};

static OpeningMoves rankOpeningMoves(const Board& board, const BitBoardContext& bitCtx,
                                     const ChainInfo& chainInfo) {
    const int boxCount = max(1, (board.rows - 1) * (board.cols - 1));
    vector<int> chainLengths(boxCount, 1);
    for (const auto& [root, boxes] : chainInfo.chains) {
        for (const auto& [row, col] : boxes) {
            const int box = boxId(row, col, board.cols);
            if (box >= 0 && box < boxCount) {
                chainLengths[box] = static_cast<int>(boxes.size());
            }
        }
    }

    OpeningMoves best;
    int bestCaptureCount = -1;
    int bestCaptureHistory = 0;
    int shortestChain = INT_MAX;
    int bestSacrificeHistory = 0;
    double bestSafeScore = -1e300;

    auto consider = [&](const Move& move) {
        int captures = 0;
        int openedChain = 0;
        auto checkBox = [&](int row, int col) {
            const int sides = bitCtx.boxSideCounts[row][col];
            if (sides == 3) {
                ++captures;
            } else if (sides == 2) {
                const int box = boxId(row, col, board.cols);
                openedChain = max(openedChain, box >= 0 && box < boxCount ? chainLengths[box] : 1);
            }
        };

        const auto [row, col, horizontal] = move;
        if (horizontal) {
            if (row > 0) checkBox(row - 1, col);
            if (row < board.rows - 1) checkBox(row, col);
        } else {
            if (col > 0) checkBox(row, col - 1);
            if (col < board.cols - 1) checkBox(row, col);
        }

        const int history = histGet(encodeMoveKey(move, board.rows, board.cols));
        if (captures > 0) {
            const bool winsTie = history > bestCaptureHistory ||
                                 (history == bestCaptureHistory && moveLess(move, best.capture));
            if (!best.hasCapture || captures > bestCaptureCount ||
                (captures == bestCaptureCount && winsTie)) {
                best.capture = move;
                best.hasCapture = true;
                bestCaptureCount = captures;
                bestCaptureHistory = history;
            }
            return;
        }

        if (openedChain > 0) {
            const bool winsTie =
                history > bestSacrificeHistory ||
                (history == bestSacrificeHistory && moveLess(move, best.sacrifice));
            if (!best.hasSacrifice || openedChain < shortestChain ||
                (openedChain == shortestChain && winsTie)) {
                best.sacrifice = move;
                best.hasSacrifice = true;
                shortestChain = openedChain;
                bestSacrificeHistory = history;
            }
            return;
        }

        const double score = -50.0 + 2.0 * history;
        if (score > bestSafeScore) {
            best.safe.clear();
            bestSafeScore = score;
        }
        if (score == bestSafeScore) {
            best.safe.push_back(move);
        }
    };

    for (int row = 0; row < board.rows; ++row) {
        for (int col = 0; col < board.cols - 1; ++col) {
            if (board.horizontalLines[row][col] == 0) consider(Move{row, col, true});
        }
    }
    for (int row = 0; row < board.rows - 1; ++row) {
        for (int col = 0; col < board.cols; ++col) {
            if (board.verticalLines[row][col] == 0) consider(Move{row, col, false});
        }
    }
    return best;
}

static void resetHeuristicCaches(const Board& board) {
    zobristInit(board.rows, board.cols);

    // The heuristic hashes edges added during its search from a zero baseline.
    _CURRENT_ZOBRIST = 0;
    _CURRENT_ZOBRIST_BOARD = 0;
    _CURRENT_ZOBRIST_SIZE = {board.rows, board.cols};
    _CURRENT_ZOBRIST_SIDE = ZOBRIST_TABLES[_CURRENT_ZOBRIST_SIZE].side;

    _transposition_table.clear();
    _transposition_table.reserve(8192);
    _chains_cache.clear();
    _chains_cache.reserve(512);
    _validMovesCache.clear();
    _validMovesCache.reserve(256);
    _bitContextCache.clear();
    _bitContextCache.reserve(256);
    _validMovesCacheHits = 0;
    _validMovesCacheMisses = 0;
    _bitContextCacheHits = 0;
    _bitContextCacheMisses = 0;
    _BOARD_IS_COMPLETED = false;
}

static void logHeuristicCacheStats() {
    size_t totalCalls = _validMovesCacheHits + _validMovesCacheMisses;
    if (totalCalls > 0) {
        double hitRate = 100.0 * _validMovesCacheHits / totalCalls;
        Log("ValidMoves Cache: " + to_string(_validMovesCacheHits) + " hits, " +
            to_string(_validMovesCacheMisses) + " misses (" + to_string((int)hitRate) +
            "% hit rate)");
    }

    size_t totalContextCalls = _bitContextCacheHits + _bitContextCacheMisses;
    if (totalContextCalls > 0) {
        double contextHitRate = 100.0 * _bitContextCacheHits / totalContextCalls;
        Log("BitContext Cache: " + to_string(_bitContextCacheHits) + " hits, " +
            to_string(_bitContextCacheMisses) + " misses (" + to_string((int)contextHitRate) +
            "% hit rate)");
    }
}

static Move firstFreeEdge(const Board& board) {
    for (int row = 0; row < board.rows; ++row) {
        for (int col = 0; col < board.cols - 1; ++col) {
            if (board.horizontalLines[row][col] == 0) return Move{row, col, true};
        }
    }
    for (int row = 0; row < board.rows - 1; ++row) {
        for (int col = 0; col < board.cols; ++col) {
            if (board.verticalLines[row][col] == 0) return Move{row, col, false};
        }
    }
    return Move{-1, -1, true};
}

static Move pickSafeMove(const Board& board, const vector<Move>& safeMoves) {
    uint64_t seed = matchSeed ^ _CURRENT_ZOBRIST; // Full zobrist including turn

    // Mix in the tied moves and the distribution of horizontal edges.
    for (const auto& m : safeMoves) {
        uint64_t moveHash = ((uint64_t)m.row << 48) | ((uint64_t)m.col << 32) |
                            ((uint64_t)m.isHorizontal << 16) | (uint64_t)safeMoves.size();
        seed ^= moveHash * 0x517cc1b727220a95ULL;
    }

    int topHalf = 0, bottomHalf = 0;
    for (int r = 0; r < board.rows / 2; ++r) {
        for (int c = 0; c < board.cols - 1; ++c) {
            topHalf += board.horizontalLines[r][c];
        }
    }
    for (int r = board.rows / 2; r < board.rows; ++r) {
        for (int c = 0; c < board.cols - 1; ++c) {
            bottomHalf += board.horizontalLines[r][c];
        }
    }
    seed ^= ((uint64_t)topHalf << 32) | (uint64_t)bottomHalf;

    _phase1_rng.seed(seed);

    // Randomly select from all safe moves with equal best score
    uniform_int_distribution<size_t> dist(0, safeMoves.size() - 1);
    size_t selectedIdx = dist(_phase1_rng);
    const Move move = safeMoves[selectedIdx];
    Log("[Phase 1] Safe move (selected " + to_string(selectedIdx + 1) + " of " +
        to_string(safeMoves.size()) + " equal moves)");
    return move;
}

static Move chooseOpeningMove(const Board& board, const OpeningMoves& opening) {
    Move move;
    if (opening.hasCapture) {
        move = opening.capture;
        Log("[Phase 1] Capture");
    } else if (!opening.safe.empty()) {
        move = pickSafeMove(board, opening.safe);
    } else {
        move = opening.hasSacrifice ? opening.sacrifice : firstFreeEdge(board);
    }
    histInc(encodeMoveKey(move, board.rows, board.cols));
    return move;
}

static int twoChainsAfterCapture(Board board, const Move& move, PlayerSide playerSide) {
    makeMoveInc(board, move, playerSide);

    // Opponent greedily captures until no capturing move remains
    BitBoardContext tempCtx = buildBitContext(board);
    Move cap = findFirstCapturingMove(board, tempCtx);
    while (cap.row != -1) {
        makeMoveInc(board, cap,
                    (playerSide == PlayerSide::FIRST_PLAYER) ? PlayerSide::SECOND_PLAYER
                                                             : PlayerSide::FIRST_PLAYER);
        tempCtx = buildBitContext(board);
        cap = findFirstCapturingMove(board, tempCtx);
    }

    // Analyze resulting chain structure
    tempCtx = buildBitContext(board);
    ChainInfo futureChains = findChains(board, tempCtx);

    // Count "effective" 2-chains, merging bridge-linked ones
    int effectiveTwoChains = countEffectiveTwoChains(board, tempCtx, futureChains);
    return effectiveTwoChains;
}

static Move refineTwoBoxSacrifice(const Board& board, const BitBoardContext& bitCtx,
                                  Move endgameMove, PlayerSide playerSide) {
    const auto [givesAway, boxes] = calculateResultingChainWithBoxes(board, endgameMove, bitCtx);
    if (givesAway != 2 || boxes.size() != 2) return endgameMove;

    const auto neutralOpt = findNeutralEdgeForTwoTwo(board, boxes[0], boxes[1]);
    const auto commonOpt = findCommonEdgeForTwo(board, boxes[0], boxes[1]);
    if (!neutralOpt && !commonOpt) return endgameMove;

    const Move probe = neutralOpt ? *neutralOpt : *commonOpt;
    const int futureTwoChainCount = twoChainsAfterCapture(board, probe, playerSide);

    // An odd number of remaining two-chains favors the neutral edge.
    Move chosen = endgameMove;
    if ((futureTwoChainCount % 2) == 1) {
        if (neutralOpt.has_value()) {
            chosen = neutralOpt.value();
            Log("[Phase 2] Predictive parity (odd future) → NEUTRAL edge " +
                to_string(futureTwoChainCount) + " effective chains remain");
        } else if (commonOpt.has_value()) {
            chosen = commonOpt.value();
            Log("[Phase 2] Predictive parity (odd future) → fallback COMMON edge");
        }
    } else {
        if (commonOpt.has_value()) {
            chosen = commonOpt.value();
            Log("[Phase 2] Predictive parity (even future) → COMMON edge " +
                to_string(futureTwoChainCount) + " effective chains remain");
        } else if (neutralOpt.has_value()) {
            chosen = neutralOpt.value();
            Log("[Phase 2] Predictive parity (even future) → fallback NEUTRAL "
                "edge");
        }
    }
    return board.isValidMove(chosen) ? chosen : endgameMove;
}

static Move chooseHeuristicEndgame(Board& board, PlayerSide playerSide,
                                   const BitBoardContext& bitCtx, const OpeningMoves& opening) {
    Log("[PHASE 2] Endgame mode");
    const Move move = solveEndgame(board, playerSide);
    if (!board.isValidMove(move)) {
        if (opening.hasSacrifice) return opening.sacrifice;
        return opening.hasCapture ? opening.capture : firstFreeEdge(board);
    }
    if (findFirstCapturingMove(board, bitCtx).row != -1) {
        Log("[Phase 2] Using move from solveEndgame");
        return move;
    }
    return refineTwoBoxSacrifice(board, bitCtx, move, playerSide);
}

static Move chooseHeuristicMove(Board board, PlayerSide playerSide) {

    resetHeuristicCaches(board);

    BitBoardContext bitCtx = buildBitContext(board);

    // Check if board is completed early to avoid unnecessary work
    if (boardIsCompleted(board)) {
        return Move{0, 0, true};
    }

    // Early exit check without allocating full validMoves vector
    if (!hasValidMoves(board)) {
        return Move{0, 0, true};
    }

    ChainInfo chainInfo = findChains(board, bitCtx);

    // Initialize chain lookup cache for this turn
    _cached_chain_lookup = buildChainLookup(chainInfo.chains);
    _cached_chains_ptr = &chainInfo.chains;

    const auto opening = rankOpeningMoves(board, bitCtx, chainInfo);
    const Move selectedMove = !chainInfo.chains.empty() && opening.safe.empty()
                                  ? chooseHeuristicEndgame(board, playerSide, bitCtx, opening)
                                  : chooseOpeningMove(board, opening);

    logHeuristicCacheStats();
    return selectedMove;
}

namespace lab {
using Clock = std::chrono::steady_clock;

struct Config {
    int searchEdges = EndgameSearch::maxEdges;
    int moveMsCap = 600;
    int maxCandidates = 64;
    bool exactCaptureOnly = false;
    int exactMin = -1;
};

inline const Config& config() {
    static const Config cfg = [] {
        Config c;
        if (const char* v = getenv("LAB_SEARCH_EDGES")) c.searchEdges = max(0, min(36, atoi(v)));
        if (const char* v = getenv("LAB_MOVE_MS")) c.moveMsCap = max(10, atoi(v));
        if (const char* v = getenv("LAB_CANDIDATES")) c.maxCandidates = max(2, atoi(v));
        c.exactCaptureOnly = getenv("LAB_EXACT_CAPTURE") != nullptr;
        if (const char* v = getenv("LAB_EXACT_MIN")) c.exactMin = max(0, atoi(v));
        return c;
    }();
    return cfg;
}

// Compact board representation for fast playouts. Edge order: all horizontal
// edges (rows * (cols - 1)), then all vertical edges ((rows - 1) * cols).
struct FastState {
    int rows = 0;
    int cols = 0;
    vector<uint8_t> drawn;
    vector<uint8_t> sides;
    vector<array<int, 2>> edgeBox;
    vector<array<int, 4>> boxEdges;
    int remaining = 0;
    int scores[2] = {0, 0};
    int turn = 0;
    // Incremental policy index: edge classes 0=safe, 1=threat, 2=cap1, 3=cap2, 255=drawn.
    // Keeps rollouts O(1) per step instead of rescanning every edge.
    vector<uint8_t> edgeClass;
    vector<int> safeList, threatList, cap1List, cap2List;
    vector<int> safePos, threatPos, cap1Pos, cap2Pos;
    vector<int> twoSidedList, twoSidedPos;
    int unclaimedBoxes = 0; // boxes with fewer than 4 drawn sides
    int twoSidedBoxes = 0;  // boxes with exactly 2 drawn sides

    int edgeCount() const { return static_cast<int>(drawn.size()); }
};

inline void removeEdgeFromList(FastState& s, int e, uint8_t cls) {
    vector<int>* list = nullptr;
    vector<int>* pos = nullptr;
    if (cls == 0) {
        list = &s.safeList;
        pos = &s.safePos;
    } else if (cls == 1) {
        list = &s.threatList;
        pos = &s.threatPos;
    } else if (cls == 2) {
        list = &s.cap1List;
        pos = &s.cap1Pos;
    } else if (cls == 3) {
        list = &s.cap2List;
        pos = &s.cap2Pos;
    } else
        return;
    const int p = (*pos)[e];
    if (p < 0) return;
    const int last = list->back();
    (*list)[p] = last;
    (*pos)[last] = p;
    list->pop_back();
    (*pos)[e] = -1;
}

inline void pushEdgeToList(FastState& s, int e, uint8_t cls) {
    vector<int>* list = nullptr;
    vector<int>* pos = nullptr;
    if (cls == 0) {
        list = &s.safeList;
        pos = &s.safePos;
    } else if (cls == 1) {
        list = &s.threatList;
        pos = &s.threatPos;
    } else if (cls == 2) {
        list = &s.cap1List;
        pos = &s.cap1Pos;
    } else if (cls == 3) {
        list = &s.cap2List;
        pos = &s.cap2Pos;
    } else
        return;
    (*pos)[e] = static_cast<int>(list->size());
    list->push_back(e);
}

inline void setEdgeClass(FastState& s, int e, uint8_t newCls) {
    const uint8_t old = s.edgeClass[e];
    if (old == newCls) return;
    if (old <= 3) removeEdgeFromList(s, e, old);
    s.edgeClass[e] = newCls;
    if (newCls <= 3) pushEdgeToList(s, e, newCls);
}

inline uint8_t classifyEdge(const FastState& s, int e) {
    int caps = 0, threat = 0;
    for (int k = 0; k < 2; ++k) {
        const int b = s.edgeBox[e][k];
        if (b < 0) continue;
        const int sc = s.sides[b];
        if (sc == 3)
            ++caps;
        else if (sc == 2)
            ++threat;
    }
    if (caps >= 2) return 3;
    if (caps == 1) return 2;
    return threat > 0 ? 1 : 0;
}

inline void refreshEdgeClass(FastState& s, int e) {
    if (s.drawn[e]) return;
    setEdgeClass(s, e, classifyEdge(s, e));
}

inline void initPolicyState(FastState& s) {
    const int E = s.edgeCount();
    const int B = static_cast<int>(s.sides.size());
    s.edgeClass.assign(E, 255);
    s.safePos.assign(E, -1);
    s.threatPos.assign(E, -1);
    s.cap1Pos.assign(E, -1);
    s.cap2Pos.assign(E, -1);
    s.safeList.clear();
    s.threatList.clear();
    s.cap1List.clear();
    s.cap2List.clear();
    s.twoSidedList.clear();
    s.twoSidedPos.assign(B, -1);
    s.unclaimedBoxes = 0;
    s.twoSidedBoxes = 0;
    for (int b = 0; b < B; ++b) {
        const uint8_t sc = s.sides[b];
        if (sc < 4) ++s.unclaimedBoxes;
        if (sc == 2) {
            ++s.twoSidedBoxes;
            s.twoSidedPos[b] = static_cast<int>(s.twoSidedList.size());
            s.twoSidedList.push_back(b);
        }
    }
    for (int e = 0; e < E; ++e) {
        if (!s.drawn[e]) refreshEdgeClass(s, e);
    }
}

inline void copyMutableState(FastState& d, const FastState& s) {
    d.drawn.assign(s.drawn.begin(), s.drawn.end());
    d.sides.assign(s.sides.begin(), s.sides.end());
    d.edgeClass.assign(s.edgeClass.begin(), s.edgeClass.end());
    d.safePos.assign(s.safePos.begin(), s.safePos.end());
    d.threatPos.assign(s.threatPos.begin(), s.threatPos.end());
    d.cap1Pos.assign(s.cap1Pos.begin(), s.cap1Pos.end());
    d.cap2Pos.assign(s.cap2Pos.begin(), s.cap2Pos.end());
    d.safeList.assign(s.safeList.begin(), s.safeList.end());
    d.threatList.assign(s.threatList.begin(), s.threatList.end());
    d.cap1List.assign(s.cap1List.begin(), s.cap1List.end());
    d.cap2List.assign(s.cap2List.begin(), s.cap2List.end());
    d.twoSidedList.assign(s.twoSidedList.begin(), s.twoSidedList.end());
    d.twoSidedPos.assign(s.twoSidedPos.begin(), s.twoSidedPos.end());
    d.remaining = s.remaining;
    d.scores[0] = s.scores[0];
    d.scores[1] = s.scores[1];
    d.turn = s.turn;
    d.unclaimedBoxes = s.unclaimedBoxes;
    d.twoSidedBoxes = s.twoSidedBoxes;
}

inline int edgeFromMove(const Move& m, int rows, int cols) {
    if (m.isHorizontal) return m.row * (cols - 1) + m.col;
    return rows * (cols - 1) + m.row * cols + m.col;
}

inline FastState buildFastState(const Board& board, PlayerSide me) {
    FastState s;
    s.rows = board.rows;
    s.cols = board.cols;
    const int rows = board.rows;
    const int cols = board.cols;
    const int boxRows = rows - 1;
    const int boxCols = cols - 1;
    const int hCount = rows * (cols - 1);
    const int vCount = boxRows * cols;
    const int E = hCount + vCount;
    s.drawn.assign(E, 0);
    s.sides.assign(max(0, boxRows * boxCols), 0);
    s.edgeBox.assign(E, array<int, 2>{-1, -1});
    s.boxEdges.assign(max(0, boxRows * boxCols), array<int, 4>{-1, -1, -1, -1});

    auto boxIdFast = [boxCols](int r, int c) { return r * boxCols + c; };
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            const int e = r * (cols - 1) + c;
            if (r > 0) s.edgeBox[e][0] = boxIdFast(r - 1, c);
            if (r < boxRows) s.edgeBox[e][1] = boxIdFast(r, c);
            s.drawn[e] = board.horizontalLines[r][c] != 0;
        }
    }
    const int vBase = hCount;
    for (int r = 0; r < boxRows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int e = vBase + r * cols + c;
            if (c > 0) s.edgeBox[e][0] = boxIdFast(r, c - 1);
            if (c < boxCols) s.edgeBox[e][1] = boxIdFast(r, c);
            s.drawn[e] = board.verticalLines[r][c] != 0;
        }
    }
    for (int r = 0; r < boxRows; ++r) {
        for (int c = 0; c < boxCols; ++c) {
            const int b = boxIdFast(r, c);
            s.boxEdges[b] = {
                r * (cols - 1) + c,
                (r + 1) * (cols - 1) + c,
                vBase + r * cols + c,
                vBase + r * cols + c + 1,
            };
        }
    }
    for (int e = 0; e < E; ++e) {
        if (!s.drawn[e]) {
            ++s.remaining;
            continue;
        }
        for (int k = 0; k < 2; ++k) {
            const int b = s.edgeBox[e][k];
            if (b >= 0) ++s.sides[b];
        }
    }
    const auto& sc = board.getScores();
    auto scoreOf = [&sc](PlayerSide side) {
        auto it = sc.find(side);
        return it == sc.end() ? 0 : it->second;
    };
    s.scores[0] = scoreOf(me);
    s.scores[1] = scoreOf(me == PlayerSide::FIRST_PLAYER ? PlayerSide::SECOND_PLAYER
                                                         : PlayerSide::FIRST_PLAYER);
    s.turn = 0;
    initPolicyState(s);
    return s;
}

inline uint64_t xorshift(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

inline int applyEdge(FastState& s, int edge) {
    s.drawn[edge] = 1;
    --s.remaining;
    setEdgeClass(s, edge, 255);
    int captures = 0;
    for (int k = 0; k < 2; ++k) {
        const int b = s.edgeBox[edge][k];
        if (b < 0) continue;
        const uint8_t oldSides = s.sides[b];
        const uint8_t newSides = oldSides + 1;
        s.sides[b] = newSides;
        if (newSides == 4) {
            ++captures;
            --s.unclaimedBoxes;
        }
        if (newSides == 2) {
            ++s.twoSidedBoxes;
            s.twoSidedPos[b] = static_cast<int>(s.twoSidedList.size());
            s.twoSidedList.push_back(b);
        } else if (oldSides == 2) {
            --s.twoSidedBoxes;
            const int p = s.twoSidedPos[b];
            if (p >= 0) {
                const int last = s.twoSidedList.back();
                s.twoSidedList[p] = last;
                s.twoSidedPos[last] = p;
                s.twoSidedList.pop_back();
                s.twoSidedPos[b] = -1;
            }
        }
        if ((oldSides == 1 && newSides == 2) || (oldSides == 2 && newSides == 3)) {
            for (int j = 0; j < 4; ++j) {
                const int e = s.boxEdges[b][j];
                if (e < 0 || s.drawn[e]) continue;
                refreshEdgeClass(s, e);
            }
        }
    }
    s.scores[s.turn] += captures;
    if (captures == 0) s.turn ^= 1;
    return captures;
}

inline Move moveFromEdge(int edge, int rows, int cols) {
    const int hCount = rows * (cols - 1);
    if (edge < hCount) return Move{edge / (cols - 1), edge % (cols - 1), true};
    const int t = edge - hCount;
    return Move{t / cols, t % cols, false};
}

// Buzzard-Ciere simple loony endgame solver (arXiv:1305.2156).
// G is a disjoint union of long chains (length >= 3) and even loops (length >= 4).
struct LoonyPosition {
    vector<int> chains;
    vector<int> loops;

    bool empty() const { return chains.empty() && loops.empty(); }
    int num3Chains() const { return static_cast<int>(count(chains.begin(), chains.end(), 3)); }
    int num4Loops() const { return static_cast<int>(count(loops.begin(), loops.end(), 4)); }
};

inline int normalizeMod(int value, int mod) {
    const int r = value % mod;
    return r < 0 ? r + mod : r;
}

inline int loonyTerminalBonus(const LoonyPosition& pos) {
    if (pos.empty()) return 0;
    const bool longChain =
        any_of(pos.chains.begin(), pos.chains.end(), [](int c) { return c >= 4; });
    if (longChain || pos.loops.empty()) return 4;
    if (pos.chains.empty()) return 8;
    return 6;
}

inline int loonyControlledValue(const LoonyPosition& pos) {
    int value = loonyTerminalBonus(pos);
    for (int c : pos.chains)
        value += c - 4;
    for (int l : pos.loops)
        value += l - 8;
    return value;
}

inline void eraseAll(vector<int>& values, int target) {
    values.erase(remove(values.begin(), values.end(), target), values.end());
}

inline void eraseOne(vector<int>& values, int target) {
    const auto it = find(values.begin(), values.end(), target);
    if (it != values.end()) values.erase(it);
}

inline int loonyValue(const LoonyPosition& pos) {
    if (pos.empty()) return 0;
    const int c = loonyControlledValue(pos);
    if (c >= 2) return c;
    const int n3 = pos.num3Chains();
    const int f = pos.num4Loops();

    if (pos.loops.empty()) {
        if (c >= 1) return c;
        return c % 2 == 0 ? 2 : 1;
    }

    if (n3 == 0) {
        if (f == 0) {
            if (c % 2 != 0) return 3;
            return normalizeMod(c, 4) == 2 ? 2 : 4;
        }
        LoonyPosition k = pos;
        eraseAll(k.loops, 4);
        const int d = normalizeMod(loonyValue(k), 8);
        return f % 2 != 0 ? abs(4 - d) : 4 - abs(4 - d);
    }

    if (n3 == 1 && pos.chains.size() == 1) {
        LoonyPosition h;
        h.loops = pos.loops;
        if (loonyValue(h) == 2) return 1;
        if (f == 0) return 3;
        LoonyPosition m = pos;
        eraseAll(m.loops, 4);
        const int d = normalizeMod(loonyValue(m), 8);
        return f % 2 != 0 ? abs(4 - d) : 4 - abs(4 - d);
    }

    if (n3 == 1) {
        if (c % 2 == 0) {
            if (f >= 1) {
                LoonyPosition without4 = pos;
                eraseOne(without4.loops, 4);
                if (loonyControlledValue(without4) == 4) return 0;
            }
            return 2;
        }
        LoonyPosition without3 = pos;
        eraseOne(without3.chains, 3);
        const int valueWithout3 = loonyValue(without3);
        if (valueWithout3 == 2) return 1;
        if (f == 0) return 3;
        LoonyPosition k = pos;
        eraseAll(k.loops, 4);
        const int d = normalizeMod(loonyValue(k), 8);
        return f % 2 != 0 ? abs(4 - d) : 4 - abs(4 - d);
    }

    if (c % 2 == 0) {
        if (f >= 1) {
            LoonyPosition without4 = pos;
            eraseOne(without4.loops, 4);
            if (loonyControlledValue(without4) == 4) return 0;
        }
        return 2;
    }
    return 1;
}

struct LoonyChoice {
    bool loop = false;
    int size = 0;
};

inline LoonyChoice loonyChooseComponent(const LoonyPosition& pos) {
    if (pos.loops.empty()) {
        return {false, *min_element(pos.chains.begin(), pos.chains.end())};
    }
    if (pos.chains.empty()) {
        return {true, *min_element(pos.loops.begin(), pos.loops.end())};
    }
    const int n3 = pos.num3Chains();
    const int f = pos.num4Loops();
    if (n3 == 0) {
        return {true, *min_element(pos.loops.begin(), pos.loops.end())};
    }

    if (n3 == 1 && pos.chains.size() == 1) {
        const int smallestLoop = *min_element(pos.loops.begin(), pos.loops.end());
        LoonyPosition h;
        h.loops = pos.loops;
        if (loonyValue(h) == 2) return {false, 3};
        if (smallestLoop == 6) {
            LoonyPosition k = h;
            eraseOne(k.loops, 6);
            if (loonyValue(k) == 2) return {false, 3};
        }
        return {true, smallestLoop};
    }

    if (n3 == 1) {
        if (loonyControlledValue(pos) <= 1 && f >= 1) {
            LoonyPosition without4 = pos;
            eraseOne(without4.loops, 4);
            LoonyPosition without3 = pos;
            eraseOne(without3.chains, 3);
            const int valueWithout3 = loonyValue(without3);
            if (loonyControlledValue(without4) == 4 || valueWithout3 == 0 || valueWithout3 == 4) {
                return {true, 4};
            }
        }
        return {false, 3};
    }

    if (f >= 1) {
        LoonyPosition without4 = pos;
        eraseOne(without4.loops, 4);
        LoonyPosition without3 = pos;
        eraseOne(without3.chains, 3);
        LoonyPosition without3And4 = without3;
        eraseOne(without3And4.loops, 4);
        if (loonyControlledValue(without4) == 4 || loonyControlledValue(without3) == 4 ||
            loonyControlledValue(without3And4) == 4) {
            return {true, 4};
        }
    }
    return {false, 3};
}

struct LoonyComponent {
    bool loop = false;
    int size = 0;
    vector<int> boxes;
};

struct LoonyBoard {
    LoonyPosition pos;
    vector<LoonyComponent> components;
};

// Returns a decomposition when every unclaimed box has exactly two drawn sides
// and every component is a long chain (>=3) or an even loop (>=4).
inline optional<LoonyBoard> buildLoonyBoard(const FastState& s) {
    const int boxCount = static_cast<int>(s.sides.size());
    for (int b = 0; b < boxCount; ++b) {
        const int sc = s.sides[b];
        if (sc != 2 && sc != 4) return std::nullopt;
    }

    LoonyBoard out;
    vector<uint8_t> visited(boxCount, 0);
    vector<int> stack;
    for (int start = 0; start < boxCount; ++start) {
        if (visited[start] || s.sides[start] != 2) continue;
        LoonyComponent comp;
        stack.clear();
        stack.push_back(start);
        visited[start] = 1;
        bool allDegreeTwo = true;
        while (!stack.empty()) {
            const int b = stack.back();
            stack.pop_back();
            comp.boxes.push_back(b);
            int degree = 0;
            for (int k = 0; k < 4; ++k) {
                const int e = s.boxEdges[b][k];
                if (e < 0 || s.drawn[e]) continue;
                const int other = s.edgeBox[e][0] == b ? s.edgeBox[e][1] : s.edgeBox[e][0];
                if (other < 0 || s.sides[other] != 2) continue;
                ++degree;
                if (!visited[other]) {
                    visited[other] = 1;
                    stack.push_back(other);
                }
            }
            if (degree != 2) allDegreeTwo = false;
        }
        comp.size = static_cast<int>(comp.boxes.size());
        comp.loop = allDegreeTwo && comp.size >= 4 && comp.size % 2 == 0;
        if (!comp.loop && comp.size < 3) return std::nullopt;
        if (comp.loop) {
            out.pos.loops.push_back(comp.size);
        } else {
            out.pos.chains.push_back(comp.size);
        }
        out.components.push_back(std::move(comp));
    }
    return out;
}

inline optional<int> simpleLoonyValue(const FastState& s) {
    const auto board = buildLoonyBoard(s);
    if (!board) return std::nullopt;
    return loonyValue(board->pos);
}

inline optional<int> simpleLoonyRootMargin(const FastState& s) {
    const auto value = simpleLoonyValue(s);
    if (!value) return std::nullopt;
    return s.turn == 0 ? -*value : *value;
}

inline optional<Move> chooseSimpleLoonyMove(const FastState& s) {
    const auto board = buildLoonyBoard(s);
    if (!board || board->pos.empty()) return std::nullopt;
    const LoonyChoice choice = loonyChooseComponent(board->pos);
    const LoonyComponent* target = nullptr;
    for (const auto& comp : board->components) {
        if (comp.loop == choice.loop && comp.size == choice.size) {
            target = &comp;
            break;
        }
    }
    if (!target) return std::nullopt;
    vector<uint8_t> inComp(s.sides.size(), 0);
    for (int b : target->boxes)
        inComp[b] = 1;
    const int edges = static_cast<int>(s.drawn.size());
    for (int e = 0; e < edges; ++e) {
        if (s.drawn[e]) continue;
        const int b0 = s.edgeBox[e][0];
        const int b1 = s.edgeBox[e][1];
        const int in0 = b0 >= 0 && inComp[b0];
        const int in1 = b1 >= 0 && inComp[b1];
        if (target->loop ? (in0 + in1 == 2) : (in0 + in1 == 1)) {
            return moveFromEdge(e, s.rows, s.cols);
        }
    }
    return std::nullopt;
}

// When exactly two linked boxes can be left for the opponent, play the outer
// edge of the pair instead of capturing, so the opponent must take two boxes
// and then open the next component (keeps control).
inline int doubleCrossEdge(const FastState& s, int captureEdge) {
    int boxA = -1, boxB = -1;
    for (int k = 0; k < 2; ++k) {
        const int b = s.edgeBox[captureEdge][k];
        if (b < 0) continue;
        if (s.sides[b] == 3) {
            if (boxA >= 0) return -1;
            boxA = b;
        } else {
            if (boxB >= 0) return -1;
            boxB = b;
        }
    }
    if (boxA < 0 || boxB < 0 || s.sides[boxB] != 2) return -1;
    int outer = -1;
    for (int k = 0; k < 4; ++k) {
        const int e = s.boxEdges[boxB][k];
        if (e < 0 || e == captureEdge) continue;
        if (!s.drawn[e]) {
            if (outer >= 0) return -1;
            outer = e;
        }
    }
    if (outer < 0) return -1;
    for (int k = 0; k < 2; ++k) {
        const int b = s.edgeBox[outer][k];
        if (b < 0 || b == boxB) continue;
        if (s.sides[b] >= 2) return -1;
    }
    if (s.unclaimedBoxes <= 2) return -1;
    return outer;
}

inline int pickPolicyEdge(const FastState& s, uint64_t& rng) {
    if (!s.cap2List.empty() || !s.cap1List.empty()) {
        const auto& capList = !s.cap2List.empty() ? s.cap2List : s.cap1List;
        const int capEdge =
            capList.size() == 1 ? capList[0] : capList[xorshift(rng) % capList.size()];
        const int cross = doubleCrossEdge(s, capEdge);
        if (cross >= 0) return cross;
        return capEdge;
    }
    if (!s.safeList.empty()) {
        const auto& safeList = s.safeList;
        return safeList.size() == 1 ? safeList[0] : safeList[xorshift(rng) % safeList.size()];
    }

    // Forced to open a component: pick the move that gives away the smallest
    // connected group of two-sided boxes (chains/loops).
    const int B = static_cast<int>(s.sides.size());
    static thread_local vector<int> parent;
    static thread_local vector<int> compSize;
    static thread_local vector<int> unsafeList;
    parent.resize(B);
    for (int b : s.twoSidedList)
        parent[b] = b;
    auto findRoot = [&](int x) {
        int r = x;
        while (parent[r] != r)
            r = parent[r];
        while (parent[x] != r) {
            const int next = parent[x];
            parent[x] = r;
            x = next;
        }
        return r;
    };
    auto unite = [&](int a, int b) {
        a = findRoot(a);
        b = findRoot(b);
        if (a != b) parent[a] = b;
    };
    for (int e : s.threatList) {
        const int b0 = s.edgeBox[e][0];
        const int b1 = s.edgeBox[e][1];
        if (b0 >= 0 && b1 >= 0 && s.sides[b0] == 2 && s.sides[b1] == 2) unite(b0, b1);
    }
    compSize.resize(B);
    for (int b : s.twoSidedList)
        compSize[b] = 0;
    for (int b : s.twoSidedList) {
        const int r = findRoot(b);
        parent[b] = r;
        ++compSize[r];
    }
    unsafeList.clear();
    int bestKey = INT_MAX;
    for (int e : s.threatList) {
        int threat = 0, maxComp = 0;
        const int b0 = s.edgeBox[e][0];
        const int b1 = s.edgeBox[e][1];
        if (b0 >= 0 && s.sides[b0] == 2) {
            ++threat;
            maxComp = compSize[parent[b0]];
        }
        if (b1 >= 0 && s.sides[b1] == 2) {
            ++threat;
            maxComp = max(maxComp, compSize[parent[b1]]);
        }
        if (threat == 0) continue;
        const int key = maxComp * 4 + threat;
        if (key < bestKey) {
            bestKey = key;
            unsafeList.clear();
            unsafeList.push_back(e);
        } else if (key == bestKey) {
            unsafeList.push_back(e);
        }
    }
    if (unsafeList.empty()) return -1;
    return unsafeList.size() == 1 ? unsafeList[0] : unsafeList[xorshift(rng) % unsafeList.size()];
}

inline int playout(FastState& s, uint64_t seed) {
    uint64_t rng = seed | 1ULL;
    while (s.remaining > 0) {
        if (s.twoSidedBoxes == s.unclaimedBoxes) {
            if (const auto margin = simpleLoonyRootMargin(s); margin) {
                return s.scores[0] - s.scores[1] + *margin;
            }
        }
        const int edge = pickPolicyEdge(s, rng);
        applyEdge(s, edge);
    }
    return s.scores[0] - s.scores[1];
}

struct RolloutCandidate {
    int edge;
    FastState position;
    int moveIndex;
    long long totalMargin = 0;
    int samples = 0;

    double meanMargin() const {
        return samples ? static_cast<double>(totalMargin) / samples : -1e300;
    }
};

static vector<RolloutCandidate> collectCandidates(const FastState& root,
                                                  const vector<Move>& moves) {
    vector<RolloutCandidate> candidates;
    candidates.reserve(min(static_cast<int>(moves.size()), config().maxCandidates));
    for (int index = 0; index < static_cast<int>(moves.size()); ++index) {
        const int edge = edgeFromMove(moves[index], root.rows, root.cols);
        if (edge < 0 || edge >= root.edgeCount() || root.drawn[edge]) continue;

        // Leave all capture turns to the exact solver or the heuristic.
        const auto kind = classifyEdge(root, edge);
        if (kind >= 2) return {};
        if (kind == 1) continue;

        auto& candidate = candidates.emplace_back(edge, root, index);
        applyEdge(candidate.position, edge);
    }
    return candidates;
}

static void capCandidates(vector<RolloutCandidate>& candidates, int limit) {
    if (static_cast<int>(candidates.size()) <= limit) return;

    const double step = static_cast<double>(candidates.size()) / limit;
    vector<RolloutCandidate> kept;
    kept.reserve(limit);
    for (int index = 0; index < limit; ++index) {
        const auto pick = min(static_cast<size_t>(index * step), candidates.size() - 1);
        kept.push_back(std::move(candidates[pick]));
    }
    candidates = std::move(kept);
}

static void pruneCandidates(vector<RolloutCandidate>& candidates) {
    vector<int> order(candidates.size());
    for (size_t index = 0; index < order.size(); ++index) {
        order[index] = static_cast<int>(index);
    }
    stable_sort(order.begin(), order.end(), [&](int left, int right) {
        const auto& a = candidates[left];
        const auto& b = candidates[right];
        if (a.meanMargin() != b.meanMargin()) return a.meanMargin() > b.meanMargin();
        return a.moveIndex < b.moveIndex;
    });

    const int keep = max(2, (static_cast<int>(candidates.size()) + 1) / 2);
    vector<RolloutCandidate> kept;
    kept.reserve(keep);
    for (int index = 0; index < keep; ++index) {
        kept.push_back(std::move(candidates[order[index]]));
    }
    candidates = std::move(kept);
}

static int rolloutBudgetMs(int remainingMs, long long localRemainingMs) {
    int budget = config().moveMsCap;
    if (remainingMs >= 0) {
        budget = min(budget, max(0, (remainingMs - 500) / 40));
    }
    return min(budget, static_cast<int>(max(0LL, localRemainingMs)));
}

static void sampleCandidates(vector<RolloutCandidate>& candidates, Clock::time_point deadline) {
    constexpr uint64_t seedMultiplier = 0x9e3779b97f4a7c15ULL;
    FastState scratch = candidates.front().position;
    uint64_t seedCounter = seedMultiplier ^ static_cast<uint64_t>(candidates.size()) ^
                           (static_cast<uint64_t>(scratch.rows) << 32) ^
                           static_cast<uint64_t>(scratch.cols);

    for (int round = 0; Clock::now() < deadline; ++round) {
        if (candidates.size() > 1 && candidates.front().samples >= 64) {
            pruneCandidates(candidates);
        }
        const int samplesPerMove = candidates.size() > 24 ? 2 : candidates.size() > 8 ? 4 : 8;
        for (auto& candidate : candidates) {
            for (int sample = 0; sample < samplesPerMove; ++sample) {
                if (Clock::now() >= deadline) return;
                copyMutableState(scratch, candidate.position);
                const uint64_t seed = (++seedCounter * seedMultiplier) ^
                                      (static_cast<uint64_t>(round) << 32) ^ candidate.edge;
                candidate.totalMargin += playout(scratch, seed);
                ++candidate.samples;
            }
        }
    }
}

static optional<Move> chooseRolloutMove(Controller& controller, const vector<Move>& moves,
                                        const FastState& root, Clock::time_point hardDeadline,
                                        long long localRemainingMs) {
    const int budgetMs = rolloutBudgetMs(controller.getTimeMs(), localRemainingMs);
    if (budgetMs <= 0 || moves.empty()) return nullopt;

    auto candidates = collectCandidates(root, moves);
    if (candidates.empty()) return nullopt;
    if (candidates.size() == 1) return moves[candidates.front().moveIndex];

    capCandidates(candidates, config().maxCandidates);
    const auto deadline = min(Clock::now() + chrono::milliseconds(budgetMs), hardDeadline);
    sampleCandidates(candidates, deadline);

    const auto best =
        max_element(candidates.begin(), candidates.end(),
                    [](const auto& a, const auto& b) { return a.meanMargin() < b.meanMargin(); });
    return moves[best->moveIndex];
}
} // namespace lab

static optional<Move> chooseExactMove(Controller& controller, const Board& board,
                                      const vector<Move>& legalMoves,
                                      chrono::steady_clock::time_point hardDeadline,
                                      long long localRemainingMs) {
    if (legalMoves.size() > static_cast<size_t>(lab::config().searchEdges)) return std::nullopt;
    const long long localBudgetMs = max(0LL, localRemainingMs);
    if (localBudgetMs <= 0) return std::nullopt;
    const int remainingMs = controller.getTimeMs();
    if (remainingMs >= 0 && remainingMs < 500) return std::nullopt;

    int searchMs = remainingMs < 0 ? 200 : std::min(200, (remainingMs - 500) / 40);
    searchMs =
        std::min<int>(searchMs, static_cast<int>(std::min<long long>(localBudgetMs, INT_MAX)));
    if (searchMs <= 0) return std::nullopt;
    const auto deadline =
        min(EndgameSearch::Clock::now() + std::chrono::milliseconds(searchMs), hardDeadline);
    EndgameSearch search(board, legalMoves, deadline);
    const auto result = search.solve();
    if (!result) {
        Log("[SEARCH] Deadline reached with " + to_string(legalMoves.size()) + " edges left");
        return std::nullopt;
    }
    const auto [edge, margin] = *result;
    Log("[SEARCH] Exact margin " + to_string(margin) + " with " + to_string(legalMoves.size()) +
        " edges left");
    return legalMoves[edge];
}

static bool shouldSearchExactly(const Board& board, const vector<Move>& moves) {
    const auto& cfg = lab::config();
    const int totalEdges = board.rows * (board.cols - 1) + (board.rows - 1) * board.cols;
    const int bandUpper = min(cfg.searchEdges, (3 * totalEdges + 4) / 5);
    const int bandLower = cfg.exactMin >= 0 ? cfg.exactMin : (2 * totalEdges + 4) / 5;
    const int remainingEdges = static_cast<int>(moves.size());

    if (!cfg.exactCaptureOnly && remainingEdges > bandUpper) return false;
    if (!cfg.exactCaptureOnly && remainingEdges >= bandLower) return true;
    return any_of(moves.begin(), moves.end(),
                  [&](const Move& move) { return board.isCapturingMove(move); });
}

static Move chooseMove(Controller& controller, const Board& board, const vector<Move>& legalMoves,
                       lab::Clock::time_point deadline, long long remainingMs) {
    const Move first = legalMoves.front();
    if (legalMoves.size() == 1) return first;

    const auto side = controller.getMySide();
    const auto root = lab::buildFastState(board, side);
    auto move = lab::chooseSimpleLoonyMove(root);
    if (!move && shouldSearchExactly(board, legalMoves)) {
        move = chooseExactMove(controller, board, legalMoves, deadline, remainingMs);
    }
    if (!move) {
        move = lab::chooseRolloutMove(controller, legalMoves, root, deadline, remainingMs);
    }

    const Move candidate = move ? *move : chooseHeuristicMove(board, side);
    return board.isValidMove(candidate) ? candidate : first;
}

std::pair<bool, Move> makeMove(Controller& controller) {
    const auto start = lab::Clock::now();
    const long long remainingMs = max(0LL, kGameBudgetMs - gameTimeUsedMs);
    const auto deadline = start + chrono::milliseconds(min(850LL, remainingMs));
    const Board board = controller.getCurrentBoard();
    const auto legalMoves = board.getValidMoves();
    if (legalMoves.empty()) return {false, Move{0, 0, true}};

    const Move move = chooseMove(controller, board, legalMoves, deadline, remainingMs);
    gameTimeUsedMs +=
        chrono::duration_cast<chrono::milliseconds>(lab::Clock::now() - start).count();
    return {controller.makeMove(move), move};
}

void Agent::run() {
    while (!controller->getCurrentBoard().isCompleted()) {
        while (true) {
            auto [requiresMoreMoves, move] = makeMove(*controller);
            if (!requiresMoreMoves || controller->getCurrentBoard().isCompleted()) break;
        }
        if (controller->getCurrentBoard().isCompleted()) {
            break;
        }
    }
}
