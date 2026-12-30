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

static uint64_t _matchSeed = 0;

// Custom hash for pair<int, int> for unordered_map
struct PairHash {
    size_t operator()(const pair<int, int>& p) const {
        return hash<long long>()((long long)p.first << 32 | p.second);
    }
};

// ==================== GLOBAL ZOBRIST HASHING ====================
struct ZobristTable {
    vector<vector<uint64_t>> h;  // horizontal lines
    vector<vector<uint64_t>> v;  // vertical lines
    uint64_t side;
};

map<pair<int, int>, ZobristTable> ZOBRIST_TABLES;
uint64_t _CURRENT_ZOBRIST = 0;
uint64_t _CURRENT_ZOBRIST_SIDE = 0;
pair<int, int> _CURRENT_ZOBRIST_SIZE = {0, 0};
uint64_t _CURRENT_ZOBRIST_BOARD = 0;  // Board-only hash for chains cache (Optimization U1)

// Global cache for board.isCompleted() (Optimization B)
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
    map<int, vector<pair<int, int>>> chains;  // Use map for deterministic iteration order
    set<int> twoSidedBoxes;  // Use set for deterministic iteration order
    vector<int> dsuParent;  // Store DSU state
    vector<int> dsuRank;
};
unordered_map<uint64_t, ChainsCacheEntry> _chains_cache;

// Global valid moves cache (Optimization #2)
unordered_map<uint64_t, vector<Move>> _validMovesCache;

// Global random number generator for seeded randomness in Phase 1
static mt19937 _phase1_rng;

// Cache statistics for verification (Optimizations #2, #3)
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
        for (size_t i = 0; i < MOVE_HISTORY_SIZE; ++i) MOVE_HISTORY_KEYS[i] = MOVE_HISTORY_EMPTY, MOVE_HISTORY_VALS[i] = 0;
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

// ==================== DISJOINT SET UNION (DSU) ====================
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

// ==================== BIT BOARD CONTEXT ====================
struct BitBoardContext {
    int rows;
    int cols;
    vector<uint64_t> horizontalMasks;
    vector<uint64_t> verticalMasks;
    vector<vector<int>> boxSideCounts;
};

// Global BitBoardContext cache (Optimization #3) - declared after struct definition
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
                       ((ctx.verticalMasks[r] >> c) & 1) +
                       ((ctx.verticalMasks[r] >> (c + 1)) & 1);
            ctx.boxSideCounts[r][c] = count;
        }
    }

    return ctx;
}

// Force inline for hot path (Optimization #5)
FORCE_INLINE int boxSideCount(const BitBoardContext& ctx, int gridRow, int gridCol) {
    if (gridRow < 0 || gridRow >= (int)ctx.boxSideCounts.size()) return 0;
    if (gridCol < 0 || gridCol >= (int)ctx.boxSideCounts[gridRow].size()) return 0;
    return ctx.boxSideCounts[gridRow][gridCol];
}

// ==================== ZOBRIST HASHING ====================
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

// Wrapper for board.isCompleted() with global cache (Optimization B)
inline bool boardIsCompleted(const Board& board) {
    if (_BOARD_IS_COMPLETED) {
        return true;  // Once completed, stays completed
    }
    bool completed = board.isCompleted();
    if (completed) {
        _BOARD_IS_COMPLETED = true;
    }
    return completed;
}

// Check if board has any valid moves without allocating vector (Optimization C)
inline bool hasValidMoves(const Board& board) {
    // Check horizontal lines
    for (int r = 0; r < board.rows; ++r) {
        for (int c = 0; c < board.cols - 1; ++c) {
            if (board.horizontalLines[r][c] == 0) {
                return true;  // Found a valid move, return immediately
            }
        }
    }
    // Check vertical lines
    for (int r = 0; r < board.rows - 1; ++r) {
        for (int c = 0; c < board.cols; ++c) {
            if (board.verticalLines[r][c] == 0) {
                return true;  // Found a valid move, return immediately
            }
        }
    }
    return false;  // No valid moves found
}

// Get valid moves with caching (Optimization #2)
inline vector<Move> getCachedValidMoves(const Board& board) {
    uint64_t key = _CURRENT_ZOBRIST_BOARD;
    auto it = _validMovesCache.find(key);
    if (it != _validMovesCache.end()) {
        _validMovesCacheHits++;  // Track cache hits
        return it->second;  // Cache hit
    }
    // Cache miss - compute and store
    _validMovesCacheMisses++;  // Track cache misses
    vector<Move> moves = board.getValidMoves();
    _validMovesCache[key] = moves;
    return moves;
}

// Get BitBoardContext with caching (Optimization #3)
inline BitBoardContext getCachedBitContext(const Board& board) {
    uint64_t key = _CURRENT_ZOBRIST_BOARD;
    auto it = _bitContextCache.find(key);
    if (it != _bitContextCache.end()) {
        _bitContextCacheHits++;  // Track cache hits
        return it->second;  // Cache hit
    }
    // Cache miss - compute and store
    _bitContextCacheMisses++;  // Track cache misses
    BitBoardContext ctx = buildBitContext(board);
    _bitContextCache[key] = ctx;
    return ctx;
}

// ==================== HELPER FUNCTIONS ====================
// Deterministic move ordering comparator (row, col, isHorizontal)
static bool moveLess(const Move &a, const Move &b) {
    if (a.row != b.row) return a.row < b.row;
    if (a.col != b.col) return a.col < b.col;
    return static_cast<int>(a.isHorizontal) < static_cast<int>(b.isHorizontal);
}

// Stack-allocated version (Optimization #2) - returns count, writes to array
inline int adjacentBoxes(const Move& move, int rows, int cols, 
                         array<pair<int, int>, 2>& boxes) {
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

int boxId(int gridRow, int gridCol, int cols) {
    return gridRow * (cols - 1) + gridCol;
}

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

// ==================== CHAIN DETECTION ====================
struct ChainInfo {
    map<int, vector<pair<int, int>>> chains;  // Use map for deterministic iteration order
    DSU dsu;
    set<int> twoSidedBoxes;  // Use set for deterministic iteration order
    
    ChainInfo(int n) : dsu(n) {}
};

ChainInfo findChains(const Board& board, const BitBoardContext& bitCtx, bool useCache = true) {
    // Check cache first
    uint64_t boardHash = 0;
    if (useCache) {
        // Optimization U1: Use O(1) incremental hash instead of O(R×C) boardHashSimple()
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

// ==================== UNDO INFO FOR INCREMENTAL MOVES ====================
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
    
    // Invalidate isCompleted cache when last line is placed (Optimization B)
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
        _CURRENT_ZOBRIST_BOARD ^= tbl.h[move.row][move.col];  // Update board-only hash (Optimization U1)
    } else {
        _CURRENT_ZOBRIST ^= tbl.v[move.row][move.col];
        _CURRENT_ZOBRIST_BOARD ^= tbl.v[move.row][move.col];  // Update board-only hash (Optimization U1)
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
            _CURRENT_ZOBRIST_BOARD ^= tbl.h[undo.move.row][undo.move.col];  // Revert board-only hash (Optimization U1)
        } else {
            _CURRENT_ZOBRIST ^= tbl.v[undo.move.row][undo.move.col];
            _CURRENT_ZOBRIST_BOARD ^= tbl.v[undo.move.row][undo.move.col];  // Revert board-only hash (Optimization U1)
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

// ==================== NIM-SUM CALCULATION ====================
int calculateNimSum(const map<int, vector<pair<int, int>>>& chains) {
    int nimSum = 0;
    for (const auto& [root, boxes] : chains) {
        nimSum ^= boxes.size();
    }
    return nimSum;
}

// ==================== CHAIN SIZE LOOKUP ====================
// Optimized: Use unordered_map for O(1) lookup instead of O(log n) map
unordered_map<pair<int, int>, int, PairHash> buildChainLookup(const map<int, vector<pair<int, int>>>& chains) {
    unordered_map<pair<int, int>, int, PairHash> lookup;
    // Pre-calculate total size to reserve
    size_t totalBoxes = 0;
    for (const auto& [root, boxes] : chains) {
        totalBoxes += boxes.size();
    }
    lookup.reserve(totalBoxes);  // Pre-allocate to avoid rehashing
    
    for (const auto& [root, boxes] : chains) {
        int chainSize = boxes.size();  // Cache size to avoid repeated .size() calls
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

// ==================== CHAIN END DETECTION ====================
// Check if a chain of exactly 2 two-sided boxes has the structure: 3-sided, 2-sided, 2-sided, 3-sided
// NOTE: findChains only includes 2-sided boxes, so a 4-box pattern will show as 2 boxes in the chain
// Returns the move that is the shared edge between the two 2-sided boxes
struct ChainEndInfo {
    bool isValid;
    Move doubleCrossMove;  // The move between the two 2-sided middle boxes
};

// NEW: Check if the last captured boxes include a connected 4-chain in 3-2-2-3 configuration
// This is called AFTER greedy capture to detect the pattern dynamically
struct FourChainDoubleCrossInfo {
    bool isValid;
    Move doubleCrossMove;
    int undoCount;          // Number of capture moves to undo
    int boxesToUndo;        // Total boxes we give back when undoing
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
    for (const auto& undo : greedyUndos) totalBoxesCaptured += (int)undo.captured.size();
    if (totalBoxesCaptured < 4) {
        Log("[4-Chain Dynamic] Only " + to_string(totalBoxesCaptured) + " boxes captured, need >= 4");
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

        for (auto it = undo.captured.rbegin(); it != undo.captured.rend() && boxesCollected < 4; ++it) {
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

    auto boxSides = [&](const CapturedBox& b) {
        return boxSideCount(tempCtx, b.row, b.col);
    };

    // Classify boxes by side count
    vector<CapturedBox> twoSided, threeSided;
    for (const auto& b : recentBoxes) {
        int sides = boxSides(b);
        Log("[4-Chain Dynamic] Box (" + to_string(b.row) + "," + to_string(b.col) + ") has " + to_string(sides) + " sides after undo");
        if (sides == 2) twoSided.push_back(b);
        else if (sides == 3) threeSided.push_back(b);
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
        if (d == 1) countDeg1++;
        else if (d == 2) countDeg2++;
        else {
            Log("[4-Chain Dynamic] Invalid degree " + to_string(d));
            return info;
        }
    }

    if (countDeg1 != 2 || countDeg2 != 2) {
        Log("[4-Chain Dynamic] Degree pattern not 1,1,2,2 (got " + to_string(countDeg1) + " deg1 and " + to_string(countDeg2) + " deg2)");
        return info;
    }

    // Ensure nodes with degree 2 correspond to 2-sided boxes
    auto matchesBox = [&](const CapturedBox& box, const vector<CapturedBox>& list) -> bool {
        for (const auto& b : list) if (b.row == box.row && b.col == box.col) return true;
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
        int u = q.front(); q.pop();
        visitedCount++;
        for (int v : adj[u]) if (!visited[v]) {
            visited[v] = 1;
            q.push(v);
        }
    }

    if (visitedCount != N) {
        Log("[4-Chain Dynamic] Boxes are not fully connected");
        return info;
    }

    // Identify the two 2-sided boxes (they have degree 2)
    CapturedBox middle1 = { -1, -1 };
    CapturedBox middle2 = { -1, -1 };
    for (int i = 0; i < N; ++i) {
        if (degree[i] == 2) {
            if (middle1.row == -1) middle1 = recentBoxes[i];
            else middle2 = recentBoxes[i];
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
    info.doubleCrossMove = Move{-1, -1, true};  // Invalid move as default
    
    Log("[4-Chain Analysis] Analyzing chain with " + to_string(chainBoxes.size()) + " 2-sided boxes");
    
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
        Log("[4-Chain Analysis] Box (" + to_string(box.first) + "," + to_string(box.second) + ") has " + to_string(sides) + " sides");
        if (sides != 2) {
            Log("[4-Chain Analysis] Box is not 2-sided, skipping");
            return info;  // Not actually 2-sided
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
        return info;  // Not a valid chain structure
    }
    Log("[4-Chain Analysis] The two 2-sided boxes are adjacent");
    
    // Now find the 3-sided boxes at the ends of this chain
    // Each 2-sided box should have exactly one 3-sided neighbor (not shared)
    auto findThreeSidedNeighbor = [&](const pair<int, int>& box) -> pair<int, int> {
        int r = box.first, c = box.second;
        vector<pair<int, int>> neighbors = {
            {r - 1, c}, {r + 1, c}, {r, c - 1}, {r, c + 1}
        };
        
        for (const auto& neighbor : neighbors) {
            if (neighbor.first >= 0 && neighbor.first < board.rows - 1 &&
                neighbor.second >= 0 && neighbor.second < board.cols - 1) {
                // Check if this neighbor is 3-sided and adjacent
                int neighborSides = boxSideCount(bitCtx, neighbor.first, neighbor.second);
                if (neighborSides == 3 && isAdjacent(box, neighbor)) {
                    Log("[4-Chain Analysis] Found 3-sided neighbor at (" + to_string(neighbor.first) + "," + to_string(neighbor.second) + ")");
                    return neighbor;
                }
            }
        }
        return {-1, -1};  // No 3-sided neighbor found
    };
    
    pair<int, int> end1 = findThreeSidedNeighbor(twoSidedBoxes[0]);
    pair<int, int> end2 = findThreeSidedNeighbor(twoSidedBoxes[1]);
    
    // Both ends must have 3-sided neighbors
    if (end1.first < 0 || end2.first < 0) {
        Log("[4-Chain Analysis] Missing 3-sided end boxes (end1: " + to_string(end1.first) + "," + to_string(end1.second) + 
            ", end2: " + to_string(end2.first) + "," + to_string(end2.second) + ")");
        return info;  // Missing 3-sided end boxes
    }
    Log("[4-Chain Analysis] Found both 3-sided end boxes");
    
    // The two end boxes should be different (not the same box)
    if (end1 == end2) {
        Log("[4-Chain Analysis] Both 2-sided boxes point to same 3-sided box, invalid structure");
        return info;  // Invalid structure - both 2-sided boxes point to same 3-sided box
    }
    
    // Find the shared edge between the two 2-sided boxes
    int r1 = twoSidedBoxes[0].first, c1 = twoSidedBoxes[0].second;
    int r2 = twoSidedBoxes[1].first, c2 = twoSidedBoxes[1].second;
    
    Move sharedEdge{-1, -1, true};
    
    if (r1 == r2 && abs(c1 - c2) == 1) {
        // Horizontally adjacent - the shared edge is the vertical line between them
        int minCol = min(c1, c2);
        sharedEdge = Move{r1, minCol + 1, false};  // Vertical line
    } else if (c1 == c2 && abs(r1 - r2) == 1) {
        // Vertically adjacent - the shared edge is the horizontal line between them
        int minRow = min(r1, r2);
        sharedEdge = Move{minRow + 1, c1, true};  // Horizontal line
    }
    
    // Verify this move is valid and not capturing
    if (sharedEdge.row >= 0) {
        bool isValidMove = false;
        if (sharedEdge.isHorizontal) {
            if (sharedEdge.row >= 0 && sharedEdge.row < board.rows &&
                sharedEdge.col >= 0 && sharedEdge.col < board.cols - 1 &&
                board.horizontalLines[sharedEdge.row][sharedEdge.col] == 0) {
                isValidMove = true;
            }
        } else {
            if (sharedEdge.row >= 0 && sharedEdge.row < board.rows - 1 &&
                sharedEdge.col >= 0 && sharedEdge.col < board.cols &&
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

// ==================== FIRST CAPTURING MOVE FINDER ====================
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

// ==================== MOVE ORDERING ====================
vector<Move> orderMoves(const Board& board, const vector<Move>& moves,
                        const map<int, vector<pair<int, int>>>& chains,
                        const BitBoardContext* bitCtx = nullptr) {  // Optimization U3
    if (moves.empty()) return moves;

    vector<Move> capturing, nonCapturing;
    capturing.reserve(moves.size());  // Optimization #6
    nonCapturing.reserve(moves.size());  // Optimization #6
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
        capturableBoxes.reserve(capturing.size() * 2);  // Pre-allocate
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
            neighbors.reserve(4);  // Optimization #6: Max 4 neighbors
            if (gridRow > 0) neighbors.push_back({gridRow - 1, gridCol});
            if (gridRow < board.rows - 2) neighbors.push_back({gridRow + 1, gridCol});
            if (gridCol > 0) neighbors.push_back({gridRow, gridCol - 1});
            if (gridCol < board.cols - 2) neighbors.push_back({gridRow, gridCol + 1});

            for (auto [nRow, nCol] : neighbors) {
                if (explored.count({nRow, nCol})) continue;
                if (countBoxSides(board, nRow, nCol) == 2) {
                    bool connected = false;
                    if (nRow < gridRow && board.horizontalLines[gridRow][gridCol] == 0) connected = true;
                    else if (nRow > gridRow && board.horizontalLines[nRow][nCol] == 0) connected = true;
                    else if (nCol < gridCol && board.verticalLines[gridRow][gridCol] == 0) connected = true;
                    else if (nCol > gridCol && board.verticalLines[gridRow][nCol] == 0) connected = true;

                    if (connected) {
                        chainBoxes.insert({nRow, nCol});
                        toExplore.push_back({nRow, nCol});
                        explored.insert({nRow, nCol});
                    }
                }
            }
        }

        int totalChainSize = chainBoxes.size();

        // Optimization U3: Use provided bitCtx if available, else build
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
            result.reserve(capturing.size() + sameChainMoves.size());  // Optimization #6
            result.insert(result.end(), sameChainMoves.begin(), sameChainMoves.end());
            return result;
        }
        
        // PRIORITY 2: Check for 4-length chain with structure: 3-sided, 2-sided, 2-sided, 3-sided (NEW LOGIC)
        // Only executes if the original 2-box logic above didn't trigger (didn't find valid moves)
        // NOTE: totalChainSize is the count of 2-sided boxes in the chain
        // For a 3-2-2-3 pattern, we expect totalChainSize == 2
        if (totalChainSize == 2 && chains.size() > 1) {
            ChainEndInfo chainEndInfo = analyze4LengthChain(board, vector<pair<int, int>>(chainBoxes.begin(), chainBoxes.end()), useBitCtx);
            
            if (chainEndInfo.isValid) {
                Log("[4-Chain Double-Cross] Detected 4-chain (3-2-2-3 pattern). Double-cross move: (" + 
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
        for (const auto &move : moves) {
            int chainSize = getChainSizeIfOpened(board, move, chains);
            moveScores.push_back({move, -chainSize});
        }
        sort(moveScores.begin(), moveScores.end(),
             [](const auto &a, const auto &b) {
                 if (a.second != b.second) return a.second > b.second;
                 return moveLess(a.first, b.first);
             });

        vector<Move> result;
        result.reserve(sampleSize);
        for (int i = 0; i < sampleSize; ++i) result.push_back(moveScores[i].first);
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


// ==================== PHASE 2 CHAIN ANALYSIS ====================

// Analyze the chain connected to the box that will be captured
struct ChainAnalysis {
    int totalBoxes = 0;  // Total boxes in the chain (including the one to be captured)
    vector<pair<int, int>> allBoxes;  // All boxes in the chain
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
        return result;  // No 3-sided box found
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
        vector<pair<pair<int, int>, bool>> neighbors;  // (box, edgeExists)
        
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
static std::optional<Move> findCommonEdgeForFour(const Board& board,
                                                  pair<int, int> box1,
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
            Log("[DEBUG] Component is CHAIN - found endpoint at (" + to_string(r) + "," + to_string(c) + ") with degree=" + to_string(degree));
            return false;
        }
    }
    
    // All boxes have degree >= 2, it's a loop
    Log("[DEBUG] Component is LOOP - minimum degree=" + to_string(minDegree));
    return true;
}

// Calculate the size of the chain AND return the actual boxes in the chain
// Uses BFS similar to analyzeChainFromCapture to count connected boxes
static pair<int, vector<pair<int, int>>> calculateResultingChainWithBoxes(const Board& board, const Move& move, const BitBoardContext& bitCtx) {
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
                    sides++;  // This box gains a side from the candidate move
                    break;
                }
            }
            
            // Count boxes that are 2-sided or 3-sided (will become capturable chain)
            bool willBecomeCapturable = (sides >= 2 && sides <= 3);
            
            if (willBecomeCapturable) {
                totalBoxes++;
                allBoxesInChain.push_back({r, c});
                
                // Explore neighbors through unplayed edges (checking board state directly)
                vector<pair<pair<int, int>, bool>> neighbors;  // (box, edgeIsPlayed)
                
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
                        int neighborSides = boxSideCount(bitCtx, neighborBox.first, neighborBox.second);
                        
                        // Check if this neighbor is adjacent to the candidate move
                        // If so, it gains a side from the move
                        array<pair<int, int>, 2> neighborAdjacent;
                        int neighborAdjCount = adjacentBoxes(move, board.rows, board.cols, neighborAdjacent);
                        for (int i = 0; i < neighborAdjCount; ++i) {
                            if (neighborAdjacent[i] == neighborBox) {
                                neighborSides++;  // This neighbor gains a side from the candidate move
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
static int calculateResultingChainSize(const Board& board, const Move& move, const BitBoardContext& bitCtx) {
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
                    sides++;  // This box gains a side from the candidate move
                    break;
                }
            }
            
            // Count boxes that are 2-sided or 3-sided (will become capturable chain)
            bool willBecomeCapturable = (sides >= 2 && sides <= 3);
            
            if (willBecomeCapturable) {
                totalBoxes++;
                
                // Explore neighbors through unplayed edges (checking board state directly)
                vector<pair<pair<int, int>, bool>> neighbors;  // (box, edgeIsPlayed)
                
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
                        int neighborSides = boxSideCount(bitCtx, neighborBox.first, neighborBox.second);
                        
                        // Check if this neighbor is adjacent to the candidate move
                        // If so, it gains a side from the move
                        array<pair<int, int>, 2> neighborAdjacent;
                        int neighborAdjCount = adjacentBoxes(move, board.rows, board.cols, neighborAdjacent);
                        for (int i = 0; i < neighborAdjCount; ++i) {
                            if (neighborAdjacent[i] == neighborBox) {
                                neighborSides++;  // This neighbor gains a side from the candidate move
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

optional<Move> findCommonEdgeForTwo(const Board& board, pair<int,int> boxA, pair<int,int> boxB);
optional<Move> findNeutralEdgeForTwoTwo(const Board& board, pair<int,int> boxA, pair<int,int> boxB);
// -----------------------------------------------------------------------------
// Counts "effective" 2-chains: only exact 2-box, both 2-sided, merges through
// 1-sided bridge boxes. Returns 0 when no valid 2-chains remain.
// -----------------------------------------------------------------------------
int countEffectiveTwoChains(const Board& board, const BitBoardContext& ctx, const ChainInfo& chainInfo) {
    // --- 1) Identify all current valid 2-chains ---
    vector<int> chainRoots;                     // root id for each valid 2-chain
    unordered_map<int,int> rootToIndex;         // root -> index in chainRoots
    unordered_map<int,int> boxIdToChainIndex;   // boxId -> chainIndex

    int idx = 0;
    for (const auto& entry : chainInfo.chains) {
        const auto& boxes = entry.second;
        if ((int)boxes.size() != 2) continue;   // must have exactly two boxes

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

    if (chainRoots.empty()) return 0;  // no valid 2-chains

    // --- 2) Merge linked 2-chains through 1-sided bridge boxes ---
    DSU dsu((int)chainRoots.size());

    vector<pair<int,int>> oneSidedBoxes;
    for (int r = 0; r < board.rows - 1; ++r) {
        for (int c = 0; c < board.cols - 1; ++c) {
            if (boxSideCount(ctx, r, c) == 1)
                oneSidedBoxes.emplace_back(r, c);
        }
    }

    for (auto [r, c] : oneSidedBoxes) {
        array<pair<int,int>,4> nbrs = {{{r-1,c},{r+1,c},{r,c-1},{r,c+1}}};
        vector<int> found;
        found.reserve(4);
        for (auto [nr, nc] : nbrs) {
            if (nr < 0 || nr >= board.rows - 1 || nc < 0 || nc >= board.cols - 1)
                continue;
            int nid = boxId(nr, nc, board.cols);
            auto it = boxIdToChainIndex.find(nid);
            if (it != boxIdToChainIndex.end())
                found.push_back(it->second);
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

    // --- 3) Count unique merged components ---
    unordered_set<int> uniq;
    for (int i = 0; i < (int)chainRoots.size(); ++i)
        uniq.insert(dsu.find(i));

    int effectiveCount = (int)uniq.size();
    if (effectiveCount <= 0 || chainRoots.empty()) return 0;
    return effectiveCount;
}



static Move openSmallestChain(const Board& board, const ChainInfo& chainInfo, PlayerSide playerSide) {
    // Pre-compute BitBoardContext once and reuse it for all candidates
    BitBoardContext bitCtx = getCachedBitContext(board);
    
    Log("[DEBUG] Total components detected: " + to_string(chainInfo.chains.size()));
    
    // Log all components
    for (const auto& entry : chainInfo.chains) {
        bool isLoop = isComponentLoop(entry.second, board);
        Log("[DEBUG] Component root=" + to_string(entry.first) + 
            ", type=" + string(isLoop ? "LOOP" : "CHAIN") + 
            ", size=" + to_string(entry.second.size()));
    }
    
    // Collect ALL possible non-capturing sacrifice moves from ALL components
    vector<pair<Move, int>> candidateMoves;  // (move, resulting chain size)
    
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
            // -----------------------------------------------------------------------------
// Special case: 2-box chain (sacrifice with parity awareness)
// -----------------------------------------------------------------------------
            if (component.size() == 2) {
                auto box1 = component[0];
                auto box2 = component[1];

                // --- Count how many other 2-length chains remain on the board ---
                int twoLengthChainsCount = 0;
                for (const auto& entry2 : chainInfo.chains) {
                    const auto& boxes2 = entry2.second;
                    if ((int)boxes2.size() == 2) {
                        bool bothTwoSided = true;
                        for (auto& b : boxes2) {
                            int sides = boxSideCount(bitCtx, b.first, b.second);
                            if (sides != 2) { bothTwoSided = false; break; }
                        }
                        if (bothTwoSided)
                            ++twoLengthChainsCount;
                    }
                }
                Log("[Phase 2] 2-box chain detected. Total 2-length chains on board: " + to_string(twoLengthChainsCount));

                // --- Identify potential edges ---
                auto neutralOpt = findNeutralEdgeForTwoTwo(board, box1, box2);
                auto commonOpt  = findCommonEdgeForTwo(board, box1, box2);

                // --- Parity-based decision (opposite of capture logic) ---
                // When sacrificing:
                //  Even -> NEUTRAL,  Odd -> COMMON
                if ((twoLengthChainsCount) == 2) {
                    if (neutralOpt.has_value() && !board.isCapturingMove(neutralOpt.value())) {
                        int resultSize = calculateResultingChainSize(board, neutralOpt.value(), bitCtx);
                        Log("[Phase 2] Sacrifice 2-chain: even parity -> NEUTRAL edge");
                        candidateMoves.push_back({neutralOpt.value(), resultSize});
                    } else if (commonOpt.has_value() && !board.isCapturingMove(commonOpt.value())) {
                        int resultSize = calculateResultingChainSize(board, commonOpt.value(), bitCtx);
                        Log("[Phase 2] Sacrifice 2-chain: neutral unavailable, fallback to COMMON edge");
                        candidateMoves.push_back({commonOpt.value(), resultSize});
                    }
                } else {
                    if (commonOpt.has_value() && !board.isCapturingMove(commonOpt.value())) {
                        int resultSize = calculateResultingChainSize(board, commonOpt.value(), bitCtx);
                        Log("[Phase 2] Sacrifice 2-chain: odd parity -> COMMON edge");
                        candidateMoves.push_back({commonOpt.value(), resultSize});
                    } else if (neutralOpt.has_value() && !board.isCapturingMove(neutralOpt.value())) {
                        int resultSize = calculateResultingChainSize(board, neutralOpt.value(), bitCtx);
                        Log("[Phase 2] Sacrifice 2-chain: common unavailable, fallback to NEUTRAL edge");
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
                if (r + 1 < board.rows - 1 && membership.count(boxId(r + 1, c, board.cols))) degree++;
                if (c > 0 && membership.count(boxId(r, c - 1, board.cols))) degree++;
                if (c + 1 < board.cols - 1 && membership.count(boxId(r, c + 1, board.cols))) degree++;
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
                    bool isEdge = !(r + 1 < board.rows - 1 && membership.count(boxId(r + 1, c, board.cols)));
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
                    bool isEdge = !(c + 1 < board.cols - 1 && membership.count(boxId(r, c + 1, board.cols)));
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
    
    Log("[Phase 2] SELECTED MOVE: (" + to_string(bestMove.row) + "," + to_string(bestMove.col) + "," +
        string(bestMove.isHorizontal ? "H" : "V") + ") gives away " + to_string(smallestResultSize) + " boxes");
    return bestMove;
}
// -----------------------------------------------------------------------------
// Detect the shared (common) undrawn edge between two adjacent boxes in a 2–3 pattern
// Works safely with your existing Board and Move definitions
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// Detect the shared (common) undrawn edge between two adjacent boxes in a 2–3 pattern
// Uses direct access to board.horizontalLines / board.verticalLines
// -----------------------------------------------------------------------------
optional<Move> findCommonEdgeForTwo(const Board& board, pair<int,int> boxA, pair<int,int> boxB) {
    int r1 = boxA.first, c1 = boxA.second;
    int r2 = boxB.first, c2 = boxB.second;

    // Boxes must be adjacent either horizontally or vertically
    if (abs(r1 - r2) + abs(c1 - c2) != 1)
        return std::nullopt;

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

// -----------------------------------------------------------------------------
// Finds a neutral (non-capturing) outer edge for a 2–2 chain before sacrifice.
// -----------------------------------------------------------------------------
optional<Move> findNeutralEdgeForTwoTwo(const Board& board, pair<int,int> boxA, pair<int,int> boxB) {
    int r1 = boxA.first, c1 = boxA.second;
    int r2 = boxB.first, c2 = boxB.second;

    // Must be adjacent boxes
    if (abs(r1 - r2) + abs(c1 - c2) != 1)
        return std::nullopt;

    // Horizontal chain (side-by-side)
    if (r1 == r2) {
        int row = r1;
        int leftCol = min(c1, c2);
        int rightCol = max(c1, c2);

        // Leftmost outer vertical edge
        if (board.verticalLines[row][leftCol] == 0)
            return Move{row, leftCol, false};

        // Rightmost outer vertical edge
        if (board.verticalLines[row][rightCol + 1] == 0)
            return Move{row, rightCol + 1, false};

        // Top horizontal edges
        if (board.horizontalLines[row][leftCol] == 0)
            return Move{row, leftCol, true};
        if (board.horizontalLines[row][rightCol] == 0)
            return Move{row, rightCol, true};

        // Bottom horizontal edges
        if (board.horizontalLines[row + 1][leftCol] == 0)
            return Move{row + 1, leftCol, true};
        if (board.horizontalLines[row + 1][rightCol] == 0)
            return Move{row + 1, rightCol, true};
    }

    // Vertical chain (stacked)
    else if (c1 == c2) {
        int col = c1;
        int topRow = min(r1, r2);
        int botRow = max(r1, r2);

        // Top outer horizontal edge
        if (board.horizontalLines[topRow][col] == 0)
            return Move{topRow, col, true};

        // Bottom outer horizontal edge
        if (board.horizontalLines[botRow + 1][col] == 0)
            return Move{botRow + 1, col, true};

        // Left vertical edges
        if (board.verticalLines[topRow][col] == 0)
            return Move{topRow, col, false};
        if (board.verticalLines[botRow][col] == 0)
            return Move{botRow, col, false};

        // Right vertical edges
        if (board.verticalLines[topRow][col + 1] == 0)
            return Move{topRow, col + 1, false};
        if (board.verticalLines[botRow][col + 1] == 0)
            return Move{botRow, col + 1, false};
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
            if (bothTwoSided)
                ++twoLengthChainsCount;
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
                vector<pair<int,int>> twoSidedBoxes, threeSidedBoxes;
                for (const auto &box : analysis.allBoxes) {
                    int sides = boxSideCount(bitCtx, box.first, box.second);
                    if (sides == 2) twoSidedBoxes.push_back(box);
                    else if (sides == 3) threeSidedBoxes.push_back(box);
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
                    Log("[Phase 2] 2 captures, choosing smaller chain (size=" + to_string(analysis1.totalBoxes) + ")");
                    return capturingMoves[0];
                } else {
                    Log("[Phase 2] 2 captures, choosing smaller chain (size=" + to_string(analysis2.totalBoxes) + ")");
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
            Log("[Phase 2] Multiple captures available, choosing smallest chain (size=" + to_string(smallestChain) + ")");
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

            // ===== Modified 2-box (2-3) logic with parity awareness =====
            else if (analysis.totalBoxes == 2 && numChains > 1) {
                // Identify the 2–3 pattern
                pair<int, int> twoSided{-1, -1}, threeSided{-1, -1};
                for (const auto& box : analysis.allBoxes) {
                    int sides = boxSideCount(bitCtx, box.first, box.second);
                    if (sides == 2 && twoSided.first == -1) twoSided = box;
                    else if (sides == 3 && threeSided.first == -1) threeSided = box;
                }

                if (twoSided.first != -1 && threeSided.first != -1) {
                    auto neutralOpt = findDoubleCrossMoveForTwo(board, bitCtx, twoSided, threeSided);
                    auto commonOpt  = findCommonEdgeForTwo(board, twoSided, threeSided);

                    // --- Simulate once: after we capture both boxes ---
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

                        int effectiveTwoChains = countEffectiveTwoChains(temp, tempCtx, futureChains);
                        return effectiveTwoChains;
                    };

                    int futureTwoChainCount = -1;
                    if (neutralOpt.has_value() || commonOpt.has_value()) {
                        Move simMove = neutralOpt.has_value()
                                        ? neutralOpt.value()
                                        : commonOpt.value();
                        futureTwoChainCount = simulateAfterCapture(simMove);
                    }

                    // --- Parity rule (we're still in control): Even → NEUTRAL, Odd → COMMON ---
                    Move chosen = firstCapture;
                    if ((futureTwoChainCount) == 1) {
                        // Odd parity → COMMON
                        if (commonOpt.has_value()) {
                            chosen = commonOpt.value();
                            Log("[Phase 2] Predictive capture parity (odd) → COMMON edge "
                                + to_string(futureTwoChainCount) + " two-chains remain");
                        } else if (neutralOpt.has_value()) {
                            chosen = neutralOpt.value();
                            Log("[Phase 2] Predictive capture parity (odd) → fallback NEUTRAL edge");
                        }
                        
                    } else {
                        // Even parity → NEUTRAL
                        if (neutralOpt.has_value()) {
                            chosen = neutralOpt.value();
                            Log("[Phase 2] Predictive capture parity (even) → NEUTRAL edge "
                                + to_string(futureTwoChainCount) + " two-chains remain");
                        } else if (commonOpt.has_value()) {
                            chosen = commonOpt.value();
                            Log("[Phase 2] Predictive capture parity (even) → fallback COMMON edge");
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


// ==================== SAFE MOVE SCORING ====================
int scoreSafeMove(const vector<pair<int, int>>& adjacentBoxes,
                  const set<int>& twoSidedBoxes, DSU& dsu, int cols) {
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

// ==================== MAIN MAKE MOVE FUNCTION ====================
void Agent::init() { 
    _matchSeed = chrono::steady_clock::now().time_since_epoch().count();

}

namespace {
class EndgameSearch {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr int maxEdges = 18;

    EndgameSearch(const Board& board, const vector<Move>& moves, Clock::time_point deadline)
        : deadline(deadline), bounds(std::size_t{1} << moves.size()) {
        vector<array<int, 2>> edgeIds;
        for (int index = 0; index < static_cast<int>(moves.size()); ++index) {
            const Move& move = moves[index];
            const int below = move.row < board.rows - 1 && move.col < board.cols - 1
                ? move.row * (board.cols - 1) + move.col : -1;
            const int other = move.isHorizontal
                ? (move.row > 0 ? (move.row - 1) * (board.cols - 1) + move.col : -1)
                : (move.col > 0 ? move.row * (board.cols - 1) + move.col - 1 : -1);
            edgeIds.push_back({below, other});
        }
        vector<uint32_t> boxMasks((board.rows - 1) * (board.cols - 1));
        for (int index = 0; index < static_cast<int>(moves.size()); ++index) {
            for (int box : edgeIds[index]) {
                if (box >= 0) boxMasks[box] |= uint32_t{1} << index;
            }
        }
        for (int index = 0; index < static_cast<int>(moves.size()); ++index) {
            for (int side = 0; side < 2; ++side) {
                const int box = edgeIds[index][side];
                adjacent[index][side] = box >= 0 ? boxMasks[box] : 0;
            }
        }
    }

    std::optional<std::pair<int, int>> solve(bool useCache = true) {
        int bestEdge = -1;
        const auto remaining = static_cast<uint32_t>(bounds.size() - 1);
        const int value = search(remaining, -infinity, infinity, useCache, &bestEdge);
        if (interrupted || bestEdge < 0) return std::nullopt;
        return std::pair{bestEdge, value};
    }

private:
    static constexpr int infinity = 2 * maxEdges + 1;
    struct Bounds {
        int8_t lower = -infinity;
        int8_t upper = infinity;
    };
    struct Candidate {
        int edge;
        int captures;
        int priority;
    };

    int search(uint32_t remaining, int alpha, int beta, bool useCache, int* bestEdge = nullptr) {
        if ((nodes++ & 255u) == 0 && Clock::now() >= deadline) interrupted = true;
        if (interrupted || !remaining) return 0;

        auto& entry = bounds[remaining];
        if (useCache && !bestEdge) {
            if (entry.lower == entry.upper || entry.lower >= beta) return entry.lower;
            if (entry.upper <= alpha) return entry.upper;
        }
        const int originalAlpha = alpha;
        array<Candidate, maxEdges> candidates;
        int count = 0;
        for (uint32_t pending = remaining; pending; pending &= pending - 1) {
            const int edge = std::countr_zero(pending);
            const uint32_t edgeBit = uint32_t{1} << edge;
            int captures = 0;
            int gifts = 0;
            for (uint32_t box : adjacent[edge]) {
                const uint32_t missing = remaining & box;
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
            const uint32_t child = remaining ^ (uint32_t{1} << edge);
            const int value = captures
                ? captures + search(child, alpha - captures, beta - captures, useCache)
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
            if (best > originalAlpha) entry.lower = std::max(entry.lower, static_cast<int8_t>(best));
            if (best < beta) entry.upper = std::min(entry.upper, static_cast<int8_t>(best));
        }
        return best;
    }

    Clock::time_point deadline;
    vector<Bounds> bounds;
    array<array<uint32_t, 2>, maxEdges> adjacent{};
    unsigned nodes = 0;
    bool interrupted = false;
};
}

static Move chooseHeuristicMove(Board board, PlayerSide playerSide) {
    
    // Initialize Zobrist hashing for this board size
    zobristInit(board.rows, board.cols);
    
    // NOTE: Python version does NOT call compute_full_zobrist here, it starts from 0
    // and relies on incremental updates in make_move_inc. This is technically incorrect
    // but we match it for behavioral parity.
    _CURRENT_ZOBRIST = 0;  // Match Python's behavior (starts from 0, not full hash)
    _CURRENT_ZOBRIST_BOARD = 0;  // Board-only hash also starts from 0 (Optimization U1)
    _CURRENT_ZOBRIST_SIZE = {board.rows, board.cols};
    _CURRENT_ZOBRIST_SIDE = ZOBRIST_TABLES[_CURRENT_ZOBRIST_SIZE].side;
    
    // Clear caches at the start of our turn
    // Reserve space to reduce rehashing overhead
    _transposition_table.clear();
    _transposition_table.reserve(8192);  // Pre-allocate to reduce rehashing
    _chains_cache.clear();
    _chains_cache.reserve(512);  // Pre-allocate
    _validMovesCache.clear();  // Clear valid moves cache (Optimization #2)
    _validMovesCache.reserve(256);  // Pre-allocate
    _bitContextCache.clear();  // Clear BitContext cache (Optimization #3)
    _bitContextCache.reserve(256);  // Pre-allocate
    _validMovesCacheHits = 0;  // Reset statistics
    _validMovesCacheMisses = 0;  // Reset statistics
    _bitContextCacheHits = 0;  // Reset statistics (Optimization #3)
    _bitContextCacheMisses = 0;  // Reset statistics (Optimization #3)
    _BOARD_IS_COMPLETED = false;  // Reset isCompleted cache (Optimization B)
    
    // Build bit context once - optimization #3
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

    // Single-pass, allocation-light Phase 1 categorization and best-candidate selection.
    // Track best capture (prefer more boxes, then history, then lexicographic),
    // best safe moves (collect all with equal best score), and best unsafe fallback (smallest chain opened).
    Move bestCaptureMove; bool hasBestCapture = false; int bestCaptureBoxes = -1; int bestCaptureHist = 0;
    vector<Move> bestSafeMoves; double bestSafeScore = -1e300;
    Move bestUnsafeMove; bool hasBestUnsafe = false; int bestUnsafeChain = INT_MAX; int bestUnsafeHist = 0;

    // Build dense arrays for chain lookup and two-sided membership to avoid hash/map overhead
    int numBoxes = (board.rows - 1) * (board.cols - 1);
    if (numBoxes <= 0) numBoxes = 1;
    vector<int> chainLookupArr(numBoxes, 1); // default 1
    vector<char> isTwoSidedArr(numBoxes, 0);
    for (const auto &entry : chainInfo.chains) {
        int chainSize = (int)entry.second.size();
        for (const auto &box : entry.second) {
            int id = boxId(box.first, box.second, board.cols);
            if (id >= 0 && id < numBoxes) chainLookupArr[id] = chainSize;
        }
    }
    for (int idx : chainInfo.twoSidedBoxes) {
        if (idx >= 0 && idx < numBoxes) isTwoSidedArr[idx] = 1;
    }

    // Inline allocation-free safe score computation using dense arrays
    auto computeSafeScoreInline = [&](int grid1_r, int grid1_c, int grid2_r, int grid2_c) -> int {
        int cols = board.cols;
        int root1 = -1, root2 = -1;
        int rootsCount = 0;
        if (grid1_r >= 0) {
            int idx1 = boxId(grid1_r, grid1_c, cols);
            if (idx1 >= 0 && idx1 < numBoxes && isTwoSidedArr[idx1]) {
                root1 = chainInfo.dsu.find(idx1);
                rootsCount++;
            }
        }
        if (grid2_r >= 0) {
            int idx2 = boxId(grid2_r, grid2_c, cols);
            if (idx2 >= 0 && idx2 < numBoxes && isTwoSidedArr[idx2]) {
                if (rootsCount == 0) root1 = chainInfo.dsu.find(idx2);
                else root2 = chainInfo.dsu.find(idx2);
                rootsCount++;
            }
        }
        if (rootsCount == 0) return 0;
        if (rootsCount == 1) return 1;
        if (root1 == root2) return 2;
        return 3;
    };

    // Optimization #1: Merge getValidMoves() with Phase 1 loop - single pass over board
    // Iterate horizontal lines
    for (int r = 0; r < board.rows; ++r) {
        for (int c = 0; c < board.cols - 1; ++c) {
            if (board.horizontalLines[r][c] != 0) continue; // Not a valid move
            
            // Create move on the stack (no allocation)
            Move move{r, c, true};
        // Inline adjacent boxes and counts using bitCtx (avoid building vectors)
        int capCount = 0; // count of adjacent boxes with 3 sides
        int twoSidedCount = 0; // count of adjacent boxes with 2 sides
        int adjGrid1_r=-1, adjGrid1_c=-1, adjGrid2_r=-1, adjGrid2_c=-1;

        if (move.isHorizontal) {
            // top box - direct array access (optimization #2)
            if (move.row > 0) {
                int cnt = bitCtx.boxSideCounts[move.row - 1][move.col];
                if (cnt == 3) capCount++;
                if (cnt == 2) { twoSidedCount++; adjGrid1_r = move.row - 1; adjGrid1_c = move.col; }
            }
            // bottom box - direct array access (optimization #2)
            if (move.row < board.rows - 1) {
                int cnt = bitCtx.boxSideCounts[move.row][move.col];
                if (cnt == 3) capCount++;
                if (cnt == 2) { twoSidedCount++; adjGrid2_r = move.row; adjGrid2_c = move.col; }
            }
        } else {
            // left box - direct array access (optimization #2)
            if (move.col > 0) {
                int cnt = bitCtx.boxSideCounts[move.row][move.col - 1];
                if (cnt == 3) capCount++;
                if (cnt == 2) { twoSidedCount++; adjGrid1_r = move.row; adjGrid1_c = move.col - 1; }
            }
            // right box - direct array access (optimization #2)
            if (move.col < board.cols - 1) {
                int cnt = bitCtx.boxSideCounts[move.row][move.col];
                if (cnt == 3) capCount++;
                if (cnt == 2) { twoSidedCount++; adjGrid2_r = move.row; adjGrid2_c = move.col; }
            }
        }

        // If capturing move
        if (capCount > 0) {
            int caps = capCount; // number of boxes captured by this move
            uint64_t key = encodeMoveKey(move, board.rows, board.cols);
            int hist = histGet(key);
            if (!hasBestCapture || caps > bestCaptureBoxes || (caps == bestCaptureBoxes && (hist > bestCaptureHist || (hist == bestCaptureHist && moveLess(move, bestCaptureMove))))) {
                bestCaptureMove = move; hasBestCapture = true; bestCaptureBoxes = caps; bestCaptureHist = hist;
            }
            continue;
        }

        // If no adjacent boxes at all (safe by adjacency empty)
        bool hasAdjacent = ((adjGrid1_r!=-1 && adjGrid1_c!=-1) || (adjGrid2_r!=-1 && adjGrid2_c!=-1));
        if (!hasAdjacent) {
            // safe move: compute safe score inline
            int safeScore = computeSafeScoreInline(-1,-1,-1,-1);
            // chainOpened for safe moves is 1 (doesn't open)
            int chainOpened = 1;
            uint64_t key = encodeMoveKey(move, board.rows, board.cols);
            int hist = histGet(key);
            double combined = - (double)safeScore * 5.0 - (double)chainOpened * 50.0 + (double)hist * 2.0;
            if (combined > bestSafeScore) {
                bestSafeMoves.clear();
                bestSafeMoves.push_back(move);
                bestSafeScore = combined;
            } else if (combined == bestSafeScore) {
                bestSafeMoves.push_back(move);
            }
            continue;
        }

        // If this move would open chain(s)
        if (twoSidedCount > 0) {
            // compute max chain size opened using chainLookupLocal
            int maxChain = 1;
            if (adjGrid1_r != -1) {
                int id1 = boxId(adjGrid1_r, adjGrid1_c, board.cols);
                if (id1 >= 0 && id1 < numBoxes) maxChain = std::max(maxChain, chainLookupArr[id1]);
            }
            if (adjGrid2_r != -1) {
                int id2 = boxId(adjGrid2_r, adjGrid2_c, board.cols);
                if (id2 >= 0 && id2 < numBoxes) maxChain = std::max(maxChain, chainLookupArr[id2]);
            }

            uint64_t key = encodeMoveKey(move, board.rows, board.cols);
            int hist = histGet(key);
            if (!hasBestUnsafe || maxChain < bestUnsafeChain || (maxChain == bestUnsafeChain && (hist > bestUnsafeHist || (hist == bestUnsafeHist && moveLess(move, bestUnsafeMove))))) {
                bestUnsafeMove = move; hasBestUnsafe = true; bestUnsafeChain = maxChain; bestUnsafeHist = hist;
            }
            continue;
        }

            // Fallback: treat as safe (touches but not 2-sided), compute safe score
            int safeScore = computeSafeScoreInline(adjGrid1_r, adjGrid1_c, adjGrid2_r, adjGrid2_c);
            int chainOpened = 1;
            uint64_t key = encodeMoveKey(move, board.rows, board.cols);
            int hist = histGet(key);
            double combined = - (double)safeScore * 5.0 - (double)chainOpened * 50.0 + (double)hist * 2.0;
            if (combined > bestSafeScore) {
                bestSafeMoves.clear();
                bestSafeMoves.push_back(move);
                bestSafeScore = combined;
            } else if (combined == bestSafeScore) {
                bestSafeMoves.push_back(move);
            }
        }
    }

    // Iterate vertical lines
    for (int r = 0; r < board.rows - 1; ++r) {
        for (int c = 0; c < board.cols; ++c) {
            if (board.verticalLines[r][c] != 0) continue; // Not a valid move
            
            // Create move on the stack (no allocation)
            Move move{r, c, false};

            // Inline adjacent boxes and counts using bitCtx (avoid building vectors)
            int capCount = 0; // count of adjacent boxes with 3 sides
            int twoSidedCount = 0; // count of adjacent boxes with 2 sides
            int adjGrid1_r=-1, adjGrid1_c=-1, adjGrid2_r=-1, adjGrid2_c=-1;

            // left box - direct array access (optimization #2)
            if (move.col > 0) {
                int cnt = bitCtx.boxSideCounts[move.row][move.col - 1];
                if (cnt == 3) capCount++;
                if (cnt == 2) { twoSidedCount++; adjGrid1_r = move.row; adjGrid1_c = move.col - 1; }
            }
            // right box - direct array access (optimization #2)
            if (move.col < board.cols - 1) {
                int cnt = bitCtx.boxSideCounts[move.row][move.col];
                if (cnt == 3) capCount++;
                if (cnt == 2) { twoSidedCount++; adjGrid2_r = move.row; adjGrid2_c = move.col; }
            }

            // If capturing move
            if (capCount > 0) {
                int caps = capCount; // number of boxes captured by this move
                uint64_t key = encodeMoveKey(move, board.rows, board.cols);
                int hist = histGet(key);
                if (!hasBestCapture || caps > bestCaptureBoxes || (caps == bestCaptureBoxes && (hist > bestCaptureHist || (hist == bestCaptureHist && moveLess(move, bestCaptureMove))))) {
                    bestCaptureMove = move; hasBestCapture = true; bestCaptureBoxes = caps; bestCaptureHist = hist;
                }
                continue;
            }

            // If no adjacent boxes at all (safe by adjacency empty)
            bool hasAdjacent = ((adjGrid1_r!=-1 && adjGrid1_c!=-1) || (adjGrid2_r!=-1 && adjGrid2_c!=-1));
            if (!hasAdjacent) {
                // safe move: compute safe score inline
                int safeScore = computeSafeScoreInline(-1,-1,-1,-1);
                // chainOpened for safe moves is 1 (doesn't open)
                int chainOpened = 1;
                uint64_t key = encodeMoveKey(move, board.rows, board.cols);
                int hist = histGet(key);
                double combined = - (double)safeScore * 5.0 - (double)chainOpened * 50.0 + (double)hist * 2.0;
                if (combined > bestSafeScore) {
                    bestSafeMoves.clear();
                    bestSafeMoves.push_back(move);
                    bestSafeScore = combined;
                } else if (combined == bestSafeScore) {
                    bestSafeMoves.push_back(move);
                }
                continue;
            }

            // If this move would open chain(s)
            if (twoSidedCount > 0) {
                // compute max chain size opened using chainLookupLocal
                int maxChain = 1;
                if (adjGrid1_r != -1) {
                    int id1 = boxId(adjGrid1_r, adjGrid1_c, board.cols);
                    if (id1 >= 0 && id1 < numBoxes) maxChain = std::max(maxChain, chainLookupArr[id1]);
                }
                if (adjGrid2_r != -1) {
                    int id2 = boxId(adjGrid2_r, adjGrid2_c, board.cols);
                    if (id2 >= 0 && id2 < numBoxes) maxChain = std::max(maxChain, chainLookupArr[id2]);
                }

                uint64_t key = encodeMoveKey(move, board.rows, board.cols);
                int hist = histGet(key);
                if (!hasBestUnsafe || maxChain < bestUnsafeChain || (maxChain == bestUnsafeChain && (hist > bestUnsafeHist || (hist == bestUnsafeHist && moveLess(move, bestUnsafeMove))))) {
                    bestUnsafeMove = move; hasBestUnsafe = true; bestUnsafeChain = maxChain; bestUnsafeHist = hist;
                }
                continue;
            }

            // Fallback: treat as safe (touches but not 2-sided), compute safe score
            int safeScore = computeSafeScoreInline(adjGrid1_r, adjGrid1_c, adjGrid2_r, adjGrid2_c);
            int chainOpened = 1;
            uint64_t key = encodeMoveKey(move, board.rows, board.cols);
            int hist = histGet(key);
            double combined = - (double)safeScore * 5.0 - (double)chainOpened * 50.0 + (double)hist * 2.0;
            if (combined > bestSafeScore) {
                bestSafeMoves.clear();
                bestSafeMoves.push_back(move);
                bestSafeScore = combined;
            } else if (combined == bestSafeScore) {
                bestSafeMoves.push_back(move);
            }
        }
    }

    bool inEndgamePhase = (!chainInfo.chains.empty() && bestSafeMoves.empty());

    Move selectedMove{-1, -1, true};
    if (inEndgamePhase) {
        Log("[PHASE 2] Endgame mode");
        Move endgameMove = solveEndgame(board, playerSide);
        
        // Check if endgame move is valid (not sentinel value and is actually a valid move on board)
        bool isValidEndgameMove = false;
        if (endgameMove.row >= 0 && endgameMove.col >= 0) {  // Check for sentinel value
            // Validate directly against board (no need to build validMoves vector)
            if (endgameMove.isHorizontal) {
                if (endgameMove.row >= 0 && endgameMove.row < board.rows &&
                    endgameMove.col >= 0 && endgameMove.col < board.cols - 1 &&
                    board.horizontalLines[endgameMove.row][endgameMove.col] == 0) {
                    isValidEndgameMove = true;
                }
            } else {
                if (endgameMove.row >= 0 && endgameMove.row < board.rows - 1 &&
                    endgameMove.col >= 0 && endgameMove.col < board.cols &&
                    board.verticalLines[endgameMove.row][endgameMove.col] == 0) {
                    isValidEndgameMove = true;
                }
            }
        }
        
        if (isValidEndgameMove) {
            // CRITICAL: If solveEndgame returned a capturing move, ALWAYS use it
            // Never override capturing moves with sacrifice optimization logic
            bool isCapturingMove = board.isCapturingMove(endgameMove);
            bool anyCaptures = false;
            {
                // Use bitCtx we already built earlier in makeMove() (BitBoardContext bitCtx = buildBitContext(board);)
                // to quickly detect if any capturing move exists.
                Move firstCap = findFirstCapturingMove(board, bitCtx);
                anyCaptures = (firstCap.row != -1);
            }
            
            if (anyCaptures) {
                // It's a capturing move - always use it as-is
                Log("[Phase 2] Using move from solveEndgame");
                selectedMove = endgameMove;
            } else {
                // It's a sacrifice (non-capturing) move
                // If it gives away exactly 2 boxes, prefer the common edge of the SPECIFIC 2-box chain being sacrificed
                // -----------------------------------------------------------------------------
                // Parity-aware refinement for 2-box sacrifice (executed after move selection)
                // -----------------------------------------------------------------------------
                auto [givesAway, chainBoxes] = calculateResultingChainWithBoxes(board, endgameMove, bitCtx);
                if (givesAway == 2 && chainBoxes.size() == 2) {
                    const auto box1 = chainBoxes[0];
                    const auto box2 = chainBoxes[1];

                    auto neutralOpt = findNeutralEdgeForTwoTwo(board, box1, box2);
                    auto commonOpt  = findCommonEdgeForTwo(board, box1, box2);

                    // --- Simulate once: after opponent captures the 2-chain ---
                    auto simulateAfterOpponentCaptures = [&](const Move& m) -> int {
                        Board temp = board;
                        makeMoveInc(temp, m, playerSide);

                        // Opponent greedily captures until no capturing move remains
                        BitBoardContext tempCtx = buildBitContext(temp);
                        Move cap = findFirstCapturingMove(temp, tempCtx);
                        while (cap.row != -1) {
                            makeMoveInc(temp, cap,
                                (playerSide == PlayerSide::FIRST_PLAYER)
                                    ? PlayerSide::SECOND_PLAYER
                                    : PlayerSide::FIRST_PLAYER);
                            tempCtx = buildBitContext(temp);
                            cap = findFirstCapturingMove(temp, tempCtx);
                        }

                        // Analyze resulting chain structure
                        tempCtx = buildBitContext(temp);
                        ChainInfo futureChains = findChains(temp, tempCtx);

                        // Count "effective" 2-chains, merging bridge-linked ones
                        int effectiveTwoChains = countEffectiveTwoChains(temp, tempCtx, futureChains);
                        return effectiveTwoChains;
                    };

                    int futureTwoChainCount = -1;
                    if (neutralOpt.has_value() || commonOpt.has_value()) {
                        Move simMove = neutralOpt.has_value()
                                        ? neutralOpt.value()
                                        : commonOpt.value();
                        futureTwoChainCount = simulateAfterOpponentCaptures(simMove);
                    }

                    // --- Parity rule (evaluating after opponent capture → flipped) ---
                    // Odd → NEUTRAL edge, Even → COMMON edge
                    Move chosen = endgameMove;
                    if ((futureTwoChainCount % 2) == 1) {
                        if (neutralOpt.has_value()) {
                            chosen = neutralOpt.value();
                            Log("[Phase 2] Predictive parity (odd future) → NEUTRAL edge "
                                + to_string(futureTwoChainCount) + " effective chains remain");
                        } else if (commonOpt.has_value()) {
                            chosen = commonOpt.value();
                            Log("[Phase 2] Predictive parity (odd future) → fallback COMMON edge");
                        }
                    } else {
                        if (commonOpt.has_value()) {
                            chosen = commonOpt.value();
                            Log("[Phase 2] Predictive parity (even future) → COMMON edge "
                                + to_string(futureTwoChainCount) + " effective chains remain");
                        } else if (neutralOpt.has_value()) {
                            chosen = neutralOpt.value();
                            Log("[Phase 2] Predictive parity (even future) → fallback NEUTRAL edge");
                        }
                    }

                    // Validate move
                    bool ok = false;
                    if (chosen.isHorizontal) {
                        if (chosen.row >= 0 && chosen.row < board.rows &&
                            chosen.col >= 0 && chosen.col < board.cols - 1 &&
                            board.horizontalLines[chosen.row][chosen.col] == 0)
                            ok = true;
                    } else {
                        if (chosen.row >= 0 && chosen.row < board.rows - 1 &&
                            chosen.col >= 0 && chosen.col < board.cols &&
                            board.verticalLines[chosen.row][chosen.col] == 0)
                            ok = true;
                    }

                    selectedMove = ok ? chosen : endgameMove;
                } else {
                    selectedMove = endgameMove;
                }

            }
        } else {
            // Fallback: sacrifice the smallest chain
            if (hasBestUnsafe) {
                selectedMove = bestUnsafeMove;
            } else if (hasBestCapture) {
                selectedMove = bestCaptureMove;
            } else {
                // Fallback to lexicographically first move
                // Find first valid move by scanning the board
                bool foundFallback = false;
                for (int r = 0; r < board.rows && !foundFallback; ++r) {
                    for (int c = 0; c < board.cols - 1; ++c) {
                        if (board.horizontalLines[r][c] == 0) {
                            selectedMove = Move{r, c, true};
                            foundFallback = true;
                            break;
                        }
                    }
                }
                if (!foundFallback) {
                    for (int r = 0; r < board.rows - 1 && !foundFallback; ++r) {
                        for (int c = 0; c < board.cols; ++c) {
                            if (board.verticalLines[r][c] == 0) {
                                selectedMove = Move{r, c, false};
                                foundFallback = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // PHASE 1: Combined heuristics (single-pass results)
        if (hasBestCapture) {
            selectedMove = bestCaptureMove;
            histInc(encodeMoveKey(selectedMove, board.rows, board.cols));
            Log("[Phase 1] Capture");
        } else if (!bestSafeMoves.empty()) {
            // Sophisticated seeding: incorporate board state AND the moves themselves
            // This creates different patterns based on which moves are available
            uint64_t seed = _matchSeed ^ _CURRENT_ZOBRIST;  // Full zobrist including turn
            
            // XOR in characteristics of all candidate moves to make seed dependent on the choice set
            for (const auto& m : bestSafeMoves) {
                uint64_t moveHash = ((uint64_t)m.row << 48) | ((uint64_t)m.col << 32) | 
                                   ((uint64_t)m.isHorizontal << 16) | (uint64_t)bestSafeMoves.size();
                seed ^= moveHash * 0x517cc1b727220a95ULL;
            }
            
            // Add position-based variety using box counts in different regions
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
            uniform_int_distribution<size_t> dist(0, bestSafeMoves.size() - 1);
            size_t selectedIdx = dist(_phase1_rng);
            selectedMove = bestSafeMoves[selectedIdx];
            
            histInc(encodeMoveKey(selectedMove, board.rows, board.cols));
            Log("[Phase 1] Safe move (selected " + to_string(selectedIdx + 1) + " of " + to_string(bestSafeMoves.size()) + " equal moves)");
        } else {
            // Fallback - use best unsafe if available, otherwise find first valid move
            if (hasBestUnsafe) {
                selectedMove = bestUnsafeMove;
            } else {
                // Find first valid move by scanning board
                bool found = false;
                for (int r = 0; r < board.rows && !found; ++r) {
                    for (int c = 0; c < board.cols - 1; ++c) {
                        if (board.horizontalLines[r][c] == 0) {
                            selectedMove = Move{r, c, true};
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) {
                    for (int r = 0; r < board.rows - 1 && !found; ++r) {
                        for (int c = 0; c < board.cols; ++c) {
                            if (board.verticalLines[r][c] == 0) {
                                selectedMove = Move{r, c, false};
                                found = true;
                                break;
                            }
                        }
                    }
                }
            }
            histInc(encodeMoveKey(selectedMove, board.rows, board.cols));
        }
    }

    // Log optimization statistics (Optimization #2 verification)
    size_t totalCalls = _validMovesCacheHits + _validMovesCacheMisses;
    if (totalCalls > 0) {
        double hitRate = 100.0 * _validMovesCacheHits / totalCalls;
        Log("ValidMoves Cache: " + to_string(_validMovesCacheHits) + " hits, " + 
            to_string(_validMovesCacheMisses) + " misses (" + 
            to_string((int)hitRate) + "% hit rate)");
    }
    
    // Log BitContext cache statistics (Optimization #3)
    size_t totalContextCalls = _bitContextCacheHits + _bitContextCacheMisses;
    if (totalContextCalls > 0) {
        double contextHitRate = 100.0 * _bitContextCacheHits / totalContextCalls;
        Log("BitContext Cache: " + to_string(_bitContextCacheHits) + " hits, " + 
            to_string(_bitContextCacheMisses) + " misses (" + 
            to_string((int)contextHitRate) + "% hit rate)");
    }

    return selectedMove;
}

static std::optional<Move> chooseExactMove(Controller& controller, const Board& board,
                                          const vector<Move>& legalMoves) {
    if (legalMoves.size() > EndgameSearch::maxEdges) return std::nullopt;
    const int remainingMs = controller.getTimeMs();
    if (remainingMs < 70) return std::nullopt;

    const int searchMs = std::min(200, (remainingMs - 50) / 20);
    const auto deadline = EndgameSearch::Clock::now() + std::chrono::milliseconds(searchMs);
    EndgameSearch search(board, legalMoves, deadline);
    const auto result = search.solve();
    if (!result) {
        Log("[SEARCH] Deadline reached with " + to_string(legalMoves.size()) + " edges left");
        return std::nullopt;
    }
    const auto [edge, margin] = *result;
    Log("[SEARCH] Exact margin " + to_string(margin) + " with " + to_string(legalMoves.size()) + " edges left");
    return legalMoves[edge];
}

std::pair<bool, Move> makeMove(Controller& controller) {
    const Board board = controller.getCurrentBoard();
    const auto legalMoves = board.getValidMoves();
    if (legalMoves.empty()) return {false, Move{0, 0, true}};

    Move move = legalMoves.front();
    if (legalMoves.size() > 1) {
        if (const auto exact = chooseExactMove(controller, board, legalMoves)) {
            move = *exact;
        } else {
            const Move candidate = chooseHeuristicMove(board, controller.getMySide());
            if (board.isValidMove(candidate)) move = candidate;
        }
    }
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
