from __future__ import annotations
import random
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Set

# --- DataClass and Logger (From Robust File) ---
try:
    from ..move import Move
except Exception:
    @dataclass(frozen=True)
    class Move:
        row: int
        col: int
        is_horizontal: bool

try:
    from ..custom_logger import log as project_log
except Exception:
    def project_log(msg: str) -> None:
        try:
            # Changed log file name to avoid conflicts
            with open("agent_refactored.log", "a") as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
        except Exception:
            pass

# --- Helper Functions (From Robust File) ---

def dims(h: List[List[int]], v: List[List[int]]) -> Tuple[int, int]:
    R = len(v)
    C = len(h[0]) if h and h[0] else 0
    return R, C

def valid_moves_from_board(board) -> List[Move]:
    try:
        return board.get_valid_moves()
    except Exception:
        h = board.horizontal_lines
        v = board.vertical_lines
        R, C = dims(h, v)
        mv: List[Move] = []
        for r in range(R + 1):
            for c in range(C):
                if h[r][c] == 0:
                    mv.append(Move(r, c, True))
        for r in range(R):
            for c in range(C + 1):
                if v[r][c] == 0:
                    mv.append(Move(r, c, False))
        return mv

def compute_box_edge_counts(h: List[List[int]], v: List[List[int]]) -> List[List[int]]:
    R, C = dims(h, v)
    be = [[0]*C for _ in range(R)]
    for r in range(R):
        for c in range(C):
            be[r][c] = (1 if h[r][c] else 0) + (1 if h[r+1][c] else 0) + \
                       (1 if v[r][c] else 0) + (1 if v[r][c+1] else 0)
    return be

def boxes_completed_by_move(h: List[List[int]], v: List[List[int]], mv: Move) -> int:
    R, C = dims(h, v)
    r, c = mv.row, mv.col
    cnt = 0
    if mv.is_horizontal:
        if 0 <= r < R and h[r+1][c] == 1 and v[r][c] == 1 and v[r][c+1] == 1:
            cnt += 1
        if 1 <= r <= R and h[r-1][c] == 1 and v[r-1][c] == 1 and v[r-1][c+1] == 1:
            cnt += 1
    else:
        if 0 <= r < R and 0 <= c < C and h[r][c] == 1 and h[r+1][c] == 1 and v[r][c+1] == 1:
            cnt += 1
        if 0 <= r < R and 0 <= c-1 < C and h[r][c-1] == 1 and h[r+1][c-1] == 1 and v[r][c-1] == 1:
            cnt += 1
    return cnt

def simulate_box_counts_after_move(be: List[List[int]], h: List[List[int]], v: List[List[int]], mv: Move) -> List[Tuple[int,int,int]]:
    R = len(be)
    C = len(be[0]) if be else 0
    res = []
    r, c = mv.row, mv.col
    if mv.is_horizontal:
        if 0 <= r < R and 0 <= c < C:
            res.append((r, c, be[r][c] + 1))
        if 1 <= r <= R and 0 <= c < C:
            res.append((r-1, c, be[r-1][c] + 1))
    else:
        if 0 <= r < R and 0 <= c-1 < C:
            res.append((r, c-1, be[r][c-1] + 1))
        if 0 <= r < R and 0 <= c < C:
            res.append((r, c, be[r][c] + 1))
    return res

def get_open_edges(be: List[List[int]], h: List[List[int]], v: List[List[int]], r: int, c: int) -> List[Move]:
    edges = []
    if h[r][c] == 0: edges.append(Move(r, c, True))
    if h[r+1][c] == 0: edges.append(Move(r+1, c, True))
    if v[r][c] == 0: edges.append(Move(r, c, False))
    if v[r][c+1] == 0: edges.append(Move(r, c+1, False))
    return edges

def get_neighbor_box(r: int, c: int, edge: Move, R: int, C: int) -> Optional[Tuple[int,int]]:
    er, ec, hor = edge.row, edge.col, edge.is_horizontal
    if hor:
        if r == er:
            return (r-1, c) if r-1 >= 0 else None
        else:
            return (r+1, c) if r+1 < R else None
    else:
        if c == ec:
            return (r, c-1) if c-1 >= 0 else None
        else:
            return (r, c+1) if c+1 < C else None

def calculate_chain_length(be: List[List[int]], h: List[List[int]], v: List[List[int]], 
                           start_r: int, start_c: int, forbidden_edge: Move, R: int, C: int) -> int:
    """Calculate length of chain starting from (start_r, start_c), not using forbidden_edge."""
    chain_len = 0
    stack = [(start_r, start_c)]
    seen = {(start_r, start_c)}
    
    while stack:
        cr, cc = stack.pop()
        chain_len += 1
        open_edges = get_open_edges(be, h, v, cr, cc)
        
        for edge in open_edges:
            if edge == forbidden_edge:
                continue
            nbr = get_neighbor_box(cr, cc, edge, R, C)
            if nbr is None or nbr in seen:
                continue
            nbr_r, nbr_c = nbr
            
            if be[nbr_r][nbr_c] == 2:
                nbr_open = get_open_edges(be, h, v, nbr_r, nbr_c)
                if edge in nbr_open:
                    seen.add(nbr)
                    stack.append(nbr)
    
    return chain_len

def analyze_sacrifice_with_parity(be: List[List[int]], h: List[List[int]], v: List[List[int]], 
                                  mv: Move, R: int, C: int) -> Tuple[int, int, bool]:
    """
    Analyze a sacrifice move considering parity.
    Returns: (total_boxes, net_gain, is_favorable)
    """
    starting_boxes = []
    for (r,c,new_count) in simulate_box_counts_after_move(be, h, v, mv):
        if be[r][c] == 2 and new_count == 3:
            starting_boxes.append((r,c))
    
    if not starting_boxes:
        return (0, 0, True)
    
    chain_lengths = []
    seen = set()
    
    for start_r, start_c in starting_boxes:
        if (start_r, start_c) in seen:
            continue
        chain_len = calculate_chain_length(be, h, v, start_r, start_c, mv, R, C)
        chain_lengths.append(chain_len)
        
        # Mark as seen
        stack = [(start_r, start_c)]
        seen.add((start_r, start_c))
        while stack:
            cr, cc = stack.pop()
            for edge in get_open_edges(be, h, v, cr, cc):
                if edge == mv:
                    continue
                nbr = get_neighbor_box(cr, cc, edge, R, C)
                if nbr and nbr not in seen and be[nbr[0]][nbr[1]] == 2:
                    nbr_open = get_open_edges(be, h, v, nbr[0], nbr[1])
                    if edge in nbr_open:
                        seen.add(nbr)
                        stack.append(nbr)
    
    total = sum(chain_lengths)
    
    if len(chain_lengths) == 0:
        return (0, 0, True)
    elif len(chain_lengths) == 1:
        L = chain_lengths[0]
        # Standard sacrifice: opponent takes L-2, we take 2
        net = 2 - (L - 2) if L >= 2 else 2
        favorable = L % 2 == 0  # Even chains are good for us
        return (total, net, favorable)
    elif len(chain_lengths) == 2:
        L_A, L_B = chain_lengths
        # Double-cross: we control which chain opponent gets
        # We'll take the larger chain
        net = max(L_A, L_B) - min(L_A, L_B)
        favorable = net > 0
        return (total, net, favorable)
    else:
        # Multi-way: generally unfavorable
        return (total, -total, False)


# --- NEW HELPER FUNCTIONS (To implement user's Prio 1 logic) ---

def get_open_edge_of_3box(h: List[List[int]], v: List[List[int]], r: int, c: int) -> Optional[Move]:
    """Get the single open edge of a 3-edge box."""
    if h[r][c] == 0:
        return Move(r, c, True)
    if h[r+1][c] == 0:
        return Move(r+1, c, True)
    if v[r][c] == 0:
        return Move(r, c, False)
    if v[r][c+1] == 0:
        return Move(r, c+1, False)
    return None

def get_capture_chain_info(h: List[List[int]], v: List[List[int]], initial_move: Move) -> Tuple[int, Move]:
    """
    Simulates a chain of *greedy captures* (3->4) starting from initial_move.
    This is different from `calculate_chain_length` which is for 2-edge chains.
    Returns (total_boxes_captured_in_chain, last_move_made_in_chain).
    """
    sim_h = [row[:] for row in h]
    sim_v = [row[:] for row in v]
    R, C = dims(h, v)
    
    moves_to_make: List[Move] = [initial_move]
    total_captures = 0
    last_move_made = initial_move
    processed_moves: Set[Move] = set()

    while moves_to_make:
        current_move = moves_to_make.pop(0)
        
        if current_move in processed_moves:
            continue
        processed_moves.add(current_move)
        
        # Check captures against *current* sim board
        captures_from_this_move = boxes_completed_by_move(sim_h, sim_v, current_move)
        
        # Apply move to sim board
        if current_move.is_horizontal:
            if sim_h[current_move.row][current_move.col] == 1: continue
            sim_h[current_move.row][current_move.col] = 1
        else:
            if sim_v[current_move.row][current_move.col] == 1: continue
            sim_v[current_move.row][current_move.col] = 1
            
        last_move_made = current_move
        total_captures += captures_from_this_move

        # If this move *was* a capture, check for new 3-boxes
        if captures_from_this_move > 0:
            boxes_to_check = [] # (r, c)
            if current_move.is_horizontal:
                r, c = current_move.row, current_move.col
                if 0 <= r < R: boxes_to_check.append((r, c)) # Box below
                if 1 <= r <= R: boxes_to_check.append((r-1, c)) # Box above
            else:
                r, c = current_move.row, current_move.col
                if 0 <= c < C: boxes_to_check.append((r, c)) # Box right
                if 0 <= c-1 < C: boxes_to_check.append((r, c-1)) # Box left
                
            for r_box, c_box in boxes_to_check:
                if not (0 <= r_box < R and 0 <= c_box < C):
                    continue 
                    
                be_val = sim_h[r_box][c_box] + sim_h[r_box+1][c_box] + sim_v[r_box][c_box] + sim_v[r_box][c_box+1]
                
                if be_val == 3:
                    open_edge = get_open_edge_of_3box(sim_h, sim_v, r_box, c_box)
                    if open_edge and open_edge not in processed_moves:
                        moves_to_make.append(open_edge)
    
    return total_captures, last_move_made


# --- NEW CORE LOGIC (Implements user's 3-priority outline) ---

def choose_best_move(board) -> Move:
    """
    Implements the 3-priority strategy from the user's outline
    using the helper functions from the "robust" file.
    """
    h = board.horizontal_lines
    v = board.vertical_lines
    all_moves = valid_moves_from_board(board)
    if not all_moves:
        return Move(0, 0, True)
    
    be = compute_box_edge_counts(h, v)
    R, C = dims(h, v)

    # --- Classify all available moves ---
    capturing_moves = []
    neutral_moves = []
    sacrificial_moves = []

    for mv in all_moves:
        captures = boxes_completed_by_move(h, v, mv)
        if captures > 0:
            capturing_moves.append(mv)
        else:
            # Check if it creates a 3-box
            is_safe = True
            for (r, c, new_count) in simulate_box_counts_after_move(be, h, v, mv):
                if new_count == 3:
                    is_safe = False
                    break
            if is_safe:
                neutral_moves.append(mv)
            else:
                sacrificial_moves.append(mv)

    # --- PRIORITY 1: Capturing Moves (User's Logic) ---
    if capturing_moves:
        project_log(f"[PRIO 1] Found {len(capturing_moves)} capturing moves.")
        
        chains = [] # (chain_len, first_move, last_move)
        for first_move in capturing_moves:
            # Use the helper function to simulate the greedy capture chain
            chain_len, last_move = get_capture_chain_info(h, v, first_move) 
            if chain_len > 0:
                chains.append((chain_len, first_move, last_move))
        
        if not chains:
             project_log(f"[ERROR] Capturing moves found but no chains simulated.")
             return random.choice(capturing_moves)
             
        chains_1 = [c for c in chains if c[0] == 1]
        chains_2 = [c for c in chains if c[0] == 2]
        chains_3_plus = [c for c in chains if c[0] >= 3]
        
        # Logic: "if yes (chain >= 3)" -> "make one 3-4 move"
        if chains_3_plus:
            best_move = chains_3_plus[0][1] # first_move
            project_log(f"[PRIO 1] Taking 3+ chain (len {chains_3_plus[0][0]})")
            return best_move
            
        # Logic: "if no (chain == 2)" -> "make the 3->4 move you would have got after that"
        if chains_2:
            best_move = chains_2[0][2] # last_move
            project_log(f"[PRIO 1] Playing last move of 2-chain: {best_move}")
            return best_move
            
        # Logic: "if no (chain == 1)" -> "just make the 3->4 move"
        if chains_1:
            best_move = chains_1[0][1] # first_move
            project_log(f"[PRIO 1] Taking 1-chain.")
            return best_move
            
        project_log(f"[PRIO 1] Fallback. Taking first chain found.")
        return chains[0][1] # Fallback

    # --- PRIORITY 2: Neutral Moves (User's Logic) ---
    if neutral_moves:
        project_log(f"[PRIO 2] Found {len(neutral_moves)} neutral moves. Scoring them.")
        
        best_mv = None
        best_score = -1 
        
        for mv in neutral_moves:
            score = 0
            # Logic: "Prefer moves that create 2-edge boxes"
            for (r,c,new_cnt) in simulate_box_counts_after_move(be, h, v, mv):
                 if be[r][c] == 1 and new_cnt == 2:
                    score += 1
            
            if score > best_score:
                best_score = score
                best_mv = mv
        
        if best_mv and best_score > 0:
            project_log(f"[PRIO 2] Playing best neutral move (creates {best_score} 2-boxes)")
            return best_mv
        
        # Fallback: no move creates a 2-box, so just pick one
        project_log(f"[PRIO 2] Playing random neutral move (no 2-boxes created)")
        return random.choice(neutral_moves)

    # --- PRIORITY 3: Sacrificial Moves (User's Logic) ---
    if sacrificial_moves:
        project_log(f"[PRIO 3] Found {len(sacrificial_moves)} sacrificial moves. Finding smallest chain.")
        
        best_move = None
        min_chain_given = float('inf')
        
        for mv in sacrificial_moves:
            # Logic: "Find the smallest chain"
            # Use the "robust" file's helper function for this
            total, net, favorable = analyze_sacrifice_with_parity(be, h, v, mv, R, C)
            
            if total < min_chain_given:
                min_chain_given = total
                best_move = mv
                
        if best_move:
            project_log(f"[PRIO 3] Sacrificing. Giving opponent smallest chain of {min_chain_given} boxes.")
            return best_move
        
        # Fallback
        project_log(f"[PRIO 3] Fallback. Playing random sacrificial move.")
        return random.choice(sacrificial_moves)

    # Should be unreachable
    project_log("[FALLBACK] No moves classified. Playing random.")
    return all_moves[0]


# --- Main Function (Modified to call new logic) ---

def make_move(controller) -> Tuple[bool, Move]:
    board = controller.get_current_board()
    
    try:
        if controller.get_time_ms() <= 300:
            project_log("[LOW TIME] Random move")
            valid = valid_moves_from_board(board)
            mv = random.choice(valid) if valid else Move(0,0,True)
            req = controller.make_move(mv)
            return req, mv
    except Exception:
        pass
    
    # Calls the new logic function
    mv = choose_best_move(board)
    req = controller.make_move(mv)
    project_log(f"[MOVE] {mv} requires_more={req}")
    return req, mv

# --- Original "Robust" Logic (Unused, for reference) ---

def choose_strategic_OLD(board) -> Move:
    """
    Strategic agent that beats the greedy double-cross opponent.
    THIS FUNCTION IS NO LONGER CALLED.
    """
    h = board.horizontal_lines
    v = board.vertical_lines
    moves = valid_moves_from_board(board)
    if not moves:
        return Move(0, 0, True)
    
    be = compute_box_edge_counts(h, v)
    R, C = dims(h, v)
    
    # Count game phase
    total_boxes = R * C
    completed_boxes = sum(1 for r in range(R) for c in range(C) if be[r][c] == 4)
    remaining = total_boxes - completed_boxes
    
    # PHASE 1: CAPTURE (always take)
    capture_moves = []
    for mv in moves:
        cnt = boxes_completed_by_move(h, v, mv)
        if cnt > 0:
            capture_moves.append((cnt, mv))
    
    if capture_moves:
        capture_moves.sort(key=lambda x: x[0], reverse=True)
        best_mv = capture_moves[0][1]
        project_log(f"[CAPTURE] Taking {capture_moves[0][0]} boxes with {best_mv}")
        return best_mv
    
    # Categorize moves
    safe_moves = []
    unsafe_moves = []
    
    for mv in moves:
        creates_three = False
        for (r,c,new_count) in simulate_box_counts_after_move(be, h, v, mv):
            if new_count == 3:
                creates_three = True
                break
        
        if not creates_three:
            safe_moves.append(mv)
        else:
            unsafe_moves.append(mv)
    
    # PHASE 2: SAFE MOVES (control building)
    if safe_moves:
        # Early game: prefer creating isolated 2-chains
        if remaining > total_boxes * 0.6:
            # Build 2-edge boxes away from existing structures
            one_to_two_isolated = []
            for mv in safe_moves:
                isolated_score = 0
                for (r,c,new_cnt) in simulate_box_counts_after_move(be, h, v, mv):
                    if be[r][c] == 1 and new_cnt == 2:
                        # Check if this box is isolated
                        neighbors_count = 0
                        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                            nr, nc = r+dr, c+dc
                            if 0 <= nr < R and 0 <= nc < C and be[nr][nc] >= 2:
                                neighbors_count += 1
                        if neighbors_count == 0:
                            isolated_score += 2
                        elif neighbors_count == 1:
                            isolated_score += 1
                
                if isolated_score > 0:
                    one_to_two_isolated.append((isolated_score, mv))
            
            if one_to_two_isolated:
                one_to_two_isolated.sort(key=lambda x: x[0], reverse=True)
                project_log(f"[EARLY] Building isolated 2-chain with {one_to_two_isolated[0][1]}")
                return one_to_two_isolated[0][1]
        
        # Mid-game: standard safe building
        one_to_two = []
        for mv in safe_moves:
            count = 0
            for (r,c,new_cnt) in simulate_box_counts_after_move(be, h, v, mv):
                if be[r][c] == 1 and new_cnt == 2:
                    count += 1
            if count > 0:
                one_to_two.append((count, mv))
        
        if one_to_two:
            one_to_two.sort(key=lambda x: x[0], reverse=True)
            project_log(f"[SAFE 1->2] Playing {one_to_two[0][1]}")
            return one_to_two[0][1]
        
        # Fallback: 0->1
        zero_to_one = []
        for mv in safe_moves:
            count = 0
            for (r,c,new_cnt) in simulate_box_counts_after_move(be, h, v, mv):
                if be[r][c] == 0 and new_cnt == 1:
                    count += 1
            if count > 0:
                zero_to_one.append((count, mv))
        
        if zero_to_one:
            zero_to_one.sort(key=lambda x: x[0], reverse=True)
            project_log(f"[SAFE 0->1] Playing {zero_to_one[0][1]}")
            return zero_to_one[0][1]
        
        project_log(f"[SAFE] Random safe move {safe_moves[0]}")
        return safe_moves[0]
    
    # PHASE 3: FORCED SACRIFICE (exploit opponent's greedy capture)
    project_log(f"[SACRIFICE] Analyzing forced sacrifices...")
    
    sacrifice_options = []
    for mv in unsafe_moves:
        total, net, favorable = analyze_sacrifice_with_parity(be, h, v, mv, R, C)
        sacrifice_options.append((total, -net, favorable, mv))  # -net because higher is better
    
    if not sacrifice_options:
        project_log(f"[FALLBACK] Random move {unsafe_moves[0]}")
        return unsafe_moves[0]
    
    # Sort: prefer favorable sacrifices, then smallest total, then best net
    sacrifice_options.sort(key=lambda x: (not x[2], x[0], x[1]))
    
    best = sacrifice_options[0]
    project_log(f"[SACRIFICE] Chose sacrifice: total={best[0]}, net={-best[1]}, favorable={best[2]}, move={best[3]}")
    return best[3]