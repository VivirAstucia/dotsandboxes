import random

from ..move import Move

from ..custom_logger import log



AUTHOR = "VivirAstucia (revised by Copilot v3)"

MODEL = "GreedyV3"



class Bot:

    """

    A robust Dots and Boxes bot that correctly implements a greedy strategy,

    including proper chain simulation and explicit 2-chain trap logic.

    """



    def __init__(self, board):

        self.h = board.horizontal_lines

        self.v = board.vertical_lines

        self.R = len(self.v)

        self.C = len(self.h[0]) if self.h and self.h[0] else 0

   

    def plan_moves(self):

        """

        Main decision-making function. Returns a sequence of moves to make.

        """

        all_moves = self._get_valid_moves(self.h, self.v)

        if not all_moves:

            return []



        # Always re-compute the board state for accuracy

        be = self._compute_box_edge_counts(self.h, self.v, self.R, self.C)

        capturing_moves, neutral_moves, sacrificial_moves = self._classify_moves(be, all_moves)



        # 1. If there are capturing moves, find the best chain.

        if capturing_moves:

            log(f"[PRIO 1] Found {len(capturing_moves)} capturing moves. Analyzing chains.")

            return self._plan_best_capture(capturing_moves)



        # 2. If no captures, play a safe, neutral move.

        if neutral_moves:

            log(f"[PRIO 2] Found {len(neutral_moves)} neutral moves. Playing safely.")

            return [self._find_best_neutral(be, neutral_moves)]



        # 3. If no other option, make a calculated sacrifice.

        if sacrificial_moves:

            log(f"[PRIO 3] Found {len(sacrificial_moves)} sacrificial moves. Minimizing opponent's gain.")

            return [self._find_best_sacrifice(sacrificial_moves)]



        log("[FALLBACK] No moves classified. Playing random.")

        return [random.choice(all_moves)] if all_moves else []



    def _plan_best_capture(self, capturing_moves):

        """

        Analyzes all possible capture chains and returns the sequence of moves for the best one.

        - Prioritizes the longest chain.

        - Correctly handles the "2-chain trap" logic by returning only one move.

        """

        best_plan = {'len': -1, 'moves': []}

        processed_starts = set()



        for move in capturing_moves:

            if move in processed_starts:

                continue



            chain_moves = self._simulate_capture_chain(self.h, self.v, move)

            chain_len = len(chain_moves)

            processed_starts.add(move)



            if chain_len > best_plan['len']:

                best_plan = {'len': chain_len, 'moves': chain_moves}



        chain_len = best_plan['len']

       

        # Explicit logic for 2-chains: Set a trap if it's safe

        if chain_len == 2:

            first_move = best_plan['moves'][0]

            log(f"[STRAT] Analyzing 2-chain. First move: {first_move}")

           

            opponent_chain_len = self._get_opponent_chain_len_after_move(first_move)

           

            if opponent_chain_len <= 2:

                # The trap is safe. Take only one box and end the turn.

                log(f"[STRAT] Trap is safe (gives {opponent_chain_len} boxes). Setting trap by taking 1 box.")

                return [first_move]

            else:

                # The trap is unsafe. Opponent gets a long chain. Take both boxes.

                log(f"[STRAT] Trap is unsafe (gives {opponent_chain_len} boxes). Taking the full 2-chain.")

                return best_plan['moves']

       

        log(f"[STRAT] Taking longest chain (len: {chain_len}).")

        return best_plan['moves']



    def _find_best_neutral(self, be, neutral_moves):

        """Finds the best neutral move (prioritizes filling 1-edge boxes to 2-edge)."""

        best_move = None

        max_score = -1

        for move in neutral_moves:

            score = 0

            for r_box, c_box, new_count in self._simulate_box_counts_after_move(be, move):

                if be[r_box][c_box] == 1 and new_count == 2:

                    score += 1

            if score > max_score:

                max_score = score

                best_move = move

       

        if best_move and max_score > 0:

            log(f"[STRAT] Playing best neutral move (creates {max_score} 2-boxes).")

            return best_move

        return random.choice(neutral_moves)



    def _find_best_sacrifice(self, sacrificial_moves):

        """Finds the sacrificial move that gives the opponent the smallest chain."""

        best_move = None

        min_boxes_given = float('inf')

        for move in sacrificial_moves:

            boxes_given = self._get_opponent_chain_len_after_move(move)

            if boxes_given < min_boxes_given:

                min_boxes_given = boxes_given

                best_move = move

       

        if best_move:

            log(f"[STRAT] Sacrificing. Best move gives opponent a chain of {min_boxes_given} boxes.")

            return best_move

        return random.choice(sacrificial_moves)



    # --- Simulation and Helper Functions ---



    def _get_opponent_chain_len_after_move(self, move):

        """Simulates making a move and calculates the length of the chain the opponent would get."""

        sim_h, sim_v = self._get_board_after_move(self.h, self.v, move)

        sim_be = self._compute_box_edge_counts(sim_h, sim_v, self.R, self.C)

       

        total_boxes_given = 0

        seen_chains = set() # To handle multiple boxes pointing to the same chain

       

        for r in range(self.R):

            for c in range(self.C):

                if sim_be[r][c] == 3:

                    opponent_move = self._get_open_edge_of_3box(sim_h, sim_v, r, c)

                    if opponent_move and opponent_move not in seen_chains:

                        chain_moves = self._simulate_capture_chain(sim_h, sim_v, opponent_move)

                        total_boxes_given += len(chain_moves)

                        # Add all moves of the simulated chain to prevent re-counting

                        for m in chain_moves:

                            seen_chains.add(m)

        return total_boxes_given



    def _simulate_capture_chain(self, h, v, initial_move):

        """

        Accurately simulates a full capture chain, returning the list of moves in order.

        """

        sim_h, sim_v = [row[:] for row in h], [row[:] for row in v]

       

        moves_in_chain = []

        moves_to_process = [initial_move]

        processed_moves = set()



        while moves_to_process:

            current_move = moves_to_process.pop(0)

            if current_move in processed_moves: continue

            processed_moves.add(current_move)



            # Check if this move *actually* completes a box on the current sim board

            if self._boxes_completed_by_move(sim_h, sim_v, current_move) == 0:

                continue



            moves_in_chain.append(current_move)

            sim_h, sim_v = self._get_board_after_move(sim_h, sim_v, current_move)

            sim_be = self._compute_box_edge_counts(sim_h, sim_v, self.R, self.C)



            # Find new 3-sided boxes to continue the chain

            for r_box in range(self.R):

                for c_box in range(self.C):

                    if sim_be[r_box][c_box] == 3:

                        next_move = self._get_open_edge_of_3box(sim_h, sim_v, r_box, c_box)

                        if next_move:

                            moves_to_process.append(next_move)

        return moves_in_chain



    def _classify_moves(self, be, all_moves):

        """Sorts all valid moves into capturing, neutral, or sacrificial."""

        capturing, neutral, sacrificial = [], [], []

        for move in all_moves:

            if self._boxes_completed_by_move(self.h, self.v, move) > 0:

                capturing.append(move)

            else:

                is_safe = True

                for _, _, new_count in self._simulate_box_counts_after_move(be, move):

                    if new_count == 3:

                        is_safe = False

                        break

                if is_safe: neutral.append(move)

                else: sacrificial.append(move)

        return capturing, neutral, sacrificial



    # --- Board State and Utility Functions (Corrected and Verified) ---



    def _get_valid_moves(self, h, v):

        moves = []

        for r in range(self.R + 1):

            for c in range(self.C):

                if h[r][c] == 0: moves.append(Move(r, c, True))

        for r in range(self.R):

            for c in range(self.C + 1):

                if v[r][c] == 0: moves.append(Move(r, c, False))

        return moves



    def _compute_box_edge_counts(self, h, v, R, C):

        be = [[0] * C for _ in range(R)]

        for r in range(R):

            for c in range(C):

                be[r][c] = h[r][c] + h[r+1][c] + v[r][c] + v[r][c+1]

        return be



    def _boxes_completed_by_move(self, h, v, move):

        r, c = move.row, move.col

        count = 0

        if move.is_horizontal:

            if r > 0 and h[r-1][c] and v[r-1][c] and v[r-1][c+1]: count += 1

            if r < self.R and h[r+1][c] and v[r][c] and v[r][c+1]: count += 1

        else: # Vertical

            if c > 0 and v[r][c-1] and h[r][c-1] and h[r+1][c-1]: count += 1

            if c < self.C and v[r][c+1] and h[r][c] and h[r+1][c]: count += 1

        return count



    def _simulate_box_counts_after_move(self, be, move):

        r, c = move.row, move.col

        affected_boxes = []

        if move.is_horizontal:

            if r < self.R: affected_boxes.append((r, c))

            if r > 0: affected_boxes.append((r-1, c))

        else: # Vertical

            if c < self.C: affected_boxes.append((r, c))

            if c > 0: affected_boxes.append((r, c-1))

       

        result = []

        for r_box, c_box in affected_boxes:

            if 0 <= r_box < self.R and 0 <= c_box < self.C:

                result.append((r_box, c_box, be[r_box][c_box] + 1))

        return result



    def _get_open_edge_of_3box(self, h, v, r_box, c_box):

        if not h[r_box][c_box]: return Move(r_box, c_box, True)

        if not h[r_box+1][c_box]: return Move(r_box+1, c_box, True)

        if not v[r_box][c_box]: return Move(r_box, c_box, False)

        if not v[r_box][c_box+1]: return Move(r_box, c_box+1, False)

        return None

       

    def _get_board_after_move(self, h, v, move):

        sim_h, sim_v = [row[:] for row in h], [row[:] for row in v]

        if move.is_horizontal: sim_h[move.row][move.col] = 1

        else: sim_v[move.row][move.col] = 1

        return sim_h, sim_v



# --- Game Controller Interaction ---

# This part is now stateful to handle multi-move turns.

move_plan = []



def make_move(controller):

    global move_plan

    board = controller.get_current_board()



    # If we have a pre-calculated plan, execute the next move.

    if move_plan:

        move = move_plan.pop(0)

        log(f"[EXEC] Executing planned move: {move}")

    else:

        # Otherwise, create a new plan.

        log("[PLAN] No plan found. Generating new move plan.")

        bot = Bot(board)

        move_plan = bot.plan_moves()

        if not move_plan:

            # This can happen if there are no valid moves left.

            log("[WARN] Planner returned no moves. Defaulting.")

            return False, Move(0, 0, True)

        move = move_plan.pop(0)

        log(f"[PLAN] New plan: {[move] + move_plan}. Executing first move: {move}")



    req = controller.make_move(move)

    if not req:

        if move_plan:

            log("[INFO] Turn ended unexpectedly. Clearing remaining plan.")

            move_plan = []

           

    return req, move