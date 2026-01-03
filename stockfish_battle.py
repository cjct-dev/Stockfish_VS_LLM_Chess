"""
LLM vs Stockfish Chess Battle

An LLM model plays chess against the Stockfish engine using OpenRouter API.
Stockfish plays as white, LLM plays as black.
Uses pygame for live board visualization.
"""

import argparse
import os
import re
import sys
import time
import chess
import chess.engine
import pygame
import cv2
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from openrouter_agent import Agent, LLMResponse

# Load environment variables from .env file
load_dotenv()


# Configuration
BASE_MAX_TOKENS = 49152  # Base tokens for chain of thought responses (increased for models with longer responses)
TOKEN_INCREMENT = 8192  # Increase tokens by this much on each retry
MAX_TOKENS_CAP = 98304  # Maximum token limit to avoid excessive costs
MAX_MOVES = 150  # Maximum number of moves (half-moves) before declaring a draw
MAX_ILLEGAL_ATTEMPTS = 5  # Max retries for illegal moves per turn
MOVE_DELAY = 1.0  # Seconds to wait between moves for visualization

# Board display settings
SQUARE_SIZE = 80
BOARD_SIZE = SQUARE_SIZE * 8
INFO_WIDTH = 300
WINDOW_WIDTH = BOARD_SIZE + INFO_WIDTH
WINDOW_HEIGHT = BOARD_SIZE

# Sprites path (relative to script location)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SPRITES_PATH = os.path.join(SCRIPT_DIR, "sprites", "chesscraft-creative-commons-master-pieces-01_classic", "pieces", "01_classic")
RUNS_DIR = os.path.join(SCRIPT_DIR, "runs")  # Directory to store run outputs

# Colors
WHITE_SQUARE = (240, 217, 181)
BLACK_SQUARE = (181, 136, 99)
HIGHLIGHT_COLOR = (186, 202, 68)
TEXT_COLOR = (20, 20, 20)
BG_COLOR = (48, 46, 43)

# Chess piece letters (uppercase for display, color distinguishes sides)
PIECE_LETTERS = {
    'P': 'P', 'N': 'N', 'B': 'B', 'R': 'R', 'Q': 'Q', 'K': 'K',
    'p': 'P', 'n': 'N', 'b': 'B', 'r': 'R', 'q': 'Q', 'k': 'K',
}

SYSTEM_PROMPT = """You are an expert chess player playing as BLACK. Your goal is to WIN the game!

You will be given the current board position and a list of legal moves. Think through your move carefully before deciding.

=== CHESS RULES REFERENCE ===

PIECE MOVEMENTS:
- PAWN (P): Moves forward 1 square (2 on first move). Captures diagonally. Promotes on 8th rank.
- KNIGHT (N): Moves in "L" shape: 2 squares + 1 square perpendicular. Can jump over pieces.
- BISHOP (B): Moves diagonally any number of squares. Cannot jump.
- ROOK (R): Moves horizontally or vertically any number of squares. Cannot jump.
- QUEEN (Q): Combines Rook + Bishop movement. Cannot jump.
- KING (K): Moves 1 square in any direction.

SPECIAL MOVES:
- CASTLING: King moves 2 squares toward rook (e1g1 or e1c1 for white, e8g8 or e8c8 for black).
  Requirements: Neither piece has moved, no pieces between, king not in/through/into check.
- EN PASSANT: Pawn captures enemy pawn that just moved 2 squares, as if it moved 1.
- PROMOTION: Pawn reaching 8th rank must become Q, R, B, or N (e.g., e7e8q).

UCI FORMAT:
- Format: [from_square][to_square][promotion_piece]
- Squares: a-h (columns) + 1-8 (rows), e.g., e2, g7, h1
- Examples: e2e4 (pawn), g1f3 (knight), e1g1 (castle kingside), e7e8q (promote to queen)

=== RESPONSE FORMAT ===

1. First, analyze the position and think through your reasoning step by step
2. Consider tactics, piece activity, king safety, and your overall strategy
3. Evaluate the most promising candidate moves from the LEGAL MOVES list
4. After your analysis, output your final move on its own line in this EXACT format:
   Answer: <move>

Where <move> is a UCI format move from the legal moves list.
Examples: e7e5, g8f6, b8c6, d7d5, f8e7, e8g8 (castle kingside)

CRITICAL RULES:
- You are playing as BLACK (your pieces start on ranks 7-8)
- Your response MUST end with "Answer: <move>"
- The <move> MUST be one of the legal moves provided in the prompt
- Use UCI format: start square + end square (e.g., e7e5 moves the piece from e7 to e5)

Example response:
"The opponent played e4, controlling the center. I should contest the center with my own pawns. Looking at my legal moves, e7e5 directly challenges the center and opens lines for my bishop and queen. d7d5 is also solid. Let me go with the classical response.

Answer: e7e5"

IMPORTANT: You are playing against Stockfish, one of the strongest chess engines. Focus on solid, strategic play!"""


def find_previous_match_summary(llm_model: str) -> tuple[str | None, str | None]:
    """Find the most recent match summary for this LLM model.

    Args:
        llm_model: The model identifier (e.g., 'google/gemini-3-flash-preview')

    Returns:
        tuple: (summary_text, run_folder_name) or (None, None) if not found
    """
    if not os.path.exists(RUNS_DIR):
        return None, None

    # Create the safe model name prefix to match folders
    safe_llm_name = llm_model.replace("/", "_").replace(":", "_").replace(" ", "_")

    # Find all matching folders for this model
    matching_folders = []
    for folder_name in os.listdir(RUNS_DIR):
        if folder_name.startswith(safe_llm_name + "_"):
            folder_path = os.path.join(RUNS_DIR, folder_name)
            if os.path.isdir(folder_path):
                summary_file = os.path.join(folder_path, "match_summary.txt")
                if os.path.exists(summary_file):
                    matching_folders.append((folder_name, folder_path, summary_file))

    if not matching_folders:
        return None, None

    # Sort by folder name (which includes timestamp) to get the most recent
    matching_folders.sort(key=lambda x: x[0], reverse=True)

    # Read the most recent summary
    most_recent = matching_folders[0]
    try:
        with open(most_recent[2], "r", encoding="utf-8") as f:
            summary = f.read()
        return summary, most_recent[0]
    except Exception as e:
        print(f"Warning: Could not read previous summary: {e}")
        return None, None


def generate_match_summary(agent: Agent, board: chess.Board, move_history: list,
                          result: str, stockfish_name: str, previous_summary: str | None) -> str:
    """Have the LLM generate a summary of the match with lessons learned.

    Args:
        agent: The LLM agent
        board: Final board state
        move_history: List of moves played
        result: Game result string
        stockfish_name: Name of the Stockfish opponent
        previous_summary: Previous match summary if available

    Returns:
        str: The generated summary
    """
    # Format the move history nicely
    moves_formatted = []
    for i in range(0, len(move_history), 2):
        move_num = i // 2 + 1
        if i + 1 < len(move_history):
            moves_formatted.append(f"{move_num}. {move_history[i]} {move_history[i+1]}")
        else:
            moves_formatted.append(f"{move_num}. {move_history[i]}")

    game_notation = " ".join(moves_formatted)

    previous_context = ""
    if previous_summary:
        previous_context = f"""
=== YOUR PREVIOUS MATCH SUMMARY ===
{previous_summary}
=== END PREVIOUS SUMMARY ===

IMPORTANT: Your previous summary contains your evolving chess strategy and lessons from ALL prior games.
Review it carefully to identify:
- Goals you set for this game - did you achieve them?
- Recurring weaknesses you've been trying to fix - did they appear again?
- Strategies that have been working - did you continue to apply them?
- Long-term patterns in your play across multiple games
"""

    prompt = f"""The chess game has ended. Please write a detailed match summary and lessons learned.

{previous_context}
=== GAME DETAILS ===
You played as: BLACK
Opponent: {stockfish_name}
Result: {result}
Total moves: {len(move_history)}

Game moves (algebraic notation):
{game_notation}

Final position (FEN): {board.fen()}

=== YOUR TASK ===
Write a comprehensive match summary that includes:

1. **Game Overview**: Brief description of how the game unfolded (opening, middlegame, endgame phases)

2. **Critical Moments**: Identify 2-3 key turning points or critical positions in the game

3. **What Went Well**: Aspects of your play that were effective

4. **Mistakes & Missed Opportunities**: Analyze any errors or better alternatives you could have played

5. **Progress Report** (if previous summary exists):
   - **Improvements**: What goals from previous games did you successfully apply? What recurring issues have you fixed?
   - **Regressions**: Did any previously-solved problems reappear? Did you forget lessons you had learned?
   - **Persistent Challenges**: What weaknesses keep appearing across multiple games that need continued focus?

6. **Lessons Learned**: Specific, actionable insights to improve your play in future games against Stockfish

7. **Strategic Notes**: Any patterns or tendencies you noticed about your opponent's play

8. **Cumulative Strategy Guide**: Maintain a running list of your most important strategic principles discovered across ALL games. Update this list by:
   - Keeping principles that continue to prove valuable
   - Removing or revising principles that haven't worked
   - Adding new insights from this game

9. **Goals for Next Game**: 2-3 concrete things to focus on in your next match, prioritizing persistent weaknesses

Be honest and analytical. This summary will be provided to you before your next game to help you continuously improve. Think of this as your evolving chess knowledge base - each game should build upon the lessons of all previous games."""

    try:
        # No token limit for summaries - let the model generate as much as needed
        summary = agent.response(prompt)
        return summary
    except Exception as e:
        return f"Error generating summary: {str(e)}"


def find_stockfish() -> str:
    """Find the Stockfish executable on the system."""
    # Common locations for Stockfish
    common_paths = [
        "stockfish",  # In PATH
        "/usr/bin/stockfish",
        "/usr/local/bin/stockfish",
        "/usr/games/stockfish",
        "/opt/stockfish/stockfish",
        "/opt/homebrew/bin/stockfish",  # macOS Homebrew
        os.path.expanduser("~/.local/bin/stockfish"),
        os.path.join(SCRIPT_DIR, "stockfish"),  # Local to project
        os.path.join(SCRIPT_DIR, "stockfish", "stockfish"),
    ]

    for path in common_paths:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
        # Try with .exe extension for Windows
        if os.path.isfile(path + ".exe"):
            return path + ".exe"

    # Try which command
    import shutil
    stockfish_path = shutil.which("stockfish")
    if stockfish_path:
        return stockfish_path

    return None


def log_llm_response(log_file: str, model_name: str, move_number: int, attempt: int, tokens_used: int,
                     response: str, parsed_move: str | None, status: str, legal_moves: list,
                     reasoning: str | None = None):
    """Log an LLM response to the log file.

    Args:
        log_file: Path to the log file
        model_name: Name of the LLM model
        move_number: Current move number in the game
        attempt: Which attempt this is (1-5)
        tokens_used: Max tokens used for this request
        response: The raw LLM response
        parsed_move: The move that was parsed (or None if parsing failed)
        status: Status of the response (SUCCESS, ILLEGAL_MOVE, PARSE_ERROR, EMPTY, etc.)
        legal_moves: List of legal moves for context
        reasoning: Optional reasoning/thinking tokens from the model
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Status markers for quick scanning
    if status == "SUCCESS":
        marker = "✓ SUCCESS"
    elif status.startswith("RECOVERED"):
        marker = "⚠ RECOVERED"
    else:
        marker = "✗ FAILED"

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*80}\n")
        f.write(f"[{marker}] {timestamp}\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Move: {move_number} | Attempt: {attempt}/{MAX_ILLEGAL_ATTEMPTS} | Tokens: {tokens_used}\n")
        f.write(f"Status: {status}\n")
        if parsed_move:
            f.write(f"Parsed Move: {parsed_move}\n")
        f.write(f"Legal Moves ({len(legal_moves)}): {', '.join(legal_moves[:10])}{'...' if len(legal_moves) > 10 else ''}\n")

        # Log reasoning/thinking tokens if available
        if reasoning:
            f.write(f"--- Reasoning ({len(reasoning)} chars) ---\n")
            # Truncate very long reasoning in the log
            if len(reasoning) > 5000:
                f.write(f"{reasoning[:2500]}\n... [truncated {len(reasoning) - 5000} chars] ...\n{reasoning[-2500:]}\n")
            else:
                f.write(f"{reasoning}\n")

        f.write(f"--- Response ({len(response)} chars) ---\n")
        # Truncate very long responses in the log
        if len(response) > 2000:
            f.write(f"{response[:1000]}\n... [truncated {len(response) - 2000} chars] ...\n{response[-1000:]}\n")
        else:
            f.write(f"{response}\n")
        f.write(f"{'='*80}\n")


def create_user_prompt(board: chess.Board, color: str, move_history: list) -> str:
    """Create the prompt for the LLM with current game state."""
    legal_moves = [move.uci() for move in board.legal_moves]

    history_str = ""
    if move_history:
        moves_paired = []
        for i in range(0, len(move_history), 2):
            move_num = i // 2 + 1
            if i + 1 < len(move_history):
                moves_paired.append(f"{move_num}. {move_history[i]} {move_history[i+1]}")
            else:
                moves_paired.append(f"{move_num}. {move_history[i]}")
        history_str = "Move history: " + " ".join(moves_paired[-10:])  # Last 10 move pairs

    return f"""You are playing as {color}. Your goal is to WIN this game!

Current board (FEN): {board.fen()}

{history_str}

Legal moves: {', '.join(legal_moves)}

Think through your move carefully, then provide your final answer.
Remember: Your response MUST end with "Answer: <move>" where <move> is one of the legal moves listed above."""


def parse_move(response: str, legal_moves: list, board: chess.Board = None) -> tuple[str | None, str]:
    """Extract UCI move from LLM response.

    Returns:
        tuple: (parsed_move or None, error_type)
        error_type is empty string if successful
    """
    legal_lower = [m.lower() for m in legal_moves]

    # First, look for "Answer: <move>" pattern (case-insensitive) with full UCI move
    answer_patterns = [
        r'(?i)answer\s*:\s*\*\*([a-h][1-8][a-h][1-8][qrbnQRBN]?)\*\*',  # **move**
        r'(?i)answer\s*:\s*`([a-h][1-8][a-h][1-8][qrbnQRBN]?)`',  # `move`
        r'(?i)answer\s*:\s*([a-h][1-8][a-h][1-8][qrbnQRBN]?)',
        r'(?i)final\s+move\s*:\s*([a-h][1-8][a-h][1-8][qrbnQRBN]?)',
        r'(?i)my\s+move\s*:\s*([a-h][1-8][a-h][1-8][qrbnQRBN]?)',
        r'(?i)i\s+(?:will\s+)?(?:play|choose|select)\s*:\s*([a-h][1-8][a-h][1-8][qrbnQRBN]?)',
    ]

    for pattern in answer_patterns:
        match = re.search(pattern, response)
        if match:
            return match.group(1).lower(), ""

    # Try to find "Answer: <single_square>" and match to legal move ending in that square
    single_square_patterns = [
        r'(?i)answer\s*:\s*\*\*([a-h][1-8])\*\*',
        r'(?i)answer\s*:\s*`([a-h][1-8])`',
        r'(?i)answer\s*:\s*([a-h][1-8])(?:\s|$|\.)',
    ]

    for pattern in single_square_patterns:
        match = re.search(pattern, response)
        if match:
            dest_square = match.group(1).lower()
            # Find legal moves that end in this square
            matching_moves = [m for m in legal_lower if m[2:4] == dest_square]
            if len(matching_moves) == 1:
                return matching_moves[0], "single_square_matched"
            elif len(matching_moves) > 1:
                # Multiple pieces can move there - try to find context clues
                # Check for piece names in the response before "Answer:"
                answer_pos = response.lower().find("answer")
                context = response[:answer_pos] if answer_pos > 0 else response
                context_lower = context.lower()

                # Try to identify the piece from context
                piece_keywords = {
                    'knight': 'n', 'nf': 'n', 'ng': 'n', 'nc': 'n', 'nb': 'n', 'na': 'n', 'nd': 'n', 'ne': 'n', 'nh': 'n',
                    'bishop': 'b', 'bf': 'b', 'bg': 'b', 'bc': 'b', 'bb': 'b', 'ba': 'b', 'bd': 'b', 'be': 'b', 'bh': 'b',
                    'rook': 'r', 'rf': 'r', 'rg': 'r', 'rc': 'r', 'rb': 'r', 'ra': 'r', 'rd': 'r', 're': 'r', 'rh': 'r',
                    'queen': 'q', 'qf': 'q', 'qg': 'q', 'qc': 'q', 'qb': 'q', 'qa': 'q', 'qd': 'q', 'qe': 'q', 'qh': 'q',
                    'king': 'k', 'kf': 'k', 'kg': 'k', 'kc': 'k', 'kb': 'k', 'ka': 'k', 'kd': 'k', 'ke': 'k', 'kh': 'k',
                    'pawn': 'p',
                }

                if board:
                    for keyword, piece_type in piece_keywords.items():
                        if keyword in context_lower:
                            for move in matching_moves:
                                from_sq = chess.parse_square(move[:2])
                                piece = board.piece_at(from_sq)
                                if piece and piece.symbol().lower() == piece_type:
                                    return move, "single_square_with_piece_context"

                # Default to first matching move (often the pawn move)
                return matching_moves[0], "single_square_ambiguous"

    # Try to parse algebraic notation (e.g., "Nf6", "Bxc4", "O-O")
    algebraic_patterns = [
        r'(?i)answer\s*:\s*\*\*([NBRQK]?[a-h]?[1-8]?x?[a-h][1-8][=]?[QRBN]?)\*\*',
        r'(?i)answer\s*:\s*`([NBRQK]?[a-h]?[1-8]?x?[a-h][1-8][=]?[QRBN]?)`',
        r'(?i)answer\s*:\s*([NBRQK]?[a-h]?[1-8]?x?[a-h][1-8][=]?[QRBN]?)(?:\s|$|\.|\+|#)',
        r'(?i)answer\s*:\s*(O-O-O|O-O|0-0-0|0-0)',  # Castling
    ]

    if board:
        for pattern in algebraic_patterns:
            match = re.search(pattern, response)
            if match:
                san_move = match.group(1)
                # Handle castling notation variations
                san_move = san_move.replace('0-0-0', 'O-O-O').replace('0-0', 'O-O')
                try:
                    move = board.parse_san(san_move)
                    if move.uci() in legal_lower:
                        return move.uci(), "algebraic_notation"
                except:
                    pass

    # If no "Answer:" format found, try to find any UCI move at the end of response
    lines = response.strip().split('\n')

    # Check the last few lines for a move pattern
    uci_pattern = r'\b([a-h][1-8][a-h][1-8][qrbnQRBN]?)\b'

    for line in reversed(lines[-5:]):  # Check last 5 lines
        line = line.strip()
        if not line:
            continue
        matches = re.findall(uci_pattern, line.lower())
        if matches:
            move = matches[-1]
            if move in legal_lower:
                return move, ""

    # Last resort: find any UCI move pattern in entire response
    all_matches = re.findall(uci_pattern, response.lower())
    if all_matches:
        for match in reversed(all_matches):  # Prefer later matches
            if match in legal_lower:
                return match, "no_answer_tag_but_found_legal_move"
        # No legal move found, return last match anyway
        return all_matches[-1], "no_answer_tag"

    # Try to find any single square at the end and match to legal moves
    single_sq_anywhere = re.findall(r'\b([a-h][1-8])\b', response.lower())
    if single_sq_anywhere:
        dest_square = single_sq_anywhere[-1]
        matching_moves = [m for m in legal_lower if m[2:4] == dest_square]
        if len(matching_moves) >= 1:
            return matching_moves[0], "fallback_single_square"

    return None, "no_move_found"


class ChessGUI:
    """Pygame-based chess board visualization with video recording."""

    def __init__(self, white_name: str, black_name: str, run_folder: str = None, record_video: bool = True, match_number: int = 1):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("LLM vs Stockfish Chess Battle")

        self.white_name = white_name
        self.black_name = black_name
        self.match_number = match_number

        # Video recording setup
        self.record_video = record_video
        self.video_writer = None
        self.video_filename = None
        if record_video:
            video_name = "game.mp4"
            if run_folder:
                self.video_filename = os.path.join(run_folder, video_name)
            else:
                # Fallback to old behavior if no run folder provided
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe_white = white_name.replace("/", "-").replace(" ", "_")[:20]
                safe_black = black_name.replace("/", "-").replace(" ", "_")[:20]
                self.video_filename = f"chess_{safe_white}_vs_{safe_black}_{timestamp}.mp4"
            # Initialize video writer with H264 codec
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                self.video_filename, fourcc, 10.0, (WINDOW_WIDTH, WINDOW_HEIGHT)
            )
            print(f"Recording video to: {self.video_filename}")

        # Load fonts - try multiple fonts for chess piece support
        piece_fonts = ["DejaVu Sans", "Noto Sans Symbols2", "Noto Sans Symbols",
                       "Symbola", "FreeSerif", "FreeSans", None]  # None = default
        self.piece_font = None
        for font_name in piece_fonts:
            try:
                self.piece_font = pygame.font.SysFont(font_name, 64)
                break
            except:
                continue
        if self.piece_font is None:
            self.piece_font = pygame.font.Font(None, 64)

        self.info_font = pygame.font.SysFont("DejaVu Sans", 18) or pygame.font.Font(None, 18)
        self.small_font = pygame.font.SysFont("DejaVu Sans", 14) or pygame.font.Font(None, 14)
        self.title_font = pygame.font.SysFont("DejaVu Sans", 24, bold=True) or pygame.font.Font(None, 24)

        self.last_move = None
        self.status_message = "Game starting..."
        self.move_log = []

        # Statistics tracking (only for LLM/black player)
        self.black_move_times = []

        # Token usage tracking
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_reasoning_tokens = 0
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_reasoning_tokens = 0

        # Load piece sprites
        self.sprites = {}
        self.use_sprites = self._load_sprites()

    def _load_sprites(self) -> bool:
        """Load chess piece sprites from the sprites folder. Returns True if successful."""
        if not os.path.exists(SPRITES_PATH):
            print(f"Sprites folder not found at {SPRITES_PATH}, using letter fallback")
            return False

        # Mapping from chess piece symbols to sprite filenames
        sprite_files = {
            'P': 'w-pawn.png', 'N': 'w-knight.png', 'B': 'w-bishop.png',
            'R': 'w-rook.png', 'Q': 'w-queen.png', 'K': 'w-king.png',
            'p': 'b-pawn.png', 'n': 'b-knight.png', 'b': 'b-bishop.png',
            'r': 'b-rook.png', 'q': 'b-queen.png', 'k': 'b-king.png',
        }

        try:
            for symbol, filename in sprite_files.items():
                filepath = os.path.join(SPRITES_PATH, filename)
                if os.path.exists(filepath):
                    # Load and scale sprite to fit square
                    sprite = pygame.image.load(filepath).convert_alpha()
                    # Scale to slightly smaller than square for padding
                    sprite_size = int(SQUARE_SIZE * 0.85)
                    sprite = pygame.transform.smoothscale(sprite, (sprite_size, sprite_size))
                    self.sprites[symbol] = sprite
                else:
                    print(f"Sprite not found: {filepath}")
                    return False

            print(f"Successfully loaded {len(self.sprites)} piece sprites")
            return True
        except Exception as e:
            print(f"Error loading sprites: {e}, using letter fallback")
            return False

    def record_move_time(self, move_time: float):
        """Record the time taken for an LLM move."""
        self.black_move_times.append(move_time)

    def record_token_usage(self, prompt_tokens: int, completion_tokens: int, reasoning_tokens: int = 0):
        """Record token usage from an LLM call."""
        self.last_prompt_tokens = prompt_tokens
        self.last_completion_tokens = completion_tokens
        self.last_reasoning_tokens = reasoning_tokens
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_reasoning_tokens += reasoning_tokens

    def get_total_tokens(self) -> int:
        """Get total tokens used."""
        return self.total_prompt_tokens + self.total_completion_tokens

    def get_avg_time(self) -> float:
        """Get average move time for the LLM player."""
        return sum(self.black_move_times) / len(self.black_move_times) if self.black_move_times else 0.0

    def draw_board(self, board: chess.Board):
        """Draw the chess board and pieces."""
        # Draw squares
        for row in range(8):
            for col in range(8):
                x = col * SQUARE_SIZE
                y = row * SQUARE_SIZE

                # Determine square color
                is_light = (row + col) % 2 == 0
                color = WHITE_SQUARE if is_light else BLACK_SQUARE

                # Highlight last move
                square = chess.square(col, 7 - row)
                if self.last_move and (square == self.last_move.from_square or square == self.last_move.to_square):
                    color = HIGHLIGHT_COLOR

                pygame.draw.rect(self.screen, color, (x, y, SQUARE_SIZE, SQUARE_SIZE))

                # Draw piece
                piece = board.piece_at(square)
                if piece:
                    symbol = piece.symbol()

                    # Try to use sprite if available
                    if self.use_sprites and symbol in self.sprites:
                        sprite = self.sprites[symbol]
                        sprite_rect = sprite.get_rect(center=(x + SQUARE_SIZE // 2, y + SQUARE_SIZE // 2))
                        self.screen.blit(sprite, sprite_rect)
                    else:
                        # Fallback to letter rendering
                        letter = PIECE_LETTERS[symbol]
                        # White pieces: white fill with black outline
                        # Black pieces: black fill with white outline
                        if piece.color:  # White
                            # Draw outline (black)
                            for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)]:
                                outline = self.piece_font.render(letter, True, (0, 0, 0))
                                outline_rect = outline.get_rect(center=(x + SQUARE_SIZE // 2 + dx, y + SQUARE_SIZE // 2 + dy))
                                self.screen.blit(outline, outline_rect)
                            # Draw fill (white)
                            text = self.piece_font.render(letter, True, (255, 255, 255))
                        else:  # Black
                            # Draw outline (white)
                            for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)]:
                                outline = self.piece_font.render(letter, True, (255, 255, 255))
                                outline_rect = outline.get_rect(center=(x + SQUARE_SIZE // 2 + dx, y + SQUARE_SIZE // 2 + dy))
                                self.screen.blit(outline, outline_rect)
                            # Draw fill (black)
                            text = self.piece_font.render(letter, True, (30, 30, 30))
                        text_rect = text.get_rect(center=(x + SQUARE_SIZE // 2, y + SQUARE_SIZE // 2))
                        self.screen.blit(text, text_rect)

    def draw_info_panel(self, board: chess.Board, move_count: int):
        """Draw the info panel on the right side."""
        # Background
        pygame.draw.rect(self.screen, BG_COLOR, (BOARD_SIZE, 0, INFO_WIDTH, WINDOW_HEIGHT))

        y_offset = 15

        # Title
        title = self.title_font.render("LLM vs Stockfish", True, (255, 255, 255))
        self.screen.blit(title, (BOARD_SIZE + 20, y_offset))
        y_offset += 35

        # White player (Stockfish) - show name and settings on separate lines
        # Parse Stockfish name to separate base name from settings
        if "(" in self.white_name:
            base_name = self.white_name.split("(")[0].strip()
            settings = "(" + self.white_name.split("(")[1]
        else:
            base_name = self.white_name
            settings = None

        white_text = self.info_font.render(f"White: {base_name}", True, (255, 255, 255))
        self.screen.blit(white_text, (BOARD_SIZE + 20, y_offset))
        y_offset += 20
        if settings:
            settings_text = self.small_font.render(f"  {settings}", True, (180, 180, 180))
            self.screen.blit(settings_text, (BOARD_SIZE + 20, y_offset))
            y_offset += 18

        y_offset += 5

        # Black player (LLM) with stats
        black_text = self.info_font.render(f"Black: {self.black_name[:20]}", True, (255, 255, 255))
        self.screen.blit(black_text, (BOARD_SIZE + 20, y_offset))
        y_offset += 20

        # LLM stats
        black_avg = self.get_avg_time()
        black_stats = self.small_font.render(
            f"  Avg move time: {black_avg:.1f}s",
            True, (150, 200, 150))
        self.screen.blit(black_stats, (BOARD_SIZE + 20, y_offset))
        y_offset += 25

        # Match number
        match_text = self.info_font.render(f"Match #{self.match_number}", True, (255, 200, 100))
        self.screen.blit(match_text, (BOARD_SIZE + 20, y_offset))
        y_offset += 22

        # Turn indicator
        turn = "White" if board.turn else "Black"
        turn_text = self.info_font.render(f"Turn: {turn}", True, (255, 255, 255))
        self.screen.blit(turn_text, (BOARD_SIZE + 20, y_offset))
        y_offset += 22

        # Move count
        move_text = self.info_font.render(f"Moves: {move_count // 2 + 1}", True, (255, 255, 255))
        self.screen.blit(move_text, (BOARD_SIZE + 20, y_offset))
        y_offset += 28

        # Status
        status_text = self.info_font.render("Status:", True, (255, 255, 255))
        self.screen.blit(status_text, (BOARD_SIZE + 20, y_offset))
        y_offset += 20

        # Wrap status message
        words = self.status_message.split()
        lines = []
        current_line = ""
        for word in words:
            test_line = current_line + " " + word if current_line else word
            if self.info_font.size(test_line)[0] < INFO_WIDTH - 40:
                current_line = test_line
            else:
                lines.append(current_line)
                current_line = word
        if current_line:
            lines.append(current_line)

        for line in lines[:3]:
            line_text = self.info_font.render(line, True, (200, 200, 200))
            self.screen.blit(line_text, (BOARD_SIZE + 20, y_offset))
            y_offset += 18

        y_offset += 15

        # Recent moves
        moves_title = self.info_font.render("Recent moves:", True, (255, 255, 255))
        self.screen.blit(moves_title, (BOARD_SIZE + 20, y_offset))
        y_offset += 22

        for move in self.move_log[-8:]:  # Reduced to make room for token stats
            move_text = self.small_font.render(move, True, (180, 180, 180))
            self.screen.blit(move_text, (BOARD_SIZE + 20, y_offset))
            y_offset += 18

        y_offset += 10

        # Token usage stats
        tokens_title = self.small_font.render("Token Usage:", True, (255, 255, 255))
        self.screen.blit(tokens_title, (BOARD_SIZE + 20, y_offset))
        y_offset += 16

        # Last move tokens
        if self.last_reasoning_tokens > 0:
            last_think = self.small_font.render(f"  Last thinking: {self.last_reasoning_tokens:,}", True, (150, 150, 200))
            self.screen.blit(last_think, (BOARD_SIZE + 20, y_offset))
            y_offset += 14
        last_resp = self.small_font.render(f"  Last response: {self.last_completion_tokens:,}", True, (150, 200, 150))
        self.screen.blit(last_resp, (BOARD_SIZE + 20, y_offset))
        y_offset += 16

        # Total tokens
        total = self.get_total_tokens()
        total_text = self.small_font.render(f"  Total: {total:,} tokens", True, (200, 200, 100))
        self.screen.blit(total_text, (BOARD_SIZE + 20, y_offset))
        if self.total_reasoning_tokens > 0:
            y_offset += 14
            thinking_total = self.small_font.render(f"  (thinking: {self.total_reasoning_tokens:,})", True, (150, 150, 200))
            self.screen.blit(thinking_total, (BOARD_SIZE + 20, y_offset))

    def capture_frame(self):
        """Capture current screen as a video frame."""
        if self.record_video and self.video_writer is not None:
            # Get pygame surface as string buffer and convert to numpy array
            frame_data = pygame.surfarray.array3d(self.screen)
            # Pygame uses (width, height, channels) but OpenCV expects (height, width, channels)
            frame_data = np.transpose(frame_data, (1, 0, 2))
            # Pygame uses RGB but OpenCV expects BGR
            frame_data = cv2.cvtColor(frame_data, cv2.COLOR_RGB2BGR)
            self.video_writer.write(frame_data)

    def update(self, board: chess.Board, move_count: int, last_move=None, status=None):
        """Update the display."""
        if last_move:
            self.last_move = last_move
        if status:
            self.status_message = status

        self.screen.fill(BG_COLOR)
        self.draw_board(board)
        self.draw_info_panel(board, move_count)
        pygame.display.flip()

        # Capture frame for video recording
        self.capture_frame()

        # Handle events to keep window responsive
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
        return True

    def add_move_log(self, move_num: int, move: str, is_white: bool):
        """Add a move to the log."""
        if is_white:
            self.move_log.append(f"{move_num}. {move}")
        else:
            if self.move_log:
                self.move_log[-1] += f" {move}"

    def close(self):
        """Close the pygame window and finalize video recording."""
        if self.record_video and self.video_writer is not None:
            self.video_writer.release()
            print(f"Video saved to: {self.video_filename}")
        pygame.quit()


def get_stockfish_move(engine: chess.engine.SimpleEngine, board: chess.Board, time_limit: float = 1.0) -> chess.Move:
    """Get a move from Stockfish.

    Returns:
        chess.Move: The move chosen by Stockfish
    """
    result = engine.play(board, chess.engine.Limit(time=time_limit))
    return result.move


def get_llm_move(agent: Agent, board: chess.Board, color: str, move_history: list,
                 gui: ChessGUI, model_name: str, log_file: str) -> tuple[chess.Move | None, float, LLMResponse | None]:
    """Get a move from the LLM, with retries for illegal moves.

    Returns:
        tuple: (move or None if forfeit, time_taken, last_llm_response)
    """
    prompt = create_user_prompt(board, color, move_history)
    legal_moves = [move.uci() for move in board.legal_moves]
    start_time = time.time()
    move_number = len(move_history) // 2 + 1
    failed_attempts = []  # Track previous failures to include in retry prompts

    # Reset token count at start of each move
    agent.max_tokens = BASE_MAX_TOKENS

    for attempt in range(MAX_ILLEGAL_ATTEMPTS):
        try:
            # Increase tokens on each retry (might help with truncated responses)
            current_tokens = BASE_MAX_TOKENS + (attempt * TOKEN_INCREMENT)
            agent.max_tokens = min(current_tokens, MAX_TOKENS_CAP)

            gui.update(board, len(move_history), status=f"{color} thinking... (attempt {attempt + 1}/{MAX_ILLEGAL_ATTEMPTS}, tokens: {agent.max_tokens})")

            llm_response = agent.response_full(prompt)
            response = llm_response.content
            reasoning = llm_response.reasoning

            # Handle empty responses
            if not response or not response.strip():
                log_llm_response(log_file, model_name, move_number, attempt + 1, agent.max_tokens,
                               "(empty response)", None, "EMPTY_RESPONSE", legal_moves, reasoning=reasoning)
                failed_attempts.append("Attempt {}: Your response was empty.".format(attempt + 1))
                prompt = f"""PREVIOUS FAILED ATTEMPTS:
{chr(10).join(failed_attempts)}

Current board (FEN): {board.fen()}
Legal moves: {', '.join(legal_moves)}

Please analyze the position and respond with your move. Your response MUST end with "Answer: <move>" where <move> is one of the legal moves listed above."""
                continue

            move_str, error_type = parse_move(response, legal_moves, board)

            if move_str is None:
                # No move found at all - log and retry
                log_llm_response(log_file, model_name, move_number, attempt + 1, agent.max_tokens,
                               response, None, f"PARSE_ERROR:{error_type}", legal_moves, reasoning=reasoning)
                failed_attempts.append(f"Attempt {attempt + 1}: Could not parse a valid move from your response.")
                prompt = f"""PREVIOUS FAILED ATTEMPTS:
{chr(10).join(failed_attempts)}

Current board (FEN): {board.fen()}
Legal moves: {', '.join(legal_moves)}

Please analyze the position and respond with your move. Your response MUST end with "Answer: <move>" where <move> is one of the legal moves listed above."""
                continue

            # Try to parse as UCI move
            try:
                move = chess.Move.from_uci(move_str)
                if move in board.legal_moves:
                    # Success! Log and return
                    status = "SUCCESS" if not error_type else f"RECOVERED:{error_type}"
                    log_llm_response(log_file, model_name, move_number, attempt + 1, agent.max_tokens,
                                   response, move_str, status, legal_moves, reasoning=reasoning)
                    elapsed = time.time() - start_time
                    return move, elapsed, llm_response
                else:
                    # Check if it might be a promotion without the piece specified
                    if len(move_str) == 4:
                        for promo in ['q', 'r', 'b', 'n']:
                            promo_move = chess.Move.from_uci(move_str + promo)
                            if promo_move in board.legal_moves:
                                status = "SUCCESS" if not error_type else f"RECOVERED:{error_type}"
                                log_llm_response(log_file, model_name, move_number, attempt + 1, agent.max_tokens,
                                               response, promo_move.uci(), status, legal_moves, reasoning=reasoning)
                                elapsed = time.time() - start_time
                                return promo_move, elapsed, llm_response

                    # Move is illegal - log and retry
                    log_llm_response(log_file, model_name, move_number, attempt + 1, agent.max_tokens,
                                   response, move_str, f"ILLEGAL_MOVE:{move_str}", legal_moves, reasoning=reasoning)
                    failed_attempts.append(f"Attempt {attempt + 1}: Your move \"{move_str}\" is ILLEGAL - not in the legal moves list.")
                    prompt = f"""PREVIOUS FAILED ATTEMPTS:
{chr(10).join(failed_attempts)}

Current board (FEN): {board.fen()}
Legal moves: {', '.join(legal_moves)}

Pick one of the legal moves above. Your response MUST end with "Answer: <move>" where <move> is a move from the list."""

            except ValueError:
                # Invalid UCI format - log and retry
                log_llm_response(log_file, model_name, move_number, attempt + 1, agent.max_tokens,
                               response, move_str, f"INVALID_UCI:{move_str}", legal_moves, reasoning=reasoning)
                failed_attempts.append(f"Attempt {attempt + 1}: \"{move_str}\" is not valid UCI format.")
                prompt = f"""PREVIOUS FAILED ATTEMPTS:
{chr(10).join(failed_attempts)}

Current board (FEN): {board.fen()}
Legal moves: {', '.join(legal_moves)}

Please respond with "Answer: <move>" where <move> is a move from the legal moves list in UCI format (e.g., e7e5, g8f6)."""

        except Exception as e:
            print(f"Error getting move: {e}")
            log_llm_response(log_file, model_name, move_number, attempt + 1, agent.max_tokens,
                           f"EXCEPTION: {str(e)}", None, "API_ERROR", legal_moves)
            failed_attempts.append(f"Attempt {attempt + 1}: API error - {str(e)}")
            time.sleep(1)

    # If all 5 attempts failed, return None to indicate forfeit
    elapsed = time.time() - start_time
    print(f"  [FORFEIT: {color} failed to make a legal move after {MAX_ILLEGAL_ATTEMPTS} attempts]")
    return None, elapsed, None


def play_game(llm_model: str, stockfish_elo: int = None, stockfish_depth: int = None, stockfish_time: float = 1.0):
    """Play a game between Stockfish (white) and an LLM (black).

    Args:
        llm_model: OpenRouter model identifier for the LLM player
        stockfish_elo: Optional ELO rating to limit Stockfish strength (e.g., 800-3000)
        stockfish_depth: Optional search depth limit (e.g., 1-20)
        stockfish_time: Time limit per move for Stockfish in seconds
    """

    # Find Stockfish
    stockfish_path = find_stockfish()
    if not stockfish_path:
        print("ERROR: Stockfish not found!")
        print("\nPlease install Stockfish:")
        print("  - Arch Linux: sudo pacman -S stockfish")
        print("  - Ubuntu/Debian: sudo apt install stockfish")
        print("  - macOS: brew install stockfish")
        print("  - Or download from: https://stockfishchess.org/download/")
        print(f"\nAlternatively, place the stockfish binary in: {SCRIPT_DIR}")
        sys.exit(1)

    print(f"Using Stockfish at: {stockfish_path}")

    # Initialize Stockfish engine
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)

    # Configure Stockfish strength
    stockfish_name = "Stockfish"
    if stockfish_elo is not None:
        # Use UCI_LimitStrength and UCI_Elo options
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": stockfish_elo})
        stockfish_name = f"Stockfish (ELO {stockfish_elo})"
        print(f"Stockfish limited to ELO {stockfish_elo}")
    elif stockfish_depth is not None:
        stockfish_name = f"Stockfish (depth {stockfish_depth})"
        print(f"Stockfish limited to depth {stockfish_depth}")
    else:
        print("Stockfish running at full strength")

    # Look for previous match summary for this LLM
    previous_summary, previous_run_folder = find_previous_match_summary(llm_model)
    if previous_summary:
        print(f"Found previous match summary from: {previous_run_folder}")
        # Enhance system prompt with lessons from previous game
        enhanced_system_prompt = f"""{SYSTEM_PROMPT}

=== LESSONS FROM YOUR PREVIOUS GAME ===
Review these insights from your last match and apply them:

{previous_summary}

=== END PREVIOUS LESSONS ===

Apply these lessons in this game to improve your play!"""
    else:
        print("No previous match summary found - this is your first game!")
        enhanced_system_prompt = SYSTEM_PROMPT

    # Create LLM agent with chain of thought prompting (and previous lessons if available)
    llm_agent = Agent(
        model=llm_model,
        max_tokens=BASE_MAX_TOKENS,
        temperature=0.7,  # Slightly higher temperature for more creative thinking
        repetition_penalty=1.15,  # Discourage repetitive responses
        reasoning=True,  # Enable reasoning/thinking tokens if model supports it
        system_prompt=enhanced_system_prompt,
    )

    # Extract short names for display
    llm_name = llm_model.split("/")[-1]

    # Create run folder with LLM name and datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_llm_name = llm_model.replace("/", "_").replace(":", "_").replace(" ", "_")
    run_folder_name = f"{safe_llm_name}_{timestamp}"
    run_folder = os.path.join(RUNS_DIR, run_folder_name)

    # Count previous match folders to determine match number (before creating new folder)
    match_number = 1
    if os.path.exists(RUNS_DIR):
        for folder_name in os.listdir(RUNS_DIR):
            if folder_name.startswith(safe_llm_name + "_"):
                folder_path = os.path.join(RUNS_DIR, folder_name)
                if os.path.isdir(folder_path):
                    match_number += 1

    os.makedirs(run_folder, exist_ok=True)

    # Set up log file path in the run folder
    log_file = os.path.join(run_folder, "llm_responses.txt")

    # Initialize game
    board = chess.Board()
    move_history = []
    move_count = 0

    # Initialize GUI (Stockfish is white, LLM is black)
    gui = ChessGUI(stockfish_name, llm_name, run_folder=run_folder, match_number=match_number)

    # Initialize log file
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"{'#'*80}\n")
        f.write(f"# New Game Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# LLM Model: {llm_model}\n")
        f.write(f"# Opponent: {stockfish_name}\n")
        f.write(f"# Token Settings: base={BASE_MAX_TOKENS}, increment={TOKEN_INCREMENT}, cap={MAX_TOKENS_CAP}\n")
        f.write(f"# Reasoning Tokens: enabled (will log if model supports it)\n")
        f.write(f"# Run Folder: {run_folder}\n")
        f.write(f"{'#'*80}\n")

    # Show initial board for 10 seconds before starting
    gui.update(board, 0, status="Game starting in 10 seconds...")
    print("GUI ready. Game will start in 10 seconds...")
    for i in range(10, 0, -1):
        gui.update(board, 0, status=f"Game starting in {i} seconds...")
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                engine.quit()
                gui.close()
                return "Game closed before starting"
        time.sleep(1)

    print(f"\n{'='*60}")
    print(f"LLM vs Stockfish Chess Battle")
    print(f"White: {stockfish_name}")
    print(f"Black: {llm_model}")
    print(f"Run folder: {run_folder}")
    print(f"{'='*60}\n")

    result = None

    try:
        while not board.is_game_over() and move_count < MAX_MOVES:
            # Check for events
            if not gui.update(board, move_count):
                print("\nGame closed by user")
                result = "Game closed"
                break

            # Determine current player
            is_white = board.turn == chess.WHITE
            color = "White" if is_white else "Black"

            if is_white:
                # Stockfish's turn
                gui.update(board, move_count, status=f"Stockfish thinking...")

                if stockfish_depth is not None:
                    # Use depth limit instead of time
                    sf_result = engine.play(board, chess.engine.Limit(depth=stockfish_depth))
                    move = sf_result.move
                else:
                    move = get_stockfish_move(engine, board, stockfish_time)

                model_name = stockfish_name
                move_time = 0  # We don't track Stockfish time
            else:
                # LLM's turn
                move, move_time, llm_response = get_llm_move(llm_agent, board, color, move_history, gui, llm_model, log_file)
                model_name = llm_name

            # Record statistics (only for LLM)
            if not is_white:
                gui.record_move_time(move_time)
                if llm_response:
                    gui.record_token_usage(
                        llm_response.prompt_tokens,
                        llm_response.completion_tokens,
                        llm_response.reasoning_tokens
                    )

            # Check for forfeit (LLM only - Stockfish always makes legal moves)
            if move is None:
                result = f"FORFEIT! Black ({llm_name}) failed to make a legal move. White ({stockfish_name}) wins!"
                print(f"\n*** {result} ***")
                break

            # Make the move
            san_move = board.san(move)
            board.push(move)
            move_history.append(san_move)
            move_count += 1

            # Update GUI
            move_num = (move_count + 1) // 2
            gui.add_move_log(move_num, san_move, is_white)
            gui.update(board, move_count, last_move=move, status=f"{model_name} played {san_move}")

            if is_white:
                print(f"Move {move_num}: {color} ({model_name}) plays {san_move}")
            else:
                print(f"Move {move_num}: {color} ({model_name}) plays {san_move} ({move_time:.1f}s)")

            time.sleep(MOVE_DELAY)

        # Determine result
        if result is None:
            if board.is_checkmate():
                winner = "Black" if board.turn == chess.WHITE else "White"
                winner_name = llm_name if board.turn == chess.WHITE else stockfish_name
                loser_name = stockfish_name if board.turn == chess.WHITE else llm_name
                result = f"Checkmate! {winner} ({winner_name}) wins!"
            elif board.is_stalemate():
                result = "Draw by stalemate"
            elif board.is_insufficient_material():
                result = "Draw by insufficient material"
            elif board.is_fifty_moves():
                result = "Draw by fifty-move rule"
            elif board.is_repetition():
                result = "Draw by repetition"
            elif move_count >= MAX_MOVES:
                result = f"Draw by move limit ({MAX_MOVES} half-moves)"
            else:
                result = "Game ended"

        print(f"\n{'='*60}")
        print(f"RESULT: {result}")
        print(f"Total moves: {move_count}")
        print(f"\n--- Statistics ---")
        print(f"White ({stockfish_name}): Stockfish engine")
        print(f"Black ({llm_name}):")
        print(f"  Average move time: {gui.get_avg_time():.1f}s")
        print(f"Run folder: {run_folder}")
        print(f"{'='*60}")

        # Log final result to file
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'#'*80}\n")
            f.write(f"# GAME RESULT: {result}\n")
            f.write(f"# Total moves: {move_count}\n")
            f.write(f"# LLM avg move time: {gui.get_avg_time():.1f}s\n")
            f.write(f"{'#'*80}\n")

        # Show final position
        gui.update(board, move_count, status=result)

        # Generate match summary with lessons learned
        print("\nGenerating match summary...")
        gui.update(board, move_count, status="Generating match summary...")
        summary = generate_match_summary(llm_agent, board, move_history, result, stockfish_name, previous_summary)

        # Save the summary to the run folder
        summary_file = os.path.join(run_folder, "match_summary.txt")
        with open(summary_file, "w", encoding="utf-8") as f:
            f.write(f"# Match Summary - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Model: {llm_model}\n")
            f.write(f"# Opponent: {stockfish_name}\n")
            f.write(f"# Result: {result}\n")
            f.write(f"# Total Moves: {move_count}\n")
            f.write(f"{'#'*80}\n\n")
            f.write(summary)

        print(f"Match summary saved to: {summary_file}")
        gui.update(board, move_count, status="Summary generated!")

        # Capture extra frames at the end so result is visible in video (5 seconds at 10fps)
        print("\nCapturing final frames for video...")
        for _ in range(50):
            gui.capture_frame()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    break
            time.sleep(0.1)

        # Wait for user to close window (or auto-close after 5 more seconds for background mode)
        print("\nClose the window to exit (auto-closing in 5 seconds)...")
        start_wait = time.time()
        running = True
        while running and (time.time() - start_wait) < 5:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nGame interrupted by user")
    finally:
        engine.quit()
        gui.close()

    return result


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="LLM vs Stockfish Chess Battle - An LLM plays chess against Stockfish",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s google/gemini-2.0-flash-001
  %(prog)s anthropic/claude-3-haiku --elo 1500
  %(prog)s openai/gpt-4o --depth 10
  %(prog)s meta-llama/llama-3-70b-instruct --elo 800 --time 0.5
        """
    )

    parser.add_argument(
        "model",
        help="OpenRouter model identifier for the LLM player (e.g., google/gemini-2.0-flash-001)"
    )

    parser.add_argument(
        "--elo",
        type=int,
        metavar="RATING",
        help="Limit Stockfish to specified ELO rating (e.g., 800-3000). Lower = easier."
    )

    parser.add_argument(
        "--depth",
        type=int,
        metavar="N",
        help="Limit Stockfish search depth (e.g., 1-20). Lower = easier. Overrides --elo."
    )

    parser.add_argument(
        "--time",
        type=float,
        default=1.0,
        metavar="SECONDS",
        help="Time limit per move for Stockfish (default: 1.0 seconds)"
    )

    args = parser.parse_args()

    # Depth takes precedence over ELO if both specified
    if args.depth is not None:
        play_game(args.model, stockfish_depth=args.depth, stockfish_time=args.time)
    else:
        play_game(args.model, stockfish_elo=args.elo, stockfish_time=args.time)


if __name__ == "__main__":
    main()
