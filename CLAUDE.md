# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Important: Version Control

When making changes to code files in this repository, always push updates to the linked GitHub repository to keep the remote in sync.

## Project Overview

LLM vs Stockfish Chess Battle - A pygame-based application that pits Large Language Models against the Stockfish chess engine, with live visualization and MP4 video recording.

## Running the Application

```bash
# Activate virtual environment
source .venv/bin/activate

# Run with default settings (full strength Stockfish)
python stockfish_battle.py "model/name"

# Limit Stockfish to specific ELO rating
python stockfish_battle.py "model/name" --elo 1500

# Limit Stockfish search depth
python stockfish_battle.py "model/name" --depth 10

# Adjust time per move
python stockfish_battle.py "model/name" --time 0.5

# Example with specific model
python stockfish_battle.py "google/gemini-2.0-flash-001" --elo 1200

# Run multiple games and graph learning progress
python learning_curve.py "model/name" --games 10 --elo 1200

# Analyze existing games without running new ones
python learning_curve.py "model/name" --games 0 --continue

# Continue from previous runs and add more games
python learning_curve.py "model/name" --games 5 --elo 1200 --continue
```

## Environment Setup

Requires `OPENROUTER_API_KEY` in `.env` file (loaded via python-dotenv).

## Architecture

### Main Files

- **`openrouter_agent.py`**: Generic OpenRouter API wrapper
  - `Agent` class handles API calls to OpenRouter
  - Supports both stateless (`response()`) and stateful (`chat()`) interactions
  - Supports reasoning/thinking tokens for compatible models
  - Configurable: temperature, max_tokens, top_p, top_k, penalties, etc.

- **`stockfish_battle.py`**: Main game orchestration
  - `ChessGUI` class: pygame visualization + OpenCV video recording
  - `get_llm_move()`: Handles LLM move requests with retry logic for illegal moves
  - `get_stockfish_move()`: Gets moves from Stockfish via `chess.engine`
  - `generate_match_summary()`: LLM generates post-game analysis
  - Configurable Stockfish strength: `--elo` (rating) or `--depth` (search depth)

- **`learning_curve.py`**: Multi-game runner with learning visualization
  - Runs multiple games sequentially and tracks metrics
  - Graphs in-context learning progress after each game
  - Tracks: game results (win/loss/draw/forfeit), moves survived, illegal attempts
  - Can analyze existing games or continue from previous runs

### Game Flow

1. Stockfish plays as White, LLM plays as Black
2. Each LLM turn: board state (FEN) + legal moves sent to LLM
3. LLM response parsed for UCI move (e.g., `e7e5`, `g8f6`)
4. Up to 5 retries for illegal moves with helpful error messages
5. Game ends on checkmate, draw conditions, forfeit, or move limit (150)
6. Post-game: LLM generates match summary with lessons learned
7. Previous match summaries are fed to LLM in future games for improvement

### Output Structure

Each game creates a run folder in `runs/` with:
- `game.mp4`: Video recording of the match
- `llm_responses.txt`: Log of all LLM responses and move attempts
- `match_summary.txt`: LLM-generated analysis and lessons learned

### Key Constants

- `MAX_ILLEGAL_ATTEMPTS = 5`: Retries before forfeit
- `MAX_MOVES = 150`: Half-moves before draw
- `MOVE_DELAY = 1.0`: Seconds between moves
- `BASE_MAX_TOKENS = 49152`: Initial token limit for LLM responses
- `TOKEN_INCREMENT = 8192`: Token increase per retry

## Dependencies

- `python-chess`: Game logic and Stockfish integration
- `pygame`: Live board visualization
- `opencv-python` (cv2): Video recording
- `requests`: API calls to OpenRouter
- `python-dotenv`: Environment variable loading
- `matplotlib`: Learning curve visualization (for learning_curve.py)
- `numpy`: Trend line calculations (optional, for learning_curve.py)

### System Requirements

Stockfish binary must be installed:
- Arch Linux: `sudo pacman -S stockfish`
- Ubuntu/Debian: `sudo apt install stockfish`
- macOS: `brew install stockfish`
