# Stockfish vs LLM Chess

A Python application that pits Large Language Models against the Stockfish chess engine. Watch AI models try to beat one of the strongest chess engines in the world!

![Chess Battle](https://img.shields.io/badge/Chess-Battle-green)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Features

- **Live Visualization**: Real-time pygame chess board with piece sprites
- **Video Recording**: Automatic MP4 recording of every game
- **Any LLM via OpenRouter**: Use any model available on OpenRouter (GPT-4, Claude, Gemini, Llama, etc.)
- **Adjustable Difficulty**: Limit Stockfish strength by ELO rating or search depth
- **Learning System**: LLMs generate post-game summaries that are fed back in future games
- **Detailed Logging**: Complete logs of all LLM responses and move attempts
- **Reasoning Token Support**: Compatible with models that support thinking/reasoning tokens

## Installation

### Prerequisites

1. **Python 3.8+**
2. **Stockfish chess engine**:
   ```bash
   # Arch Linux
   sudo pacman -S stockfish

   # Ubuntu/Debian
   sudo apt install stockfish

   # macOS
   brew install stockfish
   ```

3. **OpenRouter API Key**: Get one at [openrouter.ai](https://openrouter.ai)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/Stockfish_VS_LLM_Chess.git
cd Stockfish_VS_LLM_Chess

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install python-chess pygame opencv-python requests python-dotenv numpy

# Create .env file with your API key
echo "OPENROUTER_API_KEY=your_api_key_here" > .env
```

## Usage

### Basic Usage

```bash
# Activate virtual environment
source .venv/bin/activate

# Run a game (Stockfish at full strength)
python stockfish_battle.py "google/gemini-2.0-flash-001"

# Run with Claude
python stockfish_battle.py "anthropic/claude-3-5-sonnet"

# Run with GPT-4
python stockfish_battle.py "openai/gpt-4o"
```

### Adjusting Stockfish Difficulty

```bash
# Limit to ELO 1500 (intermediate level)
python stockfish_battle.py "google/gemini-2.0-flash-001" --elo 1500

# Limit to ELO 800 (beginner level)
python stockfish_battle.py "meta-llama/llama-3-70b-instruct" --elo 800

# Limit search depth (lower = easier)
python stockfish_battle.py "openai/gpt-4o" --depth 5

# Adjust time per move
python stockfish_battle.py "anthropic/claude-3-haiku" --time 0.5
```

### Command Line Options

| Option | Description |
|--------|-------------|
| `model` | OpenRouter model identifier (required) |
| `--elo RATING` | Limit Stockfish to ELO rating (800-3000) |
| `--depth N` | Limit search depth (1-20, overrides --elo) |
| `--time SECONDS` | Time limit per Stockfish move (default: 1.0) |

## How It Works

1. **Game Setup**: Stockfish plays as White, the LLM plays as Black
2. **LLM Prompting**: Each turn, the LLM receives:
   - Current board position (FEN notation)
   - List of legal moves
   - Chess rules reference
   - Previous game lessons (if available)
3. **Move Parsing**: The system extracts UCI moves from LLM responses
4. **Retry Logic**: Up to 5 attempts for illegal moves with helpful feedback
5. **Game End**: Checkmate, draw conditions, forfeit (5 failed moves), or move limit
6. **Post-Game**: LLM generates a match summary analyzing the game

## Output

Each game creates a folder in `runs/` containing:

```
runs/
  google_gemini-2.0-flash-001_20250103_120000/
    game.mp4              # Video recording of the match
    llm_responses.txt     # Detailed log of all LLM responses
    match_summary.txt     # LLM-generated game analysis
```

### Learning Across Games

The `match_summary.txt` from each game is automatically fed to the LLM in its next game. This creates a learning loop where the model can:
- Remember lessons from previous games
- Track recurring mistakes
- Build strategic knowledge over time

## Project Structure

```
Stockfish_VS_LLM_Chess/
  stockfish_battle.py    # Main game orchestration
  openrouter_agent.py    # OpenRouter API wrapper
  sprites/               # Chess piece images
  runs/                  # Game recordings and logs
  .env                   # API key (not tracked)
  CLAUDE.md              # Claude Code instructions
  README.md              # This file
```

## Dependencies

- `python-chess` - Chess logic and Stockfish integration
- `pygame` - Real-time board visualization
- `opencv-python` - Video recording
- `requests` - OpenRouter API calls
- `python-dotenv` - Environment variable management
- `numpy` - Array operations for video frames

## Supported Models

Any model on [OpenRouter](https://openrouter.ai/models) works, including:
- OpenAI: `openai/gpt-4o`, `openai/gpt-4-turbo`
- Anthropic: `anthropic/claude-3-5-sonnet`, `anthropic/claude-3-opus`
- Google: `google/gemini-2.0-flash-001`, `google/gemini-pro`
- Meta: `meta-llama/llama-3-70b-instruct`
- And many more...

## Tips for Better Performance

1. **Use reasoning-capable models**: Models with chain-of-thought tend to play better
2. **Start with lower ELO**: Let the LLM build confidence with `--elo 800`
3. **Check the logs**: `llm_responses.txt` shows exactly what the model is thinking
4. **Let it learn**: Run multiple games - the learning system improves play over time

## License

MIT License - feel free to use, modify, and distribute.

## Contributing

Contributions welcome! Feel free to:
- Add support for different chess UIs
- Improve the prompting strategy
- Add tournament mode for multiple models
- Create better move parsing heuristics

## Acknowledgments

- [Stockfish](https://stockfishchess.org/) - The amazing open-source chess engine
- [OpenRouter](https://openrouter.ai/) - Unified API for LLM access
- [python-chess](https://python-chess.readthedocs.io/) - Excellent chess library
- Chess piece sprites from [ChessCraft](https://github.com/thechessworld/chesscraft)
