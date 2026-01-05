#!/usr/bin/env python3
"""
LLM Learning Curve Analyzer

Runs multiple chess games against Stockfish and graphs the in-context learning progress.
Tracks metrics like game result, moves survived, and illegal move attempts over time.
"""

import argparse
import os
import re
import sys
import subprocess
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

# Script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(SCRIPT_DIR, "runs")


@dataclass
class GameResult:
    """Stores metrics from a single game."""
    game_number: int
    result: str  # 'win', 'loss', 'draw', 'forfeit'
    result_detail: str  # Full result description
    total_moves: int  # Half-moves (plies)
    illegal_attempts: int  # Total illegal move attempts
    run_folder: str
    timestamp: str


@dataclass
class LearningStats:
    """Cumulative statistics across all games."""
    games: list = field(default_factory=list)

    def add_game(self, game: GameResult):
        self.games.append(game)

    @property
    def total_games(self) -> int:
        return len(self.games)

    @property
    def wins(self) -> int:
        return sum(1 for g in self.games if g.result == 'win')

    @property
    def losses(self) -> int:
        return sum(1 for g in self.games if g.result == 'loss')

    @property
    def draws(self) -> int:
        return sum(1 for g in self.games if g.result == 'draw')

    @property
    def forfeits(self) -> int:
        return sum(1 for g in self.games if g.result == 'forfeit')

    @property
    def avg_moves(self) -> float:
        if not self.games:
            return 0.0
        return sum(g.total_moves for g in self.games) / len(self.games)

    @property
    def avg_illegal_attempts(self) -> float:
        if not self.games:
            return 0.0
        return sum(g.illegal_attempts for g in self.games) / len(self.games)

    def win_rate(self) -> float:
        if not self.games:
            return 0.0
        return self.wins / len(self.games) * 100

    def survival_rate(self) -> float:
        """Percentage of games that weren't forfeits."""
        if not self.games:
            return 0.0
        return (1 - self.forfeits / len(self.games)) * 100


def parse_log_file(log_path: str) -> int:
    """Parse the LLM responses log to count illegal move attempts.

    Returns:
        int: Total number of failed attempts (illegal moves, parse errors, etc.)
    """
    if not os.path.exists(log_path):
        return 0

    illegal_count = 0
    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()
        # Count failed attempts (marked with ✗ FAILED or ⚠ RECOVERED)
        illegal_count += len(re.findall(r'\[✗ FAILED\]', content))
        # Also count recovered attempts as they represent initial failures
        illegal_count += len(re.findall(r'\[⚠ RECOVERED\]', content))

    return illegal_count


def parse_result_from_log(log_path: str) -> tuple[str, str, int]:
    """Parse game result and move count from log file.

    Returns:
        tuple: (result_type, result_detail, total_moves)
    """
    if not os.path.exists(log_path):
        return 'unknown', 'Log file not found', 0

    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Find the GAME RESULT line
    result_match = re.search(r'# GAME RESULT: (.+)', content)
    moves_match = re.search(r'# Total moves: (\d+)', content)

    result_detail = result_match.group(1) if result_match else 'Unknown result'
    total_moves = int(moves_match.group(1)) if moves_match else 0

    # Classify the result
    result_lower = result_detail.lower()
    if 'forfeit' in result_lower:
        result_type = 'forfeit'
    elif 'checkmate' in result_lower:
        # Check if LLM (Black) won or lost
        if 'black' in result_lower and 'wins' in result_lower:
            result_type = 'win'
        else:
            result_type = 'loss'
    elif 'draw' in result_lower or 'stalemate' in result_lower:
        result_type = 'draw'
    elif 'closed' in result_lower:
        result_type = 'unknown'
    else:
        result_type = 'unknown'

    return result_type, result_detail, total_moves


def get_existing_games(model_name: str) -> list[GameResult]:
    """Load existing game results for a model from the runs directory."""
    games = []
    safe_model_name = model_name.replace("/", "_").replace(":", "_").replace(" ", "_")

    if not os.path.exists(RUNS_DIR):
        return games

    matching_folders = []
    for folder_name in os.listdir(RUNS_DIR):
        if folder_name.startswith(safe_model_name + "_"):
            folder_path = os.path.join(RUNS_DIR, folder_name)
            if os.path.isdir(folder_path):
                matching_folders.append((folder_name, folder_path))

    # Sort by folder name (timestamp) to get chronological order
    matching_folders.sort(key=lambda x: x[0])

    for i, (folder_name, folder_path) in enumerate(matching_folders, 1):
        log_path = os.path.join(folder_path, "llm_responses.txt")

        result_type, result_detail, total_moves = parse_result_from_log(log_path)
        illegal_attempts = parse_log_file(log_path)

        # Extract timestamp from folder name
        timestamp_match = re.search(r'(\d{8}_\d{6})$', folder_name)
        timestamp = timestamp_match.group(1) if timestamp_match else 'unknown'

        game = GameResult(
            game_number=i,
            result=result_type,
            result_detail=result_detail,
            total_moves=total_moves,
            illegal_attempts=illegal_attempts,
            run_folder=folder_path,
            timestamp=timestamp
        )
        games.append(game)

    return games


def plot_learning_curve(stats: LearningStats, model_name: str, save_path: Optional[str] = None):
    """Create and display/save the learning curve visualization."""
    if not stats.games:
        print("No games to plot!")
        return

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'LLM Learning Curve: {model_name}', fontsize=14, fontweight='bold')

    game_numbers = [g.game_number for g in stats.games]

    # --- Plot 1: Game Results Over Time ---
    ax1 = axes[0, 0]

    # Color-code by result
    colors = []
    for g in stats.games:
        if g.result == 'win':
            colors.append('green')
        elif g.result == 'draw':
            colors.append('blue')
        elif g.result == 'loss':
            colors.append('orange')
        else:  # forfeit
            colors.append('red')

    ax1.scatter(game_numbers, [1] * len(game_numbers), c=colors, s=200, marker='s')
    ax1.set_xlim(0.5, len(game_numbers) + 0.5)
    ax1.set_ylim(0.5, 1.5)
    ax1.set_xlabel('Game Number')
    ax1.set_title('Game Results')
    ax1.set_yticks([])
    ax1.set_xticks(game_numbers)

    # Legend
    legend_patches = [
        mpatches.Patch(color='green', label='Win'),
        mpatches.Patch(color='blue', label='Draw'),
        mpatches.Patch(color='orange', label='Loss'),
        mpatches.Patch(color='red', label='Forfeit'),
    ]
    ax1.legend(handles=legend_patches, loc='upper right')

    # --- Plot 2: Moves Survived Per Game ---
    ax2 = axes[0, 1]
    moves_per_game = [g.total_moves for g in stats.games]
    bars = ax2.bar(game_numbers, moves_per_game, color='steelblue', alpha=0.7)

    # Color bars by result
    for bar, game in zip(bars, stats.games):
        if game.result == 'win':
            bar.set_color('green')
        elif game.result == 'draw':
            bar.set_color('blue')
        elif game.result == 'loss':
            bar.set_color('orange')
        else:
            bar.set_color('red')

    ax2.set_xlabel('Game Number')
    ax2.set_ylabel('Moves (half-moves)')
    ax2.set_title('Moves Survived Per Game')
    ax2.set_xticks(game_numbers)

    # Add trend line if we have enough data
    if len(game_numbers) >= 3:
        z = np.polyfit(game_numbers, moves_per_game, 1)
        p = np.poly1d(z)
        ax2.plot(game_numbers, p(game_numbers), "r--", alpha=0.8, label=f'Trend')
        ax2.legend()

    # --- Plot 3: Illegal Move Attempts Per Game ---
    ax3 = axes[1, 0]
    illegal_per_game = [g.illegal_attempts for g in stats.games]
    ax3.bar(game_numbers, illegal_per_game, color='crimson', alpha=0.7)
    ax3.set_xlabel('Game Number')
    ax3.set_ylabel('Illegal Attempts')
    ax3.set_title('Illegal Move Attempts Per Game')
    ax3.set_xticks(game_numbers)

    # Add trend line
    if len(game_numbers) >= 3:
        z = np.polyfit(game_numbers, illegal_per_game, 1)
        p = np.poly1d(z)
        ax3.plot(game_numbers, p(game_numbers), "b--", alpha=0.8, label='Trend')
        ax3.legend()

    # --- Plot 4: Cumulative Statistics ---
    ax4 = axes[1, 1]

    # Calculate cumulative win rate and survival rate
    cumulative_wins = []
    cumulative_survival = []
    cumulative_avg_moves = []

    for i in range(len(stats.games)):
        games_so_far = stats.games[:i+1]
        wins = sum(1 for g in games_so_far if g.result == 'win')
        non_forfeits = sum(1 for g in games_so_far if g.result != 'forfeit')
        avg_moves = sum(g.total_moves for g in games_so_far) / len(games_so_far)

        cumulative_wins.append(wins / len(games_so_far) * 100)
        cumulative_survival.append(non_forfeits / len(games_so_far) * 100)
        cumulative_avg_moves.append(avg_moves)

    ax4_twin = ax4.twinx()

    line1, = ax4.plot(game_numbers, cumulative_wins, 'g-', linewidth=2, label='Win Rate %')
    line2, = ax4.plot(game_numbers, cumulative_survival, 'b-', linewidth=2, label='Survival Rate %')
    line3, = ax4_twin.plot(game_numbers, cumulative_avg_moves, 'purple', linewidth=2, linestyle='--', label='Avg Moves')

    ax4.set_xlabel('Game Number')
    ax4.set_ylabel('Rate (%)', color='black')
    ax4_twin.set_ylabel('Avg Moves', color='purple')
    ax4.set_title('Cumulative Performance')
    ax4.set_ylim(0, 105)
    ax4.set_xticks(game_numbers)

    # Combined legend
    lines = [line1, line2, line3]
    labels = [l.get_label() for l in lines]
    ax4.legend(lines, labels, loc='best')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Learning curve saved to: {save_path}")

    plt.show(block=False)
    plt.pause(0.5)  # Brief pause to ensure display updates


def run_single_game(model: str, elo: Optional[int], depth: Optional[int],
                    time_limit: float) -> bool:
    """Run a single game using stockfish_battle.py.

    Returns:
        bool: True if game completed successfully
    """
    cmd = [sys.executable, os.path.join(SCRIPT_DIR, "stockfish_battle.py"), model]

    if elo is not None:
        cmd.extend(["--elo", str(elo)])
    if depth is not None:
        cmd.extend(["--depth", str(depth)])
    cmd.extend(["--time", str(time_limit)])

    try:
        result = subprocess.run(cmd, cwd=SCRIPT_DIR)
        return result.returncode == 0
    except KeyboardInterrupt:
        print("\nGame interrupted by user")
        return False
    except Exception as e:
        print(f"Error running game: {e}")
        return False


def print_summary(stats: LearningStats, model_name: str):
    """Print a summary of all games."""
    print("\n" + "=" * 60)
    print(f"LEARNING CURVE SUMMARY: {model_name}")
    print("=" * 60)
    print(f"Total games: {stats.total_games}")
    print(f"  Wins:     {stats.wins} ({stats.win_rate():.1f}%)")
    print(f"  Losses:   {stats.losses}")
    print(f"  Draws:    {stats.draws}")
    print(f"  Forfeits: {stats.forfeits}")
    print(f"\nSurvival rate: {stats.survival_rate():.1f}%")
    print(f"Average moves: {stats.avg_moves:.1f}")
    print(f"Avg illegal attempts: {stats.avg_illegal_attempts:.1f}")
    print("=" * 60)

    # Show individual game results
    print("\nGame-by-game results:")
    for game in stats.games:
        result_emoji = {'win': '✓', 'draw': '=', 'loss': '✗', 'forfeit': '☠'}
        emoji = result_emoji.get(game.result, '?')
        print(f"  Game {game.game_number:2d}: {emoji} {game.result.upper():8s} | "
              f"{game.total_moves:3d} moves | {game.illegal_attempts:2d} illegal attempts")


def main():
    parser = argparse.ArgumentParser(
        description="Run multiple chess games and graph LLM learning progress",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run 10 games and plot learning curve
  %(prog)s google/gemini-2.0-flash-001 --games 10 --elo 1200

  # Just analyze existing games (no new games)
  %(prog)s google/gemini-2.0-flash-001 --games 0

  # Run 5 games with depth limit instead of ELO
  %(prog)s anthropic/claude-3-haiku --games 5 --depth 5

  # Continue from previous runs (adds 3 more games)
  %(prog)s google/gemini-2.0-flash-001 --games 3 --elo 1200 --continue
        """
    )

    parser.add_argument(
        "model",
        help="OpenRouter model identifier (e.g., google/gemini-2.0-flash-001)"
    )

    parser.add_argument(
        "--games", "-n",
        type=int,
        default=5,
        metavar="N",
        help="Number of games to run (default: 5, use 0 to only analyze existing)"
    )

    parser.add_argument(
        "--elo",
        type=int,
        metavar="RATING",
        help="Limit Stockfish to specified ELO rating (e.g., 800-3000)"
    )

    parser.add_argument(
        "--depth",
        type=int,
        metavar="N",
        help="Limit Stockfish search depth (e.g., 1-20). Overrides --elo."
    )

    parser.add_argument(
        "--time",
        type=float,
        default=1.0,
        metavar="SECONDS",
        help="Time limit per move for Stockfish (default: 1.0)"
    )

    parser.add_argument(
        "--continue", "-c",
        dest="continue_from_existing",
        action="store_true",
        help="Include existing games in the analysis"
    )

    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Don't display plots (useful for headless mode)"
    )

    parser.add_argument(
        "--save-plot",
        type=str,
        metavar="PATH",
        help="Save the final plot to this path (e.g., learning_curve.png)"
    )

    args = parser.parse_args()

    # Initialize statistics
    stats = LearningStats()

    # Load existing games if continuing
    if args.continue_from_existing:
        existing_games = get_existing_games(args.model)
        for game in existing_games:
            stats.add_game(game)
        print(f"Loaded {len(existing_games)} existing games for {args.model}")

    # Import numpy here for trend lines (optional dependency for plotting)
    global np
    try:
        import numpy as np
    except ImportError:
        print("Warning: numpy not available, trend lines will be disabled")
        np = None

    # Determine starting game number
    start_game = stats.total_games + 1

    # Run new games
    if args.games > 0:
        print(f"\nRunning {args.games} games with {args.model}")
        if args.depth is not None:
            print(f"Stockfish: depth {args.depth}")
        elif args.elo is not None:
            print(f"Stockfish: ELO {args.elo}")
        else:
            print("Stockfish: full strength")
        print("-" * 60)

        for i in range(args.games):
            game_num = start_game + i
            print(f"\n{'='*60}")
            print(f"Starting Game {game_num} of {start_game + args.games - 1}")
            print(f"{'='*60}\n")

            # Run the game
            success = run_single_game(
                args.model,
                args.elo if args.depth is None else None,
                args.depth,
                args.time
            )

            if not success:
                print(f"\nGame {game_num} did not complete successfully")
                # Try to continue with next game
                continue

            # Load the results of the game we just ran
            all_games = get_existing_games(args.model)
            if all_games and len(all_games) >= game_num:
                new_game = all_games[-1]
                new_game.game_number = game_num
                stats.add_game(new_game)

                print(f"\nGame {game_num} completed: {new_game.result.upper()}")
                print(f"  Moves: {new_game.total_moves}, Illegal attempts: {new_game.illegal_attempts}")

            # Update the plot after each game
            if not args.no_plot and stats.games:
                save_path = args.save_plot if i == args.games - 1 else None
                plot_learning_curve(stats, args.model, save_path)

    # If no new games but we have existing data, plot it
    elif args.games == 0 and stats.games:
        if not args.no_plot:
            plot_learning_curve(stats, args.model, args.save_plot)

    # Print summary
    if stats.games:
        print_summary(stats, args.model)
    else:
        print(f"\nNo games found for {args.model}")
        print("Run with --games N to play some games first!")

    # Keep plot open at the end
    if not args.no_plot and stats.games:
        print("\nClose the plot window to exit...")
        plt.show()


if __name__ == "__main__":
    main()
