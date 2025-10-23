#!/usr/bin/env python3
"""
Full Pipeline Execution Script (Step 1-1 through Step 1-4)

Step 1-1: Check ticker embeddings (assumed to be already generated)
Step 1-2: Fetch news from MongoDB + generate embeddings
Step 1-3: Ticker-news similarity search
Step 1-4: GPT scoring (Structured Outputs)

Usage:
    python run_pipeline.py AAPL 2025-02-01 50
    python run_pipeline.py TSLA 2025-01-30 100
"""

import sys
import os
import argparse
from pathlib import Path
from datetime import datetime

# Add each step directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "step1_2"))
sys.path.insert(0, str(Path(__file__).parent / "step1_3"))
sys.path.insert(0, str(Path(__file__).parent / "step1_4"))


def check_ticker_embedding_exists(ticker: str) -> bool:
    """
    Step 1: Check if ticker embedding exists

    Args:
        ticker: Ticker symbol

    Returns:
        Whether it exists
    """
    print(f"\n{'='*80}")
    print(f"Step 1-1: Check Ticker Embedding")
    print(f"{'='*80}")

    npz_path = Path("step1_1/ticker_embeddings.npz")

    if not npz_path.exists():
        print(f"❌ Ticker embedding file not found: {npz_path}")
        print(f"   First run 'python generate_ticker_embeddings.py' in step1.")
        return False

    # Check ticker in NPZ file
    import numpy as np
    data = np.load(npz_path, allow_pickle=True)
    all_tickers = data['tickers']

    if ticker.upper() not in all_tickers:
        print(f"❌ Ticker '{ticker}' not in embeddings.")
        print(f"   Available tickers: {len(all_tickers)}")
        return False

    print(f"✅ Ticker '{ticker}' embedding confirmed")
    print(f"   File: {npz_path}")
    return True


def run_step2_news_embedding(date: str) -> bool:
    """
    Step 1-2: Fetch news from MongoDB + generate embeddings

    Args:
        date: Date (YYYY-MM-DD)

    Returns:
        Success status
    """
    print(f"\n{'='*80}")
    print(f"Step 1-2: Generate News Embeddings")
    print(f"{'='*80}")

    # Check if already generated
    news_dir = Path(f"step1_2/mrn/{date}")
    if news_dir.exists():
        news_files = list(news_dir.glob("*.json"))
        if news_files:
            # Check sample file to verify embeddings actually exist
            import json
            sample_file = news_files[0]

            try:
                with open(sample_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                # Check if embedding field exists and is not empty
                has_embedding = (
                    'embedding' in data and
                    data['embedding'] and
                    'embedding_model' in data
                )

                if has_embedding:
                    print(f"✅ News embeddings already exist: {len(news_files):,} items")
                    print(f"   Directory: {news_dir}")
                    print(f"   Sample check: {sample_file.name} (embedding OK)")
                    print(f"   ⏭️  Skip Step 1-2")
                    return True
                else:
                    print(f"⚠️  News files exist but no embeddings: {len(news_files):,} items")
                    print(f"   Directory: {news_dir}")
                    print(f"   Sample check: {sample_file.name} (no embedding)")
                    print(f"   Starting embedding generation...")

            except Exception as e:
                print(f"⚠️  Error checking sample file: {e}")
                print(f"   Starting embedding generation...")

    # Execute generate_news_embeddings.py
    print(f"\n🚀 Generating news embeddings...")

    try:
        # Import generate_news_embeddings module from Step 1-2
        os.chdir("step1_2")

        # Set command line arguments
        original_argv = sys.argv
        sys.argv = ['generate_news_embeddings.py', date]

        # Execute module
        import generate_news_embeddings
        generate_news_embeddings.main()

        # Return to original directory
        os.chdir("..")
        sys.argv = original_argv

        print(f"✅ Step 1-2 complete")
        return True

    except Exception as e:
        print(f"❌ Step 1-2 failed: {e}")
        os.chdir("..")
        sys.argv = original_argv
        return False


def run_step3_search(ticker: str, date: str, search_size: int) -> bool:
    """
    Step 1-3: Ticker-news similarity search

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        search_size: Search size

    Returns:
        Success status
    """
    print(f"\n{'='*80}")
    print(f"Step 1-3: News Similarity Search")
    print(f"{'='*80}")

    # Check if search results already exist
    search_file = Path(f"step1_3/search/linq-v2/cosine-{search_size}/{date}/{ticker.upper()}.json")
    if search_file.exists():
        print(f"✅ Search results already exist")
        print(f"   File: {search_file}")
        print(f"   ⏭️  Skip Step 1-3")
        return True

    print(f"🚀 Searching for similarity...")

    try:
        # Import search_news module from Step 1-3
        os.chdir("step1_3")

        # Set command line arguments
        original_argv = sys.argv
        sys.argv = ['search_news.py', ticker, date, str(search_size)]

        # Execute module
        import search_news
        search_news.main()

        # Return to original directory
        os.chdir("..")
        sys.argv = original_argv

        print(f"✅ Step 1-3 complete")
        return True

    except Exception as e:
        print(f"❌ Step 1-3 failed: {e}")
        os.chdir("..")
        sys.argv = original_argv
        return False


def run_step4_filter(ticker: str, date: str, search_size: int) -> bool:
    """
    Step 1-4: GPT scoring (Structured Outputs)

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        search_size: Search size

    Returns:
        Success status
    """
    print(f"\n{'='*80}")
    print(f"Step 1-4: GPT Scoring")
    print(f"{'='*80}")

    print(f"🚀 Starting GPT scoring...")

    try:
        # Import filter_news module from Step 1-4
        os.chdir("step1_4")

        # Set command line arguments
        original_argv = sys.argv
        sys.argv = ['filter_news.py', ticker, date, str(search_size)]

        # Execute module
        import filter_news
        filter_news.main()

        # Return to original directory
        os.chdir("..")
        sys.argv = original_argv

        print(f"✅ Step 1-4 complete")
        return True

    except Exception as e:
        print(f"❌ Step 1-4 failed: {e}")
        import traceback
        traceback.print_exc()
        os.chdir("..")
        sys.argv = original_argv
        return False


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Execute full pipeline (Step 1-4)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_pipeline.py AAPL 2025-02-01 50
    python run_pipeline.py TSLA 2025-01-30 100
    python run_pipeline.py MSFT 2025-02-01 200
        """
    )

    parser.add_argument(
        'ticker',
        type=str,
        help='Ticker symbol (e.g., AAPL, TSLA, MSFT)'
    )
    parser.add_argument(
        'date',
        type=str,
        help='Date (YYYY-MM-DD format, e.g., 2025-02-01)'
    )
    parser.add_argument(
        'search_size',
        type=int,
        help='Search size (e.g., 50, 100, 300)'
    )

    args = parser.parse_args()

    # Validate date format
    try:
        datetime.strptime(args.date, '%Y-%m-%d')
    except ValueError:
        print(f"❌ Error: Invalid date format '{args.date}'")
        print("Correct format: YYYY-MM-DD (e.g., 2025-02-01)")
        return 1

    print(f"{'='*80}")
    print(f"Execute Full Pipeline")
    print(f"{'='*80}")
    print(f"\nInput parameters:")
    print(f"  - Ticker: {args.ticker}")
    print(f"  - Date: {args.date}")
    print(f"  - Search size: {args.search_size}")

    start_time = datetime.now()

    # Step 1: Check ticker embedding
    if not check_ticker_embedding_exists(args.ticker):
        return 1

    # Step 2: Generate news embeddings
    if not run_step2_news_embedding(args.date):
        return 1

    # Step 3: Similarity search
    if not run_step3_search(args.ticker, args.date, args.search_size):
        return 1

    # Step 4: GPT scoring
    if not run_step4_filter(args.ticker, args.date, args.search_size):
        return 1

    # Complete
    elapsed = datetime.now() - start_time

    print(f"\n{'='*80}")
    print(f"✅ Full pipeline complete!")
    print(f"{'='*80}")
    print(f"Elapsed time: {elapsed}")
    print(f"\nFinal results:")
    print(f"  - Search results: step1_3/search/linq-v2/cosine-{args.search_size}/{args.date}/{args.ticker.upper()}.json")
    print(f"  - Filter results: step1_4/filter/gpt-5-mini/cosine-{args.search_size}/{args.date}/{args.ticker.upper()}/")

    # Print score statistics
    print(f"\n{'='*80}")
    print(f"📊 Score Statistics")
    print(f"{'='*80}")

    filter_dir = Path(f"step1_4/filter/gpt-5-mini/cosine-{args.search_size}/{args.date}/{args.ticker.upper()}")

    if filter_dir.exists():
        # Collect scores from all JSON files
        import json
        score_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        total_files = 0

        for json_file in filter_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    score = data.get('score')
                    if score and 1 <= score <= 5:
                        score_counts[score] += 1
                        total_files += 1
            except Exception as e:
                continue

        if total_files > 0:
            print(f"\nTotal news: {total_files} items\n")

            # Print counts and percentages by score
            for score in range(5, 0, -1):  # Reverse order from 5 to 1
                count = score_counts[score]
                percentage = (count / total_files * 100) if total_files > 0 else 0
                bar_length = int(percentage / 2)  # 50% = 25 chars
                bar = '█' * bar_length

                print(f"Score {score}: {count:3d} items ({percentage:5.1f}%) {bar}")

            # Calculate average score
            total_score = sum(score * count for score, count in score_counts.items())
            avg_score = total_score / total_files if total_files > 0 else 0
            print(f"\nAverage score: {avg_score:.2f}")
        else:
            print("⚠️  No score data available.")
    else:
        print("⚠️  Filter results directory not found.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
