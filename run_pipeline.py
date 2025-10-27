#!/usr/bin/env python3
"""
Full Pipeline Execution Script (Step 1-1 through Step 3)

Step 1-1: Check ticker embeddings (assumed to be already generated)
Step 1-2: Fetch news from MongoDB + generate embeddings
Step 1-3: Ticker-news similarity search
Step 2: Generate direct summary (direct_summary.py)
Step 3: Integrate summary into MongoDB prompt and generate final commentary

Usage:
    python run_pipeline.py AAPL 2025-02-01 10
    python run_pipeline.py TSLA 2025-01-30 20
"""

import sys
import os
import argparse
from pathlib import Path
from datetime import datetime

# Add each step directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "step1_2"))
sys.path.insert(0, str(Path(__file__).parent / "step1_3"))
sys.path.insert(0, str(Path(__file__).parent / "step2"))
sys.path.insert(0, str(Path(__file__).parent / "step3"))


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


def run_step3_search(ticker: str, date: str) -> bool:
    """
    Step 1-3: Ticker-news similarity search (all news)

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)

    Returns:
        Success status
    """
    print(f"\n{'='*80}")
    print(f"Step 1-3: News Similarity Search")
    print(f"{'='*80}")

    # Check if search results already exist
    search_file = Path(f"step1_3/search/linq-v2/all/{date}/{ticker.upper()}.json")
    if search_file.exists():
        print(f"✅ Search results already exist")
        print(f"   File: {search_file}")
        print(f"   ⏭️  Skip Step 1-3")
        return True

    print(f"🚀 Searching for similarity (all news)...")

    try:
        # Import search_news module from Step 1-3
        os.chdir("step1_3")

        # Set command line arguments (use very large number to get all)
        original_argv = sys.argv
        sys.argv = ['search_news.py', ticker, date, '999999']

        # Execute module
        import search_news
        search_news.main()

        # Rename output to 'all' directory
        old_file = Path(f"search/linq-v2/cosine-999999/{date}/{ticker.upper()}.json")
        new_dir = Path(f"search/linq-v2/all/{date}")
        new_dir.mkdir(parents=True, exist_ok=True)
        new_file = new_dir / f"{ticker.upper()}.json"

        if old_file.exists():
            import shutil
            shutil.move(str(old_file), str(new_file))
            # Clean up old directory if empty
            old_dir = old_file.parent
            if old_dir.exists() and not any(old_dir.iterdir()):
                old_dir.rmdir()
                # Try to remove parent directories if empty
                try:
                    old_dir.parent.rmdir()
                except:
                    pass

        # Return to original directory
        os.chdir("..")
        sys.argv = original_argv

        print(f"✅ Step 1-3 complete")
        return True

    except Exception as e:
        print(f"❌ Step 1-3 failed: {e}")
        import traceback
        traceback.print_exc()
        os.chdir("..")
        sys.argv = original_argv
        return False


def run_step2_direct_summary(ticker: str, date: str, top_k: int) -> bool:
    """
    Step 2: Generate direct summary (direct_summary.py)

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        top_k: Number of top news to use

    Returns:
        Success status
    """
    print(f"\n{'='*80}")
    print(f"Step 2: Generate Direct Summary")
    print(f"{'='*80}")

    # Check if summary already exists
    summary_file = Path(f"step2/summary/gpt-5-mini-direct/top{top_k}/{date}/{ticker.upper()}.json")
    if summary_file.exists():
        print(f"✅ Summary already exists")
        print(f"   File: {summary_file}")
        print(f"   ⏭️  Skip Step 2")
        return True

    print(f"🚀 Generating direct summary...")

    try:
        # Import direct_summary module from Step 2
        os.chdir("step2")

        # Set command line arguments
        original_argv = sys.argv
        sys.argv = ['direct_summary.py', ticker, date, str(top_k)]

        # Execute module
        import direct_summary
        result = direct_summary.main()

        # Return to original directory
        os.chdir("..")
        sys.argv = original_argv

        if result == 0:
            print(f"✅ Step 2 complete")
            return True
        else:
            print(f"❌ Step 2 failed with exit code {result}")
            return False

    except Exception as e:
        print(f"❌ Step 2 failed: {e}")
        import traceback
        traceback.print_exc()
        os.chdir("..")
        sys.argv = original_argv
        return False


def run_step3_integrate_summary(ticker: str, date: str, top_k: int) -> bool:
    """
    Step 3: Integrate summary into MongoDB prompt and generate final commentary

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        top_k: Number of top news used in step2

    Returns:
        Success status
    """
    print(f"\n{'='*80}")
    print(f"Step 3: Integrate Summary & Generate Commentary")
    print(f"{'='*80}")

    # Check if output already exists
    output_file = Path(f"step3/output/top{top_k}/{date}/{ticker.upper()}.json")
    if output_file.exists():
        print(f"✅ Integrated commentary already exists")
        print(f"   File: {output_file}")
        print(f"   ⏭️  Skip Step 3")
        return True

    print(f"🚀 Integrating summary and generating commentary...")

    try:
        # Import integrate_summary module from Step 3
        os.chdir("step3")

        # Set command line arguments
        original_argv = sys.argv
        sys.argv = ['integrate_summary.py', ticker, date, '--top-k', str(top_k)]

        # Execute module
        import integrate_summary
        result = integrate_summary.main()

        # Return to original directory
        os.chdir("..")
        sys.argv = original_argv

        if result == 0:
            print(f"✅ Step 3 complete")
            return True
        else:
            print(f"❌ Step 3 failed with exit code {result}")
            return False

    except Exception as e:
        print(f"❌ Step 3 failed: {e}")
        import traceback
        traceback.print_exc()
        os.chdir("..")
        sys.argv = original_argv
        return False


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Execute full pipeline (Step 1-1 through Step 3)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_pipeline.py AAPL 2025-02-01 10                    # Run all steps (1-3)
    python run_pipeline.py TSLA 2025-01-30 20 --until-step 2     # Run until step 2
    python run_pipeline.py MSFT 2025-02-01 15 --until-step 1     # Run until step 1 only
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
        'top_k',
        type=int,
        help='Number of top news to use for summary (e.g., 10, 20, 50)'
    )
    parser.add_argument(
        '--until-step',
        type=int,
        default=3,
        choices=[1, 2, 3],
        help='Run pipeline until this step (1=Step1 only, 2=Step1-2, 3=Step1-3, default: 3)'
    )

    args = parser.parse_args()

    # Validate date format
    try:
        datetime.strptime(args.date, '%Y-%m-%d')
    except ValueError:
        print(f"❌ Error: Invalid date format '{args.date}'")
        print("Correct format: YYYY-MM-DD (e.g., 2025-02-01)")
        return 1

    # Determine step range
    step_names = {
        1: "Step 1 (Embeddings & Search)",
        2: "Step 2 (Direct Summary)",
        3: "Step 3 (Integrate Summary)"
    }

    print(f"{'='*80}")
    print(f"Execute Pipeline: Step 1-1 through Step {args.until_step}")
    print(f"{'='*80}")
    print(f"\nInput parameters:")
    print(f"  - Ticker: {args.ticker}")
    print(f"  - Date: {args.date}")
    print(f"  - Top-k: {args.top_k}")
    print(f"  - Until step: {args.until_step} ({step_names[args.until_step]})")

    start_time = datetime.now()

    # Step 1-1: Check ticker embedding
    if not check_ticker_embedding_exists(args.ticker):
        return 1

    # Step 1-2: Generate news embeddings
    if not run_step2_news_embedding(args.date):
        return 1

    # Step 1-3: Similarity search (all news)
    if not run_step3_search(args.ticker, args.date):
        return 1

    # Stop here if until_step is 1
    if args.until_step == 1:
        elapsed = datetime.now() - start_time
        print(f"\n{'='*80}")
        print(f"✅ Pipeline complete (until Step 1)!")
        print(f"{'='*80}")
        print(f"Elapsed time: {elapsed}")
        print(f"\nFinal results:")
        print(f"  - Search results: step1_3/search/linq-v2/all/{args.date}/{args.ticker.upper()}.json")
        return 0

    # Step 2: Generate direct summary
    if not run_step2_direct_summary(args.ticker, args.date, args.top_k):
        return 1

    # Stop here if until_step is 2
    if args.until_step == 2:
        elapsed = datetime.now() - start_time
        print(f"\n{'='*80}")
        print(f"✅ Pipeline complete (until Step 2)!")
        print(f"{'='*80}")
        print(f"Elapsed time: {elapsed}")
        print(f"\nFinal results:")
        print(f"  - Search results: step1_3/search/linq-v2/all/{args.date}/{args.ticker.upper()}.json")
        print(f"  - Direct summary: step2/summary/gpt-5-mini-direct/top{args.top_k}/{args.date}/{args.ticker.upper()}.json")

        # Print summary preview
        print(f"\n{'='*80}")
        print(f"📝 Direct Summary Preview (Step 2)")
        print(f"{'='*80}")

        summary_file = Path(f"step2/summary/gpt-5-mini-direct/top{args.top_k}/{args.date}/{args.ticker.upper()}.json")
        if summary_file.exists():
            try:
                import json
                with open(summary_file, 'r', encoding='utf-8') as f:
                    summary_data = json.load(f)

                summary_text = summary_data.get('summary', '')
                news_used = summary_data.get('news_used', 0)

                print(f"\nNews used for summary: {news_used} items")
                print(f"\nSummary preview:")
                print(f"{'-'*80}")
                preview = summary_text[:500] + "..." if len(summary_text) > 500 else summary_text
                print(preview)
                print(f"{'-'*80}")
            except Exception as e:
                print(f"⚠️  Error reading summary: {e}")

        return 0

    # Step 3: Integrate summary and generate final commentary
    if not run_step3_integrate_summary(args.ticker, args.date, args.top_k):
        return 1

    # Complete
    elapsed = datetime.now() - start_time

    print(f"\n{'='*80}")
    print(f"✅ Full pipeline complete!")
    print(f"{'='*80}")
    print(f"Elapsed time: {elapsed}")
    print(f"\nFinal results:")
    print(f"  - Search results: step1_3/search/linq-v2/all/{args.date}/{args.ticker.upper()}.json")
    print(f"  - Direct summary: step2/summary/gpt-5-mini-direct/top{args.top_k}/{args.date}/{args.ticker.upper()}.json")
    print(f"  - Final commentary: step3/output/top{args.top_k}/{args.date}/{args.ticker.upper()}.json")

    # Print final commentary preview
    print(f"\n{'='*80}")
    print(f"📝 Final Commentary Preview (Step 3)")
    print(f"{'='*80}")

    output_file = Path(f"step3/output/top{args.top_k}/{args.date}/{args.ticker.upper()}.json")
    if output_file.exists():
        try:
            import json
            with open(output_file, 'r', encoding='utf-8') as f:
                result_data = json.load(f)

            prev_score = result_data.get('prev_commentary', {}).get('score', 'N/A')
            new_score = result_data.get('new_commentary', {}).get('score', 'N/A')
            new_commentary = result_data.get('new_commentary', {}).get('commentary', '')

            print(f"\nScore comparison:")
            print(f"  - Previous score: {prev_score}")
            print(f"  - New score: {new_score}")
            print(f"\nNew commentary preview:")
            print(f"{'-'*80}")
            preview = new_commentary[:500] + "..." if len(new_commentary) > 500 else new_commentary
            print(preview)
            print(f"{'-'*80}")
        except Exception as e:
            print(f"⚠️  Error reading final commentary: {e}")
    else:
        print("⚠️  Final commentary file not found.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
