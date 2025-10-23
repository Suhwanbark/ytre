#!/usr/bin/env python3
"""
News Similarity Search Script

- Input: ticker, date, search_size
- Compares company ticker embedding with news embeddings (cosine similarity)
- Returns top N news IDs
- Output: search/{emb_model}/cosine-{search_size}/{date}/{ticker}-{CIK}.json

Usage:
    python search_news.py AAPL 2025-02-01 50

Output JSON structure:
{
    "cik": "UNKNOWN",
    "ticker": "AAPL",
    "date": "2025-02-01",
    "embedding_model": "linq-v2",
    "search_way": "cosine",
    "search_size": 50,
    "news_ids": [...]
}
"""

import os
import json
import argparse
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, Any, List, Tuple
from sklearn.metrics.pairwise import cosine_similarity

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Configuration
STEP1_DIR = Path("../step1_1")
STEP2_DIR = Path("../step1_2")
EMB_MODEL_NAME = "linq-v2"


def load_ticker_embedding(ticker: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load ticker embedding (from NPZ file)

    Args:
        ticker: Ticker symbol

    Returns:
        (embedding, metadata)
    """
    npz_path = STEP1_DIR / 'ticker_embeddings.npz'

    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")

    print(f"📁 Loading ticker embedding:")
    print(f"   File: {npz_path}")

    # Load NPZ
    data = np.load(npz_path, allow_pickle=True)
    all_tickers = data['tickers']
    all_embeddings = data['embeddings']
    metadata = pickle.loads(data['metadata'].tobytes())

    # Find ticker
    ticker_upper = ticker.upper()
    ticker_idx = np.where(all_tickers == ticker_upper)[0]

    if len(ticker_idx) == 0:
        available_tickers = ', '.join(all_tickers[:10])
        raise ValueError(
            f"Ticker '{ticker_upper}' not found.\n"
            f"Available ticker examples: {available_tickers}..."
        )

    ticker_idx = ticker_idx[0]
    ticker_embedding = all_embeddings[ticker_idx]
    ticker_metadata = metadata[ticker_upper]

    print(f"   ✅ Ticker: {ticker_upper}")
    print(f"   ✅ Embedding dimension: {ticker_embedding.shape[0]}")
    print(f"   ✅ Number of texts used: {ticker_metadata['num_texts']}\n")

    return ticker_embedding, ticker_metadata


def load_news_embeddings(date: str) -> List[Dict[str, Any]]:
    """
    Load all news embeddings for a specific date

    Args:
        date: Date (YYYY-MM-DD)

    Returns:
        List of {_id, embedding, embedding_text, data}
    """
    news_date_dir = STEP2_DIR / "mrn" / date

    if not news_date_dir.exists():
        raise FileNotFoundError(
            f"News directory for date '{date}' not found: {news_date_dir}"
        )

    news_files = list(news_date_dir.glob("*.json"))

    if not news_files:
        raise FileNotFoundError(f"No news files for date '{date}': {news_date_dir}")

    print(f"📁 Loading news embeddings:")
    print(f"   Date: {date}")
    print(f"   Directory: {news_date_dir}")
    print(f"   File count: {len(news_files):,}")

    news_list = []
    skipped_count = 0

    for news_file in news_files:
        try:
            with open(news_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Check embedding field
            if 'embedding' not in data or not data['embedding']:
                skipped_count += 1
                continue

            news_list.append({
                '_id': data.get('_id', news_file.stem),
                'embedding': np.array(data['embedding']),
                'embedding_text': data.get('embedding_text', '')[:100],
                'data': data.get('data', {})
            })

        except Exception as e:
            skipped_count += 1
            continue

    if not news_list:
        raise ValueError(f"No valid news embeddings for date '{date}'.")

    print(f"   ✅ Loaded news: {len(news_list):,}")
    print(f"   ✅ Skipped news: {skipped_count:,}\n")

    return news_list


def compute_similarity(
    query_embedding: np.ndarray,
    news_list: List[Dict[str, Any]]
) -> List[Tuple[str, float]]:
    """
    Calculate similarity (cosine similarity)

    Args:
        query_embedding: Ticker embedding
        news_list: News embedding list

    Returns:
        List of (news_id, score) - sorted by descending score
    """
    # Create news embedding matrix
    news_embeddings = np.array([news['embedding'] for news in news_list])
    query_embedding_2d = query_embedding.reshape(1, -1)

    print(f"🔍 Computing similarity:")
    print(f"   Method: cosine similarity")
    print(f"   Query embedding size: {query_embedding_2d.shape}")
    print(f"   News embedding matrix size: {news_embeddings.shape}")

    # Calculate cosine similarity
    scores = cosine_similarity(query_embedding_2d, news_embeddings)[0]

    # Match news ID and score
    results = [
        (news_list[i]['_id'], float(scores[i]))
        for i in range(len(news_list))
    ]

    # Sort by descending score
    results.sort(key=lambda x: x[1], reverse=True)

    print(f"   ✅ Total candidates: {len(results):,}\n")

    return results


def search_and_save(
    ticker: str,
    date: str,
    search_size: int
) -> Dict[str, Any]:
    """
    Search news and save results

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        search_size: Top N items

    Returns:
        Result dictionary
    """
    search_way = "cosine"

    print("=" * 80)
    print("News Similarity Search")
    print("=" * 80)
    print(f"\nParameters:")
    print(f"  - Ticker: {ticker.upper()}")
    print(f"  - Date: {date}")
    print(f"  - Search method: {search_way}")
    print(f"  - Search size: {search_size}")
    print(f"  - Embedding model: {EMB_MODEL_NAME}\n")

    # 1. Load ticker embedding
    print("=" * 80)
    print("1. Load Ticker Embedding")
    print("=" * 80)
    ticker_embedding, ticker_metadata = load_ticker_embedding(ticker)

    # 2. Load news embeddings
    print("=" * 80)
    print("2. Load News Embeddings")
    print("=" * 80)
    news_list = load_news_embeddings(date)

    # 3. Calculate similarity
    print("=" * 80)
    print("3. Calculate Similarity")
    print("=" * 80)
    similarity_results = compute_similarity(ticker_embedding, news_list)

    # 4. Select top N items
    print("=" * 80)
    print(f"4. Select Top {search_size}")
    print("=" * 80)

    top_results = similarity_results[:search_size]
    news_ids = [news_id for news_id, score in top_results]

    # Create dictionary mapping news_id to cosine score
    news_scores = {news_id: float(score) for news_id, score in top_results}

    print(f"\n✅ Selection complete:")
    print(f"   - Selected news: {len(news_ids)}")
    print(f"   - Highest score: {top_results[0][1]:.4f}")
    print(f"   - Lowest score: {top_results[-1][1]:.4f}\n")

    # 5. Save results
    print("=" * 80)
    print("5. Save Results")
    print("=" * 80)

    # Save within step3
    output_dir = Path("search") / EMB_MODEL_NAME / f"{search_way}-{search_size}" / date
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{ticker.upper()}.json"

    result_data = {
        "ticker": ticker.upper(),
        "date": date,
        "embedding_model": EMB_MODEL_NAME,
        "search_way": search_way,
        "search_size": search_size,
        "news_ids": news_ids,
        "cosine_scores": news_scores
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Results saved:")
    print(f"   - File: {output_file}\n")

    # 6. Print top 10
    print("=" * 80)
    print("6. Top 10 News")
    print("=" * 80)

    for i, (news_id, score) in enumerate(top_results[:10], 1):
        # Find corresponding news
        news_item = next((n for n in news_list if n['_id'] == news_id), None)

        if news_item:
            text_preview = news_item['embedding_text'][:70]
            headline = news_item['data'].get('headline', '')[:70]

            print(f"\n{i}. [{score:.4f}] {news_id}")
            if headline:
                print(f"   Title: {headline}...")
            else:
                print(f"   Content: {text_preview}...")

    print(f"\n{'='*80}")
    print("Search Complete!")
    print("=" * 80)

    return result_data


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="News similarity search (ticker embedding vs news embedding)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python search_news.py AAPL 2025-02-01 50
    python search_news.py TSLA 2025-01-30 100
    python search_news.py MSFT 2025-02-01 200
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
        help='Top N news (e.g., 50, 100, 300)'
    )

    args = parser.parse_args()

    try:
        # Validate date format
        from datetime import datetime
        datetime.strptime(args.date, '%Y-%m-%d')
    except ValueError:
        print(f"❌ Error: Invalid date format '{args.date}'")
        print("Correct format: YYYY-MM-DD (e.g., 2025-02-01)")
        return 1

    try:
        # Execute search
        result = search_and_save(
            ticker=args.ticker,
            date=args.date,
            search_size=args.search_size
        )

        print(f"\n✅ Success!")
        print(f"   Ticker: {result['ticker']}")
        print(f"   Date: {result['date']}")
        print(f"   Method: {result['search_way']}")
        print(f"   Searched news: {len(result['news_ids'])} items")

        return 0

    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
