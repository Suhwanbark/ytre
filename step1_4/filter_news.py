#!/usr/bin/env python3
"""
News Filtering Script (GPT Scoring with Structured Outputs)

- Input: ticker, date, search_size
- Fetches step3 results (search_news.py) and performs GPT scoring on each news
- Skips already processed news (_id exists)
- Uses Structured Outputs to ensure accurate JSON format
- Output: filter/{gpt_model}/cosine-{search_size}/{date}/{ticker}-{CIK}/{_id}.json

Usage:
    python filter_news.py AAPL 2025-02-01 50
    python filter_news.py AAPL 2025-02-01 50 --company-name "Apple Inc."
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
from openai import OpenAI
from pydantic import BaseModel, Field
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Configuration
STEP1_DIR = Path("../step1_1")
STEP2_DIR = Path("../step1_2")
STEP3_DIR = Path("../step1_3")
EMB_MODEL_NAME = "linq-v2"
GPT_MODEL = "gpt-5-mini"
MAX_WORKERS = 100

# OpenAI API Key (from environment variable)
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')


# Pydantic model definition (for Structured Outputs)
class NewsRelevanceScore(BaseModel):
    """News relevance score (1-5)"""
    score: int = Field(
        ...,
        ge=1,
        le=5,
        description="Relevance score from 1 (lowest) to 5 (highest)"
    )


def load_ticker_info(ticker: str) -> str:
    """
    Load ticker information from Step 1-1 (company description)

    Args:
        ticker: Ticker symbol

    Returns:
        Company description text
    """
    # Load ticker_consolidated_data.json file
    consolidated_file = STEP1_DIR / "ticker_consolidated_data.json"

    if not consolidated_file.exists():
        print(f"   ⚠️  Ticker data not found: {consolidated_file}")
        return ""

    with open(consolidated_file, 'r', encoding='utf-8') as f:
        all_data = json.load(f)

    ticker_upper = ticker.upper()
    if ticker_upper not in all_data:
        print(f"   ⚠️  Ticker '{ticker_upper}' not found in consolidated data")
        return ""

    ticker_data = all_data[ticker_upper]

    # Find most recent date
    dates = sorted(ticker_data.keys(), reverse=True)
    if not dates:
        print(f"   ⚠️  No data available for ticker '{ticker_upper}'")
        return ""

    latest_date = dates[0]
    latest_data = ticker_data[latest_date]

    # Use tickerDescription if available, otherwise use overviewProduct
    if 'tickerDescription' in latest_data and latest_data['tickerDescription']:
        description = latest_data['tickerDescription']
    elif 'overviewProduct' in latest_data and latest_data['overviewProduct']:
        description = latest_data['overviewProduct']
    else:
        print(f"   ⚠️  No description found for ticker '{ticker_upper}'")
        return ""

    print(f"   ✅ Ticker info loaded: {ticker_upper} (date: {latest_date}, length: {len(description)} chars)")
    return description


def get_news_relevance_scoring_prompt(ticker: str, ticker_description: str = "") -> str:
    """
    Generate prompt for news relevance scoring

    Args:
        ticker: Ticker symbol
        ticker_description: Company description

    Returns:
        Completed prompt
    """
    company_info_section = f"""
# COMPANY INFORMATION:
{ticker_description}
""" if ticker_description else ""

    prompt = f"""Your objective is to evaluate the relevance of financial news articles to {ticker} and provide a relevance score.
{company_info_section}
#RULES:
1. Read through the ARTICLE with TITLE and BODY.
2. Target company: '{ticker}'
3. Based on the COMPANY INFORMATION above, evaluate the article's relevance to {ticker}'s business and market position.
4. The news articles extracted through embedding similarity may not directly mention {ticker}. Instead, they often discuss:
   - Direct competitors in the same industry
   - Similar product categories or market segments
   - Industry-wide regulatory changes or market developments
   - Sector trends that affect the entire competitive landscape
5. Classify the news article by score among 1,2,3,4,5.
6. The news article classified as 5 should contain information that gives **IMMEDIATE IMPACT** on {ticker}'s industry or competitive position such as:
   - Direct news about {ticker}: earnings, product launches, regulatory decisions, M&A, leadership changes
   - Major competitor developments that directly affect {ticker}'s market position
   - Industry-wide regulatory changes or breakthroughs that immediately reshape the competitive landscape
   - Significant sector events that force immediate reassessment of all players in the space
7. The news article classified as 4 should contain information that gives **SIGNIFICANT INDUSTRY IMPACT** affecting {ticker} such as:
   - Competitor product launches, regulatory approvals, or setbacks in the same market segment
   - New entrants or competing technologies that change the competitive dynamics
   - Regulatory guidance or policy shifts affecting the entire sector
   - Market access or pricing changes impacting similar products
   - Peer company earnings or guidance that signal sector trends
   - Industry consolidation (M&A) that reshapes the competitive landscape
8. The news article classified as 3 should contain information that provides **SECTOR CONTEXT** or competitive intelligence for {ticker} such as:
   - Competitor strategic initiatives, partnerships, or market expansions
   - Emerging technological insights or market research relevant to the industry
   - Industry conference presentations or analyst reports
   - Market sentiment or trend analysis for the sector
   - Technology trends or innovation in adjacent spaces
   - Peer company operational updates that provide benchmarking insights
9. The news article classified as 2 should contain information that provides **BACKGROUND INDUSTRY CONTEXT** such as:
   - General sector news with indirect relevance
   - Broad market trends affecting industry valuations
   - Macroeconomic factors with sector implications
   - Routine competitor updates with limited strategic significance
   - General industry commentary or opinion pieces
10. The news article classified as 1 should contain information that provides **LOW RELEVANCE** to {ticker} such as:
   - News from completely unrelated sectors or industries
   - General financial market news with no sector-specific impact
   - Topics with no clear connection to {ticker}'s business or industry
11. Provide your relevance score (1-5) in the structured JSON format.

#ARTICLE:
Title: {{{{TITLE}}}}
Body: {{{{BODY}}}}
"""
    return prompt


def load_search_results(ticker: str, date: str, search_size: int) -> Dict[str, Any]:
    """
    Load step3 results (search_news.py results)

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        search_size: Search size

    Returns:
        Search results dictionary
    """
    search_way = "cosine"

    # Search results file path (generated in step3)
    search_file = STEP3_DIR / "search" / EMB_MODEL_NAME / f"{search_way}-{search_size}" / date / f"{ticker.upper()}.json"

    if not search_file.exists():
        raise FileNotFoundError(f"Search results not found: {search_file}")

    with open(search_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"📁 Loading search results:")
    print(f"   File: {search_file}")
    print(f"   News count: {len(data['news_ids'])}")
    print(f"   Cosine scores included: {'cosine_scores' in data}\n")

    return data


def load_news_data(news_id: str, date: str) -> Optional[Dict[str, Any]]:
    """
    Load news data (file generated in step2)

    Args:
        news_id: News ID
        date: Date (YYYY-MM-DD)

    Returns:
        News data or None
    """
    news_file = STEP2_DIR / "mrn" / date / f"{news_id}.json"

    if not news_file.exists():
        return None

    with open(news_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def check_already_processed(news_id: str, output_dir: Path) -> bool:
    """
    Check if news has already been processed

    Args:
        news_id: News ID
        output_dir: Output directory

    Returns:
        True if already processed
    """
    output_file = output_dir / f"{news_id}.json"
    return output_file.exists()


def score_single_news(
    news_id: str,
    news_data: Dict[str, Any],
    ticker: str,
    ticker_description: str,
    client: OpenAI,
    log_dir: Path = None
) -> Optional[int]:
    """
    Score single news item (using Structured Outputs)

    Args:
        news_id: News ID
        news_data: News data
        ticker: Ticker
        ticker_description: Company description
        client: OpenAI client
        log_dir: Log save directory (optional)

    Returns:
        score (1-5) or None
    """
    try:
        # Generate prompt
        prompt_template = get_news_relevance_scoring_prompt(ticker, ticker_description)

        # Extract headline and body from data field
        data_field = news_data.get('data', {})
        headline = str(data_field.get('headline', ''))
        body = str(data_field.get('body', ''))

        final_prompt = prompt_template.replace("{{TITLE}}", headline).replace("{{BODY}}", body)

        # API call using Structured Outputs
        completion = client.beta.chat.completions.parse(
            model=GPT_MODEL,
            messages=[
                {"role": "system", "content": "You are a financial news analyst expert."},
                {"role": "user", "content": final_prompt}
            ],
            response_format=NewsRelevanceScore,
            timeout=30.0
        )

        # Extract score from Pydantic model
        result = completion.choices[0].message.parsed
        if result and hasattr(result, 'score'):
            score = result.score

            # Save log
            if log_dir:
                log_file = log_dir / f"{news_id}.txt"
                with open(log_file, 'w', encoding='utf-8') as f:
                    f.write("="*80 + "\n")
                    f.write(f"NEWS ID: {news_id}\n")
                    f.write(f"TICKER: {ticker}\n")
                    f.write("="*80 + "\n\n")

                    f.write("INPUT PROMPT:\n")
                    f.write("-"*80 + "\n")
                    f.write(final_prompt)
                    f.write("\n" + "-"*80 + "\n\n")

                    f.write("OUTPUT:\n")
                    f.write("-"*80 + "\n")
                    f.write(f"Score: {score}\n")
                    f.write("-"*80 + "\n")

            return score
        else:
            return None

    except Exception as e:
        print(f"Error scoring {news_id}: {e}")

        # Record error in log as well
        if log_dir:
            log_file = log_dir / f"{news_id}_ERROR.txt"
            with open(log_file, 'w', encoding='utf-8') as f:
                f.write(f"ERROR scoring {news_id}:\n")
                f.write(str(e))

        return None


def process_news_batch(
    news_ids: List[str],
    date: str,
    ticker: str,
    ticker_description: str,
    output_dir: Path,
    client: OpenAI,
    cosine_scores: Dict[str, float] = None
) -> Dict[str, int]:
    """
    Process news batch

    Args:
        news_ids: News ID list
        date: Date
        ticker: Ticker
        ticker_description: Company description
        output_dir: Output directory
        client: OpenAI client
        cosine_scores: Cosine similarity scores by news ID (optional)

    Returns:
        Statistics dictionary {'processed': N, 'skipped': N, 'failed': N}
    """
    stats = {'processed': 0, 'skipped': 0, 'failed': 0}

    if cosine_scores is None:
        cosine_scores = {}

    # Create directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare parallel processing
    tasks = []

    for news_id in news_ids:
        # Skip already processed news
        if check_already_processed(news_id, output_dir):
            stats['skipped'] += 1
            continue

        # Load news data
        news_data = load_news_data(news_id, date)
        if news_data is None:
            print(f"Warning: News data not found for {news_id}")
            stats['failed'] += 1
            continue

        tasks.append((news_id, news_data))

    if not tasks:
        print("No news to process (all already completed)")
        return stats

    # Create log directory (logs folder in same path as output_dir)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🚀 Scoring {len(tasks)} news items with GPT...")
    print(f"   Log save location: {log_dir}\n")

    # Parallel processing
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                score_single_news,
                news_id,
                news_data,
                ticker,
                ticker_description,
                client,
                log_dir
            ): (news_id, news_data)
            for news_id, news_data in tasks
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="Scoring"):
            news_id, news_data = futures[future]
            result = future.result()

            if result is None:
                stats['failed'] += 1
                continue

            score = result

            # Save result
            output_data = {
                "date": date,
                "news_id": news_id,
                "ticker": ticker,
                "score": score,
                "cosine_score": cosine_scores.get(news_id, 0.0),
                "embedding": news_data.get('embedding', []),
                "llm_model": GPT_MODEL
            }

            output_file = output_dir / f"{news_id}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)

            stats['processed'] += 1

    return stats


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Filter news using GPT scoring with Structured Outputs"
    )
    parser.add_argument(
        'ticker',
        type=str,
        help='Stock ticker symbol (e.g., AAPL)'
    )
    parser.add_argument(
        'date',
        type=str,
        help='Date in YYYY-MM-DD format (e.g., 2025-02-01)'
    )
    parser.add_argument(
        'search_size',
        type=int,
        help='Search size used in step3 (e.g., 50)'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        default=None,
        help='OpenAI API key (optional, can use environment variable)'
    )

    args = parser.parse_args()

    print(f"{'='*80}")
    print(f"News Filtering (GPT Scoring with Structured Outputs)")
    print(f"{'='*80}\n")

    # OpenAI client (use environment variable or command-line arg)
    api_key = args.api_key or OPENAI_API_KEY
    if not api_key:
        raise ValueError("OpenAI API key is required. Provide via --api-key or OPENAI_API_KEY environment variable")

    client = OpenAI(api_key=api_key)

    # Load ticker information
    print(f"📄 Loading ticker information:")
    ticker_description = load_ticker_info(args.ticker)

    # Load search results
    search_results = load_search_results(args.ticker, args.date, args.search_size)

    ticker = search_results['ticker']
    news_ids = search_results['news_ids']
    search_way = search_results['search_way']
    search_size = search_results['search_size']
    cosine_scores = search_results.get('cosine_scores', {})

    # Output directory (save within step4)
    output_dir = Path("filter") / GPT_MODEL / f"{search_way}-{search_size}" / args.date / ticker

    print(f"\n📝 Configuration:")
    print(f"   Ticker: {ticker}")
    print(f"   Date: {args.date}")
    print(f"   Search method: {search_way}")
    print(f"   Search size: {search_size}")
    print(f"   News count: {len(news_ids)}")
    print(f"   GPT model: {GPT_MODEL}")
    print(f"   Company info length: {len(ticker_description)} chars")
    print(f"   Output directory: {output_dir}\n")

    # Process news
    stats = process_news_batch(
        news_ids=news_ids,
        date=args.date,
        ticker=ticker,
        ticker_description=ticker_description,
        output_dir=output_dir,
        client=client,
        cosine_scores=cosine_scores
    )

    print(f"\n{'='*80}")
    print(f"Filtering Complete!")
    print(f"{'='*80}")
    print(f"📊 Statistics:")
    print(f"   Processed: {stats['processed']}")
    print(f"   Skipped (already completed): {stats['skipped']}")
    print(f"   Failed: {stats['failed']}")
    print(f"   Total: {stats['processed'] + stats['skipped'] + stats['failed']}")
    print(f"\n✅ Output directory: {output_dir}")


if __name__ == "__main__":
    main()
