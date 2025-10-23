#!/usr/bin/env python3
"""
Direct Summary Generation Script (No Scoring)

- Input: ticker, date, search_size, top_k
- Loads top-k news from Step 1-3 search results (no GPT scoring)
- Directly generates summary using GPT with ticker description
- GPT decides which news are relevant and summarizes them
- Output: summary/gpt-5-mini-direct/cosine-{search_size}/top{top_k}/{date}/{ticker}.json

Usage:
    python direct_summary.py AAPL 2025-01-20 50 --top-k 10
    python direct_summary.py TSLA 2025-01-20 50 --top-k 20
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime
from openai import OpenAI
from pydantic import BaseModel, Field

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Configuration
STEP1_1_DIR = Path("../step1_1")
STEP1_2_DIR = Path("../step1_2")
STEP1_3_DIR = Path("../step1_3")
GPT_MODEL = "gpt-5-mini"
DEFAULT_TOP_K = 10

# OpenAI API Key (from environment variable)
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')


# Pydantic model definition (for Structured Outputs)
class NewsSummary(BaseModel):
    """News Summary"""
    summary: str = Field(
        ...,
        description="Summary of relevant news articles in relation to the ticker (3-5 sentences). Focus only on news that are directly or indirectly relevant to the company. If no news are relevant, state 'No directly relevant news found for [ticker].'"
    )


def generate_direct_summary_prompt(
    stock_ticker: str,
    stock_name: str,
    ticker_description: str,
    headlines: List[str],
    bodies: List[str],
    date: datetime,
) -> str:
    """
    Generate direct summary prompt that asks GPT to select and summarize relevant news

    Args:
        stock_ticker: Ticker symbol
        stock_name: Company name
        ticker_description: Company description
        headlines: News headline list
        bodies: News body list
        date: Date

    Returns:
        Prompt string
    """
    company_info_section = f"""
# COMPANY INFORMATION:
{ticker_description}
""" if ticker_description else ""

    prompt = f"""Your objective is to identify and summarize financial news articles that are relevant to '{stock_ticker}, {stock_name}'. Follow the #RULES stated below for the best practice.
{company_info_section}
#RULES:
1. You are provided COMPANY INFORMATION which includes details about '{stock_ticker}, {stock_name}'.
2. You are provided several ARTICLEs which may or may not be related to '{stock_ticker}, {stock_name}'.
3. Your task is to:
   a) First, identify which ARTICLEs are relevant to '{stock_ticker}, {stock_name}'
   b) Then, summarize ONLY the relevant articles
4. An ARTICLE is considered relevant if it discusses:
   - '{stock_ticker}, {stock_name}' directly
   - Products or services offered by '{stock_ticker}, {stock_name}'
   - Competitor companies in the same market
   - Partner companies or suppliers
   - Regulatory or industry-wide developments affecting '{stock_ticker}, {stock_name}''s market (e.g., FDA, HHS policy changes)
   - Market trends that could impact '{stock_ticker}, {stock_name}''s business
5. Please ignore any weird formatting in the ARTICLEs.
6. The summary should focus on facts related to the past, present, and future circumstances of '{stock_ticker}, {stock_name}'.
7. Include a clear rationale explaining the relevance of the news to '{stock_ticker}, {stock_name}'.
8. Output only the summary. Do not list irrelevant articles or provide additional commentary.
9. If a day (e.g. Monday, Tuesday, etc.) exists in the sentence, specify the date (e.g. January 20, 2025) by considering that the article is published on '{date.strftime('%Y-%m-%d')}'.
10. If a month (e.g. June, July, etc.) is contained in the sentence, specify the year (e.g. June, 2025) by considering that the article is published in '{date.strftime('%Y-%m')}'.
11. If none of the articles are relevant, simply state "No directly relevant news found for {stock_ticker}."
"""

    for i, (headline, body) in enumerate(zip(headlines, bodies)):
        prompt += f"""
# ARTICLE {i+1}:
# ARTICLE {i+1} HEADLINE:
{headline}

# ARTICLE {i+1} BODY:
{body}
"""
    return "\n".join([i.strip() for i in prompt.split("\n")]).strip()


def load_ticker_info(ticker: str) -> Tuple[str, str]:
    """
    Load ticker information from Step 1-1 (company name, ticker_description)

    Args:
        ticker: Ticker symbol

    Returns:
        (company_name, ticker_description)
    """
    # Load ticker_consolidated_data.json file
    consolidated_file = STEP1_1_DIR / "ticker_consolidated_data.json"

    if not consolidated_file.exists():
        raise FileNotFoundError(f"Ticker consolidated data not found: {consolidated_file}")

    with open(consolidated_file, 'r', encoding='utf-8') as f:
        all_data = json.load(f)

    ticker_upper = ticker.upper()
    if ticker_upper not in all_data:
        raise ValueError(f"Ticker '{ticker_upper}' not found in consolidated data")

    ticker_data = all_data[ticker_upper]

    # Find most recent date
    dates = sorted(ticker_data.keys(), reverse=True)
    if not dates:
        print(f"   ⚠️  No data available for ticker '{ticker_upper}'")
        return ticker_upper, ""

    latest_date = dates[0]
    latest_data = ticker_data[latest_date]

    # Use tickerDescription if available, otherwise use overviewProduct
    if 'tickerDescription' in latest_data and latest_data['tickerDescription']:
        description = latest_data['tickerDescription']
    elif 'overviewProduct' in latest_data and latest_data['overviewProduct']:
        description = latest_data['overviewProduct']
    else:
        print(f"   ⚠️  No description found for ticker '{ticker_upper}'")
        description = ""

    company_name = ticker_upper

    print(f"📄 Loading ticker information:")
    print(f"   Ticker: {company_name}")
    print(f"   Description length: {len(description)} chars\n")

    return company_name, description


def load_top_k_news(ticker: str, date: str, search_size: int, top_k: int) -> List[Dict[str, Any]]:
    """
    Load top-k news from Step 1-3 search results (based on similarity score)

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        search_size: Search size
        top_k: Number of top news to select

    Returns:
        List of top-k news items
    """
    # Step 1-3 search results file
    search_file = STEP1_3_DIR / "search" / "linq-v2" / f"cosine-{search_size}" / date / f"{ticker.upper()}.json"

    if not search_file.exists():
        raise FileNotFoundError(f"Search results not found: {search_file}")

    with open(search_file, 'r', encoding='utf-8') as f:
        search_data = json.load(f)

    # Extract news_ids and cosine_scores
    news_ids = search_data.get('news_ids', [])
    cosine_scores_dict = search_data.get('cosine_scores', {})

    print(f"📁 Loading search results:")
    print(f"   File: {search_file}")
    print(f"   Total results: {len(news_ids)} items\n")

    # Select top-k news (already sorted by similarity score in descending order)
    top_k_count = min(top_k, len(news_ids))
    top_k_news_ids = news_ids[:top_k_count]

    # Create list of news items with IDs and scores
    top_k_news = []
    for news_id in top_k_news_ids:
        score = cosine_scores_dict.get(news_id, 0.0)
        top_k_news.append({
            'news_id': news_id,
            'similarity_score': score
        })

    print(f"📊 Selecting top-{top_k} news:")
    print(f"   Selected: {len(top_k_news)} items")
    if top_k_news:
        print(f"   Top similarity score: {top_k_news[0]['similarity_score']:.4f}")
        print(f"   Bottom similarity score: {top_k_news[-1]['similarity_score']:.4f}")
    print()

    return top_k_news


def load_news_content(news_id: str, date: str) -> Tuple[str, str]:
    """
    Load headline and body from original news data in Step 1-2

    Args:
        news_id: News ID
        date: Date (YYYY-MM-DD)

    Returns:
        (headline, body)
    """
    news_file = STEP1_2_DIR / "mrn" / date / f"{news_id}.json"

    if not news_file.exists():
        print(f"   ⚠️  News file not found: {news_id}")
        return "", ""

    with open(news_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Extract headline and body from data field
    data_field = data.get('data', {})
    headline = data_field.get('headline', '')
    body = data_field.get('body', '')

    return headline, body


def generate_direct_summary(
    ticker: str,
    date: str,
    search_size: int,
    top_k: int = DEFAULT_TOP_K,
    api_key: str = None
) -> Dict[str, Any]:
    """
    Generate direct summary (GPT selects and summarizes relevant news from top-k)

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        search_size: Search size
        top_k: Number of top news to consider (default: 10)
        api_key: OpenAI API key

    Returns:
        Result dictionary
    """
    print(f"{'='*80}")
    print(f"Direct Summary Generation (No Scoring)")
    print(f"{'='*80}\n")

    # OpenAI client
    if not api_key:
        api_key = OPENAI_API_KEY
        if not api_key:
            raise ValueError("OpenAI API key is required")

    client = OpenAI(api_key=api_key)

    # 1. Load ticker information
    company_name, ticker_description = load_ticker_info(ticker)

    # 2. Load top-k news from search results
    top_k_news = load_top_k_news(ticker, date, search_size, top_k)

    if not top_k_news:
        print("⚠️  No news found")
        return None

    # 3. Collect news headlines and bodies
    headlines = []
    bodies = []
    news_ids = []
    similarity_scores = []

    print(f"📰 Loading news content...")
    for news_data in top_k_news:
        news_id = news_data['news_id']
        headline, body = load_news_content(news_id, date)

        if headline or body:
            headlines.append(headline)
            bodies.append(body)
            news_ids.append(news_id)
            similarity_scores.append(news_data.get('similarity_score', 0.0))

    print(f"   Loading complete: {len(headlines)} articles\n")

    if not headlines:
        print("⚠️  Cannot find news content")
        return None

    # 4. Generate prompt
    date_obj = datetime.strptime(date, '%Y-%m-%d')

    prompt = generate_direct_summary_prompt(
        stock_ticker=ticker.upper(),
        stock_name=company_name,
        ticker_description=ticker_description,
        headlines=headlines,
        bodies=bodies,
        date=date_obj
    )

    print(f"🚀 Generating direct summary...")
    print(f"   Prompt length: {len(prompt):,} chars")
    print(f"   Number of articles: {len(headlines)}")
    print(f"   Top-k: {top_k}\n")

    # 5. GPT API call using Structured Outputs
    system_message = "You are a senior financial analyst specializing in identifying relevant news and summarizing industry developments and competitive intelligence."

    try:
        response = client.beta.chat.completions.parse(
            model=GPT_MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt}
            ],
            response_format=NewsSummary,
            timeout=90.0
        )

        # Extract summary from Pydantic model
        result = response.choices[0].message.parsed
        if result and hasattr(result, 'summary'):
            summary = result.summary
        else:
            summary = ""

        print(f"✅ Summary generation complete!")
        print(f"   Length: {len(summary):,} chars\n")

    except Exception as e:
        print(f"❌ Summary generation failed: {e}")
        import traceback
        traceback.print_exc()
        return None

    # 6. Save results
    output_dir = Path("summary") / f"{GPT_MODEL}-direct" / f"cosine-{search_size}" / f"top{top_k}" / date
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{ticker.upper()}.json"

    # Create log directory
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Save log file
    log_file = log_dir / f"{ticker.upper()}.txt"
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write(f"TICKER: {ticker.upper()}\n")
        f.write(f"DATE: {date}\n")
        f.write(f"SEARCH_SIZE: {search_size}\n")
        f.write(f"TOP_K: {top_k}\n")
        f.write(f"NEWS_USED: {len(headlines)}\n")
        f.write("="*80 + "\n\n")

        f.write("SYSTEM MESSAGE:\n")
        f.write("-"*80 + "\n")
        f.write(system_message)
        f.write("\n" + "-"*80 + "\n\n")

        f.write("INPUT PROMPT:\n")
        f.write("-"*80 + "\n")
        f.write(prompt)
        f.write("\n" + "-"*80 + "\n\n")

        f.write("OUTPUT SUMMARY:\n")
        f.write("-"*80 + "\n")
        f.write(summary)
        f.write("\n" + "-"*80 + "\n")

    print(f"📝 Log saved: {log_file}")

    result_data = {
        "date": date,
        "ticker": ticker.upper(),
        "company_name": company_name,
        "search_size": search_size,
        "top_k": top_k,
        "news_used": len(headlines),
        "news_ids": news_ids,
        "similarity_scores": similarity_scores,
        "summary": summary,
        "llm_model": GPT_MODEL,
        "method": "direct_summary"
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)

    print(f"💾 Results saved: {output_file}\n")

    # Summary preview
    print(f"📝 Summary preview:")
    print(f"{'-'*80}")
    preview = summary[:500] + "..." if len(summary) > 500 else summary
    print(preview)
    print(f"{'-'*80}\n")

    return result_data


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Generate direct summary from top-k search results (no scoring)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python direct_summary.py AAPL 2025-01-20 50 --top-k 10
    python direct_summary.py TSLA 2025-01-20 50 --top-k 20
    python direct_summary.py MSFT 2025-01-20 100 --top-k 15
        """
    )
    parser.add_argument(
        'ticker',
        type=str,
        help='Ticker symbol (e.g., AAPL, TSLA)'
    )
    parser.add_argument(
        'date',
        type=str,
        help='Date (YYYY-MM-DD format, e.g., 2025-01-20)'
    )
    parser.add_argument(
        'search_size',
        type=int,
        help='Search size (value used in Step 1-3, e.g., 50, 100)'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=DEFAULT_TOP_K,
        help=f'Number of top news to consider (default: {DEFAULT_TOP_K})'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        default=None,
        help='OpenAI API key (optional, can use environment variable)'
    )

    args = parser.parse_args()

    # Validate date format
    try:
        datetime.strptime(args.date, '%Y-%m-%d')
    except ValueError:
        print(f"❌ Error: Invalid date format '{args.date}'")
        print("Correct format: YYYY-MM-DD (e.g., 2025-01-20)")
        return 1

    # Generate summary
    result = generate_direct_summary(
        ticker=args.ticker,
        date=args.date,
        search_size=args.search_size,
        top_k=args.top_k,
        api_key=args.api_key
    )

    if result:
        print(f"{'='*80}")
        print(f"✅ Success!")
        print(f"{'='*80}")
        print(f"   Ticker: {result['ticker']}")
        print(f"   Date: {result['date']}")
        print(f"   Top-k: {result['top_k']}")
        print(f"   News used: {result['news_used']} items")
        return 0
    else:
        print(f"{'='*80}")
        print(f"❌ Summary generation failed")
        print(f"{'='*80}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
