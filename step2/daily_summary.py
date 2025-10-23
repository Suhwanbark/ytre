#!/usr/bin/env python3
"""
Daily Summary Generation Script (Step 2)

- Input: ticker, date, search_size
- Selects news with score >= 4 from Step 1-4 results (filter_news.py)
- Generates daily summary of selected news using GPT
- Output: summary/gpt-5-mini/cosine-{search_size}/{date}/{ticker}.json

Usage:
    python daily_summary.py KZR 2025-08-26 300
    python daily_summary.py AAPL 2025-02-01 50 --min-score 3
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime
from openai import OpenAI
from pydantic import BaseModel, Field
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Configuration
STEP1_1_DIR = Path("../step1_1")
STEP1_2_DIR = Path("../step1_2")
STEP1_4_DIR = Path("../step1_4")
GPT_MODEL = "gpt-5-mini"
DEFAULT_MIN_SCORE = 4
MAX_WORKERS = 50

# OpenAI API Key (from environment variable)
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')


# Pydantic model definition (for Structured Outputs)
class NewsSummary(BaseModel):
    """News Summary"""
    summary: str = Field(
        ...,
        description="Summary of the news article in relation to the ticker (2-4 sentences). If not relevant, state 'Not directly relevant to [ticker]. [Brief reason]'"
    )


def generate_daily_stock_news_summary_prompt(
    stock_ticker: str,
    stock_name: str,
    ticker_description: str,
    headlines: List[str],
    bodies: List[str],
    date: datetime,
) -> str:
    """
    Generate daily summary prompt that processes multiple news at once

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

    prompt = f"""Your objective is to summarize the content of the financial news articles related to '{stock_ticker}, {stock_name}'. Follow the #RULES stated below for the best practice.
{company_info_section}
#RULES:
1. You are provided COMPANY INFORMATION which includes details about '{stock_ticker}, {stock_name}'.
2. You are provided several ARTICLEs which may be related to '{stock_ticker}, {stock_name}'.
3. The following financial ARTICLEs may or may not directly discuss '{stock_ticker}, {stock_name}'.
4. Given the COMPANY INFORMATION of '{stock_ticker}, {stock_name}', please summarize ARTICLEs focusing only on facts related to the past, present, and future circumstance of '{stock_ticker}, {stock_name}'.
5. Although an ARTICLE may not directly discuss '{stock_ticker}, {stock_name}', the ARTICLE can be related to '{stock_ticker}, {stock_name}' in the following aspects:
   - broader impact on the product or service related to '{stock_ticker}, {stock_name}'
   - rival company developing or offering a comparable product
   - cooperative company collaborating or offering a complementary product or service
   - regulatory or industry-wide developments affecting '{stock_ticker}, {stock_name}''s market (e.g., FDA, HHS policy changes)
6. Please ignore any weird formatting in the ARTICLEs.
7. The summary should include a recap of the ARTICLEs related to {stock_ticker}, {stock_name}, along with a clear rationale explaining their relevance.
8. Output only the summary. Do not include any additional information but summary of the recent news related to '{stock_ticker}, {stock_name}'.
9. If a day (e.g. Monday, Tuesday, etc.) exists in the sentence, specify the date (e.g. January 20, 2025) by considering that the article is published on '{date.strftime('%Y-%m-%d')}'.
10. If a month (e.g. June, July, etc.) is contained in the sentence, specify the year (e.g. June, 2025) by considering that the article is published in '{date.strftime('%Y-%m')}'.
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


def load_filtered_news(ticker: str, date: str, search_size: int, min_score: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Load news with score >= min_score from Step 1-4 results

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        search_size: Search size
        min_score: Minimum score

    Returns:
        (selected news list, all news list)
    """
    # Step 1-4 filter results directory
    filter_dir = STEP1_4_DIR / "filter" / GPT_MODEL / f"cosine-{search_size}" / date / ticker.upper()

    if not filter_dir.exists():
        raise FileNotFoundError(f"Filter results not found: {filter_dir}")

    # Load all JSON files
    json_files = list(filter_dir.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(f"No filtered news found in {filter_dir}")

    news_list = []
    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            news_list.append(data)

    print(f"📁 Loading filter results:")
    print(f"   Directory: {filter_dir}")
    print(f"   Total news: {len(news_list)} items\n")

    # Filter by score >= min_score
    selected_news = [n for n in news_list if n.get('score', 0) >= min_score]

    print(f"📊 News filtering:")
    print(f"   Minimum score: {min_score}")
    print(f"   Selected news: {len(selected_news)} items\n")

    if not selected_news:
        print(f"⚠️  No news with score >= {min_score}.")
        return [], news_list

    # Print score distribution
    score_dist = {}
    for n in selected_news:
        score = n.get('score', 0)
        score_dist[score] = score_dist.get(score, 0) + 1

    print(f"📈 Selected news score distribution:")
    for score in sorted(score_dist.keys(), reverse=True):
        print(f"   Score {score}: {score_dist[score]} items")
    print()

    return selected_news, news_list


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


def generate_daily_summary(
    ticker: str,
    date: str,
    search_size: int,
    min_score: int = DEFAULT_MIN_SCORE,
    api_key: str = None
) -> Dict[str, Any]:
    """
    Generate daily summary (processes all news at once to create single summary)

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        search_size: Search size
        min_score: Minimum score (default: 4)
        api_key: OpenAI API key

    Returns:
        Result dictionary
    """
    print(f"{'='*80}")
    print(f"Daily Summary Generation (Step 2)")
    print(f"{'='*80}\n")

    # OpenAI client
    if not api_key:
        api_key = OPENAI_API_KEY
        if not api_key:
            raise ValueError("OpenAI API key is required")

    client = OpenAI(api_key=api_key)

    # 1. Load ticker information
    company_name, ticker_description = load_ticker_info(ticker)

    # 2. Load filtered news
    selected_news, all_news = load_filtered_news(ticker, date, search_size, min_score)

    if not selected_news:
        print("⚠️  No news selected")
        return None

    # 3. Collect news headlines and bodies
    headlines = []
    bodies = []
    news_ids = []

    print(f"📰 Loading news content...")
    for news_data in selected_news:
        news_id = news_data['news_id']
        headline, body = load_news_content(news_id, date)

        if headline or body:
            headlines.append(headline)
            bodies.append(body)
            news_ids.append(news_id)

    print(f"   Loading complete: {len(headlines)} articles\n")

    if not headlines:
        print("⚠️  Cannot find news content")
        return None

    # 4. Generate prompt
    date_obj = datetime.strptime(date, '%Y-%m-%d')

    prompt = generate_daily_stock_news_summary_prompt(
        stock_ticker=ticker.upper(),
        stock_name=company_name,
        ticker_description=ticker_description,
        headlines=headlines,
        bodies=bodies,
        date=date_obj
    )

    print(f"🚀 Generating summary...")
    print(f"   Prompt length: {len(prompt):,} chars")
    print(f"   Number of articles: {len(headlines)}\n")

    # 5. GPT API call using Structured Outputs
    system_message = "You are a senior financial analyst specializing in summarizing industry news and competitive intelligence."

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
    output_dir = Path("summary") / GPT_MODEL / f"cosine-{search_size}" / date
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
        f.write(f"MIN_SCORE: {min_score}\n")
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
        "min_score": min_score,
        "total_filtered_news": len(selected_news),
        "news_used": len(headlines),
        "news_ids": news_ids,
        "summary": summary,
        "llm_model": GPT_MODEL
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
        description="Generate daily summary from filtered news (Step 2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python daily_summary.py KZR 2025-08-26 300
    python daily_summary.py AAPL 2025-02-01 50 --min-score 3
    python daily_summary.py TSLA 2025-01-30 100 --min-score 5
        """
    )
    parser.add_argument(
        'ticker',
        type=str,
        help='Ticker symbol (e.g., KZR, AAPL)'
    )
    parser.add_argument(
        'date',
        type=str,
        help='Date (YYYY-MM-DD format, e.g., 2025-08-26)'
    )
    parser.add_argument(
        'search_size',
        type=int,
        help='Search size (value used in Step 1-3, e.g., 300)'
    )
    parser.add_argument(
        '--min-score',
        type=int,
        default=DEFAULT_MIN_SCORE,
        help=f'Minimum score (default: {DEFAULT_MIN_SCORE})'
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
        print("Correct format: YYYY-MM-DD (e.g., 2025-08-26)")
        return 1

    # Generate summary
    result = generate_daily_summary(
        ticker=args.ticker,
        date=args.date,
        search_size=args.search_size,
        min_score=args.min_score,
        api_key=args.api_key
    )

    if result:
        print(f"{'='*80}")
        print(f"✅ Success!")
        print(f"{'='*80}")
        print(f"   Ticker: {result['ticker']}")
        print(f"   Date: {result['date']}")
        print(f"   Filtered news: {result['total_filtered_news']} items")
        print(f"   News used: {result['news_used']} items")
        print(f"   Minimum score: {result['min_score']}")
        return 0
    else:
        print(f"{'='*80}")
        print(f"❌ Summary generation failed")
        print(f"{'='*80}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
