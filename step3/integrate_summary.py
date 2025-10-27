#!/usr/bin/env python3
"""
Integrate Summary Script

This script integrates the summary generated from step1~step2 (embedding-based top-n news)
into the existing MongoDB commentary prompt and generates the final output.

Flow:
1. Load summary from step2 output (summary/gpt-5-mini-direct/top{k}/{date}/{ticker}.json)
2. Fetch existing commentary and commentary_log from MongoDB
3. Find insertion position in the existing prompt (before "#DESCRIPTION:" + "Followings are the news themes...")
4. Insert the generated summary into the existing prompt
5. Call OpenAI API with the combined prompt
6. Save the result

Usage:
    python integrate_summary.py AAPL 2025-01-20 --top-k 10
    python integrate_summary.py TSLA 2025-01-20 --top-k 20
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from openai import OpenAI
from pymongo import MongoClient

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Configuration
STEP2_SUMMARY_DIR = Path("../step2/summary")
OUTPUT_DIR = Path("output")
GPT_MODEL = "gpt-5-mini"
DEFAULT_TOP_K = 10

# MongoDB Configuration
MONGODB_HOST = "34.9.44.235"
MONGODB_PORT = 80
MONGODB_USERNAME = "root"
MONGODB_PASSWORD = "_biai_doc_db_"
MONGODB_AUTH_SOURCE = "admin"

# OpenAI API Key
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

# Generate MongoDB URI
MONGODB_URI = f"mongodb://{MONGODB_USERNAME}:{MONGODB_PASSWORD}@{MONGODB_HOST}:{MONGODB_PORT}/?authSource={MONGODB_AUTH_SOURCE}"


def load_step2_summary(ticker: str, date: str, top_k: int) -> Optional[Dict[str, Any]]:
    """
    Load summary generated from step2

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        top_k: Number of top news used in step2

    Returns:
        Summary data dictionary, or None if not found
    """
    summary_file = STEP2_SUMMARY_DIR / f"{GPT_MODEL}-direct" / f"top{top_k}" / date / f"{ticker.upper()}.json"

    if not summary_file.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_file}")

    with open(summary_file, 'r', encoding='utf-8') as f:
        summary_data = json.load(f)

    print(f"[INFO] Loaded step2 summary:")
    print(f"   File: {summary_file}")
    print(f"   Ticker: {summary_data.get('ticker')}")
    print(f"   Date: {summary_data.get('date')}")
    print(f"   News used: {summary_data.get('news_used')} items")
    print(f"   Summary length: {len(summary_data.get('summary', ''))} chars\n")

    return summary_data


def generate_commentary_prompt_for_daily_stock_news_summary(
    stock_ticker: str,
    stock_name: str,
    date: datetime,
    summary: str
) -> str:
    """
    Generate commentary prompt section to insert into existing MongoDB prompt

    Args:
        stock_ticker: Ticker symbol
        stock_name: Company name
        date: Date
        summary: Summary text from step2

    Returns:
        Formatted prompt section
    """
    prompt = f"""
#DESCRIPTION:
1. The section under #Daily Overview has news summary which is related to {stock_ticker} among {date.strftime('%Y-%m-%d')} news.
1-1. #Daily Overview ({date.strftime('%Y-%m-%d')}) contains the information gathered and processed from the news reported during that specific timeframe addressing directly {stock_ticker} or rival company developing or offering a comparable product or broader impact on the industry including {stock_ticker}.

#Daily Overview for {stock_ticker} ({date.strftime('%Y-%m-%d')})
{summary}
"""
    return "\n".join([i.strip() for i in prompt.split("\n")]).strip()


def fetch_mongodb_commentary(
    ticker: str,
    date: str,
    mongo_client: MongoClient
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Fetch existing commentary and commentary_log from MongoDB

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        mongo_client: MongoDB client

    Returns:
        (commentary, commentary_log) tuple
    """
    ticker_upper = ticker.upper()
    date_obj = datetime.strptime(date, '%Y-%m-%d')

    # Fetch commentary from master_score collection
    commentary = mongo_client["master_score"]["msc_us_equity_master_score"].find_one({
        "ticker": ticker_upper,
        "date": date_obj
    })

    if not commentary:
        raise ValueError(f"Commentary not found in MongoDB for {ticker_upper} on {date}")

    # Fetch commentary_log from master_score_log collection
    comment_guid = commentary.get("guid")
    if not comment_guid:
        raise ValueError(f"Commentary GUID not found for {ticker_upper} on {date}")

    commentary_log = mongo_client["master_score_log"]["msc_us_equity_master_score"].find_one({
        "guid": comment_guid
    })

    if not commentary_log:
        raise ValueError(f"Commentary log not found in MongoDB for GUID {comment_guid}")

    print(f"[INFO] Fetched MongoDB commentary:")
    print(f"   Ticker: {ticker_upper}")
    print(f"   Date: {date}")
    print(f"   Score: {commentary.get('score')}")
    print(f"   GUID: {comment_guid}")
    print(f"   Input prompt length: {len(commentary_log.get('input', ''))} chars\n")

    return commentary, commentary_log


def insert_summary_into_prompt(
    existing_prompt: str,
    summary_prompt: str
) -> tuple[str, int]:
    """
    Insert summary prompt into existing MongoDB prompt

    Finds the insertion position before "#DESCRIPTION:" + "Followings are the news themes..."
    and inserts the summary prompt at that position.

    Args:
        existing_prompt: Existing prompt from MongoDB
        summary_prompt: Summary prompt to insert

    Returns:
        (new_prompt, insert_position) tuple
    """
    # Split prompt into lines
    prompt_lines = existing_prompt.split("\n")

    # Find insertion position
    insert_position = None
    for i, line in enumerate(prompt_lines):
        if line.strip() == "#DESCRIPTION:" and i + 1 < len(prompt_lines):
            next_line = prompt_lines[i + 1].strip()
            if next_line.startswith("Followings are the news themes extracted from the news reported during the"):
                insert_position = i
                break

    if insert_position is None:
        raise ValueError("Could not find insertion position in existing prompt (looking for '#DESCRIPTION:' + 'Followings are the news themes...')")

    # Insert summary prompt at the found position
    prompt_lines.insert(insert_position, summary_prompt + "\n\n")

    # Join back into string
    new_prompt = "\n".join(prompt_lines)

    print(f"[SUCCESS] Inserted summary into prompt:")
    print(f"   Insertion position: line {insert_position}")
    print(f"   Original prompt length: {len(existing_prompt)} chars")
    print(f"   New prompt length: {len(new_prompt)} chars")
    print(f"   Added: {len(new_prompt) - len(existing_prompt)} chars\n")

    return new_prompt, insert_position


def generate_new_commentary(
    new_prompt: str,
    api_key: str
) -> Dict[str, Any]:
    """
    Generate new commentary using OpenAI API with the combined prompt

    Args:
        new_prompt: Combined prompt with inserted summary
        api_key: OpenAI API key

    Returns:
        New commentary dictionary
    """
    client = OpenAI(api_key=api_key)

    system_message = "You are a financial analyst."

    print(f"[INFO] Generating new commentary...")
    print(f"   Model: {GPT_MODEL}")
    print(f"   Prompt length: {len(new_prompt):,} chars\n")

    try:
        response = client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": new_prompt}
            ],
            timeout=120.0
        )

        new_commentary_text = response.choices[0].message.content

        # Parse JSON response
        new_commentary = json.loads(new_commentary_text)

        print(f"[SUCCESS] New commentary generated!")
        print(f"   Score: {new_commentary.get('score')}")
        print(f"   Commentary length: {len(new_commentary.get('commentary', ''))} chars\n")

        return new_commentary

    except Exception as e:
        print(f"[ERROR] Commentary generation failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def integrate_summary(
    ticker: str,
    date: str,
    top_k: int = DEFAULT_TOP_K,
    api_key: str = None
) -> Dict[str, Any]:
    """
    Main function to integrate step2 summary into MongoDB prompt and generate new commentary

    Args:
        ticker: Ticker symbol
        date: Date (YYYY-MM-DD)
        top_k: Number of top news used in step2
        api_key: OpenAI API key

    Returns:
        Result dictionary
    """
    print(f"{'='*80}")
    print(f"Summary Integration & Commentary Generation")
    print(f"{'='*80}\n")

    # Set up API key
    if not api_key:
        api_key = OPENAI_API_KEY
        if not api_key:
            raise ValueError("OpenAI API key is required")

    # 1. Load step2 summary
    summary_data = load_step2_summary(ticker, date, top_k)
    summary_text = summary_data.get('summary', '')
    company_name = summary_data.get('company_name', ticker.upper())

    if not summary_text:
        raise ValueError("Summary text is empty")

    # 2. Connect to MongoDB
    print(f"[INFO] Connecting to MongoDB...")
    mongo_client = MongoClient(MONGODB_URI)
    print(f"   Connected!\n")

    try:
        # 3. Fetch existing commentary and log from MongoDB
        commentary, commentary_log = fetch_mongodb_commentary(ticker, date, mongo_client)

        existing_prompt = commentary_log.get('input', '')
        if not existing_prompt:
            raise ValueError("Existing prompt is empty")

        # 4. Generate summary prompt section
        date_obj = datetime.strptime(date, '%Y-%m-%d')
        summary_prompt = generate_commentary_prompt_for_daily_stock_news_summary(
            stock_ticker=ticker.upper(),
            stock_name=company_name,
            date=date_obj,
            summary=summary_text
        )

        # 5. Insert summary into existing prompt
        new_prompt, insert_position = insert_summary_into_prompt(
            existing_prompt=existing_prompt,
            summary_prompt=summary_prompt
        )

        # 6. Generate new commentary
        new_commentary = generate_new_commentary(new_prompt, api_key)

        # 7. Save results
        output_dir = OUTPUT_DIR / f"top{top_k}" / date
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{ticker.upper()}.json"

        result_data = {
            "date": date,
            "ticker": ticker.upper(),
            "company_name": company_name,
            "top_k": top_k,
            "prev_commentary": {
                "score": commentary.get("score"),
                "price_lowerbound": commentary.get("priceLowerbound"),
                "price_upperbound": commentary.get("priceUpperbound"),
                "commentary": commentary.get("commentary"),
            },
            "new_commentary": {
                "score": new_commentary.get("score"),
                "price_lowerbound": new_commentary.get("price_lowerbound"),
                "price_upperbound": new_commentary.get("price_upperbound"),
                "commentary": new_commentary.get("commentary"),
            },
            "added_prompt": {
                "only_added": summary_prompt,
                "full": new_prompt,
            },
            "llm_model": GPT_MODEL,
            "method": "integrate_summary"
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)

        print(f"[SUCCESS] Results saved: {output_file}\n")

        # Create log file
        log_dir = output_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / f"{ticker.upper()}.txt"
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write(f"TICKER: {ticker.upper()}\n")
            f.write(f"DATE: {date}\n")
            f.write(f"TOP_K: {top_k}\n")
            f.write("="*80 + "\n\n")

            f.write("PREVIOUS COMMENTARY:\n")
            f.write("-"*80 + "\n")
            f.write(f"Score: {result_data['prev_commentary']['score']}\n")
            f.write(f"Price Range: [{result_data['prev_commentary']['price_lowerbound']}, "
                   f"{result_data['prev_commentary']['price_upperbound']}]\n")
            f.write(f"\n{result_data['prev_commentary']['commentary']}\n")
            f.write("-"*80 + "\n\n")

            f.write("ADDED SUMMARY PROMPT:\n")
            f.write("-"*80 + "\n")
            f.write(result_data['added_prompt']['only_added'])
            f.write("\n" + "-"*80 + "\n\n")

            f.write("NEW COMMENTARY:\n")
            f.write("-"*80 + "\n")
            f.write(f"Score: {result_data['new_commentary']['score']}\n")
            f.write(f"Price Range: [{result_data['new_commentary']['price_lowerbound']}, "
                   f"{result_data['new_commentary']['price_upperbound']}]\n")
            f.write(f"\n{result_data['new_commentary']['commentary']}\n")
            f.write("-"*80 + "\n")

        print(f"[INFO] Log saved: {log_file}\n")

        # Commentary comparison preview
        print(f"[INFO] Commentary Comparison:")
        print(f"{'-'*80}")
        print(f"Previous Score: {result_data['prev_commentary']['score']}")
        print(f"New Score:      {result_data['new_commentary']['score']}")
        print(f"{'-'*80}")
        print(f"\nNew Commentary Preview:")
        preview = result_data['new_commentary']['commentary'][:500]
        if len(result_data['new_commentary']['commentary']) > 500:
            preview += "..."
        print(preview)
        print(f"{'-'*80}\n")

        return result_data

    finally:
        # Close MongoDB connection
        mongo_client.close()
        print(f"[INFO] MongoDB connection closed\n")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Integrate step2 summary into MongoDB commentary prompt",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python integrate_summary.py AAPL 2025-01-20 --top-k 10
    python integrate_summary.py TSLA 2025-01-20 --top-k 20
    python integrate_summary.py MSFT 2025-01-20 --top-k 15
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
        '--top-k',
        type=int,
        default=DEFAULT_TOP_K,
        help=f'Number of top news used in step2 (default: {DEFAULT_TOP_K})'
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
        print(f"[ERROR] Invalid date format '{args.date}'")
        print("Correct format: YYYY-MM-DD (e.g., 2025-01-20)")
        return 1

    # Integrate summary
    try:
        result = integrate_summary(
            ticker=args.ticker,
            date=args.date,
            top_k=args.top_k,
            api_key=args.api_key
        )

        print(f"{'='*80}")
        print(f"[SUCCESS] Integration complete!")
        print(f"{'='*80}")
        print(f"   Ticker: {result['ticker']}")
        print(f"   Date: {result['date']}")
        print(f"   Top-k: {result['top_k']}")
        print(f"   Previous Score: {result['prev_commentary']['score']}")
        print(f"   New Score: {result['new_commentary']['score']}")
        return 0

    except Exception as e:
        print(f"{'='*80}")
        print(f"[ERROR] Integration failed: {e}")
        print(f"{'='*80}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
