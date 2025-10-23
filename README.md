# Financial News Analysis Pipeline

A complete ETL pipeline for analyzing financial news relevance to stock tickers using embeddings and GPT-based filtering.

## Pipeline Overview

### Two Approaches for News Summarization

#### Approach 1: Score-based (Traditional Pipeline)
```
Step 1-1: Ticker Embeddings Generation
    ↓
Step 1-2: News Embeddings Generation (Multi-GPU)
    ↓
Step 1-3: Similarity Search (Cosine)
    ↓
Step 1-4: GPT Filtering (Structured Outputs, 1-5 scoring)
    ↓
Step 2: Daily Summary Generation (score ≥ 3)
```

#### Approach 2: Direct Summary (No Scoring)
```
Step 1-1: Ticker Embeddings Generation
    ↓
Step 1-2: News Embeddings Generation (Multi-GPU)
    ↓
Step 1-3: Similarity Search (Cosine)
    ↓
Step 2: Direct Summary (GPT selects & summarizes top-k news directly)
```

## Prerequisites

- Python 3.8+
- CUDA-capable GPUs (for Step 1-2 multi-GPU embedding generation)
- MongoDB (for news data source)
- OpenAI API key

## Installation

1. Install required packages:
```bash
pip install openai pymongo numpy sentence-transformers torch tqdm pydantic
```

2. Set up environment variables:
```bash
export OPENAI_API_KEY="your-openai-api-key-here"
export MONGODB_URI="your-mongodb-connection-string"
```

## Directory Structure

```
prep_embedding/
├── README.md
├── run_pipeline.py                    # Main pipeline runner (Step 1-1 to 1-4)
├── direct_summary.py                  # Direct summary (no scoring approach)
├── step1_1/
│   ├── generate_ticker_embeddings.py  # Reference only (NPZ already generated)
│   ├── ticker_consolidated_data.json  # Ticker metadata (137MB, needed for scoring)
│   └── ticker_embeddings.npz          # Pre-generated ticker embeddings (90MB)
├── step1_2/
│   └── generate_news_embeddings.py
├── step1_3/
│   └── search_news.py
├── step1_4/
│   └── filter_news.py
└── step2/
    ├── daily_summary.py               # Score-based summary
    └── direct_summary.py              # Direct summary (alternative)
```

**Total size:** ~227MB

**Note:** Large JSON files `prep_company_profile.json` and `prep_filing.json` (1.3GB total)
are NOT included to reduce repository size. The essential `ticker_consolidated_data.json` (137MB)
is included as it's needed for GPT scoring prompts in Step 1-4.

## Usage

### Running the Full Pipeline (Step 1-1 to 1-4)

```bash
python run_pipeline.py <TICKER> <DATE> <SEARCH_SIZE>
```

**Examples:**
```bash
python run_pipeline.py AAPL 2025-01-20 300
python run_pipeline.py TSLA 2025-01-30 100
python run_pipeline.py MSFT 2025-02-01 50
```

**Parameters:**
- `TICKER`: Stock ticker symbol (e.g., AAPL, TSLA, MSFT)
- `DATE`: Date in YYYY-MM-DD format
- `SEARCH_SIZE`: Number of top similar news to retrieve (e.g., 50, 100, 300)

### Running Individual Steps

#### Step 1-1: Ticker Embeddings (Pre-generated)

The ticker embeddings are already pre-generated in `step1_1/ticker_embeddings.npz` (90MB).
This file contains embeddings for 5,253 tickers and is automatically loaded by the pipeline.

**No action needed** - the NPZ file is ready to use.

#### Step 1-2: Generate News Embeddings
```bash
cd step1_2
python generate_news_embeddings.py 2025-01-20
```

**Features:**
- Multi-GPU parallel processing (automatically detects available GPUs)
- Fetches news from MongoDB
- Generates embeddings using sentence-transformers
- **Output:** `mrn/{DATE}/{news_id}.json` (with embedding field)

#### Step 1-3: Similarity Search
```bash
cd step1_3
python search_news.py AAPL 2025-01-20 300
```

**Output:** `search/linq-v2/cosine-{SIZE}/{DATE}/{TICKER}.json`

#### Step 1-4: GPT Filtering
```bash
cd step1_4
python filter_news.py AAPL 2025-01-20 300
```

**Features:**
- Uses OpenAI GPT-5-mini with Structured Outputs
- Scores news relevance from 1 (lowest) to 5 (highest)
- Parallel processing with 100 workers
- **Output:** `filter/gpt-5-mini/cosine-{SIZE}/{DATE}/{TICKER}/{news_id}.json`

#### Step 2: Generate Daily Summary

**Option A: Score-based Summary (Traditional)**
```bash
cd step2
python daily_summary.py AAPL 2025-01-20 300
```

**Features:**
- Consolidates all score ≥3 news into single summary
- Uses GPT-5-mini with Structured Outputs
- Includes company context (ticker description)
- **Output:** `summary/gpt-5-mini/cosine-{SIZE}/{DATE}/{TICKER}.json`

**Optional parameters:**
- `--min-score`: Minimum score threshold (default: 3)
- `--api-key`: OpenAI API key (overrides environment variable)

**Option B: Direct Summary (No Scoring)**
```bash
# From root directory
python direct_summary.py AAPL 2025-01-20 50 --top-k 10

# Or from step2 directory
cd step2
python direct_summary.py AAPL 2025-01-20 50 --top-k 10
```

**Features:**
- GPT directly selects relevant news from top-k candidates
- Single API call (vs. N+1 calls in score-based approach)
- Faster processing
- **Output:** `step2/summary/gpt-5-mini-direct/cosine-{SIZE}/top{K}/{DATE}/{TICKER}.json`

**Optional parameters:**
- `--top-k`: Number of top news to consider (default: 10)
- `--api-key`: OpenAI API key (overrides environment variable)

## Output Structure

### Step 1-3 Output (Search Results)
```json
{
  "ticker": "AAPL",
  "date": "2025-01-20",
  "search_size": 300,
  "results": [
    {
      "news_id": "68aab77972a5230a2f868aaa",
      "cosine_score": 0.8523,
      "rank": 1
    }
  ]
}
```

### Step 1-4 Output (Filtered News)
```json
{
  "date": "2025-01-20",
  "ticker": "AAPL",
  "news_id": "68aab77972a5230a2f868aaa",
  "score": 5,
  "cosine_score": 0.8523,
  "llm_model": "gpt-5-mini"
}
```

### Step 2 Output (Daily Summary)
```json
{
  "date": "2025-01-20",
  "ticker": "AAPL",
  "company_name": "Apple Inc.",
  "search_size": 300,
  "min_score": 4,
  "total_filtered_news": 15,
  "news_used": 15,
  "news_ids": ["68aab77972a5230a2f868aaa", ...],
  "summary": "Consolidated summary of all relevant news articles...",
  "llm_model": "gpt-5-mini"
}
```

## Configuration

### Models Used
- **Embedding Model**: `linq-embed-mistral` (via sentence-transformers)
- **GPT Model**: `gpt-5-mini` (OpenAI)

### Performance Settings
- **Step 1-2**: Multi-GPU processing (auto-detects available GPUs)
- **Step 1-4**: 100 parallel workers for GPT scoring
- **Step 2**: 50 parallel workers for summary generation (when processing individually)

### MongoDB Configuration
Edit `step1_2/generate_news_embeddings.py` to configure MongoDB connection:
```python
MONGODB_URI = os.getenv('MONGODB_URI') or "your-mongodb-uri"
DB_NAME = "your-database-name"
COLLECTION_NAME = "your-collection-name"
```

## Skip Logic

The pipeline intelligently skips already-processed steps:
- **Step 1-2**: Skips if news embeddings already exist (checks for `embedding` field)
- **Step 1-3**: Skips if search results file exists
- **Step 1-4**: Skips individual news files that already exist

## Error Handling

- All API calls include timeout settings (90-120 seconds)
- Failed API calls are logged to `logs/` directories
- Progress tracking with tqdm progress bars
- Comprehensive error messages for debugging

## Environment Variables

Required:
- `OPENAI_API_KEY`: Your OpenAI API key

Optional:
- `MONGODB_URI`: MongoDB connection string
- `TOKENIZERS_PARALLELISM`: Set to "false" to avoid warnings

## Logging

All steps produce detailed logs:
- **Step 1-4**: `filter/.../logs/{news_id}.txt` - Full GPT prompts and responses
- **Step 2**: `summary/.../logs/{TICKER}.txt` - Full summary generation logs

## Score Distribution

After Step 1-4 completes, run_pipeline.py displays score statistics:
```
📊 Score Statistics
================================================================================

Total news: 300 items

Score 5:  25 items ( 8.3%) ████
Score 4:  45 items (15.0%) ███████
Score 3: 120 items (40.0%) ████████████████████
Score 2:  80 items (26.7%) █████████████
Score 1:  30 items (10.0%) █████

Average score: 3.15
```

## Troubleshooting

### "No valid news embeddings found"
- Run Step 1-2 first to generate embeddings
- Check if MongoDB connection is working
- Verify news files have `embedding` field

### "OpenAI API key not found"
- Set the `OPENAI_API_KEY` environment variable
- Or pass `--api-key` parameter to the script

### "CUDA out of memory"
- Reduce batch size in Step 1-2
- Reduce number of GPUs used

## License

Internal use only.
