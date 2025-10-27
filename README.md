# Financial News Analysis Pipeline

A streamlined ETL pipeline for analyzing financial news relevance to stock tickers using embeddings and GPT-based direct summarization, with integration into existing MongoDB commentary system.

## Pipeline Overview

```
Step 1-1: Ticker Embeddings Generation (Pre-generated)
    ↓
Step 1-2: News Embeddings Generation (Multi-GPU)
    ↓
Step 1-3: Similarity Search (Cosine, All News)
    ↓
Step 2: Direct Summary (GPT selects & summarizes top-k news directly)
    ↓
Step 3: Integrate Summary into MongoDB Commentary (Optional)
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
├── run_pipeline.py                    # Main pipeline runner (Step 1-1 to Step 3)
├── step1_1/
│   ├── generate_ticker_embeddings.py  # Reference only (NPZ already generated)
│   ├── ticker_consolidated_data.json  # Ticker metadata (137MB, needed for summary)
│   └── ticker_embeddings.npz          # Pre-generated ticker embeddings (90MB)
├── step1_2/
│   └── generate_news_embeddings.py    # Multi-GPU news embedding generation
├── step1_3/
│   └── search_news.py                 # Similarity search (cosine)
├── step2/
│   └── direct_summary.py              # Direct GPT-based summarization
└── step3/
    ├── integrate_summary.py           # Integrate summary into MongoDB commentary
    └── daily_stock_news_summary (1).py  # Prompt generation utilities
```

**Total size:** ~227MB

**Note:** Large JSON files `prep_company_profile.json` and `prep_filing.json` (1.3GB total)
are NOT included to reduce repository size. The essential `ticker_consolidated_data.json` (137MB)
is included as it's needed for GPT prompts in Step 2.

## Usage

### Running the Full Pipeline (Recommended)

```bash
python run_pipeline.py <TICKER> <DATE> <TOP_K> [--until-step STEP]
```

**Examples:**
```bash
# Run full pipeline (Step 1-3, default)
python run_pipeline.py AAPL 2025-01-20 10

# Run until Step 1 (Embeddings & Search only)
python run_pipeline.py AAPL 2025-01-20 10 --until-step 1

# Run until Step 2 (Embeddings, Search, & Summary)
python run_pipeline.py TSLA 2025-01-30 20 --until-step 2

# Run until Step 3 (Full pipeline with MongoDB integration)
python run_pipeline.py MSFT 2025-02-01 15 --until-step 3
```

**Parameters:**
- `TICKER`: Stock ticker symbol (e.g., AAPL, TSLA, MSFT)
- `DATE`: Date in YYYY-MM-DD format
- `TOP_K`: Number of top similar news to use for summary (e.g., 10, 20, 50)
- `--until-step`: (Optional) Run pipeline until this step (1, 2, or 3). Default: 3

**Step Selection Guide:**
- **Step 1**: Use when you only need similarity search results
- **Step 2**: Use when you need news summary but don't have MongoDB commentary data
- **Step 3**: Use when you want to integrate summary into existing MongoDB commentary system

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
python search_news.py AAPL 2025-01-20 999999
```

**Note:** Use a large number (e.g., 999999) to get all news sorted by similarity.

**Output:** `search/linq-v2/all/{DATE}/{TICKER}.json`

#### Step 2: Generate Direct Summary
```bash
cd step2
python direct_summary.py AAPL 2025-01-20 10
```

**Features:**
- GPT directly selects relevant news from top-k candidates
- Single API call for efficiency
- Includes company context (ticker description)
- **Output:** `summary/gpt-5-mini-direct/top{K}/{DATE}/{TICKER}.json`

**Optional parameters:**
- `--api-key`: OpenAI API key (overrides environment variable)

#### Step 3: Integrate Summary into MongoDB Commentary
```bash
cd step3
python integrate_summary.py AAPL 2025-01-20 --top-k 10
```

**Features:**
- Loads summary from Step 2
- Fetches existing commentary prompt from MongoDB (requires `quotePermId`)
- Inserts daily news summary into existing prompt
- Generates updated commentary with new information
- **Output:** `output/top{K}/{DATE}/{TICKER}.json`

**Optional parameters:**
- `--api-key`: OpenAI API key (overrides environment variable)

**Requirements:**
- Step 2 must be completed first
- MongoDB must have existing commentary data for the ticker/date
- **Note:** Currently requires `quotePermId` mapping (see Limitations section)

## Output Structure

### Step 1-3 Output (Search Results)
```json
{
  "ticker": "AAPL",
  "date": "2025-01-20",
  "embedding_model": "linq-v2",
  "search_way": "cosine",
  "search_size": 1755,
  "news_ids": ["news_id_1", "news_id_2", ...],
  "cosine_scores": {
    "news_id_1": 0.8523,
    "news_id_2": 0.8102,
    ...
  }
}
```

### Step 2 Output (Direct Summary)
```json
{
  "date": "2025-01-20",
  "ticker": "AAPL",
  "company_name": "Apple Inc.",
  "top_k": 10,
  "news_used": 10,
  "news_ids": ["68aab77972a5230a2f868aaa", ...],
  "similarity_scores": [0.8523, 0.8102, ...],
  "summary": "Summary of relevant news articles...",
  "llm_model": "gpt-5-mini",
  "method": "direct_summary"
}
```

### Step 3 Output (Integrated Commentary)
```json
{
  "date": "2025-01-20",
  "ticker": "AAPL",
  "company_name": "Apple Inc.",
  "top_k": 10,
  "prev_commentary": {
    "score": 65,
    "price_lowerbound": 180.5,
    "price_upperbound": 195.2,
    "commentary": "Previous commentary text..."
  },
  "new_commentary": {
    "score": 68,
    "price_lowerbound": 182.3,
    "price_upperbound": 197.8,
    "commentary": "Updated commentary with new summary..."
  },
  "added_prompt": {
    "only_added": "Daily news summary section...",
    "full": "Complete prompt with summary integrated..."
  },
  "llm_model": "gpt-5-mini",
  "method": "integrate_summary"
}
```

**Additional Files:**
- `logs/{TICKER}.txt`: Detailed comparison of previous and new commentary

## Configuration

### Models Used
- **Embedding Model**: `linq-embed-mistral` (via sentence-transformers)
- **GPT Model**: `gpt-5-mini` (OpenAI)

### Performance Settings
- **Step 1-2**: Multi-GPU processing (auto-detects available GPUs)
- **Step 2**: Single API call per ticker (efficient)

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
- **Step 2**: Skips if summary file exists
- **Step 3**: Skips if integrated commentary file exists

## Error Handling

- All API calls include timeout settings (90 seconds)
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
- **Step 2**: `step2/summary/.../logs/{TICKER}.txt` - Full summary generation logs including prompts and responses
- **Step 3**: `step3/output/.../logs/{TICKER}.txt` - Commentary comparison and integration details

## Limitations

### Step 3 (MongoDB Integration)

**Current Limitation:**
- Step 3 requires existing commentary data in MongoDB with `quotePermId` field
- The mapping from `ticker` → `quotePermId` is not currently automated
- MongoDB stores commentary using `quotePermId` (not ticker symbol)

**Workaround:**
- Use `--until-step 2` to run pipeline without MongoDB integration
- Step 2 output provides complete news summary that can be used independently
- For Step 3, ensure the ticker has existing commentary data in MongoDB

**Future Enhancement:**
- Automated ticker → quotePermId mapping through additional MongoDB collections
- Support for tickers without existing commentary data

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

### "Search results not found"
- Make sure Step 1-3 has completed successfully
- Check that the search results are in `step1_3/search/linq-v2/all/{DATE}/{TICKER}.json`

### "Commentary not found in MongoDB" (Step 3)
- Verify the ticker has existing commentary data in MongoDB
- Check if the date exists in the `master_score` collection
- Use `--until-step 2` to skip Step 3 and only generate summary
- Run the provided diagnostic scripts:
  ```bash
  python check_mongodb.py KZR              # Check available dates for ticker
  python check_mongodb.py --date 2025-01-20  # Check available tickers for date
  ```

### Step 3 fails but Step 1-2 succeeded
- This is expected if MongoDB doesn't have commentary data
- Use `--until-step 2` option to only generate summaries
- Step 2 output is self-contained and useful without Step 3

## License

Internal use only.
