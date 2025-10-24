# Financial News Analysis Pipeline

A streamlined ETL pipeline for analyzing financial news relevance to stock tickers using embeddings and GPT-based direct summarization.

## Pipeline Overview

```
Step 1-1: Ticker Embeddings Generation (Pre-generated)
    ↓
Step 1-2: News Embeddings Generation (Multi-GPU)
    ↓
Step 1-3: Similarity Search (Cosine, All News)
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
├── run_pipeline.py                    # Main pipeline runner (Step 1-1 to Step 2)
├── step1_1/
│   ├── generate_ticker_embeddings.py  # Reference only (NPZ already generated)
│   ├── ticker_consolidated_data.json  # Ticker metadata (137MB, needed for summary)
│   └── ticker_embeddings.npz          # Pre-generated ticker embeddings (90MB)
├── step1_2/
│   └── generate_news_embeddings.py    # Multi-GPU news embedding generation
├── step1_3/
│   └── search_news.py                 # Similarity search (cosine)
└── step2/
    └── direct_summary.py              # Direct GPT-based summarization
```

**Total size:** ~227MB

**Note:** Large JSON files `prep_company_profile.json` and `prep_filing.json` (1.3GB total)
are NOT included to reduce repository size. The essential `ticker_consolidated_data.json` (137MB)
is included as it's needed for GPT prompts in Step 2.

## Usage

### Running the Full Pipeline (Recommended)

```bash
python run_pipeline.py <TICKER> <DATE> <TOP_K>
```

**Examples:**
```bash
# Get summary from top 10 most similar news
python run_pipeline.py AAPL 2025-01-20 10

# Get summary from top 20 most similar news
python run_pipeline.py TSLA 2025-01-30 20

# Get summary from top 50 most similar news
python run_pipeline.py MSFT 2025-02-01 50
```

**Parameters:**
- `TICKER`: Stock ticker symbol (e.g., AAPL, TSLA, MSFT)
- `DATE`: Date in YYYY-MM-DD format
- `TOP_K`: Number of top similar news to use for summary (e.g., 10, 20, 50)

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
- **Step 2**: `summary/.../logs/{TICKER}.txt` - Full summary generation logs including prompts and responses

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

## License

Internal use only.
