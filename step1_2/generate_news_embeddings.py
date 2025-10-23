#!/usr/bin/env python3
"""
MRN News Embedding Generation Script (MongoDB Integration)

- Automatically fetches news from MongoDB for a specific date
- Uses linq-v2 model
- Multi-GPU parallel processing (GPUs 1-15)
- Input: MongoDB prep_data.prep_mrn
- Output: mrn/{date}/{_id}.json (including embeddings)
"""

import json
import os
import torch
from sentence_transformers import SentenceTransformer
import numpy as np
from pymongo import MongoClient
from datetime import datetime
from bson import ObjectId
from pathlib import Path
from multiprocessing import Process, Manager, get_context
import time
from tqdm import tqdm

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

# MongoDB configuration
MONGODB_USERNAME = "root"
MONGODB_PASSWORD = "_biai_doc_db_"
MONGODB_HOST = "34.9.44.235"
MONGODB_PORT = 80
MONGODB_DB = "prep_data"
MONGODB_COLLECTION = "prep_mrn"

# Model configuration
ADAPTER_NAME = 'theme-emb/linq-v2'
EMB_MODEL_NAME = 'linq-v2'
ENCODE_BATCH_SIZE = 8
USE_GPUS = list(range(1, 16))  # Use GPUs 1-15

# Output directory
OUTPUT_BASE_DIR = Path('mrn')


def convert_to_json_serializable(obj):
    """Convert MongoDB objects to JSON serializable format"""
    if isinstance(obj, ObjectId):
        return str(obj)
    elif isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    else:
        return obj


def fetch_news_from_mongodb(date_str):
    """Fetch news data from MongoDB for a specific date"""
    connection_string = f'mongodb://{MONGODB_USERNAME}:{MONGODB_PASSWORD}@{MONGODB_HOST}:{MONGODB_PORT}/'

    client = MongoClient(connection_string)
    db = client[MONGODB_DB]
    collection = db[MONGODB_COLLECTION]

    # Calculate date range
    start_datetime = datetime.strptime(date_str, '%Y-%m-%d')
    end_datetime = datetime.strptime(date_str, '%Y-%m-%d').replace(hour=23, minute=59, second=59)

    # Query
    query = {
        'timestamp': {
            '$gte': start_datetime,
            '$lte': end_datetime
        }
    }

    print(f"Fetching data from MongoDB ({date_str})...")
    documents = list(collection.find(query))

    client.close()

    return documents


def process_news_batch(gpu_id, news_batch, date_str, result_list):
    """Process news batch on each GPU"""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    try:
        # Log model loading start
        print(f'\n   [GPU {gpu_id}] Starting model load...')
        start_load = time.time()

        device = 'cuda:0'
        model = SentenceTransformer(ADAPTER_NAME, device=device)

        load_time = time.time() - start_load
        print(f'   [GPU {gpu_id}] Model loaded ({load_time:.1f}s)')

        # Create output directory
        output_dir = OUTPUT_BASE_DIR / date_str
        output_dir.mkdir(parents=True, exist_ok=True)

        local_count = 0

        for news_doc in news_batch:
            try:
                _id = str(news_doc.get('_id', ''))
                if not _id:
                    continue

                # Output file path
                output_path = output_dir / f"{_id}.json"

                # Extract body (embedding target)
                data_content = news_doc.get('data', {})
                body = (data_content.get('body') or '').strip()

                if not body:
                    # Save without embedding if body is empty
                    serializable_doc = convert_to_json_serializable(news_doc)
                    serializable_doc['embedding_text'] = ''
                    serializable_doc['embedding'] = []
                    serializable_doc['embedding_model'] = EMB_MODEL_NAME

                    with open(output_path, 'w', encoding='utf-8') as f:
                        json.dump(serializable_doc, f, ensure_ascii=False, indent=2)

                    local_count += 1
                    continue

                # Generate embedding
                embedding = model.encode(
                    body,
                    convert_to_numpy=True,
                    batch_size=1,
                    show_progress_bar=False,
                    normalize_embeddings=False
                )

                # Add embedding to original data
                serializable_doc = convert_to_json_serializable(news_doc)
                serializable_doc['embedding_text'] = body
                serializable_doc['embedding'] = embedding.tolist()
                serializable_doc['embedding_model'] = EMB_MODEL_NAME

                # Save file
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(serializable_doc, f, ensure_ascii=False, indent=2)

                local_count += 1

            except Exception as e:
                print(f'GPU {gpu_id} news processing error ({_id}): {e}')
                continue

        # Add result after GPU task completion
        result_list.append(local_count)

    except Exception as e:
        print(f'GPU {gpu_id} worker error: {e}')
        result_list.append(0)


def split_list(lst, n):
    """Split list into n chunks"""
    chunk_size = len(lst) // n
    chunks = []

    for i in range(n):
        if i == n - 1:
            chunks.append(lst[i * chunk_size:])
        else:
            chunks.append(lst[i * chunk_size:(i + 1) * chunk_size])

    return chunks


def main():
    import sys

    # Get date from command line argument
    if len(sys.argv) < 2:
        print("Usage: python generate_news_embeddings.py YYYY-MM-DD")
        print("Example: python generate_news_embeddings.py 2025-01-30")
        sys.exit(1)

    date_to_process = sys.argv[1]

    # Validate date format
    try:
        datetime.strptime(date_to_process, '%Y-%m-%d')
    except ValueError:
        print(f"Invalid date format: {date_to_process}")
        print("Correct format: YYYY-MM-DD")
        sys.exit(1)

    print('=' * 80)
    print(f'MRN News Embedding Generation (Multi-GPU)')
    print('=' * 80)
    print(f'Date: {date_to_process}')
    print(f'Model: {ADAPTER_NAME}')
    print(f'GPUs used: {USE_GPUS}')

    # 0. Download model to cache first (for parallel loading)
    print('\n0. Downloading model to cache...')
    try:
        _ = SentenceTransformer(ADAPTER_NAME, device='cpu')
        print('   - Model cached successfully')
    except Exception as e:
        print(f'   - Error caching model (continuing anyway): {e}')

    # 1. Fetch news from MongoDB
    print('\n1. Fetching news from MongoDB...')
    news_documents = fetch_news_from_mongodb(date_to_process)

    if len(news_documents) == 0:
        print(f'No news found for date ({date_to_process}).')
        return

    print(f'   - Total news count: {len(news_documents):,}')
    print(f'   - News per GPU: ~{len(news_documents) // len(USE_GPUS):,}')

    # 2. Split news by number of GPUs
    news_batches = split_list(news_documents, len(USE_GPUS))

    # 3. Parallel processing with multiprocessing
    print(f'\n2. Generating embeddings with multi-GPU...')

    ctx = get_context('spawn')
    manager = Manager()
    result_list = manager.list()

    processes = []
    # Create all processes first
    for i, gpu_id in enumerate(USE_GPUS):
        p = ctx.Process(
            target=process_news_batch,
            args=(gpu_id, news_batches[i], date_to_process, result_list)
        )
        processes.append(p)
        print(f'   - GPU {gpu_id} ready ({len(news_batches[i]):,} news)')

    # Start all processes in parallel
    print(f'\n   - Starting all GPUs in parallel...')
    for p in processes:
        p.start()
    print(f'   - All {len(USE_GPUS)} GPUs started')

    # Monitor progress
    total_news = len(news_documents)
    start_time = time.time()

    while any(p.is_alive() for p in processes):
        completed = sum(result_list)
        elapsed = time.time() - start_time
        rate = completed / elapsed if elapsed > 0 else 0
        pct = (completed / total_news * 100) if total_news else 0

        print(f'\r   Progress: {completed:,}/{total_news:,} ({pct:.1f}%) | Speed: {rate:.1f} news/s | GPUs done: {len(result_list)}/{len(USE_GPUS)}', end='', flush=True)
        time.sleep(2)

    # Wait for all processes to finish
    for p in processes:
        p.join()

    print(f'\n   - All GPU tasks completed')

    # 4. Print results
    elapsed_total = time.time() - start_time
    total_processed = sum(result_list)

    print('\n' + '=' * 80)
    print('Embedding Generation Complete!')
    print('=' * 80)
    print(f'Date: {date_to_process}')
    print(f'Processed news: {total_processed:,} / {total_news:,}')
    print(f'Elapsed time: {elapsed_total:.1f}s')
    print(f'Average speed: {total_processed / elapsed_total:.1f} news/s' if elapsed_total > 0 else 'Average speed: N/A')
    print(f'Output directory: {OUTPUT_BASE_DIR / date_to_process}/')


if __name__ == '__main__':
    torch.set_num_threads(1)
    try:
        torch.multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
