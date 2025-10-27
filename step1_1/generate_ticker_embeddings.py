#!/usr/bin/env python3
"""
Ticker Embedding Generation Script
- Uses linq-v2 model
- Multi-GPU parallel processing (GPUs 0-15)
- Input: ticker_consolidated_data.json
- Output: ticker_embeddings.json
"""

import json
import gzip
import os
import torch
from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm
from multiprocessing import Process, Manager, get_context
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

# Configuration
ADAPTER_NAME = 'theme-emb/linq-v2'
EMB_MODEL_NAME = 'linq-v2'
ENCODE_BATCH_SIZE = 8
OUTPUT_FILE = 'ticker_embeddings.json'
USE_GPUS = list(range(0, 16))  # Use GPUs 0-15


def process_ticker_batch(gpu_id, ticker_list, ticker_data, result_dict):
    """Process ticker batch on each GPU"""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    try:
        # Load model
        device = 'cuda:0'
        model = SentenceTransformer(ADAPTER_NAME, device=device)

        for ticker in ticker_list:
            dates_data = ticker_data[ticker]

            # Collect all description texts for each ticker
            all_texts = []
            text_metadata = []

            for date, sections in dates_data.items():
                # tickerDescription
                if 'tickerDescription' in sections and sections['tickerDescription']:
                    all_texts.append(sections['tickerDescription'])
                    text_metadata.append({
                        'date': date,
                        'section': 'tickerDescription'
                    })

                # overviewProduct
                if 'overviewProduct' in sections and sections['overviewProduct']:
                    all_texts.append(sections['overviewProduct'])
                    text_metadata.append({
                        'date': date,
                        'section': 'overviewProduct'
                    })

                # strategyMarketOps
                if 'strategyMarketOps' in sections and sections['strategyMarketOps']:
                    all_texts.append(sections['strategyMarketOps'])
                    text_metadata.append({
                        'date': date,
                        'section': 'strategyMarketOps'
                    })

            # Skip if no texts
            if not all_texts:
                continue

            # Embed each text
            embeddings = model.encode(
                all_texts,
                convert_to_numpy=True,
                batch_size=ENCODE_BATCH_SIZE,
                show_progress_bar=False,
                normalize_embeddings=False
            )

            # Average pooling of embeddings
            pooled_embedding = np.mean(embeddings, axis=0)

            # Save result
            result_dict[ticker] = {
                'ticker': ticker,
                'embedding': pooled_embedding.tolist(),
                'embedding_model': EMB_MODEL_NAME,
                'num_texts': len(all_texts),
                'text_metadata': text_metadata,
                'embedding_dim': len(pooled_embedding)
            }
    except Exception as e:
        print(f'GPU {gpu_id} error: {e}')


def split_tickers(tickers, n_gpus):
    """Split ticker list into n_gpus chunks"""
    ticker_list = list(tickers)
    chunk_size = len(ticker_list) // n_gpus
    chunks = []

    for i in range(n_gpus):
        if i == n_gpus - 1:
            chunks.append(ticker_list[i * chunk_size:])
        else:
            chunks.append(ticker_list[i * chunk_size:(i + 1) * chunk_size])

    return chunks


def main():
    print('=' * 80)
    print('Starting Ticker Embedding Generation (Multi-GPU)')
    print('=' * 80)

    # 1. Load ticker_consolidated_data.json.gz
    print('\n1. Loading consolidated data...')
    with gzip.open('ticker_consolidated_data.json.gz', 'rt', encoding='utf-8') as f:
        ticker_data = json.load(f)

    print(f'   - Total tickers: {len(ticker_data)}')
    print(f'   - GPUs used: {USE_GPUS}')
    print(f'   - Tickers per GPU: ~{len(ticker_data) // len(USE_GPUS)}')

    # 2. Split tickers by number of GPUs
    ticker_chunks = split_tickers(ticker_data.keys(), len(USE_GPUS))

    # 3. Parallel processing with multiprocessing
    print(f'\n2. Generating embeddings with multi-GPU...')

    ctx = get_context('spawn')
    manager = Manager()
    result_dict = manager.dict()

    processes = []
    for i, gpu_id in enumerate(USE_GPUS):
        p = ctx.Process(
            target=process_ticker_batch,
            args=(gpu_id, ticker_chunks[i], ticker_data, result_dict)
        )
        p.start()
        processes.append(p)
        print(f'   - GPU {gpu_id} started ({len(ticker_chunks[i])} tickers)')

    # Monitor progress
    total_tickers = len(ticker_data)
    while any(p.is_alive() for p in processes):
        completed = len(result_dict)
        pct = (completed / total_tickers * 100) if total_tickers else 0
        print(f'\r   Progress: {completed}/{total_tickers} ({pct:.1f}%)', end='', flush=True)
        time.sleep(2)

    # Wait for all processes to finish
    for p in processes:
        p.join()

    print(f'\n   - All GPU tasks completed')

    # 4. Merge and save results
    print(f'\n3. Saving results: {OUTPUT_FILE}')
    ticker_embeddings = dict(result_dict)

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(ticker_embeddings, f, ensure_ascii=False, indent=2)

    # 5. Print statistics
    print('\n' + '=' * 80)
    print('Embedding Generation Complete')
    print('=' * 80)
    print(f'Total tickers: {len(ticker_embeddings)}')
    print(f'Embedding dimension: {ticker_embeddings[list(ticker_embeddings.keys())[0]]["embedding_dim"] if ticker_embeddings else "N/A"}')
    print(f'Output file: {OUTPUT_FILE}')

    # Sample output
    if ticker_embeddings:
        sample_ticker = list(ticker_embeddings.keys())[0]
        sample_data = ticker_embeddings[sample_ticker]
        print(f'\nSample ticker: {sample_ticker}')
        print(f'  - Number of texts used: {sample_data["num_texts"]}')
        print(f'  - Embedding dimension: {sample_data["embedding_dim"]}')
        print(f'  - Text metadata (first 3):')
        for meta in sample_data['text_metadata'][:3]:
            print(f'    - {meta["date"]}: {meta["section"]}')
        print(f'  - Embedding vector (first 5 values): {sample_data["embedding"][:5]}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    try:
        torch.multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
