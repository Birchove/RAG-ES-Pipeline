import json
from typing import Dict, List

import pdfplumber
import requests
from sentence_transformers import SentenceTransformer
import numpy as np


"""
本文件是在 `RAG101_05_RAG检索BERT_Segment.py` 基础上，
改造成"标准 ES 存储格式"的版本。

核心目标：
- 对 PDF 中的每个 chunk 生成一条 ES 文档，写入向量索引（http://127.0.0.1:9200/car_manual_chunks_bge）；
- 索引完成后，用 questions.json 对 ES 做向量检索，并写出 JSON，方便 06_ES / 09_ES 等后续使用。

输出 JSON：
- submit_bge_sgement_retrieval_ES_top1.json
- submit_bge_sgement_retrieval_ES_top10.json

注意：运行前请确保本机 ES 已启动且地址配置正确。
"""


# ====================== ES 基本配置（按需修改） ======================
ELASTICSEARCH_URL = "http://127.0.0.1:9200"
AUTH = None  # 如果 ES 开启了用户名密码，则改成 ('elastic', 'your_password')
VERIFY_SSL = False  # 仅测试环境可以关闭证书验证
INDEX_NAME = "car_manual_chunks_bge"  # 当前脚本使用的索引名称


def es_request(method: str, endpoint: str, data: Dict | None = None):
    """对 ES 发起 HTTP 请求的简单封装，方便后面使用。"""
    url = f"{ELASTICSEARCH_URL}/{endpoint}"
    headers = {"Content-Type": "application/json"}
    try:
        resp = requests.request(
            method, url, headers=headers, json=data, auth=AUTH, verify=VERIFY_SSL
        )
        resp.raise_for_status()
        if resp.text:
            return resp.json()
        return {}
    except requests.exceptions.RequestException as err:
        print(f"[ES ERROR] {err}")
        if hasattr(err, "response") and err.response is not None:
            print(f"[ES ERROR BODY] {err.response.text}")
        return None


def create_index_if_not_exists(dim: int):
    """
    创建 ES 索引（如果不存在）。
    - content: 文本字段，可配中文分词器（此处使用默认 text）
    - page: 页码标识（例如 'page_23'）
    - embedding: BGE 向量，使用 dense_vector 存储
    """
    # 判断索引是否已经存在
    resp = es_request("HEAD", INDEX_NAME)
    if resp is not None:
        # HEAD 返回 2xx 时，本封装中 resp 不为 None 说明索引已存在
        print(f"[ES] index '{INDEX_NAME}' already exists, skip creating.")
        return

    mapping = {
        "mappings": {
            "properties": {
                "page": {"type": "keyword"},
                "content": {"type": "text"},
                "embedding": {
                    "type": "dense_vector",
                    "dims": dim,
                    "index": True,
                    "similarity": "cosine",
                },
            }
        }
    }
    print(f"[ES] creating index '{INDEX_NAME}' ...")
    es_request("PUT", INDEX_NAME, mapping)


def index_chunks_to_es(
    chunks: List[Dict[str, str | int]], embeddings: np.ndarray
) -> None:
    """
    将切分后的 chunk 及其对应的向量写入 ES。

    标准存储格式：
    - 一条 ES 文档对应一个 chunk；
    - 字段示例：
        {
          "doc_id":  "car_manual",      # 原始文档 ID，可按需修改
          "page":    23,                # 页码（整数）
          "chunk_id": "23_5",           # 该页的第几个 chunk
          "content": "...",             # chunk 文本
          "embedding": [ ... ]          # BGE 向量
        }

    chunks: [{'doc_id': 'car_manual', 'page': 23, 'chunk_id': '23_5', 'content': '...'}, ...]
    embeddings: shape = (num_chunks, dim)
    """
    assert len(chunks) == embeddings.shape[0]
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        doc = {
            "doc_id": chunk["doc_id"],
            "page": chunk["page"],
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
            "embedding": emb.tolist(),
        }
        # 使用 i 作为文档 id，便于调试（生产中可用更稳定的 id）
        endpoint = f"{INDEX_NAME}/_doc/{i}"
        es_request("PUT", endpoint, doc)
    print(f"[ES] indexed {len(chunks)} chunks into '{INDEX_NAME}'.")


def split_text_fixed_size(text: str, chunk_size: int) -> List[str]:
    """按固定长度对文本做简单切分，保持与原 BERT_Segment 逻辑一致。"""
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def remove_duplicates(input_list: List[str]) -> List[str]:
    """保持顺序的去重，用于 Top10 页码去重。"""
    seen = set()
    result = []
    for item in input_list:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def es_knn_search(query_vector: np.ndarray, k: int = 100) -> List[Dict]:
    """在 ES 中基于 embedding 字段做 knn 检索，返回 hits（含 _source.page）。"""
    body = {
        "knn": {
            "field": "embedding",
            "query_vector": query_vector.tolist(),
            "k": k,
            "num_candidates": k,
        },
        "_source": ["page"],
    }
    resp = es_request("POST", f"{INDEX_NAME}/_search", body)
    if not resp or "hits" not in resp:
        return []
    return resp["hits"]["hits"]


if __name__ == "__main__":
    # ===== 1. 读取 PDF，并做 chunking（按页 + 固定长度） =====
    # 这里不再读取 questions.json，因为本脚本专注于「建库入 ES」。
    pdf = pdfplumber.open("汽车知识手册.pdf")
    pdf_chunks: List[Dict[str, str | int]] = []

    DOC_ID = "car_manual"  # 简单起一个文档ID，实际场景可从文件名等生成

    for page_idx in range(len(pdf.pages)):
        page_num = page_idx + 1
        text = pdf.pages[page_idx].extract_text()
        if not text:
            continue

        # 对每一页做简单的固定长度切分，每个分片成为一个 chunk
        chunk_texts = split_text_fixed_size(text, 200)  # 这里可以根据需要调整 chunk_size
        for chunk_idx, chunk_text in enumerate(chunk_texts):
            pdf_chunks.append(
                {
                    "doc_id": DOC_ID,
                    "page": page_num,
                    "chunk_id": f"{page_num}_{chunk_idx}",
                    "content": chunk_text,
                }
            )

    # ===== 2. 使用 BGE 计算向量，并把所有 chunk 写入 ES =====
    model = SentenceTransformer("../models/BAAI/bge-small-zh-v1.5/")
    pdf_content_sentences: List[str] = [str(x["content"]) for x in pdf_chunks]

    print("[BGE] encoding PDF chunks ...")
    pdf_embeddings = model.encode(
        pdf_content_sentences, normalize_embeddings=True, show_progress_bar=True
    )

    dim = pdf_embeddings.shape[1]
    create_index_if_not_exists(dim)
    index_chunks_to_es(pdf_chunks, pdf_embeddings)

    # ===== 3. 用 questions 对 ES 做向量检索，写出 Top1 / Top10 JSON，供 06_ES、09_ES 使用 =====
    with open("questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)
    question_sentences: List[str] = [str(x["question"]) for x in questions]
    print("[BGE] encoding questions ...")
    question_embeddings = model.encode(
        question_sentences,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Top1：每问取 ES 检索第一名 chunk 所在页
    for i, q_emb in enumerate(question_embeddings):
        hits = es_knn_search(q_emb, k=50)
        if not hits:
            questions[i]["reference"] = "page_1"
            continue
        page_val = hits[0]["_source"]["page"]
        questions[i]["reference"] = "page_" + str(page_val)

    with open("submit_bge_sgement_retrieval_ES_top1.json", "w", encoding="utf8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=4)

    # Top10：每问取 ES 检索结果按页去重后前 10 页
    for i, q_emb in enumerate(question_embeddings):
        hits = es_knn_search(q_emb, k=100)
        if not hits:
            questions[i]["reference"] = ["page_1"]
            continue
        page_keys = ["page_" + str(h["_source"]["page"]) for h in hits]
        questions[i]["reference"] = remove_duplicates(page_keys)[:10]

    with open("submit_bge_sgement_retrieval_ES_top10.json", "w", encoding="utf8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=4)

    print("[ES] wrote submit_bge_sgement_retrieval_ES_top1.json and submit_bge_sgement_retrieval_ES_top10.json.")
