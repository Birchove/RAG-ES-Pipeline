import json
from typing import List, Dict

import pdfplumber
import requests

"""
本文件是 `RAG101_03_RAG检索BM25.py` 的 Elasticsearch 版本：

- 使用 Elasticsearch 存储每一页的文本（page-level 文档）；
- 使用 ES 自带的 BM25 打分，对每个问题做检索；
- 输出与原脚本结构并行的结果文件：
  - `submit_bm25_ES_retrieval_top1.json`
  - `submit_bm25_ES_retrieval_top10.json`

这样后续流程（多路召回/重排序/问答）可以选择使用原生 BM25 结果，
也可以切换到基于 ES 的 BM25 结果。
"""


# ====================== ES 基本配置（按需修改） ======================
ELASTICSEARCH_URL = "http://127.0.0.1:9200"
AUTH = None  # 如果 ES 开启了用户名密码，则改成 ('elastic', 'your_password')
VERIFY_SSL = False  # 仅测试环境可以关闭证书验证
INDEX_NAME = "car_manual_pages_bm25"  # 本脚本使用的索引名称（按页存储）


def es_request(method: str, endpoint: str, data: Dict = None):
    """对 ES 发起 HTTP 请求的简单封装。"""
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


def create_index_if_not_exists():
    """
    创建存放“按页文本”的 ES 索引（如果不存在）。

    标准 BM25 存储结构（每条文档 = PDF 一页）：
    - doc_id: 原始文档 ID（这里固定为 'car_manual'）
    - page:   页码（整数）
    - page_key: 'page_23' 这种字符串形式，方便与原 JSON 对齐
    - content: 该页的全文（用于 BM25 检索）
    """
    resp = es_request("HEAD", INDEX_NAME)
    if resp is not None:
        # HEAD 返回 2xx 时，本封装中 resp 不为 None 说明索引已存在
        print(f"[ES] index '{INDEX_NAME}' already exists, skip creating.")
        return

    mapping = {
        "mappings": {
            "properties": {
                "doc_id": {"type": "keyword"},
                "page": {"type": "integer"},
                "page_key": {"type": "keyword"},
                # 可根据需要配置中文分词器（这里先用默认 analyzer）
                "content": {"type": "text"},
            }
        }
    }
    print(f"[ES] creating index '{INDEX_NAME}' ...")
    es_request("PUT", INDEX_NAME, mapping)


def index_pages_to_es(pages: List[Dict[str, str]]) -> None:
    """
    将每一页的文本写入 ES。

    pages: [{'page': 1, 'page_key': 'page_1', 'content': '...'}, ...]
    """
    for i, page in enumerate(pages):
        doc = {
            "doc_id": "car_manual",
            "page": page["page"],
            "page_key": page["page_key"],
            "content": page["content"],
        }
        endpoint = f"{INDEX_NAME}/_doc/{i}"
        es_request("PUT", endpoint, doc)
    print(f"[ES] indexed {len(pages)} pages into '{INDEX_NAME}'.")


def es_bm25_search(question: str, top_k: int = 10) -> List[Dict]:
    """
    使用 ES 的 BM25（match 查询）对单个问题做检索。

    返回 hits 列表，每个元素包含 _source.page_key 和 _score。
    """
    body = {
        "query": {
            "match": {
                "content": question  # 直接用中文问题文本，ES 内部会分词 + BM25
            }
        },
        "_source": ["page_key", "page"],
        "size": top_k,
    }
    resp = es_request("POST", f"{INDEX_NAME}/_search", body)
    if not resp or "hits" not in resp:
        return []
    return resp["hits"]["hits"]


if __name__ == "__main__":
    # ===== 1. 读取 questions.json 和 PDF，每页做成一条候选文档 =====
    with open("questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)

    pdf = pdfplumber.open("汽车知识手册.pdf")
    pages: List[Dict[str, str]] = []
    for page_idx in range(len(pdf.pages)):
        page_num = page_idx + 1
        text = pdf.pages[page_idx].extract_text()
        if not text:
            continue
        pages.append(
            {
                "page": page_num,
                "page_key": f"page_{page_num}",
                "content": text,
            }
        )

    # ===== 2. 写入 ES（按页） =====
    create_index_if_not_exists()
    index_pages_to_es(pages)

    # ===== 3. 针对每个问题，从 ES 用 BM25 检索 Top1 / Top10，并写出 JSON 结果 =====

    # Top1
    for q_idx, q in enumerate(questions):
        question_text = q["question"]
        hits = es_bm25_search(question_text, top_k=10)
        if not hits:
            # 如果 ES 检索失败，保底指定 page_1
            questions[q_idx]["reference"] = "page_1"
            continue
        # hits 已按 _score 从高到低排序
        top_page_key = hits[0]["_source"]["page_key"]
        questions[q_idx]["reference"] = top_page_key

    with open(
        "submit_bm25_ES_retrieval_top1.json", "w", encoding="utf8"
    ) as up:
        json.dump(questions, up, ensure_ascii=False, indent=4)

    # Top10
    for q_idx, q in enumerate(questions):
        question_text = q["question"]
        hits = es_bm25_search(question_text, top_k=10)
        if not hits:
            questions[q_idx]["reference"] = ["page_1"]
            continue
        page_keys = [h["_source"]["page_key"] for h in hits]
        questions[q_idx]["reference"] = page_keys

    with open(
        "submit_bm25_ES_retrieval_top10.json", "w", encoding="utf8"
    ) as up:
        json.dump(questions, up, ensure_ascii=False, indent=4)
