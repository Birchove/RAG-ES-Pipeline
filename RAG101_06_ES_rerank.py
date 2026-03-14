"""
ES 流程下的多路召回 + 重排序：读取 ES 版 BGE segment Top10 与 BM25 Top10 → 融合 → rerank → 输出。
供 09_ES 读取，用于对比「使用 ES」与「不使用 ES」的效果。

依赖：
- submit_bge_sgement_retrieval_ES_top10.json（需先有脚本从 ES BGE 索引检索并生成）
- submit_bm25_ES_retrieval_top10.json（由 RAG101_03_pro_BM25_ES.py 生成）
"""
import json
import os
import pdfplumber
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 读取 PDF 页内容，供 reranker 构造 (question, page_content) 对
with open("questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)
pdf = pdfplumber.open("汽车知识手册.pdf")
pdf_content = []
for page_idx in range(len(pdf.pages)):
    pdf_content.append({
        "page": "page_" + str(page_idx + 1),
        "content": pdf.pages[page_idx].extract_text(),
    })

RERANK_MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/BAAI/bge-reranker-base"))
tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL_DIR, local_files_only=True)
rerank_model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL_DIR, local_files_only=True)
rerank_model.eval()

# 读取 ES 两路检索结果
with open("submit_bge_sgement_retrieval_ES_top10.json", "r", encoding="utf-8") as f:
    bge = json.load(f)
with open("submit_bm25_ES_retrieval_top10.json", "r", encoding="utf-8") as f:
    bm25 = json.load(f)

fusion_result = []
k = 60
for q1, q2 in zip(bge, bm25):
    print(len(fusion_result), len(bge))

    # 多路融合：与 06 相同
    fusion_score = {}
    for idx, q in enumerate(q1["reference"]):
        if q not in fusion_score:
            fusion_score[q] = 1 / (idx + k)
        else:
            fusion_score[q] += 1 / (idx + k)
    for idx, q in enumerate(q2["reference"]):
        if q not in fusion_score:
            fusion_score[q] = 1 / (idx + k)
        else:
            fusion_score[q] += 1 / (idx + k)

    sorted_dict = sorted(fusion_score.items(), key=lambda item: item[1], reverse=True)

    # 取融合 Top3，构造 (question, page_content) 对送 reranker
    # reference 可能是 page_N 或 page_page_N（ES BGE segment），统一用最后一段作为页码
    pairs = []
    for sorted_result in sorted_dict[:3]:
        page_num = int(sorted_result[0].split("_")[-1])
        page_index = page_num - 1
        pairs.append([q1["question"], pdf_content[page_index]["content"]])

    inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)
    with torch.no_grad():
        inputs = {key: inputs[key] for key in inputs.keys()}
        scores = rerank_model(**inputs, return_dict=True).logits.view(-1,).float()

    best_idx = scores.cpu().numpy().argmax()
    sorted_result = sorted_dict[best_idx]
    q1["reference"] = sorted_result[0]
    fusion_result.append(q1)

with open("submit_fusion_bge+bm25_ES_rerank_retrieval.json", "w", encoding="utf8") as up:
    json.dump(fusion_result, up, ensure_ascii=False, indent=4)
