# RAG + Elasticsearch 检索与问答流程

基于 Elasticsearch 的 RAG（检索增强生成）流水线：混合检索（BM25 + BGE 向量）+ 融合重排序 + 大模型问答。

---

## 目录

- [项目简介](#项目简介)
- [流程概览](#流程概览)
- [环境与依赖](#环境与依赖)
- [运行前准备](#运行前准备)
- [脚本说明与运行顺序](#脚本说明与运行顺序)
- [输入输出文件](#输入输出文件)
- [配置说明](#配置说明)
- [许可证与说明](#许可证与说明)

---

## 项目简介

本项目实现了一套 **RAG + Elasticsearch** 的完整流程，将检索阶段的数据与计算放在 Elasticsearch 中完成，从而：

- **减轻本地内存占用**：文档与向量存储在 ES，进程只做请求与融合。
- **支持规模扩展**：索引可分片、集群扩容，便于知识库增长。
- **建库一次、多次复用**：索引常驻，可反复检索、调参而不重复建库。

流程采用 **混合检索**：稀疏检索（BM25）与稠密检索（BGE 向量）并行，再对两路结果做融合与重排序（Rerank），最后用大模型（DeepSeek）基于检索到的页面内容生成答案。

---

## 流程概览

```
                    ┌─────────────────────────────────────┐
                    │  questions.json + 汽车知识手册.pdf   │
                    └─────────────────┬───────────────────┘
                                      │
         ┌────────────────────────────┼────────────────────────────┐
         ▼                                                            ▼
┌─────────────────────┐                                ┌─────────────────────────┐
│ 03_pro_BM25_ES      │                                │ 05_pro_ES_BERT_chunking │
│ 按页写入 ES + BM25   │                                │ 按 chunk 写入 ES + BGE   │
│ 检索 Top10          │                                │ 向量检索 Top10           │
└──────────┬──────────┘                                └────────────┬────────────┘
           │                                                         │
           │  submit_bm25_ES_retrieval_top10.json                    │  submit_bge_sgement_retrieval_ES_top10.json
           └────────────────────────────┬────────────────────────────┘
                                        ▼
                        ┌───────────────────────────────┐
                        │ 06_ES_rerank                  │
                        │ 两路融合 (RR) + Rerank 取 1 页 │
                        └───────────────┬───────────────┘
                                        │ submit_fusion_bge+bm25_ES_rerank_retrieval.json
                                        ▼
                        ┌───────────────────────────────┐
                        │ 09_ES_RAG全流程                │
                        │ 按页取 PDF 内容 + DeepSeek 问答 │
                        └───────────────┬───────────────┘
                                        │ submit_fusion_bge+bm25_ES_rerank_retrieval_deepseek.json
                                        ▼
                                   最终问答结果
```

---

## 环境与依赖

- **Python**：建议 3.8+
- **Elasticsearch**：需本地或远程运行（默认 `http://127.0.0.1:9200`）
- **模型**（本地）：
  - BGE 向量模型：`../models/BAAI/bge-small-zh-v1.5/`（05 建索引与检索）
  - BGE Reranker：`../models/BAAI/bge-reranker-base`（06 重排序）

安装 Python 依赖：

```bash
pip install -r requirements.txt
```

---

## 运行前准备

1. **启动 Elasticsearch**  
   确保 ES 已启动并可访问（脚本内默认 `http://127.0.0.1:9200`，可在各脚本内修改 `ELASTICSEARCH_URL`）。

2. **准备知识库 PDF**  
   将 **`汽车知识手册.pdf`** 放在项目根目录（与各脚本同级）。脚本会按页读取并写入 ES 或用于 rerank/问答。

3. **准备问题列表**  
   项目已包含 **`questions.json`**（每项含 `question`、`answer`、`reference` 等字段）。若需自建，请保持相同结构。

4. **准备模型路径**  
   若模型不在 `../models/BAAI/` 下，请在 `RAG101_05_pro_ES_BERT_chunking.py` 与 `RAG101_06_ES_rerank.py` 中修改模型路径。

---

## 脚本说明与运行顺序

| 顺序 | 脚本 | 作用 |
|------|------|------|
| 1 | `RAG101_03_pro_BM25_ES.py` | 按页读取 PDF，写入 ES 索引 `car_manual_pages_bm25`，用 BM25 对每个问题检索，输出 Top1/Top10 JSON。 |
| 2 | `RAG101_05_pro_ES_BERT_chunking.py` | 按页按固定长度切 chunk，用 BGE 编码后写入 ES 索引 `car_manual_chunks_bge`，再对每个问题做 KNN 检索，输出 Top1/Top10 JSON。 |
| 3 | `RAG101_06_ES_rerank.py` | 读取上述两路 Top10 JSON，做融合（RR 式打分）并取 Top3 送 BGE Reranker，得到每题 1 页，输出融合+rerank 结果 JSON。 |
| 4 | `RAG101_09_ES_RAG全流程.py` | 读取 06 的输出与 PDF，按页取内容构造 prompt，调用 DeepSeek 生成答案，输出带答案的 JSON。 |

**推荐执行顺序**（在项目根目录下）：

```bash
python RAG101_03_pro_BM25_ES.py
python RAG101_05_pro_ES_BERT_chunking.py
python RAG101_06_ES_rerank.py
python RAG101_09_ES_RAG全流程.py
```

---

## 输入输出文件

| 类型 | 文件名 | 说明 |
|------|--------|------|
| 输入 | `questions.json` | 问题列表，每项含 `question` 等字段。 |
| 输入 | `汽车知识手册.pdf` | 知识库 PDF，需自行放置于项目根目录。 |
| 输出 | `submit_bm25_ES_retrieval_top1.json` / `submit_bm25_ES_retrieval_top10.json` | 03 产出的 BM25 检索结果。 |
| 输出 | `submit_bge_sgement_retrieval_ES_top1.json` / `submit_bge_sgement_retrieval_ES_top10.json` | 05 产出的 BGE 检索结果。 |
| 输出 | `submit_fusion_bge+bm25_ES_rerank_retrieval.json` | 06 产出的融合+rerank 结果（每题 1 页）。 |
| 输出 | `submit_fusion_bge+bm25_ES_rerank_retrieval_deepseek.json` | 09 产出的最终问答结果。 |

---

## 配置说明

- **ES 地址与认证**：在各脚本顶部修改 `ELASTICSEARCH_URL`、`AUTH`、`VERIFY_SSL`。
- **索引名**：03 使用 `car_manual_pages_bm25`，05 使用 `car_manual_chunks_bge`，可按需修改 `INDEX_NAME`。
- **DeepSeek API**：09 中需配置 `DEEPSEEK_API_KEY`（脚本内变量），用于调用 DeepSeek 生成答案。

---

## 许可证与说明

本仓库仅包含 **RAG + Elasticsearch** 相关脚本与上述输入输出示例文件，用于学习和复现基于 ES 的 RAG 流程。知识库 PDF 需自行准备并放置；若使用自有数据，请确保符合相关版权与使用规范。
