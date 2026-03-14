"""
RAG 全流程（ES 分支，含 rerank）：读取 06_ES 重排序结果 → 取 PDF 页内容 → 调 DeepSeek 生成答案。
依赖：先运行 RAG101_06_ES_rerank.py 生成 submit_fusion_bge+bm25_ES_rerank_retrieval.json。
"""
import json
import pdfplumber
import requests


DEEPSEEK_API_KEY = "********************"   #这里使用的是deepseek作为agent接入,可以按需自己替换


def ask_deepseek(content: str) -> str:
    """
    调用 DeepSeek 大模型，返回回答文本。
    """
    url = "https://api.deepseek.com/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
    }
    data = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "user", "content": content}
        ],
    }

    response = requests.post(url, headers=headers, json=data, timeout=30)
    print("【大模型返回】")
    print(response)
    resp_json = response.json()
    return resp_json["choices"][0]["message"]["content"]


# 全流程 = ES 多路召回 + 重排序(06_ES) + 问答。直接读取 06_ES 的 rerank 结果。
with open("submit_fusion_bge+bm25_ES_rerank_retrieval.json", "r", encoding="utf-8") as f:
    fused = json.load(f)

with open("questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

pdf = pdfplumber.open("汽车知识手册.pdf")
pdf_content_dict = {}
for page_idx in range(len(pdf.pages)):
    pdf_content_dict["page_" + str(page_idx + 1)] = pdf.pages[page_idx].extract_text()


fusion_result = []
for item in fused:
    question = item["question"]
    reference = item["reference"]  # 可能是 page_N 或 page_page_N（ES BGE segment）

    # 统一用最后一段作为页码，兼容 page_23 与 page_page_23
    reference_page_num = int(reference.split("_")[-1])
    reference_key = "page_" + str(reference_page_num)
    reference_text = pdf_content_dict[reference_key].replace("\n", " ")
    reference_content = (
        reference_text + "\t" + "上述内容在第" + str(reference_page_num) + "页"
    )

    print("【用户提问】\n" + question)
    print("【参考资料】\n" + pdf_content_dict[reference_key])

    prompt = """你是一个汽车专家，你擅长编写和回答汽车相关的用户提问，帮我结合给定的资料，回答下面的问题。
如果问题无法从资料中获得，或无法从资料中进行回答，请只输出：[[UNANSWERABLE]]，不要输出其它内容。
如果问题可以从资料中获得，则不要输出 [[UNANSWERABLE]]，而是用中文逐步回答问题。

资料：{0}


问题：{1}
""".format(
        reference_content, question
    )

    max_error = 0
    while True:
        if max_error > 5:
            answer = "结合给定的资料，无法回答问题。"
            break
        try:
            answer = ask_deepseek(prompt)
            if answer:
                break
        except Exception:
            max_error += 1
            continue

    if answer.strip() == "[[UNANSWERABLE]]":
        answer = "结合给定的资料，无法回答问题。"

    item["answer"] = answer
    print("【模型回答】\n" + item["answer"])
    print("\n\n\n")

    fusion_result.append(item)


# 输出 ES 分支的问答结果
with open(
    "submit_fusion_bge+bm25_ES_rerank_retrieval_deepseek.json", "w", encoding="utf8"
) as up:
    json.dump(fusion_result, up, ensure_ascii=False, indent=4)
