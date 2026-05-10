"""
VNM Legal QA — Streamlit Demo (local inference)
Run: streamlit run app.py
"""

import os, gc, json, time
import torch
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VNM Legal QA",
    page_icon="🚦",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — edit these paths before running locally
# ─────────────────────────────────────────────────────────────────────────────
MODEL_NAME     = "vilm/vinallama-7b-chat"
EMBED_MODEL    = "bkai-foundation-models/vietnamese-bi-encoder"
FAISS_PATH     = "./faiss_index"          # pre-built FAISS index directory
FINETUNED_PATH = "./finetuned_model/last" # fine-tuned adapter directory
HF_TOKEN       = os.environ.get("HF_TOKEN", "")

MAX_SEQ_LENGTH = 4096
TOP_K          = 5
SCORE_THRESHOLD = 0.2

TEMPLATE_RAG = (
    "### Instruction:\n"
    "Bạn là một trợ lý nghiêm ngặt tập trung vào việc trích dẫn cho các nguồn dữ liệu riêng.\n"
    "Hãy tuân thủ các quy tắc sau:\n"
    "1. Chỉ sử dụng ngữ cảnh được cung cấp để trả lời câu hỏi.\n"
    "2. Nếu không có câu trả lời rõ ràng từ ngữ cảnh, hãy nói \"Tôi không biết\".\n"
    "3. Không sử dụng kiến thức bên ngoài, không đoán hoặc tìm kiếm trên mạng.\n"
    "4. Nếu có thể, hãy trích dẫn nguồn mà bạn sử dụng.\n\n"
    "Dựa vào thông tin sau:\n{context}\n\n"
    "Câu hỏi: {question}\n"
    "### Response:\n"
)

TEMPLATE_NO_RAG = (
    "### Instruction:\n"
    "Bạn là trợ lý hỏi đáp chuyên về luật giao thông Việt Nam.\n"
    "Hãy trả lời câu hỏi dựa trên kiến thức của bạn.\n\n"
    "Câu hỏi: {question}\n"
    "### Response:\n"
)

# ─────────────────────────────────────────────────────────────────────────────
# Lazy imports (heavy — only load when first needed)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading embedding model & FAISS index…")
def load_vectorstore():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
    vs = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    return vs


@st.cache_resource(show_spinner="Loading model…")
def load_llm(model_id: str):
    from unsloth import FastLanguageModel
    from transformers import pipeline
    from langchain_community.llms import HuggingFacePipeline

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_id,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
        token=HF_TOKEN or None,
    )
    tokenizer.model_max_length = MAX_SEQ_LENGTH
    model.config.max_position_embeddings = MAX_SEQ_LENGTH
    FastLanguageModel.for_inference(model)

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        max_length=None,
        truncation=True,
        return_full_text=False,
    )
    return HuggingFacePipeline(pipeline=pipe)


def format_docs(docs):
    return "\n\n".join(
        f"[Nguồn: {d.metadata.get('title', '?')}]\n{d.page_content}"
        for d in docs
    )


def build_chain(llm, retriever, use_rag: bool):
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser

    if use_rag:
        prompt = ChatPromptTemplate.from_template(TEMPLATE_RAG)
        return (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm.bind(stop=["Câu hỏi:", "###", "\n\n3.", "\n\n4."])
            | StrOutputParser()
        )
    else:
        prompt = ChatPromptTemplate.from_template(TEMPLATE_NO_RAG)
        return (
            {"question": RunnablePassthrough()}
            | prompt
            | llm.bind(stop=["Câu hỏi:", "###"])
            | StrOutputParser()
        )


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
st.title("🚦 VNM Legal QA — Luật Giao thông")
st.caption("So sánh 4 cấu hình: base/fine-tuned × no-RAG/RAG")

with st.sidebar:
    st.header("⚙️ Cài đặt")
    st.markdown("**Paths** (chỉnh trong `app.py` nếu cần)")
    st.code(f"Base model : {MODEL_NAME}\nFT adapter : {FINETUNED_PATH}\nFAISS      : {FAISS_PATH}")

    st.divider()
    run_configs = st.multiselect(
        "Chọn config để chạy",
        options=["A — Base, no RAG", "B — Base + RAG", "C — Fine-tuned, no RAG", "D — Fine-tuned + RAG"],
        default=["A — Base, no RAG", "B — Base + RAG", "C — Fine-tuned, no RAG", "D — Fine-tuned + RAG"],
    )
    max_new_tokens = st.slider("Max new tokens", 64, 512, 256, step=32)

question = st.text_area("Nhập câu hỏi:", placeholder="VD: Tốc độ tối đa trong khu dân cư là bao nhiêu?", height=100)
submit = st.button("🔍 So sánh", type="primary", disabled=not question.strip())

if submit and question.strip():
    # Load shared resources once
    vs        = load_vectorstore()
    retriever = vs.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": TOP_K, "score_threshold": SCORE_THRESHOLD},
    )

    config_map = {
        "A — Base, no RAG":       (MODEL_NAME,     False),
        "B — Base + RAG":         (MODEL_NAME,     True),
        "C — Fine-tuned, no RAG": (FINETUNED_PATH, False),
        "D — Fine-tuned + RAG":   (FINETUNED_PATH, True),
    }

    cols = st.columns(max(1, len(run_configs)))
    for col, label in zip(cols, run_configs):
        model_id, use_rag = config_map[label]
        with col:
            st.subheader(label)
            with st.spinner(f"Đang chạy {label}…"):
                try:
                    llm   = load_llm(model_id)
                    chain = build_chain(llm, retriever, use_rag)
                    t0    = time.time()
                    ans   = chain.invoke(question).strip()
                    elapsed = time.time() - t0
                    st.success(ans)
                    st.caption(f"⏱ {elapsed:.1f}s")
                except Exception as e:
                    st.error(f"Lỗi: {e}")

    if any("RAG" in c for c in run_configs):
        with st.expander("📚 Xem retrieved docs"):
            try:
                rdocs = retriever.invoke(question)
                if rdocs:
                    for i, d in enumerate(rdocs, 1):
                        st.markdown(f"**[{i}] {d.metadata.get('title','?')}**")
                        st.text(d.page_content[:400] + "…")
                        st.divider()
                else:
                    st.info("Không tìm thấy document nào vượt score threshold.")
            except Exception as e:
                st.error(f"Retriever error: {e}")

elif not submit:
    st.info("Nhập câu hỏi và nhấn **So sánh** để bắt đầu.")
