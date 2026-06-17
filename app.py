"""
最终项目：RAG知识库问答系统（完整版）
这是你的简历项目，可以放到GitHub上

运行方式：
1. 安装依赖：pip install -r requirements.txt
2. 运行：streamlit run app.py
"""

import os

# 设置HuggingFace国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# ============================================
# 页面配置
# ============================================

st.set_page_config(
    page_title="知识库问答系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# 自定义样式
# ============================================

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton > button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# 初始化Session State
# ============================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "embeddings" not in st.session_state:
    st.session_state.embeddings = None

if "llm" not in st.session_state:
    st.session_state.llm = None

# ============================================
# 初始化模型
# ============================================

@st.cache_resource
def init_embeddings():
    """初始化Embedding模型"""
    return HuggingFaceEmbeddings(
        model_name="shibing624/text2vec-base-chinese",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

def init_llm(api_key):
    """初始化LLM"""
    return ChatOpenAI(
        model="glm-4-flash",
        temperature=0.7,
        api_key=api_key,
        base_url="https://open.bigmodel.cn/api/paas/v4"
    )

# ============================================
# 文档处理函数
# ============================================

def process_document(text, embeddings):
    """处理文档"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", "，", " "]
    )

    chunks = text_splitter.split_text(text)

    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        collection_name="knowledge_base"
    )

    return vectorstore, len(chunks)

def query_knowledge_base(question, vectorstore, llm, chat_history):
    """查询知识库"""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个专业的知识库问答助手。

规则：
1. 根据提供的上下文回答问题
2. 如果上下文中没有相关信息，请说"根据现有知识库，我没有找到相关信息"
3. 用简洁清晰的中文回答
4. 必要时引用原文

上下文：
{context}"""),
        MessagesPlaceholder(variable_name="history"),
        ("user", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "context": context,
        "history": chat_history,
        "question": question
    })

    return result, docs

# ============================================
# 侧边栏
# ============================================

with st.sidebar:
    st.markdown("## ⚙️ 配置")

    # API密钥
    api_key = st.text_input(
        "智谱AI API密钥",
        value="346df84280294456811aa0b729a77962.V7Bu1PbhV7wbdxpT",
        type="password",
        help="访问 open.bigmodel.cn 获取密钥"
    )

    # 初始化模型
    if api_key:
        st.session_state.llm = init_llm(api_key)
        st.session_state.embeddings = init_embeddings()
        st.success("✅ 模型就绪")

    st.markdown("---")

    # 文件上传
    st.markdown("## 📄 上传文档")
    uploaded_file = st.file_uploader(
        "选择文件",
        type=["txt", "md"],
        help="支持TXT和Markdown格式"
    )

    if uploaded_file and st.session_state.embeddings:
        with st.spinner("正在处理..."):
            text = uploaded_file.read().decode("utf-8")
            st.session_state.vectorstore, chunk_count = process_document(
                text,
                st.session_state.embeddings
            )
        st.success(f"✅ 加载完成！共{chunk_count}个片段")

    st.markdown("---")

    # 操作按钮
    st.markdown("## 🔧 操作")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ 清空对话"):
            st.session_state.messages = []
            st.experimental_rerun()
    with col2:
        if st.button("🗑️ 清空知识库"):
            if st.session_state.vectorstore:
                st.session_state.vectorstore.delete_collection()
            st.session_state.vectorstore = None
            st.session_state.messages = []
            st.experimental_rerun()

    st.markdown("---")

    # 统计信息
    st.markdown("## 📊 统计")
    if st.session_state.vectorstore:
        collection = st.session_state.vectorstore._collection
        st.metric("文档片段数", collection.count())
    else:
        st.info("未加载文档")

    st.markdown("---")

    # 使用说明
    st.markdown("## 📖 使用说明")
    st.markdown("""
    1. 输入API密钥
    2. 上传TXT/MD文件
    3. 输入问题提问
    """)

# ============================================
# 主界面
# ============================================

st.markdown('<p class="main-header">📚 知识库问答系统</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">上传文档，基于文档内容智能问答</p>', unsafe_allow_html=True)

# 提示信息
if not st.session_state.vectorstore:
    st.info("👈 请先在左侧上传文档")

# 显示对话历史
for message in st.session_state.messages:
    with st.container():
        if message["role"] == "user":
            st.markdown(f"**🧑 你：** {message['content']}")
        else:
            st.markdown(f"**🤖 AI：** {message['content']}")
        st.markdown("---")

# 用户输入
user_input = st.text_input("请输入您的问题：", key="question_input", placeholder="例如：什么是列表推导式？")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    send_button = st.button("📤 发送", use_container_width=True)

if send_button and user_input:
    if not st.session_state.vectorstore:
        st.error("请先上传文档")
        st.stop()

    if not st.session_state.llm:
        st.error("请先输入API密钥")
        st.stop()

    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": user_input})

    # 获取回答
    with st.spinner("正在思考..."):
        result, source_docs = query_knowledge_base(
            user_input,
            st.session_state.vectorstore,
            st.session_state.llm,
            st.session_state.messages
        )

    # 添加AI回答
    st.session_state.messages.append({"role": "assistant", "content": result})

    st.experimental_rerun()

# ============================================
# 页脚
# ============================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.9rem;'>
    基于 LangChain + ChromaDB + 智谱GLM-4 构建 | 
    <a href="https://github.com/xxx" target="_blank">GitHub</a>
</div>
""", unsafe_allow_html=True)
