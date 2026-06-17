# 📚 知识库问答系统

基于 RAG（检索增强生成）技术的智能问答系统，支持上传文档，基于文档内容回答问题。

## ✨ 功能特点

- 📄 支持上传 TXT、Markdown 文档
- 🔍 基于语义检索的智能问答
- 💬 多轮对话，支持上下文记忆
- 🚀 本地 Embedding 模型，无需额外 API 费用
- 🌐 Web 界面，开箱即用

## 🛠️ 技术栈

- **Python 3.9+**
- **LangChain** - AI 应用框架
- **ChromaDB** - 向量数据库
- **智谱GLM-4** - 大语言模型
- **Streamlit** - Web 界面
- **text2vec-base-chinese** - 中文 Embedding 模型

## 📦 安装步骤

```bash
# 1. 克隆仓库
git clone https://github.com/xxx/rag-qa-system.git

# 2. 进入目录
cd rag-qa-system

# 3. 创建虚拟环境（推荐）
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# 4. 安装依赖
pip install -r requirements.txt

# 5. 运行
streamlit run app.py
```

## 📖 使用说明

1. **获取 API 密钥**
   - 访问 [智谱AI](https://open.bigmodel.cn/) 注册账号
   - 在"API密钥"页面创建密钥

2. **启动应用**
   - 运行 `streamlit run app.py`
   - 浏览器自动打开 http://localhost:8501

3. **使用功能**
   - 在左侧输入 API 密钥
   - 上传 TXT 或 Markdown 文件
   - 输入问题进行问答

## 📁 项目结构

```
rag-qa-system/
├── app.py              # 主程序
├── requirements.txt    # 依赖文件
└── README.md          # 说明文档
```

## 🎯 核心原理

### RAG（检索增强生成）

```
用户提问
    ↓
语义检索（从知识库找到相关文档）
    ↓
将文档作为上下文传给大模型
    ↓
大模型基于上下文生成回答
```

### 为什么选择 RAG？

1. **解决幻觉问题** - 基于事实文档回答
2. **支持私有数据** - 企业内部知识库
3. **实时更新** - 文档更新后立即生效
4. **可追溯** - 可以查看参考来源

## 🔧 配置说明

### 环境变量

```bash
# HuggingFace 国内镜像（可选，加速下载）
HF_ENDPOINT=https://hf-mirror.com
```

### 模型说明

- **LLM**: 智谱 GLM-4-Flash（免费额度）
- **Embedding**: shibing624/text2vec-base-chinese（本地运行）

## 📝 更新日志

### v1.0.0 (2024-03-01)
- 初始版本
- 支持 TXT、Markdown 文档
- 实现基础问答功能
- 添加 Web 界面

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 License

MIT License

## 🙏 致谢

- [LangChain](https://github.com/langchain-ai/langchain)
- [ChromaDB](https://github.com/chroma-core/chroma)
- [智谱AI](https://open.bigmodel.cn/)
- [Streamlit](https://streamlit.io/)
