# 🚀 AI Document Intelligence System

A powerful, multilingual document analysis system with beautiful UI, supporting **Arabic & English** PDFs, web articles, and Google Drive links. Built with React, Flask, and state-of-the-art AI models.

## ✨ Key Features

### 🌍 **Multilingual Support**
- Full Arabic and English support
- Automatic language detection
- RTL (Right-to-Left) interface for Arabic
- Bilingual embeddings for accurate semantic search

### 📚 **Multi-Document Analysis**
- Upload multiple PDFs simultaneously
- Query across ALL documents at once
- Intelligent source attribution
- Chunk-based retrieval for precise answers

### 🔗 **Web & Cloud Integration**
- **Google Drive PDF support** - Paste Google Drive links directly
- **Web article extraction** - Analyze online articles
- **Direct PDF URLs** - Process PDFs from any URL
- Smart content extraction with BeautifulSoup

### 🎨 **Beautiful Modern UI**
- Animated gradient backgrounds
- Smooth transitions and micro-interactions
- Responsive design (mobile-friendly)
- Dark theme optimized for readability
- Language toggle (EN/AR)

### 🧠 **Advanced AI Features**
- **RAG (Retrieval-Augmented Generation)** architecture
- **Semantic search** with multilingual embeddings
- **Context-aware answers** (300-400 words)
- **Source tracking** - Know which document answered your question
- **GPU acceleration** for faster inference

## 🏗️ Architecture

```
┌─────────────────┐
│   React Frontend │  Beautiful UI with real-time updates
└────────┬─────────┘
         │ REST API
┌────────▼─────────┐
│  Flask Backend   │  Document processing & AI inference
├──────────────────┤
│  • PDF Loader    │  Extract text from PDFs
│  • URL Fetcher   │  Scrape web content
│  • Text Splitter │  Chunk documents
│  • Vector Store  │  FAISS indexing
│  • LLM Engine    │  Qwen2.5 model
└──────────────────┘
```

## 📋 Requirements

- **Python**: 3.8+
- **RAM**: 8GB+ (16GB recommended)
- **GPU**: CUDA-capable GPU recommended (works on CPU too)
- **Disk**: 10GB+ free space
- **Browser**: Modern browser (Chrome, Firefox, Safari, Edge)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements_new.txt
```

### 2. Start the Backend Server

```bash
python backend.py
```

You should see:
```
🚀 AI Document Intelligence Server Starting...
📚 Model: Qwen/Qwen2.5-3B-Instruct
🔤 Embedding: paraphrase-multilingual-MiniLM-L12-v2
💻 Device: CUDA
🌍 Languages: Arabic & English
```

The server will run on `http://localhost:5000`

### 3. Open the Frontend

Open `app_with_backend.html` in your browser:

```bash
# On Linux/Mac:
open app_with_backend.html

# On Windows:
start app_with_backend.html

# Or manually navigate to the file in your browser
```

### 4. Start Using!

1. **Upload PDFs**: Drag & drop or click to browse
2. **Add URLs**: Paste Google Drive links, articles, or PDF URLs
3. **Ask Questions**: Query in Arabic or English
4. **Get Answers**: Receive detailed, source-attributed responses

## 📖 Usage Examples

### Example 1: Arabic Research Paper
```
1. Upload: محاضرة_الذكاء_الاصطناعي.pdf
2. Ask: "ما هي التطبيقات الرئيسية للتعلم العميق؟"
3. Get: Detailed Arabic answer with sources
```

### Example 2: Multiple English PDFs
```
1. Upload: research_paper_1.pdf, research_paper_2.pdf
2. Ask: "Compare the methodologies used in both papers"
3. Get: Comparative analysis across both documents
```

### Example 3: Google Drive Link
```
1. Paste: https://drive.google.com/file/d/1ABC.../view
2. Ask: "Summarize the main findings"
3. Get: Comprehensive summary
```

### Example 4: Web Article
```
1. Paste: https://example.com/article-about-ai
2. Ask: "What are the key points discussed?"
3. Get: Extracted insights from the article
```

## 🔧 API Endpoints

### Health Check
```bash
GET http://localhost:5000/health
```

### Upload PDF
```bash
POST http://localhost:5000/upload
Content-Type: multipart/form-data
Body: file=<pdf_file>
```

### Add URL
```bash
POST http://localhost:5000/add-url
Content-Type: application/json
Body: {"url": "https://..."}
```

### Ask Question
```bash
POST http://localhost:5000/ask
Content-Type: application/json
Body: {"query": "Your question here"}
```

### Clear All Documents
```bash
POST http://localhost:5000/clear
```

### List Documents
```bash
GET http://localhost:5000/list
```

## ⚙️ Configuration

Edit `backend.py` to customize:

```python
class Config:
    MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"  # Change model
    EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    CHUNK_SIZE = 1000  # Adjust chunk size
    CHUNK_OVERLAP = 200  # Adjust overlap
    MAX_CONTEXT_CHUNKS = 5  # Number of chunks to retrieve
    MAX_NEW_TOKENS = 500  # Answer length
```

## 🎯 Model Options

### Language Models (LLM)
- **Qwen/Qwen2.5-3B-Instruct** (default) - Best balance
- **Qwen/Qwen2.5-7B-Instruct** - Better quality, needs more RAM
- **microsoft/Phi-3-mini-4k-instruct** - Alternative multilingual model

### Embedding Models
- **paraphrase-multilingual-MiniLM-L12-v2** (default) - Best for Arabic/English
- **sentence-transformers/all-MiniLM-L6-v2** - Faster, English-focused
- **intfloat/multilingual-e5-large** - Highest quality, slower

## 🐛 Troubleshooting

### CUDA Out of Memory
```python
# In backend.py, change:
torch_dtype=torch.float32  # Instead of float16
# Or use CPU:
device_map=None
```

### Slow Performance
- **Use GPU**: Install CUDA and PyTorch with GPU support
- **Reduce chunk size**: Lower `CHUNK_SIZE` in config
- **Use smaller model**: Switch to 1B or 3B models

### Google Drive Access Issues
- Make sure the file is **publicly accessible** or **anyone with the link can view**
- The link format should be: `/file/d/FILE_ID/view`

### Arabic Text Issues
- Ensure your terminal/console supports UTF-8
- Check that fonts support Arabic characters
- Verify PDF contains actual text (not scanned images)

## 📊 Performance

| Task | Time (GPU) | Time (CPU) |
|------|-----------|-----------|
| Upload 1 PDF (10 pages) | ~5s | ~15s |
| Add URL | ~8s | ~20s |
| Answer question | ~3s | ~10s |
| Process 5 PDFs | ~25s | ~75s |

*Tested on RTX 3060 (GPU) and Intel i7 (CPU)*

## 🔒 Security Notes

- **Local Processing**: All data processed locally (no cloud)
- **No Data Storage**: Documents cleared when server restarts
- **CORS Enabled**: Modify `CORS(app)` for production
- **URL Validation**: Only fetches from provided URLs

## 🛣️ Roadmap

- [ ] Image support in PDFs (OCR)
- [ ] Excel/Word document support
- [ ] Chat history persistence
- [ ] Export conversation to PDF
- [ ] Multi-user support
- [ ] Fine-tuned Arabic models
- [ ] Mobile app

## 📝 License

MIT License - feel free to use for any purpose!

## 🙏 Acknowledgments

- **Qwen Team** - For excellent multilingual models
- **LangChain** - Document processing framework
- **FAISS** - Vector similarity search
- **Sentence Transformers** - Multilingual embeddings
- **Flask** - Backend framework
- **React** - Frontend library

## 💡 Tips

1. **Better Answers**: Upload relevant documents only
2. **Faster Processing**: Use smaller PDFs or split large ones
3. **Arabic Questions**: Type in Arabic for better Arabic responses
4. **Multiple Sources**: Upload related documents for comprehensive answers
5. **URL Formats**: Use direct links, avoid shortened URLs

## 📧 Support

For issues or questions:
1. Check Troubleshooting section
2. Review error messages in browser console
3. Check backend logs in terminal

---

**Happy Document Analysis! 📚✨**
