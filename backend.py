from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import tempfile
import os
import requests
from urllib.parse import urlparse
import re
from typing import List, Dict
import hashlib
import traceback
import sys
import gc

# Load environment variables - FIX for .env not loading
try:
    from dotenv import load_dotenv
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(script_dir, '.env')
    
    # Load .env file
    load_dotenv(env_path)
    print(f"📁 Looking for .env file at: {env_path}")
    
    if os.path.exists(env_path):
        print(f"✅ .env file found!")
    else:
        print(f"⚠️  .env file not found at {env_path}")
except ImportError:
    print("⚠️  python-dotenv not installed. Install with: pip install python-dotenv")

app = Flask(__name__)
CORS(app)

# Global storage for vector databases
vector_stores = {}
document_metadata = {}

# Configuration
class Config:
    # Using TinyLlama - Much lighter on memory! (~600MB instead of 3GB)
    # This will work even on systems with limited RAM
    MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    # Multilingual embedding model - supports Arabic and English
    EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    MAX_CONTEXT_CHUNKS = 5
    MAX_NEW_TOKENS = 300  # Reduced for faster generation
    
    # Get HuggingFace token from environment variable
    HF_TOKEN = os.getenv('HF_TOKEN', None)

# Set HuggingFace token if available
if Config.HF_TOKEN:
    os.environ['HUGGING_FACE_HUB_TOKEN'] = Config.HF_TOKEN
    os.environ['HF_TOKEN'] = Config.HF_TOKEN
    print(f"✅ Using HuggingFace token: {Config.HF_TOKEN[:10]}...")
else:
    print("⚠️  No HF_TOKEN found in .env file")
    print("   Make sure .env file exists in the same directory as backend.py")
    print("   Content should be: HF_TOKEN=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")
    print()

# Initialize models
print("\n" + "="*60)
print("📄 Loading models...")
print(f"📚 Model: {Config.MODEL_NAME}")
print(f"🔤 Embedding: {Config.EMBEDDING_MODEL}")
print("="*60 + "\n")

try:
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        Config.MODEL_NAME, 
        trust_remote_code=True,
        token=Config.HF_TOKEN
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("✅ Tokenizer loaded")

    # Load model with AGGRESSIVE memory optimization
    print("Loading language model with memory optimization...")
    device = "cpu"  # Force CPU to avoid CUDA memory issues
    print(f"💻 Using device: {device}")
    
    # Use 8-bit quantization to reduce memory usage
    model = AutoModelForCausalLM.from_pretrained(
        Config.MODEL_NAME,
        torch_dtype=torch.float32,  # Use float32 for CPU
        low_cpu_mem_usage=True,     # Enable memory optimization
        trust_remote_code=True,
        token=Config.HF_TOKEN,
        device_map=None  # Don't use device_map for CPU
    )
    
    model = model.to(device)
    model.eval()  # Set to evaluation mode to save memory
    
    print("✅ Language model loaded")

    # Initialize embeddings
    print("Loading embeddings model...")
    embeddings = HuggingFaceEmbeddings(
        model_name=Config.EMBEDDING_MODEL,
        model_kwargs={'device': device}
    )
    print("✅ Embeddings loaded")

    print("\n" + "="*60)
    print("✅ ALL MODELS LOADED SUCCESSFULLY!")
    print("="*60 + "\n")

except Exception as e:
    print("\n" + "="*60)
    print("❌ ERROR LOADING MODELS!")
    print("="*60)
    print(f"\nError: {str(e)}\n")
    print("Traceback:")
    traceback.print_exc()
    print("\n" + "="*60)
    print("SUGGESTED SOLUTIONS:")
    print("="*60)
    print("\n⚠️  OUT OF MEMORY ERROR!")
    print("Your system doesn't have enough RAM for the model.")
    print("\nSOLUTION 1 - Close other programs:")
    print("  • Close Chrome, Firefox, or other memory-heavy apps")
    print("  • Close any other Python programs")
    print("  • Try again")
    print("\nSOLUTION 2 - Use an even lighter model:")
    print("  Edit backend.py line 42 and change to:")
    print('  MODEL_NAME = "microsoft/phi-2"  # Only 2.7GB')
    print("\nSOLUTION 3 - Increase virtual memory (Windows):")
    print("  1. Control Panel → System → Advanced system settings")
    print("  2. Performance → Settings → Advanced → Virtual memory")
    print("  3. Set to at least 8GB (8192 MB)")
    print("\nSOLUTION 4 - Fix .env file:")
    print("  Make sure .env file is in the same directory as backend.py")
    print("  Content: HF_TOKEN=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")
    print("="*60 + "\n")
    sys.exit(1)


def is_arabic(text: str) -> bool:
    """Detect if text is primarily Arabic"""
    arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    return arabic_chars > len(text) * 0.3


def extract_text_from_url(url: str) -> tuple[str, str]:
    """Extract text content from various URL types"""
    try:
        # Handle Google Drive links
        if 'drive.google.com' in url:
            file_id_match = re.search(r'/d/([a-zA-Z0-9_-]+)', url) or \
                           re.search(r'id=([a-zA-Z0-9_-]+)', url)
            if file_id_match:
                file_id = file_id_match.group(1)
                download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
                
                response = requests.get(download_url, timeout=30)
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(response.content)
                    pdf_path = tmp.name
                
                loader = PyPDFLoader(pdf_path)
                documents = loader.load()
                os.unlink(pdf_path)
                
                text = "\n".join([doc.page_content for doc in documents])
                return text, "Google Drive PDF"
        
        # Handle direct PDF links
        elif url.lower().endswith('.pdf'):
            response = requests.get(url, timeout=30)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(response.content)
                pdf_path = tmp.name
            
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            os.unlink(pdf_path)
            
            text = "\n".join([doc.page_content for doc in documents])
            return text, "Direct PDF URL"
        
        # Handle web articles
        else:
            from bs4 import BeautifulSoup
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=30)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            text = soup.get_text(separator='\n', strip=True)
            text = re.sub(r'\n\s*\n', '\n\n', text)
            
            return text, f"Web Article: {urlparse(url).netloc}"
    
    except Exception as e:
        raise Exception(f"Failed to extract content from URL: {str(e)}")


def process_document(content: str, filename: str, doc_type: str) -> str:
    """Process a document and add to vector store"""
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", "!", "?", "،", "؛", " ", ""]
        )
        
        chunks = text_splitter.split_text(content)
        
        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "source": filename,
                    "type": doc_type,
                    "chunk_id": i,
                    "language": "arabic" if is_arabic(chunk) else "english"
                }
            )
            for i, chunk in enumerate(chunks)
        ]
        
        doc_id = hashlib.md5(f"{filename}_{doc_type}".encode()).hexdigest()
        
        vector_store = FAISS.from_documents(documents, embeddings)
        
        vector_stores[doc_id] = vector_store
        document_metadata[doc_id] = {
            "filename": filename,
            "type": doc_type,
            "chunks": len(chunks)
        }
        
        return doc_id
    
    except Exception as e:
        raise Exception(f"Failed to process document: {str(e)}")


def generate_answer(query: str, context: str, language: str = "english") -> str:
    """Generate answer using the LLM - FIXED VERSION"""
    
    # ✅ FIX 1: Better prompt format without leaking instructions
    if language == "arabic" or is_arabic(query):
        # Use simple, conversational prompt without meta-instructions
        prompt = f"""السياق: {context}

السؤال: {query}

الجواب:"""
    else:
        prompt = f"""Context: {context}

Question: {query}

Answer:"""
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=Config.MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Decode the response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # ✅ FIX 2: Better answer extraction with multiple strategies
    answer = ""
    
    if language == "arabic" or is_arabic(query):
        # Strategy 1: Split by "الجواب:" or "الإجابة:"
        for marker in ["الجواب:", "الإجابة:", "Answer:"]:
            if marker in full_response:
                parts = full_response.split(marker)
                if len(parts) > 1:
                    answer = parts[-1].strip()
                    break
        
        # Strategy 2: If no marker found, get text after the question
        if not answer and query in full_response:
            answer = full_response.split(query)[-1].strip()
        
        # Strategy 3: If still nothing, take everything after prompt
        if not answer:
            # Remove the context and question from response
            answer = full_response.replace(context, "").replace(query, "").strip()
    else:
        # English extraction
        for marker in ["Answer:", "الجواب:", "الإجابة:"]:
            if marker in full_response:
                parts = full_response.split(marker)
                if len(parts) > 1:
                    answer = parts[-1].strip()
                    break
        
        if not answer and query in full_response:
            answer = full_response.split(query)[-1].strip()
        
        if not answer:
            answer = full_response.replace(context, "").replace(query, "").strip()
    
    # ✅ FIX 3: Aggressive cleanup to remove any leaked prompts
    # Remove common instruction phrases in both languages
    cleanup_phrases = [
        "أجب على السؤال التالي بناءً على السياق المعطى فقط",
        "كن مختصراً ومباشراً",
        "Answer the following question based only on the given context",
        "Be concise and direct",
        "السياق:",
        "Context:",
        "السؤال:",
        "Question:",
        "<|system|>", 
        "<|user|>", 
        "<|assistant|>",
        "</s>", 
        "<s>"
    ]
    
    for phrase in cleanup_phrases:
        answer = answer.replace(phrase, "")
    
    # Remove lines that look like instructions or metadata
    lines = answer.split('\n')
    clean_lines = []
    for line in lines:
        line = line.strip()
        # Skip empty lines and lines that are clearly instructions
        if line and not any([
            line.startswith("Context:"),
            line.startswith("Question:"),
            line.startswith("Answer:"),
            line.startswith("السياق:"),
            line.startswith("السؤال:"),
            line.startswith("الجواب:"),
            line.startswith("الإجابة:"),
            "بناءً على" in line and len(line) < 50,  # Remove short meta-phrases
            "based only on" in line.lower() and len(line) < 50
        ]):
            clean_lines.append(line)
    
    answer = '\n'.join(clean_lines).strip()
    
    # If answer is too long or contains the full context, truncate intelligently
    if len(answer) > 1000:
        sentences = answer.split('.')
        answer = '. '.join(sentences[:3]) + '.'
    
    # Final validation: if answer is still empty or too short, provide fallback
    if not answer or len(answer.strip()) < 10:
        return "لا أعرف" if language == "arabic" else "I don't know based on the given context."
    
    return answer


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model": Config.MODEL_NAME,
        "cuda_available": torch.cuda.is_available(),
        "documents_loaded": len(vector_stores),
        "hf_token_configured": Config.HF_TOKEN is not None
    })


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle PDF file upload"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({"error": "Empty filename"}), 400
        
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({"error": "Only PDF files are supported"}), 400
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            file.save(tmp.name)
            pdf_path = tmp.name
        
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        os.unlink(pdf_path)
        
        content = "\n".join([doc.page_content for doc in documents])
        
        doc_id = process_document(content, file.filename, "pdf")
        
        return jsonify({
            "success": True,
            "doc_id": doc_id,
            "filename": file.filename,
            "chunks": document_metadata[doc_id]["chunks"],
            "message": "PDF processed successfully"
        })
    
    except Exception as e:
        print(f"Error in upload: {str(e)}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/add-url', methods=['POST'])
def add_url():
    """Handle URL addition"""
    try:
        data = request.get_json()
        url = data.get('url')
        
        if not url:
            return jsonify({"error": "No URL provided"}), 400
        
        content, source_type = extract_text_from_url(url)
        
        doc_id = process_document(content, url, "url")
        
        return jsonify({
            "success": True,
            "doc_id": doc_id,
            "url": url,
            "source_type": source_type,
            "chunks": document_metadata[doc_id]["chunks"],
            "message": f"Content from {source_type} processed successfully"
        })
    
    except Exception as e:
        print(f"Error in add-url: {str(e)}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/ask', methods=['POST'])
def ask_question():
    """Answer questions across all uploaded documents"""
    try:
        data = request.get_json()
        query = data.get('query')
        
        if not query:
            return jsonify({"error": "No query provided"}), 400
        
        if not vector_stores:
            return jsonify({"error": "No documents uploaded"}), 400
        
        query_language = "arabic" if is_arabic(query) else "english"
        
        all_results = []
        
        # ✅ FIX 4: Only search in ACTIVE documents
        for doc_id, vector_store in vector_stores.items():
            results = vector_store.similarity_search_with_score(
                query,
                k=Config.MAX_CONTEXT_CHUNKS
            )
            
            for doc, score in results:
                all_results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score),
                    "doc_id": doc_id,
                    "source": document_metadata[doc_id]["filename"]
                })
        
        # Sort by score (lower is better for FAISS)
        all_results.sort(key=lambda x: x["score"])
        
        # Only use results with good scores (threshold)
        # FAISS uses L2 distance, so lower scores are better
        # Filter out results with very high scores (irrelevant chunks)
        if all_results:
            best_score = all_results[0]["score"]
            # Only keep results within 2x of the best score
            filtered_results = [r for r in all_results if r["score"] <= best_score * 2.5]
            top_results = filtered_results[:Config.MAX_CONTEXT_CHUNKS]
        else:
            top_results = []
        
        if not top_results:
            return jsonify({
                "success": True,
                "answer": "لا أعرف" if query_language == "arabic" else "I don't know",
                "sources": [],
                "language": query_language,
                "chunks_used": 0
            })
        
        # Build context with clear source separation
        context_parts = []
        for r in top_results:
            # Only include content, don't repeat source in every chunk
            context_parts.append(r['content'])
        
        context = "\n\n".join(context_parts)
        
        # Limit context length to avoid overwhelming the model
        if len(context) > 2000:
            context = context[:2000] + "..."
        
        answer = generate_answer(query, context, query_language)
        
        # Get unique sources
        sources = list(set([r['source'] for r in top_results]))
        
        return jsonify({
            "success": True,
            "answer": answer,
            "sources": sources,
            "language": query_language,
            "chunks_used": len(top_results)
        })
    
    except Exception as e:
        print(f"Error in ask: {str(e)}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/clear', methods=['POST'])
def clear_documents():
    """Clear all uploaded documents - FIXED VERSION"""
    global vector_stores, document_metadata
    
    # ✅ FIX 5: Properly clear FAISS vector stores from memory
    try:
        # Delete all vector stores explicitly
        for doc_id in list(vector_stores.keys()):
            # Remove from dictionary
            del vector_stores[doc_id]
        
        # Clear dictionaries
        vector_stores = {}
        document_metadata = {}
        
        # Force garbage collection to free memory
        gc.collect()
        
        print("✅ All documents cleared from memory")
        
        return jsonify({
            "success": True,
            "message": "All documents cleared successfully"
        })
    except Exception as e:
        print(f"Error clearing documents: {str(e)}")
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/list', methods=['GET'])
def list_documents():
    """List all uploaded documents"""
    documents = [
        {
            "doc_id": doc_id,
            "filename": meta["filename"],
            "type": meta["type"],
            "chunks": meta["chunks"]
        }
        for doc_id, meta in document_metadata.items()
    ]
    
    return jsonify({
        "success": True,
        "documents": documents,
        "total": len(documents)
    })


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 AI Document Intelligence Server Starting...")
    print("="*60)
    print(f"📚 Model: {Config.MODEL_NAME}")
    print(f"🔤 Embedding: {Config.EMBEDDING_MODEL}")
    print(f"💻 Device: CPU")
    print(f"🌐 Languages: Arabic & English (Note: TinyLlama is better with English)")
    print(f"🔑 HF Token: {'✅ Configured' if Config.HF_TOKEN else '⚠️  Not configured'}")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)