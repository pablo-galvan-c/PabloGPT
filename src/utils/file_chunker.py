"""
File chunking utilities for advanced file processing.

Provides standardized chunking for different file types (PDF, PPTX, text, etc.)
to support RAG and vector search integration.
"""

import os
from pathlib import Path
from typing import Dict, List, Any, Optional

# Try to import optional dependencies
try:
    import fitz  # pymupdf
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    from pptx import Presentation
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False


# Chunk structure type hint
ChunkDict = Dict[str, List[Dict[str, Any]]]


def create_chunks_dict(chunks: List[Dict[str, Any]]) -> ChunkDict:
    """
    Create standardized chunks dictionary.
    
    Args:
        chunks: List of chunk dictionaries
    
    Returns:
        Standardized chunks dictionary with metadata
    """
    return {
        "chunks": chunks,
        "total_chunks": len(chunks),
        "chunk_type": None  # Will be set by individual chunkers
    }


def chunk_text_file(
    file_path: str,
    max_chars_per_chunk: int = 5000,
    overlap_chars: int = 500
) -> ChunkDict:
    """
    Chunk a text file by line ranges.
    
    Args:
        file_path: Path to text file
        max_chars_per_chunk: Maximum characters per chunk
        overlap_chars: Overlap between chunks for context
    
    Returns:
        Chunks dictionary with text chunks
    """
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    
    chunks = []
    current_text = ""
    current_start_line = 0
    
    for line_idx, line in enumerate(lines):
        current_text += line
        
        # Check if we should create a chunk
        if len(current_text) >= max_chars_per_chunk or line_idx == len(lines) - 1:
            if current_text.strip():  # Only add non-empty chunks
                # Format: 1-indexed for display, 0-indexed for page_index
                start_line_display = current_start_line + 1
                end_line_display = line_idx + 1
                
                chunks.append({
                    "text": current_text.strip(),
                    "page_index": len(chunks),  # Chunk sequence number
                    "page_name": f"Lines {start_line_display}-{end_line_display}",
                    "metadata": {
                        "start_line": current_start_line,
                        "end_line": line_idx,
                        "char_count": len(current_text)
                    }
                })
            
            # Reset for next chunk with overlap
            if line_idx < len(lines) - 1:
                # Keep last overlap_chars for context
                if len(current_text) > overlap_chars:
                    # Find a good break point (newline) in the overlap region
                    overlap_start = len(current_text) - overlap_chars
                    last_newline = current_text.rfind('\n', overlap_start)
                    if last_newline > overlap_start:
                        current_text = current_text[last_newline + 1:]
                    else:
                        current_text = current_text[overlap_start:]
                    current_start_line = line_idx + 1 - len(current_text.split('\n'))
                else:
                    current_text = ""
                    current_start_line = line_idx + 1
    
    result = create_chunks_dict(chunks)
    result["chunk_type"] = "text"
    return result


def chunk_pdf_file(file_path: str) -> ChunkDict:
    """
    Chunk a PDF file by pages using PyMuPDF (fitz).
    
    Args:
        file_path: Path to PDF file
    
    Returns:
        Chunks dictionary with one chunk per page
    """
    if not PDF_AVAILABLE:
        raise ImportError("PyMuPDF not installed. Run: pip install PyMuPDF")
    
    chunks = []
    
    try:
        pdf_document = fitz.open(file_path)
        total_pages = len(pdf_document)
        
        for page_idx in range(total_pages):
            page = pdf_document[page_idx]
            text = page.get_text()
            
            chunks.append({
                "text": text,
                "page_index": page_idx,
                "page_name": f"Page {page_idx + 1}",
                "metadata": {
                    "total_pages": total_pages,
                    "char_count": len(text) if text else 0
                }
            })
        
        pdf_document.close()
    except Exception as e:
        raise Exception(f"Error reading PDF: {str(e)}")
    
    result = create_chunks_dict(chunks)
    result["chunk_type"] = "pdf"
    return result


def chunk_pptx_file(file_path: str) -> ChunkDict:
    """
    Chunk a PowerPoint file by slides.
    
    Args:
        file_path: Path to PPTX file
    
    Returns:
        Chunks dictionary with one chunk per slide
    """
    if not PPTX_AVAILABLE:
        raise ImportError("python-pptx not installed. Run: pip install python-pptx")
    
    chunks = []
    
    try:
        presentation = Presentation(file_path)
        
        for slide_idx, slide in enumerate(presentation.slides):
            # Extract text from all shapes in the slide
            slide_text = []
            
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text.append(shape.text)
                elif hasattr(shape, "table"):
                    # Handle tables
                    table = shape.table
                    for row in table.rows:
                        row_text = []
                        for cell in row.cells:
                            row_text.append(cell.text)
                        if row_text:
                            slide_text.append(" | ".join(row_text))
            
            text = "\n".join(slide_text)
            
            chunks.append({
                "text": text,
                "page_index": slide_idx,
                "page_name": f"Slide {slide_idx + 1}",
                "metadata": {
                    "total_slides": len(presentation.slides),
                    "char_count": len(text)
                }
            })
    except Exception as e:
        raise Exception(f"Error reading PPTX: {str(e)}")
    
    result = create_chunks_dict(chunks)
    result["chunk_type"] = "pptx"
    return result


def chunk_file(
    file_path: str,
    file_type: Optional[str] = None,
    **kwargs
) -> ChunkDict:
    """
    Automatically chunk a file based on its type.
    
    Args:
        file_path: Path to file
        file_type: File type override (pdf, pptx, text). If None, detect from extension
        **kwargs: Additional arguments for specific chunkers
    
    Returns:
        Chunks dictionary
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Detect file type from extension if not specified
    if file_type is None:
        ext = Path(file_path).suffix.lower()
        file_type = {
            '.pdf': 'pdf',
            '.pptx': 'pptx',
            '.ppt': 'pptx',
            '.txt': 'text',
            '.md': 'text',
            '.py': 'text',
            '.js': 'text',
            '.json': 'text',
            '.csv': 'text',
        }.get(ext, 'text')  # Default to text
    
    file_type = file_type.lower()
    
    if file_type == 'pdf':
        return chunk_pdf_file(file_path)
    elif file_type == 'pptx':
        return chunk_pptx_file(file_path)
    elif file_type in ('text', 'txt', 'md', 'code'):
        return chunk_text_file(file_path, **kwargs)
    else:
        # Try text chunking as fallback
        return chunk_text_file(file_path, **kwargs)


def chunks_to_text(chunks_dict: ChunkDict, max_preview_chars: Optional[int] = None) -> str:
    """
    Convert chunks dictionary to formatted text for display.
    
    Args:
        chunks_dict: Chunks dictionary from a chunker
        max_preview_chars: Maximum characters to show per chunk (None = all)
    
    Returns:
        Formatted text representation
    """
    output = []
    chunks = chunks_dict.get("chunks", [])
    chunk_type = chunks_dict.get("chunk_type", "unknown")
    
    output.append(f"Total {chunk_type.upper()} Chunks: {len(chunks)}\n")
    output.append("-" * 60 + "\n")
    
    for chunk in chunks:
        page_name = chunk.get("page_name", "Unknown")
        text = chunk.get("text", "")
        
        # Truncate if needed
        if max_preview_chars and len(text) > max_preview_chars:
            text = text[:max_preview_chars] + f"\n[... truncated, showing first {max_preview_chars} chars ...]"
        
        output.append(f"\n📄 **{page_name}**\n")
        output.append(text)
        output.append("\n" + "-" * 60 + "\n")
    
    return "".join(output)


def should_use_advanced_mode(file_path: str, max_file_size_kb: float = 500) -> bool:
    """
    Determine if a file should use advanced chunking mode.
    
    Args:
        file_path: Path to file
        max_file_size_kb: Threshold file size in KB
    
    Returns:
        True if advanced mode should be used
    """
    if not os.path.exists(file_path):
        return False
    
    file_size_kb = os.path.getsize(file_path) / 1024
    ext = Path(file_path).suffix.lower()
    
    # Use advanced mode for:
    # - Binary formats (PDF, PPTX)
    # - Large text files
    binary_formats = {'.pdf', '.pptx', '.ppt', '.docx', '.doc'}
    
    if ext in binary_formats:
        return True
    
    if file_size_kb > max_file_size_kb:
        return True
    
    return False


def index_chunks_to_qdrant(file_path: str, chunks_dict: ChunkDict) -> dict[str, Any]:
    """
    Index file chunks to Qdrant for RAG functionality.
    
    This stores chunk embeddings so they can be searched semantically.
    
    Args:
        file_path: Source file path
        chunks_dict: Chunks dictionary from a chunker
    
    Returns:
        Dictionary with indexing status and metadata
    """
    try:
        from qdrant_manager import get_manager
        manager = get_manager()
        
        if manager is None:
            return {
                "success": False,
                "error": "Qdrant dependencies not available. Run: pip install qdrant-client sentence-transformers"
            }
        
        chunks = chunks_dict.get("chunks", [])
        count = manager.add_chunks(file_path, chunks)
        
        return {
            "success": True,
            "file_path": file_path,
            "chunks_indexed": count,
            "total_chunks": len(chunks)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def search_chunks_in_qdrant(
    query: str,
    file_path: Optional[str] = None,
    limit: int = 5
) -> dict[str, Any]:
    """
    Search for relevant chunks using semantic similarity.
    
    Args:
        query: Search query
        file_path: Optional file path to limit search to specific file
        limit: Maximum number of results
    
    Returns:
        Dictionary with search results
    """
    try:
        from qdrant_manager import get_manager
        manager = get_manager()
        
        if manager is None:
            return {
                "success": False,
                "error": "Qdrant dependencies not available. Run: pip install qdrant-client sentence-transformers"
            }
        
        results = manager.search_chunks(
            query=query,
            file_path=file_path,
            limit=limit
        )
        
        if not results:
            return {
                "success": True,
                "query": query,
                "results": [],
                "message": f"No relevant chunks found for: {query}"
            }
        
        return {
            "success": True,
            "query": query,
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
