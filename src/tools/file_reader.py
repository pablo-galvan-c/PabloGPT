"""
File reader tool for the agentic chatbot.

This tool reads text content from files with support for both normal and advanced modes:
- Normal mode: Raw text for simple files
- Advanced mode: Chunked content for PDFs, presentations, and large files
"""

import os
import sys
from pathlib import Path
from typing import Any
from agent_types import ToolResult

# Add utils directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Import chunking utilities
try:
    from utils.file_chunker import chunk_file, chunks_to_text, should_use_advanced_mode
    CHUNKER_AVAILABLE = True
except ImportError as e:
    CHUNKER_AVAILABLE = False

name = "file_reader"
description = "Read text content from files with support for PDFs, presentations, and large files using smart chunking"
input_schema = {
    "type": "object",
    "properties": {
        "directory": {
            "type": "string",
            "description": "The directory path where the file is located (can be absolute or relative). Assume it's . if not specified"
        },
        "filename": {
            "type": "string",
            "description": "The name of the file to read (including extension)"
        },
        "mode": {
            "type": "string",
            "enum": ["auto", "normal", "advanced"],
            "description": "Reading mode: 'auto' (default) - smart detection, 'normal' - raw text, 'advanced' - chunked (for PDFs, PPTX, large files)",
            "default": "auto"
        },
        "max_lines": {
            "type": "integer",
            "description": "Maximum number of lines to read in normal mode (default: 0 = read all)",
            "default": 0,
            "minimum": 0,
            "maximum": 1000
        },
        "max_chars_per_chunk": {
            "type": "integer",
            "description": "Maximum characters per chunk in advanced mode (default: 5000)",
            "default": 5000,
            "minimum": 100,
            "maximum": 100000
        },
        "encoding": {
            "type": "string",
            "description": "Text encoding to use in normal mode (default: utf-8)",
            "default": "utf-8",
            "enum": ["utf-8", "ascii", "latin-1", "cp1252"]
        },
        "max_preview_chars": {
            "type": "integer",
            "description": "Max characters to show per chunk in advanced mode output (default: 1000, None = all)",
            "default": 1000,
            "minimum": 100
        },
        "query": {
            "type": "string",
            "description": "Optional semantic search query for RAG (requires index_to_qdrant=true). Used to find relevant chunks, not required for basic file reading",
            "default": ""
        },
        "index_to_qdrant": {
            "type": "boolean",
            "description": "If true, index chunks to Qdrant for RAG search (default: false). First time reading a file, set to true to enable semantic search",
            "default": False
        }
    },
    "required": ["directory", "filename"]
}


def _read_normal_mode(file_path: str, max_lines: int, encoding: str) -> tuple[str, str]:
    """
    Read file in normal mode (raw text).
    
    Returns:
        Tuple of (content, thinking)
    """
    with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
        if max_lines > 0:
            lines = []
            for i, line in enumerate(f):
                if i >= max_lines:
                    lines.append(f"\n[... truncated after {max_lines} lines ...]")
                    break
                lines.append(line.rstrip('\n'))
            content = '\n'.join(lines)
        else:
            content = f.read()

    file_size = os.path.getsize(file_path)
    file_info = f"File: {Path(file_path).name}\nPath: {file_path}\nSize: {file_size} bytes\nEncoding: {encoding}\n"

    if max_lines > 0 and len(content.split('\n')) > max_lines:
        file_info += f"Content: (showing first {max_lines} lines)\n\n"
    else:
        file_info += f"Content: ({len(content.split())} words, {len(content)} characters)\n\n"

    thinking = f"Read file '{Path(file_path).name}' in normal mode - {file_size} bytes"
    return file_info + content, thinking


def _read_advanced_mode(
    file_path: str,
    max_chars_per_chunk: int,
    max_preview_chars: int,
    query: str = "",
    index_to_qdrant: bool = False
) -> tuple[str, str]:
    """
    Read file in advanced mode (chunked) with optional RAG search.
    
    Returns:
        Tuple of (content, thinking)
    """
    if not CHUNKER_AVAILABLE:
        raise RuntimeError("File chunker not available")
    
    chunks_dict = chunk_file(file_path, max_chars_per_chunk=max_chars_per_chunk)
    chunk_type = chunks_dict.get("chunk_type", "unknown")
    total_chunks = chunks_dict.get("total_chunks", 0)
    
    # Index chunks to Qdrant if requested
    if index_to_qdrant:
        from utils.file_chunker import index_chunks_to_qdrant
        index_result = index_chunks_to_qdrant(file_path, chunks_dict)
        if index_result.get("success"):
            indexed_count = index_result.get("chunks_indexed", 0)
    
    # Search if query provided
    if query.strip():
        from utils.file_chunker import search_chunks_in_qdrant
        search_result = search_chunks_in_qdrant(query, file_path=file_path, limit=10)
        
        if search_result.get("success"):
            search_chunks = search_result.get("results", [])
            
            if search_chunks:
                # Format search results with relevance scores
                content = f"**Search Results for: \"{query}\"**\n\n"
                content += f"Found {len(search_chunks)} relevant chunk(s):\n\n"
                
                for i, chunk in enumerate(search_chunks, 1):
                    score = chunk.get("score", 0)
                    relevance_pct = int(score * 100)
                    page_name = chunk.get("page_name", "Unknown")
                    text = chunk.get("text", "")
                    
                    # Truncate if needed
                    if max_preview_chars and len(text) > max_preview_chars:
                        text = text[:max_preview_chars] + f"\n[... truncated ...]"
                    
                    content += f"**{i}. {page_name}** (Relevance: {relevance_pct}%)\n"
                    content += f"```\n{text}\n```\n\n"
                
                thinking = f"Read file '{Path(file_path).name}' in advanced mode ({chunk_type.upper()}) - Search for '{query}' returned {len(search_chunks)} relevant chunks"
                return content, thinking
        
        # If search failed or returned no results, fall through to show all chunks
        thinking = f"Read file '{Path(file_path).name}' in advanced mode ({chunk_type.upper()}) - {total_chunks} chunks (query search completed)"
    else:
        thinking = f"Read file '{Path(file_path).name}' in advanced mode ({chunk_type.upper()}) - {total_chunks} chunks"
    
    # Convert chunks to formatted text (default view)
    display_chars = max_preview_chars if max_preview_chars > 0 else None
    content = chunks_to_text(chunks_dict, max_preview_chars=display_chars)
    
    return content, thinking


def execute(arguments: dict[str, Any]):
    """
    Read a file from the specified directory with automatic mode detection.

    Args:
        arguments: Tool arguments containing directory, filename, and options

    Returns:
        ToolResult with file content and optional thinking message
    """
    directory = arguments.get("directory", "").strip()
    filename = arguments.get("filename", "").strip()
    mode = arguments.get("mode", "auto").lower()
    max_lines = arguments.get("max_lines", 0)
    max_chars_per_chunk = arguments.get("max_chars_per_chunk", 5000)
    encoding = arguments.get("encoding", "utf-8")
    max_preview_chars = arguments.get("max_preview_chars", 1000)
    query = arguments.get("query", "").strip()
    index_to_qdrant = arguments.get("index_to_qdrant", False)

    # Validate inputs
    if not directory:
        return ToolResult(content="Error: No directory specified")

    if not filename:
        return ToolResult(content="Error: No filename specified")

    thinking = f"Reading file '{filename}' from directory '{directory}'"

    # Security check: prevent directory traversal
    if ".." in directory or ".." in filename:
        return ToolResult(
            content="Error: Directory traversal not allowed",
            thinking=thinking
        )

    # Resolve directory path (works with both absolute and relative paths)
    resolved_directory = os.path.abspath(directory)
    file_path = os.path.join(resolved_directory, filename)

    # Security check: ensure the final path is still within the specified directory
    if not os.path.abspath(file_path).startswith(resolved_directory):
        return ToolResult(
            content="Error: Invalid file path - potential directory traversal attempt",
            thinking=thinking
        )

    try:
        # Check if file exists
        if not os.path.exists(file_path):
            return ToolResult(
                content=f"Error: File not found: {file_path}",
                thinking=thinking
            )

        # Check if it's actually a file
        if not os.path.isfile(file_path):
            return ToolResult(
                content=f"Error: Path is not a file: {file_path}",
                thinking=thinking
            )

        # Determine read mode
        should_chunk = False
        if mode == "auto":
            should_chunk = should_use_advanced_mode(file_path)
            actual_mode = "advanced" if should_chunk else "normal"
        else:
            actual_mode = mode
            should_chunk = mode == "advanced"

        # Read file according to mode
        if should_chunk:
            if not CHUNKER_AVAILABLE:
                return ToolResult(
                    content="Error: Advanced mode requires file_chunker module (PDFs require PyMuPDF, PPTX requires python-pptx). Try normal mode instead or install: pip install PyMuPDF python-pptx",
                    thinking="Advanced mode not available"
                )
            
            content, actual_thinking = _read_advanced_mode(
                file_path,
                max_chars_per_chunk,
                max_preview_chars,
                query=query,
                index_to_qdrant=index_to_qdrant
            )
            return ToolResult(content=content, thinking=actual_thinking)
        else:
            content, actual_thinking = _read_normal_mode(
                file_path,
                max_lines if max_lines > 0 else 0,
                encoding
            )
            return ToolResult(content=content, thinking=actual_thinking)

    except UnicodeDecodeError as e:
        error_msg = f"Error: Unable to decode file with {encoding} encoding: {str(e)}"
        return ToolResult(content=error_msg, thinking=thinking)
    except PermissionError:
        error_msg = f"Error: Permission denied reading file: {file_path}"
        return ToolResult(content=error_msg, thinking=thinking)
    except ImportError as e:
        error_msg = f"Error: Missing library for advanced mode: {str(e)}\n\nInstall with: pip install PyMuPDF python-pptx"
        return ToolResult(content=error_msg, thinking=thinking)
    except OSError as e:
        error_msg = f"Error: OS error reading file: {str(e)}"
        return ToolResult(content=error_msg, thinking=thinking)
    except Exception as e:
        error_msg = f"Error: {str(e)}"
        return ToolResult(content=error_msg, thinking=thinking)