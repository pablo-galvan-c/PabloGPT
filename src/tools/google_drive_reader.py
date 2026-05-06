"""
Google Drive downloader tool for the agentic chatbot.

This tool allows searching for and downloading files from Google Drive.
Downloaded files are saved to ~/Downloads/PabloGPT for later processing with the file_reader tool.
Requires Google Drive API credentials to be configured.
"""

import os
from pathlib import Path
from typing import Any
from agent_types import ToolResult

try:
    from google.auth.transport.requests import Request
    from google.oauth2.service_account import Credentials
    from google.oauth2.credentials import Credentials as UserCredentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    import io
    GOOGLE_DRIVE_AVAILABLE = True
except ImportError:
    GOOGLE_DRIVE_AVAILABLE = False

name = "google_drive_reader"
description = "Search for files on Google Drive and download them for processing. Downloaded files are saved to ~/Downloads/PabloGPT. Use the file_reader tool to read and analyze downloaded files with RAG capabilities."
input_schema = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["search", "download"],
            "description": "Action to perform: 'search' to find files on Google Drive, 'download' to download a file by ID to ~/Downloads/PabloGPT"
        },
        "query": {
            "type": "string",
            "description": "Search query for 'search' action, or file ID for 'download' action. The documents might be in Spanish, Catalan or English"
        },
        "file_type": {
            "type": "string",
            "enum": ["text", "document", "sheet"],
            "description": "Type of file to search for (only for search action, default: text)",
            "default": "text"
        }
    },
    "required": ["action", "query"]
}


def _get_drive_service():
    """
    Initialize Google Drive API service.
    
    Looks for credentials in this order:
    1. ~/.pablogpt/google_drive_credentials.json (service account)
    2. ~/.pablogpt/google_drive_oauth_token.json (OAuth2 user token)
    
    Returns:
        Google Drive service object or None if not available
    """
    if not GOOGLE_DRIVE_AVAILABLE:
        return None
    
    creds_dir = os.path.expanduser("~/.pablogpt")
    service_account_file = os.path.join(creds_dir, "google_drive_credentials.json")
    oauth_token_file = os.path.join(creds_dir, "google_drive_oauth_token.json")
    
    credentials = None
    
    # Try service account credentials first
    if os.path.exists(service_account_file):
        try:
            credentials = Credentials.from_service_account_file(
                service_account_file,
                scopes=['https://www.googleapis.com/auth/drive.readonly']
            )
        except Exception as e:
            return None
    
    # Try OAuth2 user credentials
    elif os.path.exists(oauth_token_file):
        try:
            credentials = UserCredentials.from_authorized_user_file(
                oauth_token_file,
                scopes=['https://www.googleapis.com/auth/drive.readonly']
            )
            # Refresh if expired
            if credentials.expired and credentials.refresh_token:
                credentials.refresh(Request())
        except Exception as e:
            return None
    
    if credentials is None:
        return None
    
    try:
        service = build('drive', 'v3', credentials=credentials)
        return service
    except Exception as e:
        return None


def _search_files(service, query: str, file_type: str = "text", max_results: int = 10):
    """
    Search for files in Google Drive.
    
    Args:
        service: Google Drive service object
        query: Search query string
        file_type: Type of file to search for (text, document, sheet)
        max_results: Maximum number of results to return
    
    Returns:
        List of file metadata or empty list on error
    """
    try:
        # Build MIME type filter based on file_type
        mime_filters = []
        if file_type == "text":
            mime_filters = [
                "text/plain",
                "text/markdown",
                "text/csv",
                "application/json"
            ]
        elif file_type == "document":
            mime_filters = [
                "application/vnd.google-apps.document",
                "application/msword",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "application/pdf"
            ]
        elif file_type == "sheet":
            mime_filters = [
                "application/vnd.google-apps.spreadsheet",
                "application/vnd.ms-excel",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ]
        
        # Build query with MIME type filters
        search_query = f"name contains '{query}' and trashed = false"
        if mime_filters:
            mime_parts = " or ".join([f"mimeType = '{m}'" for m in mime_filters])
            search_query += f" and ({mime_parts})"
        
        results = service.files().list(
            q=search_query,
            spaces='drive',
            pageSize=max_results,
            fields='files(id, name, mimeType, modifiedTime, owners)',
            pageToken=None
        ).execute()
        
        return results.get('files', [])
    except Exception as e:
        return []


def _download_file(service, file_id: str):
    """
    Download a file from Google Drive to ~/Downloads/PabloGPT.
    
    Handles both regular files and Google Docs Editor files (Docs, Sheets, Slides).
    Google Docs files are exported to appropriate formats (PDFs, CSVs).
    
    Args:
        service: Google Drive service object
        file_id: File ID to download
    
    Returns:
        Tuple of (file_path, download_info_message)
    """
    try:
        downloads_dir = Path.home() / "Downloads" / "PabloGPT"
        downloads_dir.mkdir(parents=True, exist_ok=True)
        
        # Get file metadata
        file_metadata = service.files().get(fileId=file_id, fields='name, mimeType, size, webViewLink').execute()
        mime_type = file_metadata.get('mimeType', '')
        
        # Map of Google Docs Editor MIME types to export formats
        docs_editor_formats = {
            'application/vnd.google-apps.document': ('application/pdf', '.pdf'),  # Google Docs -> PDF
            'application/vnd.google-apps.spreadsheet': ('text/csv', '.csv'),  # Google Sheets -> CSV
            'application/vnd.google-apps.presentation': ('application/pdf', '.pdf'),  # Google Slides -> PDF
        }
        
        # Determine file extension and export format if needed
        if mime_type in docs_editor_formats:
            export_format, file_ext = docs_editor_formats[mime_type]
            file_name = Path(file_metadata['name']).stem + file_ext
            
            # Use export endpoint for Google Docs files
            request = service.files().export_media(fileId=file_id, mimeType=export_format)
            file_stream = io.BytesIO()
            downloader = MediaIoBaseDownload(file_stream, request)
            
            done = False
            while not done:
                _, done = downloader.next_chunk()
            
            file_bytes = file_stream.getvalue()
        else:
            # Regular file - download directly
            file_name = file_metadata['name']
            request = service.files().get_media(fileId=file_id)
            file_stream = io.BytesIO()
            downloader = MediaIoBaseDownload(file_stream, request)
            
            done = False
            while not done:
                _, done = downloader.next_chunk()
            
            file_bytes = file_stream.getvalue()
        
        # Write file to downloads directory
        file_path = downloads_dir / file_name
        with open(file_path, 'wb') as f:
            f.write(file_bytes)
        
        file_size_mb = len(file_bytes) / (1024 * 1024)
        info_msg = f"Downloaded: {file_name} ({file_size_mb:.2f} MB)\nLocation: {file_path}"
        
        return str(file_path), info_msg
    except Exception as e:
        raise


def execute(arguments: dict[str, Any]) -> ToolResult:
    """
    Execute Google Drive operations (search and download).
    
    Args:
        arguments: Tool arguments
    
    Returns:
        ToolResult with file information or download confirmation
    """
    if not GOOGLE_DRIVE_AVAILABLE:
        return ToolResult(
            content="Error: Google Drive API libraries not installed. Run: pip install google-auth-oauthlib google-auth-httplib2 google-api-python-client",
            thinking="Google Drive libraries not available"
        )
    
    action = arguments.get("action", "").lower()
    query = arguments.get("query", "").strip()
    file_type = arguments.get("file_type", "text")
    
    if not action or not query:
        return ToolResult(
            content="Error: 'action' and 'query' parameters are required",
            thinking="Missing required parameters"
        )
    
    # Get Google Drive service
    service = _get_drive_service()
    if service is None:
        creds_dir = os.path.expanduser("~/.pablogpt")
        oauth_token_file = os.path.join(creds_dir, "google_drive_oauth_token.json")
        error_msg = "Error: Google Drive credentials not found or invalid.\n\n"
        error_msg += "You need to authenticate first. Run:\n"
        error_msg += "  python cli.py --login\n\n"
        error_msg += f"This will save credentials to: {oauth_token_file}\n"
        return ToolResult(
            content=error_msg,
            thinking="Google Drive credentials not configured"
        )
    
    try:
        if action == "search":
            thinking = f"Searching Google Drive for {file_type} files matching '{query}'"
            files = _search_files(service, query, file_type, max_results=10)
            
            if not files:
                return ToolResult(
                    content=f"No {file_type} files found matching '{query}'",
                    thinking=thinking
                )
            
            # Format results with download instructions
            results = "Found files:\n\n"
            for file in files:
                owner_name = file.get('owners', [{}])[0].get('displayName', 'Unknown')
                results += f"📄 **{file['name']}**\n"
                results += f"   ID: `{file['id']}`\n"
                results += f"   Type: {file['mimeType']}\n"
                results += f"   Modified: {file.get('modifiedTime', 'N/A')}\n"
                results += f"   Owner: {owner_name}\n\n"
            
            results += "---\n\n"
            results += "To download a file, use the download action with the file ID.\n"
            results += "After downloading, use the file_reader tool to read and analyze the file with RAG capabilities.\n"
            
            thinking += f" - Found {len(files)} file(s)"
            return ToolResult(content=results, thinking=thinking)
        
        elif action == "download":
            thinking = f"Downloading file from Google Drive: {query}"
            file_path, info_msg = _download_file(service, query)
            
            result_msg = f"✅ **File Downloaded**\n\n"
            result_msg += info_msg
            result_msg += "\n\n---\n\n"
            result_msg += "Next steps:\n"
            result_msg += f"1. Use the **file_reader** tool to read this file:\n"
            result_msg += f"   - Set the filename to: `{Path(file_path).name}`\n"
            result_msg += f"   - Set index_to_qdrant to `true` to enable RAG capabilities\n"
            result_msg += f"2. Then use the **query** parameter to search semantically over the file content\n"
            
            thinking += f" - Downloaded to {file_path}"
            return ToolResult(content=result_msg, thinking=thinking)
        
        else:
            return ToolResult(
                content="Error: Invalid action. Must be 'search' or 'download'",
                thinking="Invalid action parameter"
            )
    
    except Exception as e:
        error_msg = f"Error during {action}: {str(e)}\n\n"
        error_msg += "Common causes:\n"
        error_msg += "- Your authentication token expired (run: python cli.py --login)\n"
        error_msg += "- You don't have permission to access the file\n"
        error_msg += "- The file ID is incorrect\n"
        return ToolResult(
            content=error_msg,
            thinking=f"Error during {action} operation: {str(e)}"
        )
