"""
Google Drive OAuth2 authentication module.

Handles user login and credential management for Google Drive access.
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

try:
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    GOOGLE_AUTH_AVAILABLE = True
except ImportError:
    GOOGLE_AUTH_AVAILABLE = False


# Google OAuth2 client secrets need to be downloaded from Google Cloud Console
# For now, we'll use a placeholder that users need to provide
CLIENT_SECRETS_TEMPLATE = {
    "installed": {
        "client_id": "YOUR_CLIENT_ID.apps.googleusercontent.com",
        "client_secret": "YOUR_CLIENT_SECRET",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
        "redirect_uris": ["urn:ietf:wg:oauth:2.0:oob", "http://localhost"]
    }
}

# User-specific credentials directory (not in git)
CREDENTIALS_DIR = Path.home() / ".pablogpt"
OAUTH_TOKEN_FILE = CREDENTIALS_DIR / "google_drive_oauth_token.json"

# Determine project root (handle bundled vs source)
def _get_project_root() -> Path:
    """Get project root, handling both bundled and source deployments."""
    # Check if running from bundled executable
    exe_dir = Path(sys.executable).parent
    bundled_secrets = exe_dir / "google_drive_client_secrets.json"
    if bundled_secrets.exists():
        return exe_dir
    
    # Fall back to source directory
    return Path(__file__).parent.parent.parent

PROJECT_ROOT = _get_project_root()
PROJECT_CLIENT_SECRETS_FILE = PROJECT_ROOT / "google_drive_client_secrets.json"

# Fallback location (for backward compatibility)
HOME_CLIENT_SECRETS_FILE = CREDENTIALS_DIR / "google_drive_client_secrets.json"

SCOPES = ['https://www.googleapis.com/auth/drive.readonly']


def _get_client_secrets_path() -> Optional[Path]:
    """
    Get the path to client secrets.
    
    Checks in this order:
    1. Project root (shared, can be in git)
    2. Home directory (for backward compatibility)
    
    Returns:
        Path to client secrets file if found, None otherwise
    """
    if PROJECT_CLIENT_SECRETS_FILE.exists():
        return PROJECT_CLIENT_SECRETS_FILE
    if HOME_CLIENT_SECRETS_FILE.exists():
        return HOME_CLIENT_SECRETS_FILE
    return None


def ensure_credentials_dir() -> None:
    """Ensure the credentials directory exists."""
    CREDENTIALS_DIR.mkdir(parents=True, exist_ok=True)


def _save_credentials(credentials: 'Credentials') -> None:
    """Save OAuth2 credentials to file."""
    ensure_credentials_dir()
    
    cred_data = {
        'token': credentials.token,
        'refresh_token': credentials.refresh_token,
        'token_uri': credentials.token_uri,
        'client_id': credentials.client_id,
        'client_secret': credentials.client_secret,
        'scopes': credentials.scopes
    }
    
    with open(OAUTH_TOKEN_FILE, 'w') as f:
        json.dump(cred_data, f, indent=2)
    
    # Restrict file permissions
    os.chmod(OAUTH_TOKEN_FILE, 0o600)


def _load_credentials() -> Optional['Credentials']:
    """Load OAuth2 credentials from file if available."""
    if not OAUTH_TOKEN_FILE.exists():
        return None
    
    try:
        with open(OAUTH_TOKEN_FILE, 'r') as f:
            cred_data = json.load(f)
        
        credentials = Credentials(
            token=cred_data.get('token'),
            refresh_token=cred_data.get('refresh_token'),
            token_uri=cred_data.get('token_uri'),
            client_id=cred_data.get('client_id'),
            client_secret=cred_data.get('client_secret'),
            scopes=cred_data.get('scopes', SCOPES)
        )
        
        # Refresh if expired
        if credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())
            _save_credentials(credentials)
        
        return credentials
    except Exception as e:
        print(f"Error loading credentials: {e}")
        return None


def has_valid_credentials() -> bool:
    """Check if valid OAuth2 credentials are available."""
    if not GOOGLE_AUTH_AVAILABLE:
        return False
    
    creds = _load_credentials()
    return creds is not None and creds.valid


def login_interactive() -> bool:
    """
    Perform interactive OAuth2 login flow.
    
    Opens a browser for user authorization and saves the credentials.
    
    Returns:
        True if login was successful, False otherwise
    """
    if not GOOGLE_AUTH_AVAILABLE:
        print("Error: Google authentication libraries not installed.")
        print("Run: pip install google-auth-oauthlib google-auth-httplib2 google-api-python-client")
        return False
    
    ensure_credentials_dir()
    
    # Check if client secrets are available
    client_secrets_path = _get_client_secrets_path()
    if client_secrets_path is None:
        print("Error: Google OAuth2 client secrets not found!")
        print()
        print("Please download your credentials from Google Cloud Console and save to one of:")
        print(f"  1. Project root: {PROJECT_CLIENT_SECRETS_FILE} (recommended, shared with team)")
        print(f"  2. Home directory: {HOME_CLIENT_SECRETS_FILE} (personal only)")
        print()
        print("Setup steps:")
        print("1. Go to https://console.cloud.google.com/")
        print("2. Create a new project or select existing one")
        print("3. Enable Google Drive API (APIs & Services > Library > Search 'Google Drive API')")
        print("4. Go to APIs & Services > Credentials")
        print("5. Create Credentials > OAuth 2.0 Client IDs > Desktop application")
        print("6. Download the JSON file and save it to the project root as:")
        print(f"   google_drive_client_secrets.json")
        print()
        print("Or for personal use only:")
        print(f"   {HOME_CLIENT_SECRETS_FILE}")
        return False
    
    try:
        print("Starting Google Drive authentication...")
        print("A browser window will open for you to authorize access.")
        print()
        
        flow = InstalledAppFlow.from_client_secrets_file(
            str(client_secrets_path),
            scopes=SCOPES
        )
        
        # Run the local server for OAuth2 flow
        creds = flow.run_local_server(port=0, open_browser=True)
        
        # Save credentials
        _save_credentials(creds)
        
        print()
        print("✅ Authentication successful!")
        print(f"Credentials saved to: {OAUTH_TOKEN_FILE}")
        print()
        print("You can now use Google Drive tools in the chatbot.")
        
        return True
    
    except Exception as e:
        print(f"❌ Authentication failed: {e}")
        return False


def logout() -> bool:
    """
    Clear saved OAuth2 credentials.
    
    Returns:
        True if logout was successful
    """
    if OAUTH_TOKEN_FILE.exists():
        try:
            OAUTH_TOKEN_FILE.unlink()
            print(f"✅ Credentials removed from {OAUTH_TOKEN_FILE}")
            return True
        except Exception as e:
            print(f"❌ Error removing credentials: {e}")
            return False
    else:
        print("No credentials found to remove.")
        return False


def get_status() -> str:
    """Get current authentication status."""
    if has_valid_credentials():
        return "✅ Google Drive authentication: Valid credentials available"
    elif OAUTH_TOKEN_FILE.exists():
        return "⚠️  Google Drive authentication: Credentials found but may be invalid"
    else:
        return "❌ Google Drive authentication: Not logged in"
