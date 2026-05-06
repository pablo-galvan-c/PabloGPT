# PabloGPT - Agentic Chatbot for ESN UPC Barcelona

An intelligent agentic chatbot powered by AWS Bedrock LLMs that helps manage ESN UPC Barcelona activities, documents, and information retrieval. The chatbot features a terminal UI with conversation history and seamless integration with external tools.

## Features

- **Agentic Tool System**: 6 specialized tools for various tasks
  - `activity_text_writer`: Write formatted text descriptions for activities
  - `file_reader`: Read and extract content from local files
  - `google_drive_reader`: Access and retrieve files from Google Drive
  - `record_memory`: Store and retrieve conversation memories
  - `report_writer`: Generate .docx activity reports from templates
  - `search_knowledge`: Search vector database for activity information

- **Multiple LLM Models**: Support for various AWS Bedrock models
  - Claude Haiku 4.5 (default)
  - Claude Sonnet 4
  - Amazon Nova Lite / Pro
  - Llama 4 Scout
  - Amazon Titan

- **Vector Database**: Qdrant-powered knowledge base with 2 pre-loaded collections
  - `esn_upc_ri`: ESN regulations and international information (31 chunks)
  - `esn_upc_estatuts`: ESN bylaws and statutes (16 chunks)

- **Rich Terminal UI**: User-friendly interface with Rich library
  - Formatted output with colors and tables
  - Conversation history saved locally
  - Real-time tool execution feedback

- **Secure Compilation**: Stand-alone executable with embedded credentials
  - No AWS environment variables needed in compiled version
  - Bearer token authentication for AWS Bedrock API
  - All dependencies bundled including templates and databases

## Installation

### Development Setup

1. **Clone the repository**
   ```powershell
   git clone <repository-url>
   cd PabloGPT
   ```

2. **Create Python virtual environment** (Python 3.14+)
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Set up credentials**
   - For local development, set the AWS Bedrock bearer token:
     ```powershell
     $env:AWS_BEARER_TOKEN_BEDROCK = "your-token-here"
     ```

5. **Run the chatbot**
   ```powershell
   python src/cli.py
   ```

### Running the Pre-built Executable

Download the compiled executable from `dist/PabloGPT/PabloGPT.exe` and run it directly:
```powershell
.\dist\PabloGPT\PabloGPT.exe
```

The executable includes all dependencies and the AWS Bedrock token (embedded during compilation).

## First-Time Setup & Login

### Critical: Login Step

**⚠️ Important**: Before using PabloGPT for the first time, you must run the login command to set up Google Drive authentication.

1. **Run the login command:**
   ```powershell
   .\dist\PabloGPT\PabloGPT.exe --login
   ```

2. **Follow the Google authentication flow:**
   - The chatbot will prompt you to visit a Google authorization URL
   - Copy the URL and open it in your browser
   - Log in with your Google account
   - Grant permission for PabloGPT to access Google Drive
   - Copy the authorization code from the browser
   - Paste it back into the terminal when prompted

3. **Verification:**
   ```
   Please visit this URL to authorize access:
   https://accounts.google.com/o/oauth2/auth?...
   
   Enter the authorization code: [paste code here]
   ✓ Authorization successful!
   ```

After login completes, your Google Drive credentials are saved and you can run the chatbot normally.

### AWS Bedrock API Setup

The AWS Bedrock bearer token is **already embedded** in the executable during compilation. No additional setup is needed for AWS Bedrock authentication.

For **development** (running `python src/cli.py`), set the token:
```powershell
$env:AWS_BEARER_TOKEN_BEDROCK = (Get-Content token.txt | Select-Object -First 1)
```

### Google Drive Integration

The chatbot can access files from Google Drive using the `google_drive_reader` tool.

1. **Obtain Google Drive Credentials** (if needed)
   
   You have two options:
   
   **Option A: Request from a developer (Recommended)**
   - Ask a project developer for the `google_drive_client_secrets.json` file
   - Place it in the project root: `PabloGPT/google_drive_client_secrets.json`
   
   **Option B: Set up your own credentials**
   - Go to [Google Cloud Console](https://console.cloud.google.com/)
   - Create a new project or select existing one
   - Enable the Google Drive API
   - Create OAuth 2.0 credentials (Desktop application)
   - Download the credentials JSON file
   - Rename to `google_drive_client_secrets.json`
   - Place in project root

2. **Login for authorization** (see above)
   ```powershell
   .\dist\PabloGPT\PabloGPT.exe --login
   ```

3. **Use Google Drive features**
   - Once logged in, you can ask the chatbot to access Google Drive:
   ```
   You: List files from Google Drive
   You: Download the latest photos from the activities folder
   ```

## Building from Source

### Prerequisites

- Python 3.14+ virtual environment with dependencies installed
- AWS Bedrock API token stored in `token.txt` (first line) or `AWS_BEARER_TOKEN_BEDROCK` environment variable
- PyInstaller 6.x

### Build Steps

The build system is automated via PowerShell script:

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Set token environment variable
$env:AWS_BEARER_TOKEN_BEDROCK = (Get-Content token.txt | Select-Object -First 1)

# Run build (creates dist/PabloGPT/ folder)
.\build.ps1
```

**Build Output**: `./dist/PabloGPT/PabloGPT.exe`

#### Build Process Details

The `build.ps1` script performs the following:
1. Validates/reads AWS Bedrock token from environment or `token.txt`
2. Backs up `src/core/credentials.py`
3. Embeds token as hardcoded string (replacing `{{AWS_BEDROCK_TOKEN_PLACEHOLDER}}`)
4. Cleans Python cache and old builds
5. Runs PyInstaller with `PabloGPT.spec` configuration
6. Bundles database collections (`dbs/` folder)
7. Restores placeholder in credentials.py for clean version control

## Configuration

### Models

Change the default model in `src/cli.py`:
```python
def _init_chatbot(console: Console, model_name: str = "claude-haiku-4"):
    # Default model can be changed here
```

Available model names:
- `nova-lite` (amazon.nova-lite-v1:0)
- `nova-pro` (amazon.nova-pro-v1:0)
- `claude-haiku-4` (eu.anthropic.claude-haiku-4-5-20251001-v1:0)
- `claude-sonnet-4` (eu.anthropic.claude-sonnet-4-20250514-v1:0)
- `llama4-scout` (eu.meta.llama4-scout-17b-instruct-v1:0)
- `titan-express` (amazon.titan-text-express-v1)
- `titan-lite` (amazon.titan-text-lite-v1)

### Vector Database

The Qdrant database is configured in `collections_config.yaml`:
- Local instance running on `localhost:6333`
- Two pre-loaded collections with ESN UPC information

To add new collections:
1. Place collection data in `dbs/collection/{collection_name}/`
2. Update `collections_config.yaml` with collection metadata

### Output Folder

Generated reports and files are saved to `./output/` folder in the current working directory.

## Project Structure

```
PabloGPT/
├── src/
│   ├── cli.py                    # Main CLI entry point
│   ├── core/
│   │   ├── agent.py              # Agentic logic and tool execution
│   │   ├── llm.py                # AWS Bedrock LLM integration
│   │   ├── tool_manager.py       # Tool loading and management
│   │   ├── credentials.py        # Token/credential handling
│   │   ├── google_auth.py        # Google Drive authentication
│   │   └── command_handler.py    # Tool command processing
│   └── tools/
│       ├── activity_text_writer.py
│       ├── file_reader.py
│       ├── google_drive_reader.py
│       ├── record_memory.py
│       ├── report_writer.py
│       └── search_knowledge.py
├── dbs/                          # Qdrant vector database collections
│   ├── collection/
│   │   ├── esn_upc_ri/
│   │   └── esn_upc_estatuts/
│   ├── sources/
│   └── meta.json
├── templates/                    # Word document templates (.docx)
│   ├── Report.docx
│   ├── Texto.docx
│   └── ...
├── PabloGPT.spec                 # PyInstaller configuration
├── build.ps1                     # Build automation script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Usage Examples

### Basic Conversation
```
You: What activities has ESN Barcelona organized?
PabloGPT: [Searches knowledge base and responds]
```

### Generate Activity Report
```
You: Generate a report for "Beach Day" on 15/05/2026 with 20 Erasmus students and 3 coordinators
PabloGPT: [Creates filled report template and saves to output/]
```

### Search Documents
```
You: Find information about ESN regulations
PabloGPT: [Searches vector database and returns relevant chunks]
```

### Access Google Drive
```
You: Get the photos from the last event on Google Drive
PabloGPT: [Retrieves files from Google Drive]
```

## Environment Variables

### Development
- `AWS_BEARER_TOKEN_BEDROCK`: AWS Bedrock API bearer token
- `AWS_BEDROCK_INFERENCE_PROFILE`: (Optional) Custom Bedrock inference profile

### Compiled Executable
- Token is embedded during compilation
- No environment variables required for normal operation

## Authentication

### AWS Bedrock
- **Development**: Uses environment variable `AWS_BEARER_TOKEN_BEDROCK`
- **Compiled**: Bearer token embedded during build process via `build.ps1`
- **Authentication Method**: HTTP Bearer token (not AWS credentials)

### Google Drive
- Requires `google_drive_client_secrets.json` in project root
- OAuth2 authentication for accessing Google Drive files
- First-time setup will prompt for authorization

## Troubleshooting

### Token Not Found
```
Error: Could not find a suitable bearer token
```
**Solution**: Set `AWS_BEARER_TOKEN_BEDROCK` environment variable or rebuild executable with `build.ps1`

### Templates Missing
```
Error: Report template not found
```
**Solution**: Ensure `templates/Report.docx` and `templates/Texto.docx` exist and rebuild executable

### Collections Not Found
```
Error: Collections not discoverable
```
**Solution**: Verify `dbs/collection/` folders exist and rebuild with `build.ps1`

### Unicode/Emoji Issues (Windows)
```
UnicodeEncodeError: 'charmap' codec can't encode character
```
**Solution**: Set `PYTHONIOENCODING=utf-8` environment variable before running

## Requirements

- Python 3.14+
- AWS Bedrock API access with bearer token
- Qdrant vector database running locally (for knowledge base searches)
- (Optional) Google Drive API credentials for file access
- PyInstaller 6.x (for building executable)

See `requirements.txt` for Python package dependencies.

## Contributors

- Pablo G
- ESN UPC Barcelona

## Support

For issues or questions, please contact [contact information].

## Changelog

### v0.1.0
- Initial release with 6 tools
- Support for multiple LLM models
- Compiled executable with embedded credentials
- Vector database integration
- Report generation from templates
