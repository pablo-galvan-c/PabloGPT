"""
Activity text writer tool for the agentic chatbot.

This tool generates WhatsApp and AMP activity promotion texts for ESN UPC Barcelona
by filling in the official text template (templates/Texto.docx) with user-provided data.
Outputs a filled .docx file to the output/ folder in the project root.
"""

import os
import sys
import re
from pathlib import Path
from typing import Any
from agent_types import ToolResult

sys.path.insert(0, os.path.dirname(__file__))

try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


name = "activity_text_writer"
description = (
    "Generate WhatsApp and AMP promotion texts for an ESN UPC Barcelona activity "
    "using the official text template. Fills in activity details and produces a "
    "ready-to-use .docx file saved to the output/ folder."
    "Use the google_drive_reader tool to fetch the activity Report from Drive"
    "(usually named 'Report [ActivityName]') if you don't have the details at hand,"
    "and then use the relevant info into the input fields."
    "Do this especially if the user doesn't provide all the required fields, as the Report can be"
    "a source of missing information."
)
input_schema = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": "Name of the activity [Name]"
        },
        "date_and_time": {
            "type": "string",
            "description": "Date and time of the activity, e.g. 'Tuesday, April 14th at 17:15' [Date and time]"
        },
        "where": {
            "type": "string",
            "description": "Location including address, metro stop, and optionally a maps link [Where]"
        },
        "cost": {
            "type": "string",
            "description": "Cost for Erasmus students, e.g. '9€' or 'FREE!' [FREE!/Cost]"
        },
        "greeting": {
            "type": "string",
            "description": "Opening greeting line. It has to include '¡Hola gente guapa!', but it can be given a twist or include emojis [Greeting]"
        },
        "body": {
            "type": "string",
            "description": "Main body text describing the activity with one or two paragraphs, ONLY THE BODY, without farewells or greetings, and without including the other fields (do NOT include 'WHAT', 'WHEN', 'WHERE', 'REGISTER HERE', 'See you soon!', etc.). For WhatsApp this can include emojis and be slightly shorter; for AMP it will be used as-is but with fewer emojis if amp_body is not provided. Also make sure it seems human generated, with no elements such as em dashes. [Body]"
        },
        "amp_body": {
            "type": "string",
            "description": "Optional separate body text for the AMP version (fewer emojis, slightly more formal). If not provided, the body field is used for both versions.",
            "default": ""
        },
        "farewell": {
            "type": "string",
            "description": "Closing line, e.g. 'See you soon!' [Farewell]",
            "default": "See you soon!"
        },
        "signature": {
            "type": "string",
            "description": "Signature line, e.g. 'ESN UPC Barcelona Team 🦉' [Signature]",
            "default": "ESN UPC Barcelona Team 🦉"
        },
        "amp_signature": {
            "type": "string",
            "description": "Optional separate signature for the AMP version (without emoji if preferred). Defaults to signature if not provided.",
            "default": ""
        },
        "register_url": {
            "type": "string",
            "description": "Registration URL shown in the WhatsApp version (REGISTER HERE line)",
            "default": "https://www.esn-upc.org/eventos"
        },
        "output_filename": {
            "type": "string",
            "description": "Output filename without extension (default: auto-generated from activity name)",
            "default": ""
        }
    },
    "required": ["name", "date_and_time", "where", "cost", "greeting", "body"]
}


_TOOLS_DIR    = Path(__file__).resolve().parent   # src/tools
_SRC_DIR      = _TOOLS_DIR.parent                  # src
_PROJECT_ROOT = _SRC_DIR.parent                    # project root
_TEMPLATE_PATH = _PROJECT_ROOT / "templates" / "Texto.docx"
_OUTPUT_DIR    = _PROJECT_ROOT / "output"


def _build_replacements(args: dict[str, Any], section: str) -> dict[str, str]:
    """
    Build placeholder → value mapping for a given section ('whatsapp' or 'amp').
    The two sections share all fields except body and signature can differ.
    """
    is_amp = section == "amp"

    body = (args.get("amp_body") or args.get("body", "")).strip() if is_amp else args.get("body", "").strip()
    signature = (args.get("amp_signature") or args.get("signature", "ESN UPC Barcelona Team 🦉")).strip() if is_amp else args.get("signature", "ESN UPC Barcelona Team 🦉").strip()

    return {
        "[Name]":          args.get("name", "").strip(),
        "[Date and time]": args.get("date_and_time", "").strip(),
        "[Where]":         args.get("where", "").strip(),
        "[FREE!/Cost]":    args.get("cost", "").strip(),
        "[Greeting]":      args.get("greeting", "").strip(),
        "[Body]":          body,
        "[Farewell]":      args.get("farewell", "See you soon!").strip(),
        "[Signature]":     signature,
        # WhatsApp register URL (AMP section doesn't have this line so it's harmless)
        "https://www.esn-upc.org/eventos": args.get("register_url", "https://www.esn-upc.org/eventos").strip(),
    }


def _replace_in_paragraph(paragraph, replacements: dict[str, str]) -> None:
    """
    Replace all placeholders in a paragraph, handling split runs.
    Preserves the formatting (bold, italic, etc.) of the first run when rewriting.
    """
    # Fast path: per-run replacement
    for run in paragraph.runs:
        for placeholder, value in replacements.items():
            if placeholder in run.text:
                run.text = run.text.replace(placeholder, value)

    # Slow path: handle cross-run splits
    full_text = "".join(run.text for run in paragraph.runs)
    modified = full_text
    for placeholder, value in replacements.items():
        modified = modified.replace(placeholder, value)

    if modified != full_text and paragraph.runs:
        paragraph.runs[0].text = modified
        for run in paragraph.runs[1:]:
            run.text = ""


def _fill_template(template_path: Path, replacements: dict[str, str]) -> Document:
    """Load the template and substitute all placeholders in paragraphs and tables."""
    doc = Document(str(template_path))

    for paragraph in doc.paragraphs:
        _replace_in_paragraph(paragraph, replacements)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    _replace_in_paragraph(paragraph, replacements)

    return doc


def _sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "_", name).strip()


def execute(arguments: dict[str, Any]) -> ToolResult:
    """
    Fill the ESN UPC text template with activity promotion data and save
    the resulting .docx file to <project_root>/output/.
    """
    if not DOCX_AVAILABLE:
        return ToolResult(
            content="Error: python-docx is required. Install with: pip install python-docx",
            thinking="python-docx library not available"
        )

    activity_name = arguments.get("name", "").strip()
    thinking = f"Generating activity texts for '{activity_name}'"

    # Determine output filename
    output_filename = arguments.get("output_filename", "").strip()
    if not output_filename:
        safe_name = _sanitize_filename(activity_name)
        output_filename = f"Texto_{safe_name}"
    output_path = _OUTPUT_DIR / f"{output_filename}.docx"

    try:
        if not _TEMPLATE_PATH.exists():
            return ToolResult(
                content=f"Error: Text template not found at {_TEMPLATE_PATH}",
                thinking=thinking
            )

        # Both sections use the same placeholders but body/signature can differ.
        # Since the template has two sections (WhatsApp then AMP) in one document,
        # we do a single replacement pass. Fields that are the same in both sections
        # (name, date, where, cost, greeting, farewell) are identical, so they
        # replace correctly everywhere. For body/signature we use the WhatsApp
        # value first, then patch the AMP section separately if amp_body is given.
        whatsapp_replacements = _build_replacements(arguments, "whatsapp")
        doc = _fill_template(_TEMPLATE_PATH, whatsapp_replacements)

        # If an AMP-specific body or signature was provided, do a second targeted
        # pass on the AMP section only. We identify it as paragraphs after the
        # "AMP" heading paragraph.
        amp_body = (arguments.get("amp_body") or "").strip()
        amp_sig  = (arguments.get("amp_signature") or "").strip()
        whatsapp_body = arguments.get("body", "").strip()
        whatsapp_sig  = arguments.get("signature", "ESN UPC Barcelona Team 🦉").strip()

        if amp_body or amp_sig:
            in_amp_section = False
            for paragraph in doc.paragraphs:
                # Detect the AMP heading
                if paragraph.text.strip().upper() == "AMP":
                    in_amp_section = True
                    continue

                if in_amp_section:
                    amp_replacements = {}
                    # Patch body: the WhatsApp body has already been substituted,
                    # so replace that value with the AMP-specific one
                    if amp_body and whatsapp_body in paragraph.text:
                        amp_replacements[whatsapp_body] = amp_body
                    # Patch signature similarly
                    if amp_sig and whatsapp_sig in paragraph.text:
                        amp_replacements[whatsapp_sig] = amp_sig

                    if amp_replacements:
                        _replace_in_paragraph(paragraph, amp_replacements)

        # Create output directory and save
        _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_path))

        result = (
            f"Activity texts generated successfully.\n"
            f"File: {output_path}\n\n"
            f"Activity: {activity_name}\n"
            f"Date/Time: {arguments.get('date_and_time', '')}\n"
            f"Template: {_TEMPLATE_PATH}\n\n"
            f"The file contains both the WhatsApp and AMP versions."
        )
        return ToolResult(content=result, thinking=f"Texts saved to {output_path}")

    except PermissionError:
        return ToolResult(
            content=f"Error: Permission denied writing to {output_path}",
            thinking=thinking
        )
    except Exception as e:
        return ToolResult(
            content=f"Error generating activity texts: {str(e)}",
            thinking=thinking
        )