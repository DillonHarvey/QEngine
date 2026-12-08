"""Compatibility import for the Codex Responses adapter now under src/codex."""
import sys
from pathlib import Path

# server/app.py is executed as a script; its import path starts at server/.
_root = str(Path(__file__).resolve().parents[1])
if _root not in sys.path:
    sys.path.insert(0, _root)

from src.codex.responses_api import (ResponseInputError, ToolOutputError, convert_request,
                                    new_response, usage, output_items, finish, event,
                                    tool_item_events)
