"""Global runtime state shared across DREAMS modules.

Reconstructed based on references in invoke.py, src/utils.py,
src/planNexe2.py, and src/tools.py (the original file was missing
from the upstream repository).
"""

#: Active working directory path loaded from ``WORKING_DIR`` in config.
my_WORKING_DIRECTORY = None

#: Full configuration key-value dictionary populated by :func:`src.utils.load_config`.
OTHER_GLOBAL_VARIABLES = {}

#: Flag controlling whether agent transcripts are appended to ``his.txt``.
my_SAVE_DIALOGUE = True

#: Accumulated ``usage_metadata`` dictionaries collected from streamed LLM replies.
TOKEN_USAGE = []
