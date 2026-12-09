"""Global runtime state shared across DREAMS modules.

Reconstructed based on references in invoke.py, src/utils.py,
src/planNexe2.py, and src/tools.py (the original file was missing
from the upstream repository).
"""

#: Active per-run working directory path (created under ``RUNS_DIR`` / legacy
#: ``WORKING_DIR`` by :func:`src.utils.create_run_directory` in ``invoke.py``).
my_WORKING_DIRECTORY = None

#: Full configuration key-value dictionary populated by :func:`src.utils.load_config`.
OTHER_GLOBAL_VARIABLES = {}

#: Flag controlling whether agent transcripts are appended to ``his.txt``.
my_SAVE_DIALOGUE = True

#: Per-call token usage records collected across all agents (Supervisor, workers, helpers).
TOKEN_USAGE = []

#: Set of LangChain message IDs already counted in :data:`TOKEN_USAGE` to prevent double counting.
SEEN_USAGE_MESSAGE_IDS = set()
