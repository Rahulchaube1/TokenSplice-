"""TokenSplice — offline token counts, editing and patches for ordinary text."""

from importlib.metadata import version

from ._core import ENCODINGS, EncodingError, count
from .budget import Budget, BudgetResult
from .prompt import Edit, Prompt, TokenPatch
from .stream import Stream

__version__ = version("tokensplice")
__all__ = [
    "ENCODINGS",
    "Budget",
    "BudgetResult",
    "Edit",
    "EncodingError",
    "Prompt",
    "Stream",
    "TokenPatch",
    "__version__",
    "count",
]
