"""Download files from the Hugging Face Hub (``hf://`` URLs), with a token if needed."""

import os
import traceback
import warnings
from functools import partial
from getpass import getpass
from pathlib import Path

from huggingface_hub import (
    constants,
    get_token,
    hf_hub_download,
    repo_info,
)
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

# An hf:// URL names an owner, a repository and a file path in it.
_HF_URL_PARTS = 3


def parse_hf_url(url: str) -> tuple[str, str, str, str | None]:
    """Parse a Hugging Face URL into components.

    Args:
        url: URL in format hf://owner/repo/path/to/file[@version]

    Returns:
        Tuple of (owner, repo, file_path, version)
        version is None if not specified

    """
    parts = url.split("/")[2:]

    if len(parts) < _HF_URL_PARTS:
        msg = (
            f"Invalid hf:// URL format: {url}. "
            "Expected format: hf://owner/repo/path/to/file[@version]"
        )
        raise ValueError(msg)

    owner = parts[0]
    repo = parts[1]
    file_path = "/".join(parts[2:])

    version = None
    if "@" in file_path:
        file_path, version = file_path.rsplit("@", 1)

    return owner, repo, file_path, version


def _access_denied(error: Exception) -> bool:
    # RepositoryNotFoundError also covers GatedRepoError and hidden private repos.
    return isinstance(error, RepositoryNotFoundError) or (
        isinstance(error, HfHubHTTPError)
        and error.response is not None
        and error.response.status_code in (401, 403)
    )


def download_huggingface_dataset(
    repo: str,
    repo_filename: str,
    version: str | None = None,
    local_dir: str | Path | None = None,
    repo_type: str = "model",
) -> str:
    """Download a PolicyEngine dataset file from the Hugging Face Hub.

    For private or gated repositories, Core uses HUGGING_FACE_TOKEN first.
    Otherwise it lets the Hub use its own login. On a terminal, Core prompts
    once if neither is available or the Hub rejects the login. Public,
    ungated repositories always use token=None and never prompt.

    Args:
        repo: Hugging Face repository identifier in ``owner/name`` format.
        repo_filename: Path to the dataset file within the repository.
        version: Repository revision to download, such as a branch, tag, or
            commit hash. If omitted, Hugging Face uses the repository's
            default revision.
        local_dir: Directory in which to place the downloaded file. If
            omitted, Hugging Face uses its local cache.
        repo_type: Use ``"dataset"`` for a dataset repository. Existing callers
            default to ``"model"`` for files in model repositories.

    Returns:
        Path to the downloaded local file.

    Warns:
        UserWarning: If the repository requires authentication and neither
            Core nor the Hub can supply a token. Core still tries the download.

    """
    # Public repositories can still require approval to download files.
    try:
        info = repo_info(repo, repo_type=repo_type)
        requires_authentication = bool(info.private or info.gated)
    except Exception as error:
        if not _access_denied(error):
            msg = (
                f"Unable to download dataset {repo_filename} from Hugging "
                "Face. This may be because the repo "
                "is private, the URL is malformed, or the dataset does "
                f"not exist. The full error is {traceback.format_exc()}"
            )
            raise Exception(msg) from error  # noqa: TRY002  # another type changes the error's type name or what except clauses catch
        requires_authentication = True

    authentication_token: str | None = None
    has_login = False
    # Leave implicit tokens to the Hub so Core never copies one into the
    # environment or overrides the user's implicit-token preference.
    if requires_authentication:
        authentication_token = os.environ.get("HUGGING_FACE_TOKEN") or None
        has_login = authentication_token is not None or (
            not constants.HF_HUB_DISABLE_IMPLICIT_TOKEN and get_token() is not None
        )
    if requires_authentication and not has_login:
        authentication_token = get_or_prompt_hf_token()
        if authentication_token is None:
            warnings.warn(
                f"Hugging Face repo '{repo}' requires authentication, but no "
                "HUGGING_FACE_TOKEN was available and the Hub cannot send "
                "an implicit token. Set HUGGING_FACE_TOKEN to a token with "
                "access. If you allow implicit tokens "
                "(HF_HUB_DISABLE_IMPLICIT_TOKEN is off), you can also set "
                "HF_TOKEN or run `hf auth login` (`huggingface-cli login` "
                "before huggingface_hub 0.34). The download may raise "
                "RepositoryNotFoundError or GatedRepoError (401 without a "
                "token, or 403 if the repository owner has not granted access).",
                stacklevel=2,
            )

    download = partial(
        hf_hub_download,
        repo_id=repo,
        repo_type=repo_type,
        filename=repo_filename,
        revision=version,
        local_dir=local_dir,
    )
    try:
        return download(token=authentication_token)
    except HfHubHTTPError as error:
        if not (has_login and _access_denied(error) and os.isatty(0)):
            raise
        token = getpass("Access denied. Enter a different Hugging Face token: ").strip()
        if not token:
            raise
        return download(token=token)


def get_or_prompt_hf_token() -> str | None:
    """Get the Hugging Face token from the environment, or prompt the user for it.

    The token is read from ``HUGGING_FACE_TOKEN``. The user is prompted only
    when standard input is interactive (``os.isatty(0)``), and a token entered
    there is stored in ``HUGGING_FACE_TOKEN`` for later calls in the process.

    Returns:
        str | None: The Hugging Face token, or None if not available
        and running non-interactively (e.g., in CI without secrets).

    """
    token = os.environ.get("HUGGING_FACE_TOKEN")
    # Treat empty string same as None (handles CI with missing secrets)
    if not token:
        # Check if running interactively before prompting
        if os.isatty(0):
            token = getpass(
                "Enter your Hugging Face token (or set HUGGING_FACE_TOKEN "
                "environment variable): "
            )
            # Store in env for subsequent calls in same session
            if token:
                os.environ["HUGGING_FACE_TOKEN"] = token
            else:
                # User entered empty string - return None
                return None
        else:
            # Non-interactive (CI) - return None instead of prompting
            return None

    return token
