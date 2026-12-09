"""Downloads into `./datasets`, each file fetched once."""

import shutil
from pathlib import Path
from urllib.request import Request, urlopen

DATASETS_DIRECTORY = Path("datasets")


def download(url: str, destination: Path, byte_limit: int | None = None) -> Path:
    """Fetches a file unless it is already there.

    Args:
        url: Where the file lives.
        destination: Where to keep it.
        byte_limit: Fetch only this many bytes from the start of the file.

    Returns:
        `destination`.
    """
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Written under another name first, so an interrupted download is never mistaken for the file.
        unfinished = destination.with_name(destination.name + ".part")
        with urlopen(Request(url, headers={"Range": f"bytes=0-{byte_limit - 1}"} if byte_limit else {})) as response, unfinished.open("wb") as unfinished_file:
            shutil.copyfileobj(response, unfinished_file)
        unfinished.rename(destination)
    return destination
