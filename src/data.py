"""Download and load the YouTube Spam Collection dataset (UCI, CC BY 4.0).

Source: Alberto, T.C., Lochter, J.V. & Almeida, T.A. (2015). TubeSpam: Comment Spam
Filtering on YouTube. https://archive.ics.uci.edu/dataset/380/youtube+spam+collection
"""
from pathlib import Path
import io
import re
import urllib.error
import urllib.request
import zipfile

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip"
VIDEO_FILES = {
    "Youtube01-Psy.csv": "Psy",
    "Youtube02-KatyPerry.csv": "Katy Perry",
    "Youtube03-LMFAO.csv": "LMFAO",
    "Youtube04-Eminem.csv": "Eminem",
    "Youtube05-Shakira.csv": "Shakira",
}


def download_dataset(raw_dir: Path) -> None:
    """Download the five CSV files into raw_dir if they are not there yet."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if all((raw_dir / name).exists() for name in VIDEO_FILES):
        print("Dataset already downloaded.")
        return
    print(f"Downloading dataset from {DATA_URL} ...")
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
    except urllib.error.URLError as err:
        if "CERTIFICATE_VERIFY_FAILED" not in str(err):
            raise RuntimeError(
                f"Download failed ({err}). Check your internet connection, or download the zip "
                f"manually from {DATA_URL} and extract the 5 CSV files into {raw_dir.resolve()}") from err
        # Some Windows Python installs lack root certificates: retry with certifi's bundle
        import ssl, certifi
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(request, timeout=60, context=context) as response:
            payload = response.read()
    archive = zipfile.ZipFile(io.BytesIO(payload))
    for member in archive.namelist():
        name = Path(member).name
        if name in VIDEO_FILES and "__MACOSX" not in member:
            (raw_dir / name).write_bytes(archive.read(member))
    missing = [n for n in VIDEO_FILES if not (raw_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"Could not find {missing} in the downloaded archive.")
    print("Saved:", ", ".join(VIDEO_FILES))


def load_dataset(raw_dir: Path) -> pd.DataFrame:
    """Combine the five per-video CSVs into one DataFrame with a 'video' column."""
    frames = []
    for name, video in VIDEO_FILES.items():
        frame = pd.read_csv(Path(raw_dir) / name, encoding="utf-8")
        frame.columns = [c.strip().upper() for c in frame.columns]
        frame = frame.rename(columns={"TAG": "CLASS"})  # some copies call the label TAG
        frame["VIDEO"] = video
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"COMMENT_ID": "comment_id", "AUTHOR": "author", "DATE": "date",
                            "CONTENT": "comment", "CLASS": "spam", "VIDEO": "video"})
    return df[["comment_id", "video", "author", "date", "comment", "spam"]]


URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+|\S+\.(com|net|org|ly|be)\S*)", re.I)


def clean_text(text: str) -> str:
    """Lower-case, replace links with a 'urltoken' word, strip HTML and extra symbols."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)           # html tags such as <br />
    text = URL_PATTERN.sub(" urltoken ", text)      # every link becomes one token
    text = re.sub(r"\d+", " numtoken ", text)       # numbers -> one token
    text = re.sub(r"[^a-z\s]", " ", text)           # keep letters only
    return re.sub(r"\s+", " ", text).strip()
