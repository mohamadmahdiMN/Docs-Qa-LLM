# Data

The raw documentation snapshot used to build this project is **not** included
in this repository (it is large and easy to re-download). What is included is
`data/chunks.jsonl` — the small chunked text file the app actually searches.
The Chroma vector database is also not included: it is generated locally and
rebuilt automatically on first start.

## Download the source documents

Run from the project root (Python standard library only, no API key needed):

```powershell
python src/fetch_docs.py
```

```bash
python src/fetch_docs.py
```

This downloads the English FastAPI Markdown documentation
(`docs/en/docs/**/*.md` from `fastapi/fastapi`, branch `master`) into
`data/raw/`. The download is pinned to the commit fetched at download time,
and the script prints that commit hash — a later re-download may therefore
differ slightly from the snapshot originally used here.

## Rebuild the chunks

```powershell
python src/chunker.py
python src/index.py
```

`src/chunker.py` turns `data/raw/` into `data/chunks.jsonl`;
`src/index.py` embeds those chunks into a local Chroma database under
`data/chroma/` (generated, not committed).

## License

The FastAPI documentation is used under its own license (MIT). See the
[FastAPI repository license](https://github.com/fastapi/fastapi/blob/master/LICENSE)
and the [FastAPI documentation source](https://github.com/fastapi/fastapi/tree/master/docs/en/docs).
This project's own code is MIT-licensed; see [../LICENSE](../LICENSE).
