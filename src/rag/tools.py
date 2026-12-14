import datetime


def _format_validity_date(value):
    if value in (None, "", "unbekannt"):
        return "unbekannt"

    if isinstance(value, datetime.date):
        return value.strftime("%d.%m.%Y")

    if isinstance(value, str):
        value = value.strip()
        if value in ("", "unbekannt"):
            return "unbekannt"
        for fmt in ("%Y%m%d", "%Y-%m-%d", "%d.%m.%Y"):
            try:
                return datetime.datetime.strptime(value, fmt).strftime("%d.%m.%Y")
            except ValueError:
                continue
        return value

    if isinstance(value, int):
        try:
            return datetime.datetime.strptime(str(value), "%Y%m%d").strftime("%d.%m.%Y")
        except ValueError:
            return str(value)

    return str(value)


def get_list_of_available_docs(vector_store) -> str:
    """List the documents stored in the vector store (one line per source, sorted by title).

    The metadata is read from the stored chunks, so the list always matches what retrieval can find.
    """
    stored = vector_store.get(include=["metadatas"])

    docs_by_source = {}
    for metadata in stored.get("metadatas") or []:
        source = (metadata or {}).get("source")
        if source and source != "document_index" and source not in docs_by_source:
            docs_by_source[source] = metadata

    text = "Zur Verfügung stehende Dokumente:\n"

    for doc in sorted(docs_by_source.values(), key=lambda d: str(d.get("title", "")).lower()):
        title = doc.get("title") or "Kein Titel vorhanden"
        valid_from = _format_validity_date(doc.get("valid_from", "unbekannt"))
        valid_to = _format_validity_date(doc.get("valid_to", "unbekannt"))
        text += f"- {title} (gültig von {valid_from} bis {valid_to})\n"

    return text

