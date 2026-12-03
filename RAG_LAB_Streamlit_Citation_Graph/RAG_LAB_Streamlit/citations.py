"""Highlight verified source spans; do not fabricate supporting citations."""
import html
import re


def highlight_source(text: str, verified_quote: str = "", query: str = "") -> tuple[str, str]:
    text = text or ""
    quote = (verified_quote or "").strip()
    label = "Trích dẫn do backend cung cấp"
    if quote and quote.casefold() in text.casefold():
        return _mark(text, [quote]), label
    # Keyword highlighting is a search aid, never presented as model evidence.
    words = [w for w in re.findall(r"[\wÀ-ỹ]+", query or "") if len(w) >= 5]
    words = list(dict.fromkeys(words))[:12]
    if words:
        return _mark(text, words), "Tô sáng từ khóa câu hỏi (không phải xác minh bằng chứng)"
    return html.escape(text), "Nguyên văn nguồn"


def _mark(text: str, phrases: list[str]) -> str:
    phrases = [p for p in phrases if p]
    if not phrases:
        return html.escape(text)
    patt = re.compile("|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True)), re.IGNORECASE)
    end, parts = 0, []
    for match in patt.finditer(text):
        parts.append(html.escape(text[end:match.start()]))
        parts.append('<mark class="rag-highlight">' + html.escape(match.group()) + "</mark>")
        end = match.end()
    parts.append(html.escape(text[end:]))
    return "".join(parts).replace("\n", "<br>")
