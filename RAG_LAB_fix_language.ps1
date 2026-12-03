$ErrorActionPreference = 'Stop'
$root = 'D:\Ki1_Nam4\Hoc_Sau\GraphRAG'
$target = Join-Path $root 'rag_lab\backend\benchmark_core.py'
$python = Join-Path $root 'venv\Scripts\python.exe'
if (!(Test-Path $target)) { throw "Khong tim thay: $target" }
if (!(Test-Path $python)) { throw "Khong tim thay: $python" }
Set-Location $root
$patchFile = Join-Path $root 'rag_lab\_apply_language_fix.py'
@'
from pathlib import Path
from datetime import datetime
import py_compile

src = Path('rag_lab/backend/benchmark_core.py')
s = src.read_text(encoding='utf-8-sig')
old_call = "response = g.llm.complete(PROMPT.format(context=context or '(No retrieved evidence)', question=question)).text.strip()"
new_call = "response = g.llm.complete(_web_language_prompt(question, context or '(No retrieved evidence)')).text.strip()"
marker = 'MAX_CHUNKS, SEED_CHUNKS, GRAPH_CHUNKS = 8, 4, 4'
function = '''
# Web-only language policy: the source evidence is kept unchanged.
# This file lives inside rag_lab; the old benchmark scores are unaffected.
def _web_language_prompt(question: str, context: str) -> str:
    q = question.lower()
    vi_marks = (
        "àáạảãăằắặẳẵâầấậẩẫèéẹẻẽêềếệểễ"
        "ìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
        "ùúụủũưừứựửữỳýỵỷỹđ"
    )
    # Handles accented Vietnamese and several common unaccented queries.
    tokens = set(q.replace('?', ' ').replace(',', ' ').replace('.', ' ').split())
    plain_vi = {'nhan', 'vien', 'phai', 'lam', 'gi', 'nguoi',
                'cach', 'the', 'nao', 'cho', 'toi', 'khong', 'duoc', 've'}
    is_vi = any(c in vi_marks for c in q) or len(tokens & plain_vi) >= 3
    if is_vi:
        rule = (
            'QUY TẮC NGÔN NGỮ BẮT BUỘC: Câu hỏi là tiếng Việt. '
            'Toàn bộ câu trả lời phải viết bằng TIẾNG VIỆT tự nhiên, '
            'bao gồm tiêu đề, giải thích và các mục liệt kê. '
            'Không pha tiếng Indonesia, tiếng Malay hoặc tiếng Anh vào câu văn; '
            'chỉ giữ nguyên tên riêng, thuật ngữ thật sự cần thiết và mã trích dẫn. '
            'Tài liệu nguồn có thể viết bằng ngôn ngữ khác: hãy diễn giải '
            'bằng tiếng Việt, không sao chép nguyên câu ngoại ngữ. '
            'Nếu bằng chứng không đủ thì nói rõ không tìm thấy đủ thông tin '
            'trong tài liệu. Không tự suy đoán.'
        )
        end = 'CHỈ VIẾT CÂU TRẢ LỜI BẰNG TIẾNG VIỆT:'
    else:
        rule = (
            'MANDATORY OUTPUT LANGUAGE: Answer in the same language as '
            'the user question. For an English question, answer entirely '
            'in English. The evidence may use a different language; '
            'translate and summarize as needed. Preserve proper nouns '
            'and chunk citation IDs. If evidence is insufficient, say so. '
            'Do not invent facts.'
        )
        end = 'ANSWER IN THE LANGUAGE OF THE QUESTION:'
    base = PROMPT.format(context=context, question=question)
    return f'{rule}\\n\\n{base}\\n\\n{rule}\\n{end}\\n'

'''
if new_call in s and '_web_language_prompt' in s:
    print('Language fix already installed; no changes made.')
else:
    if s.count(old_call) != 1 or s.count(marker) != 1:
        raise RuntimeError('Unexpected benchmark_core.py version. No files changed.')
    backup = src.with_name(src.name + '.bak_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    backup.write_text(s, encoding='utf-8')
    s = s.replace(marker, function + marker, 1)
    s = s.replace(old_call, new_call, 1)
    src.write_text(s, encoding='utf-8')
    try:
        py_compile.compile(str(src), doraise=True)
    except Exception:
        src.write_text(backup.read_text(encoding='utf-8'), encoding='utf-8')
        raise
    print('Backup:', backup)
    print('Updated:', src)

# Non-LLM checks of the prompt used in the live web pipeline.
import importlib.util
spec = importlib.util.spec_from_file_location('rag_lab_language_probe', src)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
for question, expected in [
    ('Nhân viên Lotteria phải làm gì?', 'CHỈ VIẾT CÂU TRẢ LỜI BẰNG TIẾNG VIỆT:'),
    ('What is Hugging Face?', 'ANSWER IN THE LANGUAGE OF THE QUESTION:'),
    ('nhan vien lotteria phai lam gi?', 'CHỈ VIẾT CÂU TRẢ LỜI BẰNG TIẾNG VIỆT:'),
]:
    prompt = m._web_language_prompt(question, 'Evidence text')
    assert expected in prompt, question
    assert 'Evidence text' in prompt
    print('Language prompt OK:', question)
print('SUCCESS: language fix installed. Restart backend to apply.')
'@ | Set-Content -LiteralPath $patchFile -Encoding UTF8
try {
    & $python $patchFile
    if ($LASTEXITCODE -ne 0) { throw 'Language patch failed' }
} finally {
    Remove-Item -LiteralPath $patchFile -ErrorAction SilentlyContinue
}
Write-Host 'DA SUA NGON NGU. Hay khoi dong lai backend de ap dung.' -ForegroundColor Green
