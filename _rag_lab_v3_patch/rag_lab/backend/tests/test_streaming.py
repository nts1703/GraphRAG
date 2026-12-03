from types import SimpleNamespace
import sys
import types

from rag_lab.backend.language import detect_question_language, answer_prompt
from rag_lab.backend import streaming, ingest


def test_language_is_based_on_question_not_english_evidence():
    prompt, code = answer_prompt(
        'Nhân viên Lotteria cần làm gì?',
        '[CHUNK: x] Employees must wear uniforms and keep food safe.')
    assert code == 'vi'
    assert 'Vietnamese' in prompt
    assert 'Employees must wear uniforms' in prompt
    assert 'Never switch to Indonesian' in prompt


def test_unaccented_vietnamese_question():
    assert detect_question_language('nhan vien lotteria phai lam gi?')[0] == 'vi'


def test_english_question_with_nonenglish_evidence():
    prompt, code = answer_prompt('What should employees do?', 'Nhân viên phải vệ sinh khu bếp.')
    assert code == 'en'
    assert 'English' in prompt
    assert 'Nhân viên phải vệ sinh' in prompt


def test_native_ollama_stream_true_and_gpu_options(monkeypatch):
    calls=[]
    class Client:
        def __init__(self, **kwargs):
            calls.append(('init',kwargs))
        def generate(self, **kwargs):
            calls.append(('generate', kwargs))
            yield {'response': 'Xin '}
            yield SimpleNamespace(response='chào')
            yield {'response': '', 'done': True}
    fake=types.ModuleType('ollama')
    fake.Client=Client
    monkeypatch.setitem(sys.modules,'ollama',fake)
    graph=SimpleNamespace(llm=SimpleNamespace(model='qwen2.5:3b', temperature=0.1,
        additional_kwargs={'num_ctx':4096,'num_predict':700,'num_gpu':-1},request_timeout=400),
        OLLAMA_BASE_URL='http://127.0.0.1:11434', OLLAMA_NUM_GPU=-1)
    assert ''.join(streaming._stream_ollama(graph,'Test prompt')) == 'Xin chào'
    request=dict(calls[-1][1])
    assert request['stream'] is True
    assert request['model']=='qwen2.5:3b'
    assert request['options']['num_gpu']==-1
    assert request['options']['num_ctx']==4096


def test_answer_stream_emits_tokens_without_touching_source(monkeypatch):
    source={'chunk_id':'c1','file_name':'safety.pdf', 'text':'Employees must wear uniforms.', 'score':.8,'origin':'FAISS'}
    def fake_retrieve(*args):
        return [source],[source],[],[],[], '',{'hyde_s':0, 'vector_s':0.1,'graph_s':0}
    monkeypatch.setattr(streaming.core,'retrieve',fake_retrieve)
    monkeypatch.setattr(streaming, '_stream_ollama', lambda graph, prompt: iter(['Nhân viên ', 'phải mặc đồng phục.']))
    events=[]
    result=streaming.answer_stream(object(),'Nhân viên phải làm gì?','naive',None,None,None,None,
                                   lambda event,data: events.append((event,data)))
    assert ''.join(x['delta'] for e,x in events if e=='token') == 'Nhân viên phải mặc đồng phục.'
    assert result['retrieved_chunks'][0]['text'] == source['text']
    assert result['response'] == 'Nhân viên phải mặc đồng phục.'
    assert result['language_code']=='vi'


def test_job_progress_shows_sub_file_fraction():
    manager=ingest.IngestionManager()
    manager.jobs['job']={'state':'running','processed':1,'total':3,'files':[
        {'name':'one.pdf'}, {'name':'two.pdf'}, {'name':'three.pdf'}]}
    manager._phase('job','two.pdf','embedding',25,'embedding 3/12')
    status=manager.job_status('job')
    assert status['current_percent']==25
    assert status['overall_percent']==round(100*(1+.25)/3,2)
    assert status['files'][1]['percent']==25
    assert status['files'][1]['phase']=='embedding'
