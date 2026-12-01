"""The pilot test set (PLAN.md steps 16-20): questions over course notes (computer security, databases) and health
guidelines,
answered by phone-sized models and marked word by word by two people. It is a test set only.

pilot/questions.jsonl holds the questions with their passages (step 16). Step 17 asks each phone-sized
model every question with RAGTruth's question-answering prompt, so that the answers look like the ones
the checkers were trained and tested on, and saves the answers in <work-dir>/pilot/answers.jsonl.
"""
import hashlib
import json
import os
import re

# The phone-sized models that answer the pilot questions. Granite was added on 28 November because
# Qwen2.5-0.5B replied "Unable to answer based on given passages." to 66 of the 67 questions.
GENERATORS = ['qwen2.5-0.5b', 'qwen2.5-1.5b', 'smollm2-1.7b', 'granite-3.3-2b']
QUESTIONS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pilot', 'questions.jsonl')
REFUSAL = 'Unable to answer based on given passages.'

# The marking sample (rule of 1 December 2026, EVALUATION.md section 9): the annotators mark at most PER_QUESTION
# answers to each question, so that about 200 answers over all 101 questions are marked instead of about 270.
SAMPLE_SALT = 'pilot-marking-sample-2026-12-01'
PER_QUESTION = 2


def load_questions(path=QUESTIONS, statuses=('final',)):
    """The questions of the pilot set with one of the given statuses, in file order. 'final': the scored
    questions; 'example': the two worked examples shown on the marking page, answered like the others but never
    scored."""
    with open(path, encoding='utf-8') as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if r.get('status') in statuses]


def prompt_of(question, passage):
    """RAGTruth's question-answering prompt (as in its source_info.jsonl), with one passage instead of three.
    The last sentence is RAGTruth's own, word for word."""
    return ('Briefly answer the following question:\n'
            f'{question}\n'
            'Bear in mind that your response should be strictly based on the following passage:\n'
            f'passage 1:{passage}\n\n'
            'In case the passages do not contain the necessary information to answer the question, '
            f'please reply with: "{REFUSAL}"\n'
            'output:')


def is_refusal(answer):
    """True when the answer says that the passage does not answer the question (RAGTruth's reply)."""
    return 'unable to answer based on given passage' in ' '.join(answer.lower().split())


def is_bare_refusal(answer):
    """True when the answer is only RAGTruth's refusal sentence. Such an answer makes no claim, so the annotators
    do not mark it; it counts as an answer without errors."""
    return re.sub(r'[\s"\'\u201c\u201d.]+', ' ', answer.lower()).strip() == 'unable to answer based on given passages'


def answer_id(question_id, generator):
    return f'{question_id}/{generator}'


def load_answers(path):
    """{answer id: row} of the answers saved so far."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as fh:
        return {r['id']: r for r in map(json.loads, (line for line in fh if line.strip()))}


def save_answers(path, rows):
    """All answers, one per line, written to a temporary file first so a stopped run never leaves half a file."""
    with open(path + '.tmp', 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(path + '.tmp', path)


def summary(rows, questions, generators):
    """Counts per answering model: answers, unfinished ones, refusals by whether the passage answers the
    question (yes / partly / no), and the mean length in words."""
    label = {q['id']: q['answerable'] for q in questions}
    out = {}
    for g in generators:
        rs = [r for r in rows if r['generator'] == g]
        if not rs:
            continue
        words = [len(r['answer'].split()) for r in rs]
        refused = {a: sum(1 for r in rs if label[r['question_id']] == a and is_refusal(r['answer']))
                   for a in ('yes', 'partly', 'no')}
        asked = {a: sum(1 for r in rs if label[r['question_id']] == a) for a in ('yes', 'partly', 'no')}
        out[g] = {'answers': len(rs), 'to_mark': sum(1 for r in rs if not is_bare_refusal(r['answer'])),
                  'unfinished': sum(1 for r in rs if not r['finished']),
                  'retried': sum(1 for r in rs if r['attempts'] > 1),
                  'refused': refused, 'asked': asked, 'mean_words': round(sum(words) / len(words), 1)}
    return out


def _rank(answer_id, purpose='marking'):
    """A fixed pseudo-random order of answers: sha256 of the salt, the purpose and the answer id."""
    return hashlib.sha256(f'{SAMPLE_SALT}/{purpose}/{answer_id}'.encode('utf-8')).hexdigest()


def marking_sample(answers, questions, keep=(), per_question=PER_QUESTION):
    """Ids of the answers the annotators mark, in question order. For every question: its answers with content
    (not only the bare refusal); when there are more than per_question, the answers in `keep` (the practice answers)
    come first and the rest follow in the fixed order of _rank, up to per_question. Bare refusals are never marked
    and always count as answers without errors."""
    keep = set(keep)
    by_q = {}
    for aid, r in answers.items():
        if not is_bare_refusal(r['answer']):
            by_q.setdefault(r['question_id'], []).append(aid)
    out = []
    for q in questions:
        ids = sorted(by_q.get(q['id'], []), key=lambda a: (a not in keep, _rank(a)))
        out += ids[:max(per_question, sum(a in keep for a in ids))]
    return out


def practice_extra(sample, answers, questions, domain='database', n=2):
    """The n answers added to the practice round from one domain (rule of 1 December 2026): the first n answers of
    the marking sample in that domain, in the fixed order of _rank with purpose 'practice', from different questions."""
    dom = {q['id'] for q in questions if q['domain'] == domain}
    out, seen = [], set()
    for aid in sorted((a for a in sample if answers[a]['question_id'] in dom), key=lambda a: _rank(a, 'practice')):
        qid = answers[aid]['question_id']
        if qid not in seen:
            out.append(aid)
            seen.add(qid)
        if len(out) == n:
            break
    return out
