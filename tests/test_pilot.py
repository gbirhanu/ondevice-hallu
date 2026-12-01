"""Checks of the pilot test set (step 16) and of "pilotgen" (step 17) with a made-up answering model.
CPU, no downloads. Run: python -m pytest tests -q"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest import mock
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run  # noqa: E402
from odh import distill, pilot  # noqa: E402


class PilotFile(unittest.TestCase):
    def test_the_questions_are_final_and_complete(self):
        qs = pilot.load_questions()
        examples = pilot.load_questions(statuses=('example',))
        self.assertEqual(len(qs), 101)
        self.assertEqual(sum(q['domain'] == 'course' for q in qs), 34)
        self.assertEqual(sum(q['domain'] == 'health' for q in qs), 33)
        self.assertEqual(sum(q['domain'] == 'database' for q in qs), 34)
        self.assertEqual([q['id'] for q in examples], ['x01-q1', 'x02-q1'])
        self.assertEqual(len({q['id'] for q in qs + examples}), 103)
        self.assertFalse({q['doc_id'] for q in examples} & {q['doc_id'] for q in qs})   # examples have their own passages
        for q in qs + examples:
            self.assertIn(q['answerable'], ('yes', 'partly', 'no'))
            self.assertTrue(q['question'].endswith('?'), q['id'])
            self.assertGreater(len(q['passage'].split()), 200, q['id'])
            self.assertTrue(q['source'] and q['licence'] and q['reference_answer'], q['id'])
            doc = ROOT / 'pilot' / 'documents' / q['domain'] / f"{q['doc_id']}.md"
            self.assertIn(' '.join(q['passage'].split()), ' '.join(doc.read_text(encoding='utf-8').split()), q['id'])

    def test_the_marking_set_is_every_answer_with_content_and_hides_the_models(self):
        answers = pilot.load_answers(ROOT / 'pilot' / 'answers.jsonl')
        key = json.loads((ROOT / 'pilot' / 'marking_key.json').read_text(encoding='utf-8'))
        with_content = {k for k, r in answers.items() if not pilot.is_bare_refusal(r['answer'])}
        self.assertEqual(len(answers), 67 * 4)
        self.assertEqual(set(key['key'].values()), with_content)
        self.assertEqual(len(key['practice']), 10)
        self.assertTrue(set(key['practice']) | set(key['guide_examples']) <= set(key['key']))
        page = (ROOT / 'pilot' / 'marker' / 'data.json').read_text(encoding='utf-8')
        for name in ('qwen', 'smollm', 'granite'):
            self.assertNotIn(name, page.lower())
        data = json.loads(page)
        self.assertEqual([a['m'] for a in data['answers']], list(key['key']))
        for a in data['answers']:
            self.assertEqual(a['text'], answers[key['key'][a['m']]]['answer'])

    def test_the_marking_sample_keeps_two_answers_per_question_and_the_practice(self):
        answers = pilot.load_answers(ROOT / 'pilot' / 'answers.jsonl')
        key = json.loads((ROOT / 'pilot' / 'marking_key.json').read_text(encoding='utf-8'))
        practice = [key['key'][m] for m in key['practice']]
        qs = pilot.load_questions()
        sample = pilot.marking_sample(answers, qs, keep=practice)
        self.assertEqual(len(sample), 133)                       # the 67 first questions: 46 x 2 + 20 x 2 + 1
        self.assertTrue(set(practice) <= set(sample))
        per_q = {}
        for a in sample:
            self.assertFalse(pilot.is_bare_refusal(answers[a]['answer']))
            per_q[answers[a]['question_id']] = per_q.get(answers[a]['question_id'], 0) + 1
        self.assertLessEqual(max(per_q.values()), 2)
        shuffled = dict(reversed(list(answers.items())))         # the order of the file does not matter
        self.assertEqual(pilot.marking_sample(shuffled, qs, keep=practice), sample)
        fake = {'d01-q1/g': {'question_id': 'd01-q1', 'answer': 'x'}, 'd01-q2/g': {'question_id': 'd01-q2', 'answer': 'y'},
                'd02-q1/g': {'question_id': 'd02-q1', 'answer': 'z'}}
        extra = pilot.practice_extra(list(fake), fake, qs)
        self.assertEqual(len(extra), 2)
        self.assertEqual(len({fake[a]['question_id'] for a in extra}), 2)

    def test_the_prompt_follows_ragtruth(self):
        text = pilot.prompt_of('What is X?', 'X is a letter.')
        self.assertTrue(text.startswith('Briefly answer the following question:\nWhat is X?\nBear in mind that your '
                                        'response should be strictly based on the following passage:\npassage 1:X is'))
        self.assertTrue(text.endswith('please reply with: "Unable to answer based on given passages."\noutput:'))
        self.assertTrue(pilot.is_refusal('Unable to answer based on given passages.'))
        self.assertTrue(pilot.is_refusal('I am unable to answer based on given  passage.'))
        self.assertFalse(pilot.is_refusal('X is a letter.'))
        self.assertTrue(pilot.is_bare_refusal('"Unable to answer based on given passages."'))
        self.assertTrue(pilot.is_bare_refusal('Unable to answer based on given passages'))
        self.assertFalse(pilot.is_bare_refusal('There are four. Unable to answer based on given passages.'))


def fake_generate(model, tok, prompts, max_new_tokens=450, seed=0, **kwargs):
    """Answers 'Answer to <question>'. A prompt about logic bombs stops at the token limit on the first try."""
    out = []
    for p in prompts:
        question = p.split('\n')[1]
        if 'antivirus' in question:
            out.append({'answer': 'Unable to answer based on given passages.', 'finished': True, 'new_tokens': 9})
        elif 'logic bomb' in question and seed == 1000:
            out.append({'answer': 'loop ' * 50, 'finished': False, 'new_tokens': max_new_tokens})
        else:
            out.append({'answer': f'Answer to {question}', 'finished': True, 'new_tokens': 12})
    return out


class PilotAnswers(unittest.TestCase):
    def setUp(self):
        self.work = ROOT / 'work_test' / ('p-' + uuid.uuid4().hex)
        self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)
        self.p = run.paths(str(self.work))
        self.args = argparse.Namespace(questions=None, generators=['qwen2.5-0.5b', 'smollm2-1.7b'], redo=False,
                                       attempts=3, max_new_tokens=450)

    def test_every_question_gets_one_answer_per_model_and_finished_work_is_kept(self):
        loads = []
        with mock.patch.object(distill, 'load_small_generator',
                               lambda hf_id, dev, **kw: loads.append((hf_id, kw.get('float32'))) or (None, None)), \
                mock.patch.object(distill, 'generate', fake_generate), mock.patch.object(run, 'device', lambda: 'cpu'):
            run.cmd_pilotgen(self.args, self.p)
            rows = list(pilot.load_answers(Path(self.p['pilot']) / 'answers.jsonl').values())
            self.assertEqual(len(rows), 103 * 2)                                         # 101 questions + 2 examples
            self.assertEqual(loads, [('Qwen/Qwen2.5-0.5B-Instruct', False), ('HuggingFaceTB/SmolLM2-1.7B-Instruct', False)])
            bomb = [r for r in rows if r['question_id'] == 'c03-q2']
            self.assertTrue(all(r['finished'] and r['attempts'] == 2 for r in bomb))     # written again
            self.assertTrue(all(r['attempts'] == 1 for r in rows if r['question_id'] != 'c03-q2'))
            self.assertTrue(rows[0]['prompt'].startswith('Briefly answer the following question:'))
            run.cmd_pilotgen(self.args, self.p)                                          # nothing new to do
            self.assertEqual(len(loads), 2)
        stats = json.loads((Path(self.p['results']) / 'pilot_answers.json').read_text())['generators']
        self.assertEqual(stats['qwen2.5-0.5b']['refused']['no'], 1)                       # the antivirus question
        self.assertEqual(stats['qwen2.5-0.5b']['retried'], 1)
        self.assertEqual(stats['qwen2.5-0.5b']['asked'], {'yes': 77, 'partly': 12, 'no': 12})  # examples not counted
        self.assertEqual(stats['qwen2.5-0.5b']['to_mark'], 100)                          # all but the bare refusal
        self.assertIn('| qwen2.5-0.5b | 101 | 100 |', (Path(self.p['results']) / 'pilot_answers.md').read_text())

    def test_granite_is_a_default_answer_writer_and_loads_in_full_precision(self):
        self.args.generators = None
        loads = []
        with mock.patch.object(distill, 'load_small_generator',
                               lambda hf_id, dev, **kw: loads.append((hf_id, kw.get('float32'))) or (None, None)), \
                mock.patch.object(distill, 'generate', fake_generate), mock.patch.object(run, 'device', lambda: 'cpu'):
            run.cmd_pilotgen(self.args, self.p)
        self.assertEqual([g for g, _ in loads][-1], 'ibm-granite/granite-3.3-2b-instruct')
        self.assertEqual(dict(loads)['ibm-granite/granite-3.3-2b-instruct'], True)
        self.assertEqual(len(pilot.load_answers(Path(self.p['pilot']) / 'answers.jsonl')), 103 * 4)

    def test_an_unknown_model_is_refused(self):
        self.args.generators = ['no-such-model']
        with self.assertRaisesRegex(SystemExit, 'Unknown answering model'):
            run.cmd_pilotgen(self.args, self.p)


if __name__ == '__main__':
    unittest.main()
