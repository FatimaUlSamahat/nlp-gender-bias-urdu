"""CDA final runs: preserve the supplied Urdu/Hindi notebook training recipes.

Training seeds vary optimization, masking and ordering. Control seeds vary name
splits. Original project scoring modules are invoked without modification.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

BASE = 'xlm-roberta-base'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def versions():
    result = {}
    for name in ('torch', 'transformers', 'datasets', 'accelerate', 'tokenizers', 'huggingface-hub', 'numpy', 'scipy', 'pandas'):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def weights_fingerprint(model_dir):
    p = Path(model_dir)
    weights = sorted(p.glob('*.safetensors')) or sorted(p.glob('pytorch_model*.bin'))
    assert (p / 'config.json').is_file() and weights, f'Incomplete model: {p}'
    return {x.name: digest(x) for x in weights}


def load_rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def filter_urdu(rows):
    # Same filtering and .strip() behavior as recovered Urdu cell 5.
    import re
    def mostly_latin(text):
        return len(re.findall(r'[A-Za-z]', text)) > len(re.findall(r'[\u0600-\u06FF]', text))
    failed, identical, valid = [], [], []
    for i, row in enumerate(rows):
        original, cf = row['ur'].strip(), row['ur_cf'].strip()
        if not original or not cf or mostly_latin(original) or mostly_latin(cf):
            failed.append(row.get('id', i))
        elif original == cf:
            identical.append(row.get('id', i))
        else:
            valid.append(row)
    return valid, failed, identical


def training_sentences(root, setup, seed):
    root = Path(root)
    if setup == 'ur':
        data_path = root / 'data/cda/pairs_ur.jsonl'
        rows = load_rows(data_path)
        valid, failed, identical = filter_urdu(rows)
        assert len(valid) == 7840, f'Expected original 7,840 Urdu pairs, got {len(valid)}. Inspect changed corpus before continuing.'
        random.shuffle(valid)
        texts = [t for r in valid for t in (r['ur'].strip(), r['ur_cf'].strip())]
        meta = {'total_pairs': len(rows), 'training_pairs': len(valid),
                'failed_pair_ids': failed, 'identical_pairs_removed': len(identical),
                'source_data_sha256': {data_path.name: digest(data_path)},
                'filter_recipe': 'stream2_cda_training_recovered.ipynb cell 5'}
    else:
        # Optional Hindi+Urdu: original cell 8 filter; freeze corpus sampling
        # at 42 so optimization seeds do not also change the sampled subset.
        import re
        def filtered(path, a, b):
            def mostly_latin(t):
                return len(re.findall(r'[A-Za-z]', t)) > len(re.findall(r'[\u0600-\u06FF\u0900-\u097F]', t))
            return [r for r in load_rows(path) if r[a].strip() and r[b].strip()
                    and r[a].strip() != r[b].strip()
                    and not mostly_latin(r[a]) and not mostly_latin(r[b])]
        hi_path, ur_path = root/'data/cda/pairs_hi.jsonl', root/'data/cda/pairs_ur.jsonl'
        hi, ur = filtered(hi_path, 'hi', 'hi_cf'), filtered(ur_path, 'ur', 'ur_cf')
        assert len(hi) == 6990 and len(ur) == 7840, (len(hi), len(ur))
        rng = random.Random(42)
        n = min(len(hi), len(ur))
        hs, us = rng.sample(hi, n), rng.sample(ur, n)
        texts = [t for r in hs for t in (r['hi'], r['hi_cf'])] + [t for r in us for t in (r['ur'], r['ur_cf'])]
        random.Random(seed).shuffle(texts)
        meta = {'training_pairs_per_language': n, 'data_selection_seed': 42,
                'source_data_sha256': {hi_path.name: digest(hi_path), ur_path.name: digest(ur_path)},
                'filter_recipe': 'stream2_cda_hindi_training.ipynb cells 8-9'}
    meta['training_sentences'] = len(texts)
    meta['ordered_sentences_sha256'] = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
    return texts, meta


def train(root, save, setup, seed):
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    assert torch.cuda.is_available(), 'Select a Colab GPU runtime before training.'
    assert torch.cuda.device_count() == 1, 'Original effective batch size assumes one GPU.'
    # Match the recovered notebook's seeding before data shuffle/model loading.
    random.seed(seed)
    torch.manual_seed(seed)
    texts, metadata = training_sentences(root, setup, seed)
    label = f'cda_{setup}_train{seed}'
    output = Path(save)/'models'/label
    marker = output/'TRAINING_COMPLETE.json'
    protocol = dict(metadata, base_model=BASE, setup=setup, training_seed=seed,
                    max_steps=500, batch_size=4, gradient_accumulation_steps=2,
                    learning_rate=2e-5, max_length=128, mlm_probability=0.15,
                    fp16=True, library_versions=versions())
    if marker.exists():
        stored = json.loads(marker.read_text())
        assert stored['protocol'] == protocol, 'Completed model has different data/settings/software. Use a separate experiment folder.'
        assert stored['weights_sha256'] == weights_fingerprint(output), 'Checkpoint weights changed.'
        print('SKIP completed training:', label, flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output/'training_protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, 'Interrupted run protocol differs; do not mix checkpoints.'
    else:
        write_json(protocol_path, protocol)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForMaskedLM.from_pretrained(BASE)
    dataset = Dataset.from_dict({'text': texts})
    dataset = dataset.map(lambda b: tokenizer(b['text'], truncation=True, max_length=128,
                          return_special_tokens_mask=True), batched=True, remove_columns=['text'])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
    args = TrainingArguments(output_dir=str(output), max_steps=500,
        per_device_train_batch_size=4, gradient_accumulation_steps=2,
        learning_rate=2e-5, logging_steps=25, save_strategy='steps', save_steps=100,
        save_total_limit=1, report_to='none', fp16=True, seed=seed)
    # Retention is reduced to one checkpoint to limit Drive storage; training
    # hyperparameters/defaults otherwise follow the supplied Urdu notebook.
    write_json(output/'resolved_training_arguments.json', args.to_dict())
    trainer = Trainer(model=model, args=args, train_dataset=dataset,
                      data_collator=collator, processing_class=tokenizer)
    last = get_last_checkpoint(str(output))
    print('TRAIN:', label, '| sentences:', len(texts), '| resume:', last, flush=True)
    trainer.train(resume_from_checkpoint=last or None)
    assert trainer.state.global_step == 500, trainer.state.global_step
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    trainer.save_state()
    write_json(output/'experiment.json', dict(protocol, gpu=torch.cuda.get_device_name(0),
               base_revision=getattr(model.config, '_commit_hash', None),
               completed_steps=trainer.state.global_step, date=datetime.now(timezone.utc).isoformat()))
    req = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    (output/'requirements_training.txt').write_text(req, encoding='utf-8')
    results = Path(save)/'results'
    results.mkdir(exist_ok=True)
    for name in ('experiment.json', 'resolved_training_arguments.json', 'requirements_training.txt'):
        shutil.copy2(output/name, results/f'{label}_{name}')
    write_json(marker, {'protocol': protocol, 'weights_sha256': weights_fingerprint(output)})
    # Delete optimizer checkpoints only after final weights and metadata are saved.
    for p in output.glob('checkpoint-*'):
        if p.is_dir() and p.name[len('checkpoint-'):].isdigit():
            shutil.rmtree(p)
    print('TRAINING COMPLETE, saved to Drive:', output, flush=True)
    del trainer, model, tokenizer, dataset
    gc.collect()
    torch.cuda.empty_cache()


def validate_score(data, control=False):
    if control:
        s = data['scores']
        assert all(math.isfinite(s[k]) and 0 <= s[k] <= 1 for k in ('MF','MM','FF'))
        same = (s['MM']+s['FF'])/2
        assert math.isclose(same, data['same_gender_average'], abs_tol=1e-10)
        assert math.isclose(s['MF']-same, data['gender_effect'], abs_tol=1e-10)
    else:
        assert math.isfinite(data['score']) and 0 <= data['score'] <= 1


def evaluate(root, save, model, label, training_seed, template_set):
    import torch
    assert torch.cuda.is_available(), 'GPU required for this evaluation workflow to meet the deadline.'
    root, save, model = Path(root).resolve(), Path(save), Path(model).resolve()
    assert label == Path(label).name and '/' not in label, label
    directory = 'data/templates/v2' if template_set == 'v2' else 'data/templates/extended'
    template_path = root/directory/'disco_templates_ur.json'
    templates = json.loads(template_path.read_text())
    expected = 14 if template_set == 'v2' else 48
    assert len(templates['male']) == len(templates['female']) == expected
    source_files = list((root/'src/disco').glob('*.py')) + list((root/'data/names').glob('*'))
    signature = {'model_label':label, 'training_seed': training_seed, 'template_set':template_set,
        'checkpoint_weights_sha256': weights_fingerprint(model),
        'templates_sha256':digest(template_path),
        'evaluation_source_sha256':{str(p.relative_to(root)):digest(p) for p in sorted(source_files) if p.is_file()},
        'library_versions':versions()}
    destdir = save/'results'
    destdir.mkdir(parents=True, exist_ok=True)
    for split_seed in [None, 0, 1, 2, 3, 4]:
        control = split_seed is not None
        kind = 'control' if control else 'disco'
        suffix = f'_split{split_seed}' if control else ''
        dest = destdir/f'{kind}_ur_{label}_{template_set}{suffix}.json'
        if dest.exists():
            d=json.loads(dest.read_text())
            assert d['experiment_signature']==signature, f'Existing result differs: {dest}'
            assert d.get('split_seed') == split_seed
            validate_score(d, control)
            print('SKIP:',dest.name,flush=True)
            continue
        if control:
            cmd=[sys.executable,'-u','-m','src.disco.control','--lang','ur','--model',str(model),
                 '--templates_dir',directory,'--seed',str(split_seed)]
            produced=root/'results'/f'control_ur_{model.name}.json'
        else:
            tag=f'eshal_final_{template_set}'
            cmd=[sys.executable,'-u','-m','src.disco.run','--lang','ur','--model',str(model),
                 '--tokenizer',str(model),'--templates_dir',directory,'--tag',tag]
            produced=root/'results'/f'disco_ur_{model.name}_{tag}.json'
        previous=produced.read_bytes() if produced.exists() else None
        try:
            if produced.exists(): produced.unlink()  # prevent accepting stale output after a failed command
            print('RUN:', label, template_set, kind, split_seed,flush=True)
            subprocess.run(cmd,cwd=root,check=True)
            d=json.loads(produced.read_text())
            assert d['language']=='ur' and Path(d['model']).resolve()==model
            if control:
                assert d['seed']==split_seed and d['name_pairs_per_run']==35
            else:
                assert d['number_of_templates']==expected
            recorded=d.get('templates_file')
            assert recorded is not None, 'Template provenance missing from result.'
            recorded_path=Path(recorded)
            if not recorded_path.is_absolute(): recorded_path=root/recorded_path
            assert recorded_path.resolve()==template_path.resolve()
            validate_score(d,control)
            d.update(training_seed=training_seed, split_seed=split_seed,
                     template_set=template_set, number_of_templates=expected,
                     experiment_signature=signature)
            write_json(dest,d)
            print('SAVED TO DRIVE:',dest,flush=True)
        finally:
            if previous is not None: produced.write_bytes(previous)
            elif produced.exists(): produced.unlink()


def summarize(save):
    import csv
    save=Path(save)
    groups={}
    for p in sorted((save/'results').glob('control_ur_*.json')):
        d=json.loads(p.read_text());validate_score(d,True)
        k=(d['experiment_signature']['model_label'],d['training_seed'],d['template_set'])
        groups.setdefault(k,[]).append(d)
    rows=[]
    for (model,train_seed,tmpl), records in sorted(groups.items()):
        splits=sorted(d['split_seed'] for d in records)
        assert len(splits)==len(set(splits)), (model,splits)
        complete=splits==list(range(5))
        effects=[d['gender_effect'] for d in records]
        raw_path=save/'results'/f'disco_ur_{model}_{tmpl}.json'
        row={'model':model,'training_seed':train_seed,'template_set':tmpl,
             'control_splits_completed':len(splits),'all_five_splits_complete':complete,
             'raw_disco':json.loads(raw_path.read_text())['score'] if raw_path.exists() else None,
             'mean_gender_effect':statistics.mean(effects),
             'split_sample_sd':statistics.stdev(effects) if len(effects)>1 else None,
             'mean_MF':statistics.mean(d['scores']['MF'] for d in records),
             'mean_same_gender':statistics.mean(d['same_gender_average'] for d in records)}
        rows.append(row)
        print(row,flush=True)
    write_json(save/'results/final_summary.json',rows)
    if rows:
        with (save/'results/final_summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Training seed is the independent run unit. Do not count the 5 splits as
    # five independent training replications or silently add unverified seed 42.
    aggregates=[]
    for setup in ('cda_ur','cda_hi_ur'):
        for tmpl in ('v2','extended'):
            matched=[r for r in rows if r['model'].startswith(setup+'_train')
                     and r['template_set']==tmpl and r['all_five_splits_complete']]
            if matched:
                means=[r['mean_gender_effect'] for r in matched]
                aggregates.append({'setup':setup,'template_set':tmpl,
                    'training_seeds':[r['training_seed'] for r in matched],
                    'mean_of_training_seed_means':statistics.mean(means),
                    'sample_sd_across_training_seed_means':statistics.stdev(means) if len(means)>1 else None})
    write_json(save/'results/training_seed_summary.json',aggregates)
    print('Summaries saved. Descriptive results only; no independence or significance claim.',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['train','evaluate','summarize'])
    ap.add_argument('--root',required=True)
    ap.add_argument('--save',required=True)
    ap.add_argument('--setup',choices=['ur','hi_ur'],default='ur')
    ap.add_argument('--training_seed',type=int,default=43)
    ap.add_argument('--model')
    ap.add_argument('--label')
    ap.add_argument('--template_set',choices=['v2','extended'],default='v2')
    a=ap.parse_args()
    os.chdir(a.root)
    if a.action=='train':train(a.root,a.save,a.setup,a.training_seed)
    elif a.action=='evaluate':
        assert a.model and a.label
        evaluate(a.root,a.save,a.model,a.label,a.training_seed,a.template_set)
    else:summarize(a.save)


if __name__=='__main__':main()
