"""Run the four experiments in a separate directory under runs/."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs' / ('four_generators_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
SPECS = {
    'reinvent': {'model': 'reinvent_pubchem.prior', 'input': None},
    'libinvent': {'model': 'libinvent.prior', 'input': '*c1ccccc1'},
    'linkinvent': {'model': 'linkinvent.prior', 'input': 'c1ccccc1*|*c1ccncc1'},
    'mol2mol': {'model': 'mol2mol.prior', 'input': 'CC(=O)Nc1ccccc1'},
}

def prepare(family, steps=30, samples=96, batch=16):
    spec = SPECS[family]
    folder = OUT / family
    folder.mkdir(parents=True, exist_ok=True)
    prior = ROOT / 'priors' / spec['model']
    if not prior.exists():
        raise FileNotFoundError(prior)
    condition = ''
    if spec['input']:
        source = folder / 'input.smi'
        source.write_text(spec['input'] + '\n')
        condition = f'smiles_file = {json.dumps(str(source))}\n'
    checkpoint = folder / 'agent.chkpt'
    for phase, model in [('before', prior), ('after', checkpoint)]:
        text = f'''run_type = "sampling"
device = "cpu"
[parameters]
model_file = {json.dumps(str(model))}
output_file = {json.dumps(str(folder / (phase + '.csv')))}
num_smiles = {samples}
unique_molecules = false
randomize_smiles = true
{condition}'''
        tomllib.loads(text)
        (folder / f'{phase}.toml').write_text(text)
    text = f'''run_type = "staged_learning"
device = "cpu"
[parameters]
prior_file = {json.dumps(str(prior))}
agent_file = {json.dumps(str(prior))}
summary_csv_prefix = {json.dumps(str(folder / 'rl'))}
batch_size = {batch}
randomize_smiles = true
use_checkpoint = false
{condition}
[learning_strategy]
type = "dap"
sigma = 128
rate = 0.0001
[[stage]]
chkpt_file = {json.dumps(str(checkpoint))}
termination = "simple"
max_score = 1.0
min_steps = {steps}
max_steps = {steps}
[stage.scoring]
type = "geometric_mean"
[[stage.scoring.component]]
[stage.scoring.component.Qed]
[[stage.scoring.component.Qed.endpoint]]
name = "QED"
weight = 1.0
'''
    tomllib.loads(text)
    (folder / 'train.toml').write_text(text)
    manifest = {'family': family, 'steps': steps, 'samples': samples, 'batch': batch,
                'seed_training': 42, 'seed_before': 101, 'seed_after': 202,
                'condition': spec['input'], 'objective': 'QED', 'device': 'cpu',
                'prior_sha256': hashlib.sha256(prior.read_bytes()).hexdigest()}
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return folder

def run_phase(folder, phase, seed):
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', MPLCONFIGDIR='/tmp/reinvent-mpl')
    start = time.monotonic()
    # Each process owns one family's models; exit releases its working memory.
    command = [sys.executable, '-m', 'reinvent', '-s', str(seed),
               '-l', str(folder / f'{phase}.log'), str(folder / f'{phase}.toml')]
    with (folder / f'{phase}.console.log').open('w') as log:
        result = subprocess.run(command, cwd=folder, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=1800)
    seconds = time.monotonic() - start
    if result.returncode:
        raise RuntimeError((folder / f'{phase}.console.log').read_text()[-6000:])
    return seconds

def run_family(family, **kwargs):
    folder = prepare(family, **kwargs)
    timing = {}
    for phase, seed in [('before', 101), ('train', 42), ('after', 202)]:
        print(f'{family}: {phase}', flush=True)
        timing[phase] = run_phase(folder, phase, seed)
        (folder / 'timing.json').write_text(json.dumps(timing, indent=2))
    return folder

if __name__ == '__main__':
    for family in (sys.argv[1:] or SPECS):
        run_family(family)
