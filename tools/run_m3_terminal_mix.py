"""M3 terminal-count experiment with the existing seed-4101 checkpoints."""
import argparse
import os
import shutil
import sys
from pathlib import Path
from statistics import mean

SEED = 4101
CYCLE = (13, 13, 13, 14)
TEST_SCENARIOS = tuple(range(41, 61))
METRICS = ('truncated_delay_s', 'high_truncated_delay_s', 'low_truncated_delay_s',
           'cost_per_s', 'energy_w_compute_comm', 'unfinished_rate')

os.environ['P2_DEVICE'] = 'cpu'
os.environ['P2_THREADS'] = '2'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from p2 import common as C, evaluate, learn


def status(root, phase, **fields):
    C.write_json(root/'status.json', dict(phase=phase, pid=os.getpid(), **fields))
    print(f'Phase: {phase}', flush=True)


def validate_schedule(root, cycle, episodes):
    rows = C.read_jsonl(C.run_dir(root, SEED, 'M3')/'train.jsonl')
    observed = [(row['episode'], row['terminals_per_region']) for row in rows]
    expected = [(i, cycle[(i-1) % len(cycle)]) for i in range(1, episodes+1)]
    if observed != expected:
        raise RuntimeError(f'Episode sequence differs from the planned schedule: {observed}')


def paired_evaluation(root, original):
    result = {}
    for count in (13, 15):
        scene = C.scaled_scene(C.load_base_scene(), terminals=count)
        groups = {}
        for name, model_root in (('v3', original), ('mixed', root)):
            make = evaluate.factory(*_evaluation_arguments(model_root))
            folder = root/'comparison'/f'terminals_{count}'/name
            rows = []
            for scenario in TEST_SCENARIOS:
                rows.append(evaluate.evaluate_one(
                    make, scene, 'test', scenario, folder/f'{scenario:02d}.json',
                    identity=dict(seed=SEED, variant=name, terminals_per_region=count)))
            groups[name] = {metric: mean(row[metric] for row in rows) for metric in METRICS}
            print(f'Evaluated {name} at {count} terminals per region: {len(rows)} scenarios',
                  flush=True)
        groups['mixed_minus_v3'] = {metric: groups['mixed'][metric]-groups['v3'][metric]
                                    for metric in METRICS}
        result[count] = groups
        C.write_json(root/'comparison'/'summary.json',
                     dict(seed=SEED, test_scenarios=TEST_SCENARIOS, results=result))


def _evaluation_arguments(root):
    method, learner, upper = evaluate.method_paths(root, SEED, 'Proposed')
    return method, SEED, learner, upper


def main(root, original):
    design = C.design()
    original_seed = C.seed_dir(original, SEED)
    original_selection = C.read_json(original_seed/'selected.json')
    upper = original_selection['ProposedUpper']
    initial = dict(m1=evaluate.checkpoint(original, SEED, 'M1', 'final'),
                   upper=evaluate.checkpoint(original, SEED, 'M2', upper))
    recipe = dict(finetune='v3', parameters=C.FINETUNE_RECIPES['v3'])
    C.write_json(root/'recipe.json', recipe)
    C.write_json(root/'experiment.json', dict(
        seed=SEED, nominal_source=str(original),
        initial_checkpoints={key: str(value) for key, value in initial.items()},
        cycle=CYCLE, episodes=design['budget']['M3'], recipe=recipe,
        selection=dict(terminals_per_region=13, scenarios=design['dev'],
                       metric=C.SELECTION_METRIC),
        comparison=dict(terminals_per_region=(13, 15), test_scenarios=TEST_SCENARIOS)))
    for stage, episode, key in (('M1', 'final', 'm1'), ('M2', upper, 'upper')):
        target = evaluate.checkpoint(root, SEED, stage, episode)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            staging = target.with_suffix('.copy.tmp')
            shutil.copyfile(initial[key], staging)
            staging.replace(target)
    selected = C.seed_dir(root, SEED)/'selected.json'
    if not selected.exists():
        C.write_json(selected, dict(ProposedUpper=upper))

    status(root, 'smoke')
    smoke = root/'smoke'
    smoke_cycle = (14, 13, 13, 13)
    C.write_json(smoke/'recipe.json', recipe)
    learn.train_sac_stage('M3', SEED, smoke, smoke=True, init_paths=initial,
                          terminals_cycle=smoke_cycle)
    validate_schedule(smoke, smoke_cycle, C.design(smoke=True)['budget']['M3'])

    status(root, 'training')
    learn.train_sac_stage('M3', SEED, root, init_paths=initial, terminals_cycle=CYCLE)
    validate_schedule(root, CYCLE, design['budget']['M3'])

    status(root, 'validation')
    for candidate in design['lower_candidates']:
        evaluate.dev_job(root, SEED, 'ProposedLower', candidate)
    selection = evaluate.select(root, SEED, ['ProposedLower'])
    print(f'Selected M3 checkpoint: {selection["ProposedLower"]}', flush=True)

    status(root, 'paired_evaluation')
    paired_evaluation(root, original)
    status(root, 'complete', selected=selection['ProposedLower'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main', required=True, type=Path, help='Completed nominal v3 output')
    parser.add_argument('--out', required=True, type=Path, help='Dedicated experiment output')
    args = parser.parse_args()
    original, root = args.main.resolve(), args.out.resolve()
    if root == original or root in original.parents or original in root.parents:
        parser.error('--out and --main must be separate directories')
    marker = root/'experiment.json'
    if root.exists() and any(root.iterdir()):
        if not marker.is_file() or Path(C.read_json(marker).get('nominal_source', '')).resolve() != original:
            parser.error('--out already holds a different experiment')
    if C.recipe_name(original) != 'v3':
        parser.error('--main must use the v3 fine-tuning recipe')
    try:
        main(root, original)
    except Exception as failure:
        status(root, 'failed', error=str(failure))
        raise
