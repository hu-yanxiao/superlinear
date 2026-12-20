"""Check fresh, saved and legacy ZBL behavior with the native trainer on a CPU node."""
from pathlib import Path
import math
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def check(binary, work):
    def command(*args, fail=False, cache=None):
        env = os.environ.copy()
        if cache is not None:
            env['MLIP_CACHE_NEIGHBORHOODS'] = str(cache)
        result = subprocess.run([binary, *args], cwd=work, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=180, env=env)
        if fail:
            assert result.returncode != 0 and 'zbl' in result.stdout.lower(), (args, result.stdout[-800:])
        else:
            assert result.returncode == 0, (args, result.stdout[-800:])
        return result.stdout

    def header(model):
        return dict(re.findall(r'^(zbl_\w+)\s*=\s*(.*)$', model.read_text(), re.M))

    def validate(model, kind, factor):
        fields = header(model)
        assert fields['zbl_enabled'] == 'true'
        assert float(fields['zbl_outer']) == 1.4
        assert float(fields['zbl_inner']) == (.7 if kind == 'fixed' else 0.)
        assert fields['zbl_typewise_cutoff_enabled'] == ('false' if kind == 'fixed' else 'true')
        assert math.isclose(float(fields['zbl_typewise_cutoff_factor']), factor)
        if kind == 'v1':
            assert 'zbl_atomic_numbers' not in fields
            assert fields['zbl_radius_table'] == 'sl-zbl-radii-v1'
            assert fields['zbl_atomic_numbers_v2'] == '{6, 8}'
            assert [float(v) for v in fields['zbl_effective_radii'].strip('{}').split(',')] == [.5832, .4939]
        else:
            assert fields['zbl_atomic_numbers'] == '{6, 8}' and len(fields) == 6

    shapes = ['--species-count=2', '--scaling-map=K', '--l-max=2', '--k-max=2',
              '--two-layer-gate-k-rank=2', '--outer-k-rank=2', '--radial-basis-size=3',
              '--two-layer-gate', '--body-order=3', '--two-layer-gate-body-order=3',
              '--cutoff=4.4', '--scaling=0.5', '--effect-radial-layout=mix-basis']
    mapping = '--zbl-elements=C,O'
    text = Path(__file__).with_name('pure_w_regularization.cfg').read_text()
    (work / 't.cfg').write_text(text.replace('2.47 1.19 3.06', '2.13 1.72 1.41'))
    train = ['t.cfg', '--init-params=random', '--init-random-seed=2316', '--max-iter=1',
             '--skip-preinit', '--optimizer=lbfgs']
    command('init-sh', 'off.sus2', *shapes)
    assert not header(work / 'off.sus2')
    for name, kind, factor, options in (
        ('default', 'v1', 1., []),
        ('explicit', 'v1', 1., ['--zbl-radius-table=sl-zbl-radii-v1']),
        ('multiplier', 'v1', .85, ['--zbl-typewise-cutoff-factor=0.85']),
        ('legacy', 'legacy', .7, ['--zbl-radius-table=legacy']),
        ('fixed', 'fixed', .7, ['--zbl-inner=0.7']),
    ):
        topology = name + '.sus2'
        trained = name + '.trained.sus2'
        command('init-sh', topology, *shapes, mapping, *options)
        validate(work / topology, kind, factor)
        command('train', topology, *train, '--trained-pot-name=' + trained)
        validate(work / trained, kind, factor)
        command('calc-efs', trained, 't.cfg', name + '.cfg', '--no-loss')
        # The training attachment path must obey the same defaults.
        command('train', 'off.sus2', *train, mapping, *options, '--trained-pot-name=attached.sus2')
        validate(work / 'attached.sus2', kind, factor)
        command('train', trained, 't.cfg', '--init-params=same', '--max-iter=0',
                mapping, '--trained-pot-name=restated.sus2')
        validate(work / 'restated.sus2', kind, factor)

    # A 4.4 A model cache cannot cover a fixed 5 A ZBL interaction.
    command('init-sh', 'wide.sus2', *shapes, mapping, '--zbl-inner=0.7', '--zbl-outer=5')
    for cache in (0, 1):
        log = command('train', 'wide.sus2', *train,
                      '--trained-pot-name=wide.trained.sus2', cache=cache)
        assert 'mode=zbl-neighborhoods' in log and 'Training references restored' in log
        command('calc-efs', 'wide.trained.sus2', 't.cfg', f'wide-{cache}.cfg', '--no-loss')
    assert (work / 'wide-0.cfg').read_text() == (work / 'wide-1.cfg').read_text()

    command('train', 'legacy.trained.sus2', 't.cfg', '--init-params=same', '--max-iter=0',
            mapping, '--zbl-radius-table=sl-zbl-radii-v1', fail=True)
    command('init-sh', 'bad.sus2', *shapes, mapping, '--zbl-radius-table=unknown', fail=True)
    command('init-sh', 'bad.sus2', *shapes, '--zbl-elements=H,Og', '--zbl-radius-table=legacy', fail=True)
    command('init-sh', 'heavy.sus2', *shapes, '--zbl-elements=H,Og')
    assert header(work / 'heavy.sus2')['zbl_atomic_numbers_v2'] == '{1, 118}'
    text = (work / 'default.trained.sus2').read_text()
    for damaged in (
        text.replace('sl-zbl-radii-v1', 'unknown'),
        text.replace('zbl_atomic_numbers_v2', 'zbl_atomic_numbers'),
        text.replace('{6, 8}', '{8, 6}'),
        text.replace('{6, 8}', '{6, 8, 1}'),
        text.replace('zbl_effective_radii = {', 'zbl_effective_radii = {0.5, '),
        text + '\nzbl_atomic_numbers = {6, 8}\n',
    ):
        assert damaged != text
        (work / 'bad.mtp').write_text(damaged)
        command('calc-efs', 'bad.mtp', 't.cfg', 'bad.cfg', fail=True)
    print('PASS ZBL fresh initialization, residual training, export, reload and malformed inputs')


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        check(Path(sys.argv[1]).resolve(), Path(folder))
