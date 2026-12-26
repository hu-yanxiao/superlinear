"""Exercise embedded_model_check against PT on the same modified WBN-Cross exports."""
import argparse
import math
from pathlib import Path
import re
import subprocess
import tempfile

from sus2shpt.io.mtp import load_mtp_model, MTPParseError


def variants(text):
    fields = dict(line.split(' = ', 1) for line in text.splitlines() if ' = ' in line)

    def replace(key, data):
        value = fields[key]
        assert value and text.count(key+' = '+value+'\n') == 1
        return text.replace(key+' = '+value+'\n', key+' = '+data+'\n')

    def sequence(a):
        return '{'+', '.join(map(str, a))+'}'

    first = int(fields['outer_k_rank1_product_begin'])
    groups = int(fields['outer_k_rank'])
    assert groups > 1
    mapping = list(map(int, fields['alpha_moment_mapping'].strip('{}').split(',')))
    stride = len(mapping)//groups
    assert stride > 1
    yield 'original', True, text
    yield 'unowned', False, replace('alpha_moments_count', str(int(fields['alpha_moments_count'])+1))
    for name, a, b in [('group-major', 0, stride), ('scalar-template', stride, stride+1)]:
        ids = mapping.copy()
        ids[a], ids[b] = ids[b], ids[a]
        yield name, False, replace('alpha_moment_mapping', sequence(ids))

    rows = re.findall(r'\{([^{}]+)\}', fields['sh_products'])
    def graph(terms):
        return replace('sh_products', sequence('{'+row+'}' for row in terms))

    # Virtual channels descend inside each degree. Moving the first term
    # from another group to the front preserves each group's order.
    start = int(fields['outer_k_rank1_basic_begin'])
    owner = {}
    for j in range(int(fields['sh_l_max']), -1, -1):
        for g in reversed(range(groups)):
            for _ in range(2*(2*j+1)):
                owner[start] = g
                start += 1
    a,b,d,w = rows[first].split(',')
    g = owner[int(a)]
    second = next(i for i in range(first+1, len(rows))
                  if owner.get(int(rows[i].split(',')[0]), g) != g)
    r = rows.copy()
    r.insert(first, r.pop(second))
    yield 'interleaved', True, graph(r)
    foreign = next(str(i) for i, group in owner.items() if group != g)
    for name, other, coeff in [
        ('cross-group', foreign, w),
        ('single-ulp', b, repr(math.nextafter(float(w), math.inf))),
    ]:
        r = rows.copy()
        r[first] = ', '.join((a, other, d, coeff))
        yield name, False, graph(r)

    writers = {}
    for i in range(first, len(rows)):
        a,b,d,_ = rows[i].split(',')
        for operand in (int(a),int(b)):
            if len(writers.get(operand, ())) >= 2:
                r = rows.copy()
                r.insert(i, r.pop(writers[operand][-1]))
                yield 'unfinished', False, graph(r)
                return
        writers.setdefault(int(d), []).append(i)
    raise AssertionError('need a fixture that uses a sum as input')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reader', type=Path)
    parser.add_argument('models', nargs='+', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for path in args.models:
            for name, valid, text in variants(path.read_text()):
                target = Path(tmp)/(name+'.mtp')
                target.write_text(text)
                try:
                    load_mtp_model(target)
                    pt = True
                except MTPParseError:
                    pt = False
                cpp = subprocess.run([str(args.reader.resolve()), str(target)],
                                     capture_output=True, text=True)
                assert pt == valid, (path, name, pt)
                assert cpp.returncode == int(not valid), (path, name, cpp.stderr)
                if not valid:
                    assert 'SUS2 superlinear model:' in cpp.stderr, cpp.stderr
                print(path.name, name, 'accepted' if valid else cpp.stderr.strip())


if __name__ == '__main__':
    main()
