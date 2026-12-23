"""Generate inline, ordered real-harmonic ladder operations from BondFrame's tables."""
import math
import re
from pathlib import Path

here = Path(__file__).resolve().parents[2]/'dev_src'
source = (here / 'sus2_sl_azimuth.h').read_text()
lines = []
emit = lines.append
emit("""// Generated with native_tests/dpa4_effect_lab/gen_frame.py.
// The same ordered ladder builds regular and densely packed rows.
// Input normalization is provided by the caller.
struct DenseRows {
    double* p;
    int n;
    double* operator[](int i) const {return p+n*i;}
};""")

for j in range(1, 5):
    terms = source.split('static const Term g%d[] = {' % j)[1].split('};', 1)[0]
    n = j * 2 + 1
    rows = [[] for _ in range(n)]
    for axis, fr, to, coeff in re.findall(r'{(\d+), (\d+), (\d+), ([-.0-9e]+)}', terms):
        rows[int(fr)].append((int(axis), int(to), float(coeff)))
    assert sum(map(len, rows)) == 10*j - 4 and all(rows)
    emit('template<class Rows> void build_%d(const double* yy,double norm,Rows d) const {' % j)
    emit('    for(int i=0;i<%d;++i)d[%d][i]=norm*yy[%d+i];' % (n,j,j*j))
    emit('    const double x0=-ex[0], x1=-ex[1], x2=-ex[2];')
    emit('    const double y0=ey[0], y1=ey[1], y2=ey[2];')
    previous = None
    for m in range(1, j + 1):
        a = .5 * math.sqrt((j+m)*(j-m+1)*(2 if m == 1 else 1)) / j
        emit('    // |m|=%d' % m)
        emit('    const double inv%d=%.17g;' % (m, 1./a))
        for idx, row in enumerate(rows):
            for sign in (1, -1):
                axis_name = 'x' if sign < 0 and m == 1 else 'y'
                result = ''
                if m > (1 if sign > 0 else 2):
                    result += '%.17g*d[%d]' % (previous, (j+sign*(m-2))*n+idx)
                for axis, to, coeff in row:
                    op = '-' if coeff < 0 else ('+' if result else '')
                    factor = ('%.17g*' % abs(coeff)) if abs(coeff) != 1 else ''
                    result += '%s%s%s%d*d[%d]' % (op, factor, axis_name, axis, (j+sign*(m-1))*n+to)
                result=re.sub(r'd\[(\d+)\]',lambda m:'d[%d][%d]'%divmod(int(m[1]),n),result)
                emit('    d[%d][%d]=(%s)*inv%d;' % (j+sign*m,idx,result,m))
        previous = a
    emit('}')
emit("""template<class Rows> void fill_order(int j,const double* y,double norm,Rows d) const {
    switch(j) {
    case 1:build_1(y,norm,d);break;
    case 2:build_2(y,norm,d);break;
    case 3:build_3(y,norm,d);break;
    case 4:build_4(y,norm,d);break;
    }
}
void ordered_degree(int j,const double* y,double norm) {
    fill_order(j,y,norm,r+j*j);
}
void packed_degree(int j,const double* y,double norm,double* out) const {
    fill_order(j,y,norm,DenseRows{out,2*j+1});
}""")
(here/'sus2_sl_ordered_rows.inc').write_text('\n'.join(lines)+'\n')
