#!/usr/bin/env python3
"""Check the deployed metadata reader against both official v1 SHA-256 digests."""
from pathlib import Path
import hashlib
import os
import shlex
import subprocess
import tempfile

TICKS = 'efc7e4f2fb90982d4a00fcbd45b0939b9f48f19e389f3bee58927c9c0808349b'
MATRIX = '18eece51551177f76f12e5608d7fe6e030d9513d99cf933859b7632e6d8891b3'
SOURCE = r'''
#include "sus2_sl_zbl_metadata.h"
#include <iomanip>
#include <iostream>
using namespace sus2_zbl_md;

using Lines = std::vector<std::string>;
Metadata read(const Lines& header, int n=2, bool gp=false) {
  Section s;
  for (auto& line : header) s.line(line);
  return parse(s.fields, n, gp);
}
void reject(const Lines& lines) {
  for (bool gp : {false, true}) {
    try { read(lines,2,gp); }
    catch (const std::runtime_error&) { continue; }
    throw std::logic_error("corrupt ZBL metadata passed validation");
  }
}
int main() {
  Lines fields={"zbl_enabled = true","zbl_inner = 0","zbl_outer = 1.4",
                "zbl_typewise_cutoff_enabled = true","zbl_typewise_cutoff_factor = 1",
                "zbl_radius_table = sl-zbl-radii-v1","zbl_atomic_numbers_v2 = {6, 8}",
                "zbl_effective_radii = {5.8320e-01, 4.9390e-01}"};
  auto md=read(fields);
  check(md.enabled && md.v1 && md.typewise && md.factor==1., "v1 selection");
  double inner[4], outer[4], square[4];
  md.fill_v1(inner,outer,square);
  check(std::abs(outer[1]-1.0771)<1.e-14 && outer[2]==outer[1], "C-O radius");
  auto scaled=fields;
  scaled[4]="zbl_typewise_cutoff_factor = 0.85";
  read(scaled).fill_v1(inner,outer,square);
  check(std::abs(outer[1]-.85*1.0771)<1.e-14, "explicit multiplier");
  for (size_t i=0;i<fields.size();++i) {
    auto corrupt=fields;
    corrupt.erase(corrupt.begin()+i);
    reject(corrupt);
    corrupt=fields; corrupt.push_back(fields[i]); reject(corrupt);
  }
  for (auto key : {"zbl_atomic_numbers = {6,8}", "zbl_unrecognized = 1",
                   "scaling_elements = {O, C}"}) {
    auto corrupt=fields; corrupt.push_back(key); reject(corrupt);
  }
  const Lines invalid={"zbl_enabled = false","zbl_inner=0.7","zbl_outer=0",
      "zbl_typewise_cutoff_enabled=false","zbl_typewise_cutoff_factor=nan",
      "zbl_radius_table=legacy","zbl_atomic_numbers_v2={6,119}",
      "zbl_effective_radii={0.5832,0.494}"};
  for (size_t i=0;i<invalid.size();++i) {
    auto corrupt=fields; corrupt[i]=invalid[i]; reject(corrupt);
  }
  auto swapped=fields; std::swap(swapped[2],swapped[3]); reject(swapped);
  Lines legacy(fields.begin(),fields.begin()+4);
  legacy.push_back("zbl_atomic_numbers={6,8}");
  check(!read(legacy).v1 && read(legacy).factor==.7,"legacy default");
  legacy.insert(legacy.end()-1,fields[4]);
  check(!read(legacy).v1 && read(legacy).factor==1.,"legacy explicit factor");
  legacy.back()="zbl_atomic_numbers={95,118}";
  reject(legacy);
  legacy[3]="zbl_typewise_cutoff_enabled=false";
  check(!read(legacy).typewise && !read(legacy).v1,"fixed");
  legacy[4]="zbl_typewise_cutoff_factor=0";
  check(!read(legacy).typewise && read(legacy).factor==0.,"fixed ignores typewise factor");
  check(!read({}).enabled && !read({"zbl_enabled=false"}).enabled, "off");
  std::ostringstream z,r,s;
  z << "zbl_atomic_numbers_v2={";
  r << "zbl_effective_radii={" << std::fixed << std::setprecision(4);
  s << "scaling_elements={";
  for(int i=1;i<=118;++i) {
    if(i>1) { z<<','; r<<','; s<<','; std::cout<<','; }
    z<<i; r<<radius_v1(i); s<<symbol(i);
    std::cout<<std::lround(radius_v1(i)*1.e4);
  }
  fields[6]=z.str()+"}"; fields[7]=r.str()+"}"; fields.push_back(s.str()+"}");
  const auto all=read(fields,118);
  std::vector<double> I(118*118), R(I), S(I);
  check(all.fill_v1(I.data(),R.data(),S.data())==1.4,"maximum cutoff");
  std::cout<<"\nelement_Angstrom";
  for(int i=1;i<=118;++i)std::cout<<','<<symbol(i);
  std::cout<<'\n'<<std::fixed<<std::setprecision(4);
  for(int i=0;i<118;++i) {
    std::cout<<symbol(i+1);
    for(int j=0;j<118;++j) {
      const int p=i*118+j;
      check(R[p]==R[j*118+i] && I[p]==0. && S[p]==R[p]*R[p],"pair symmetry");
      std::cout<<','<<R[p];
    }
    std::cout<<'\n';
  }
}
'''


def test_zbl_radius_table():
    root = Path(__file__).resolve().parents[1]
    headers = root / 'ML-SUS2' if (root / 'ML-SUS2').is_dir() else root / 'src/force'
    with tempfile.TemporaryDirectory() as work:
        exe = str(Path(work) / 'check')
        cmd = shlex.split(os.environ.get('CXX', 'c++'))
        subprocess.run(cmd + ['-std=c++14', '-I', str(headers), '-x', 'c++', '-',
                              '-o', exe], input=SOURCE.encode(), check=True)
        ticks, csv = subprocess.check_output([exe]).split(b'\n', 1)
    assert hashlib.sha256(ticks).hexdigest() == TICKS
    assert hashlib.sha256(csv).hexdigest() == MATRIX


if __name__ == '__main__':
    test_zbl_radius_table()
    print('ZBL v1 verified for 118 radii and 13,924 ordered pairs')
