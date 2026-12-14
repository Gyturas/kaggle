# writes curve.dat (the data of the figure) from numbers.json
# run from the project folder: uv run python report_en/make_curve.py
import json
d = json.load(open('report_en/numbers.json'))['curve']
with open('report_en/curve.dat', 'w') as f:
    f.write('q pi15 pi25 pi35\n')
    for i, q in enumerate(d['qs']):
        f.write(f'{q:.2f} {d["pi15"][i]:.4f} {d["pi25"][i]:.4f} {d["pi35"][i]:.4f}\n')
print('saved report_en/curve.dat')
