# Virtual Lab Bench 3D (source)

`virtual_lab_bench_3d.html` (one folder up) is the finished file. Double-click it; it works offline.

To rebuild after editing `main.js` or `template.html`:

```
cd prototype_sim/bench3d/src
npm install three@0.160.0 esbuild@0.20.2
python build.py
```

`bench_data.js` comes from `prototype_sim/bench/make_bench_data.py` (real spectra plus held-out models).
