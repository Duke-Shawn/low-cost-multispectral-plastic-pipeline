"""Bundles main.js (three.js + OrbitControls inlined) and the bench data into one offline HTML file."""
import os, subprocess
here = os.path.dirname(os.path.abspath(__file__))
subprocess.run(["npx", "esbuild", "main.js", "--bundle", "--minify", "--format=iife", "--target=es2019",
                "--outfile=bundle.js", "--log-level=warning"], cwd=here, check=True)
t = open(os.path.join(here, "template.html"), encoding="utf-8").read()
data = open(os.path.join(here, "bench_data.js"), encoding="utf-8").read()
bundle = open(os.path.join(here, "bundle.js"), encoding="utf-8").read().replace("</script", "<\\/script")
body = t.replace("/*BENCH_DATA*/", data).replace("/*BUNDLE*/", bundle)
head_end = body.index("</style>") + len("</style>")
full = ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        + body[:head_end] + "\n</head>\n<body>\n" + body[head_end:] + "\n</body>\n</html>\n")
open(os.path.join(here, "virtual_lab_bench_3d.html"), "w", encoding="utf-8").write(full)
open(os.path.join(here, "_publish_body.html"), "w", encoding="utf-8").write(body)
print("wrote virtual_lab_bench_3d.html", round(len(full) / 1024), "KB")
