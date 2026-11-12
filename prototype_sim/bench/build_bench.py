"""Inlines bench_data.js into the template -> virtual_lab_bench.html (double-click to open, works offline
except fonts, which fall back to system fonts)."""
import os
here = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(here, "bench_template.html"), encoding="utf-8").read()
data = open(os.path.join(here, "bench_data.js"), encoding="utf-8").read()
body = t.replace("/*BENCH_DATA*/", data)
head_end = body.index("</style>") + len("</style>")
full = ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        + body[:head_end] + "\n</head>\n<body>\n" + body[head_end:] + "\n</body>\n</html>\n")
open(os.path.join(here, "virtual_lab_bench.html"), "w", encoding="utf-8").write(full)
open(os.path.join(here, "_publish_body.html"), "w", encoding="utf-8").write(body)
print("wrote virtual_lab_bench.html", len(full))
