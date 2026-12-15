import sys, datetime, pathlib, argparse, nbformat

p = argparse.ArgumentParser()
p.add_argument("num")                 # e.g. 03 or 03a
p.add_argument("slug")                # e.g. kv-cache
p.add_argument("title")               # e.g. "KV cache, step by step"
p.add_argument("sources", nargs="+")  # one or more notebooks, in order
p.add_argument("--chapter", type=int)
a = p.parse_args()

dest = pathlib.Path(f"blog/posts/{a.num}-{a.slug}")
if (dest / "index.ipynb").exists():
    sys.exit(f"{dest}/index.ipynb already exists, not overwriting")
dest.mkdir(parents=True, exist_ok=True)

merged = nbformat.read(a.sources[0], as_version=4)
for src in a.sources[1:]:
    nb = nbformat.read(src, as_version=4)
    heading = pathlib.Path(src).stem.split("_", 1)[-1].replace("_", " ").capitalize()
    merged.cells.append(nbformat.v4.new_markdown_cell(f"## {heading}"))
    merged.cells.extend(nb.cells)

cats = f"[chapter-{a.chapter:02d}]" if a.chapter else "[]"
front = f'''---
title: "Part {a.num.lstrip('0')}: {a.title}"
description: ""
date: "{datetime.date.today()}"
categories: {cats}
draft: true
---'''
merged.cells.insert(0, nbformat.v4.new_raw_cell(front))
nbformat.write(merged, dest / "index.ipynb")
print(f"Created {dest/'index.ipynb'} from {len(a.sources)} notebook(s)")