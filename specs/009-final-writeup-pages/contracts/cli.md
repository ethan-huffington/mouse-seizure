# Contract: `experiments/make_writeup.py`

```bash
uv run python experiments/make_writeup.py           # write every block into docs/*.html
uv run python experiments/make_writeup.py --check   # change nothing; exit 1 on any problem
```

- **Default.** Loads every source, builds every block, and writes the pages only if every
  block was built. It prints one line per page: the number of blocks and whether the page
  changed.
- **`--check`.** Builds every block in memory and reports each page that would change. It
  resolves every cited run ID on all five pages and reports the IDs that resolve to none or
  to several. It runs `check_page` on every page. Exit 0 only if nothing would change and
  nothing is wrong.
- **Missing source.** It prints the missing run or artifact, writes nothing and exits 1.
