# Path configuration in `code/`

The conversion code uses environment variables and relative defaults. Set them to local locations before re-running.

| file | line | path as written | what it is / what to use |
|---|---|---|---|
| `code/b3w3_common.py` | 5 | `CONVERSION_ROOT` | optional source/code root; defaults to `.` |
| `code/convert_msit.py` | 17 | `CONVERSION_ROOT` | optional source/code root; defaults to `.` |
| `code/convert_msit.py` | 18 | `WORK_DIR` | optional temporary working directory; defaults to `<PATH_TO_DATA>/work` relative to the conversion root |
