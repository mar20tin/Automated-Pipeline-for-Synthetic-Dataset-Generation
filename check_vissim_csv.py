"""
check_vissim_csv.py  -  diagnosis for a UnicodeDecodeError in BlenderActions

Blender reads the combined Vissim CSV as UTF-8. This script finds every byte
sequence in that file that is not valid UTF-8 and prints the affected line.

Run inside a normal Python console (not in Blender):
    python check_vissim_csv.py
"""

import datetime

import project_config as cfg

MAX_REPORTS = 20

path = cfg.VISSIM_EXPORT_DIR / cfg.COMBINED_CSV_NAME
data = path.read_bytes()
mtime = datetime.datetime.fromtimestamp(path.stat().st_mtime)

print("File:          {}".format(path))
print("Size:          {} bytes".format(len(data)))
print("Last modified: {}".format(mtime))
print("Header:        {}".format(data[:data.find(b"\n")]))

found = 0
pos = 0
while found < MAX_REPORTS:
    try:
        data[pos:].decode("utf-8")
        break                                   # rest of the file is valid
    except UnicodeDecodeError as e:
        s = pos + e.start                       # absolute byte offset
        line_no = data.count(b"\n", 0, s) + 1
        line_start = data.rfind(b"\n", 0, s) + 1
        line_end = data.find(b"\n", s)
        line = data[line_start:line_end if line_end != -1 else None]
        print("Line {}: invalid byte 0x{:02X} at offset {} (column {})".format(
            line_no, data[s], s, s - line_start + 1))
        print("    {}".format(line))
        found += 1
        pos = s + 1

if found == 0:
    print("\n=== File OK: the file is valid UTF-8. ===")
else:
    print("\n{} invalid UTF-8 sequence(s) shown (max {}).".format(found, MAX_REPORTS))
    print("The file was likely modified or corrupted by something else (Excel, an")
    print("editor or a copy process that was interrupted).")
    print("Re-create it with VissimParser.py and run this check again before starting")
    print("the pipeline.")
