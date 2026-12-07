"""Build paper/main.pdf with tectonic.

Manual:  python paper/build.py
Hook:    python paper/build.py --hook   (reads Claude Code PostToolUse JSON on stdin; rebuilds only when a
         .tex/.bib file directly in paper/ was edited; on a LaTeX error exits 2 so the error reaches Claude)
Tectonic path: $TECTONIC, else C:/Users/Hung/tools/tectonic/tectonic.exe, else `tectonic` on PATH.
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

PAPER = Path(__file__).resolve().parent


def tectonic():
    for c in (os.environ.get('TECTONIC'), r'C:\Users\Hung\tools\tectonic\tectonic.exe', shutil.which('tectonic')):
        if c and Path(c).is_file():
            return c
    sys.exit('tectonic not found (set $TECTONIC)')


def build():
    t0 = time.time()
    r = subprocess.run([tectonic(), '-X', 'compile', 'main.tex'], cwd=PAPER, capture_output=True,
                       text=True, encoding='utf8', errors='replace')
    out = r.stdout + r.stderr
    errs = [l for l in out.splitlines() if l.startswith('error') or l.startswith('!')]
    warns = sorted({l for l in out.splitlines()
                    if l.startswith('warning') and 'lineno.sty' not in l and 'were issued' not in l})
    return r.returncode, errs, warns, time.time() - t0


def main():
    if '--hook' in sys.argv:
        try:
            data = json.load(sys.stdin)
        except ValueError:
            return 0
        f = (data.get('tool_input') or {}).get('file_path') or (data.get('tool_response') or {}).get('filePath')
        if not f:
            return 0
        p = Path(f).resolve()
        if p.parent != PAPER or p.suffix not in ('.tex', '.bib'):
            return 0
        code, errs, warns, dt = build()
        if code != 0:
            sys.stderr.write('LaTeX build of paper/main.pdf FAILED after editing %s:\n%s\n'
                             % (p.name, '\n'.join(errs[:15]) or 'see tectonic output'))
            return 2
        msg = 'main.pdf rebuilt in %.0fs' % dt
        if warns:
            msg += '; %d warning(s): %s' % (len(warns), ' | '.join(w[9:120] for w in warns[:3]))
        print(json.dumps({'systemMessage': msg,
                          'hookSpecificOutput': {'hookEventName': 'PostToolUse', 'additionalContext': msg}}))
        return 0

    code, errs, warns, dt = build()
    for l in errs + warns:
        print(l)
    print('%s in %.0fs -> %s' % ('OK' if code == 0 else 'FAILED', dt, PAPER / 'main.pdf'))
    return code


if __name__ == '__main__':
    sys.exit(main())
