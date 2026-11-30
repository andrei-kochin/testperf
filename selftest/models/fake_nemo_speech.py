"""Stand-in for the NeMo-Speech.cpp CLI: answers "bench asr", "transcribe" and "diarize" like the real tool."""
import json
import os
import sys
from pathlib import Path


def arg(name, default=None):
  return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


command = sys.argv[1:3] if sys.argv[1] == 'bench' else sys.argv[1:2]
audio_dir = Path(sys.argv[3] if command == ['bench', 'asr'] else sys.argv[2])
files = sorted(audio_dir.glob('*.wav'))
concurrency_levels = [int(c) for c in arg('-c', '1').split(',')]

if command == ['bench', 'asr']:
  runs = []
  for concurrency in concurrency_levels:
    # Like the real tool, mismatches are against the first run of this call; later runs report one
    run = {'audio_seconds': 100.0, 'concurrency': concurrency, 'rtfx': 10.0 * concurrency,
           'transcript_mismatches': 1 if runs else 0, 'utterances': len(files), 'utterances_per_second': 1.5,
           'wall_seconds': 10.0}
    if arg('--mode') == 'stream' and 'FAKE_NEMO_SPEECH_NO_FIRST_PARTIAL' not in os.environ:
      right_context = int(arg('--asr.streaming.rnnt_right_context', '0'))
      run.update({'first_partial_ms_p50': 90.0 + right_context, 'first_partial_ms_p95': 120.0 * concurrency})
    runs.append(run)
  print(json.dumps({'command': 'bench asr', 'files': len(files), 'load_ms': 1.5, 'mode': arg('--mode'), 'runs': runs}))
elif command == ['transcribe']:
  output_dir = Path(arg('--output-dir'))
  skip = int(os.environ.get('FAKE_NEMO_SPEECH_SKIP_FILES', '0'))
  for path in files[skip:]:
    hypothesis = output_dir / f'{path.stem}.txt'
    if hypothesis.exists() and '--force' not in sys.argv:
      sys.exit(f'{hypothesis} exists, pass --force to replace it')
    hypothesis.write_text('hello world')
elif command == ['diarize']:
  output_dir = Path(arg('--output-dir'))
  for path in files:
    (output_dir / f'{path.stem}.rttm').write_text(f'SPEAKER {path.stem} 1 0.00 1.00 <NA> <NA> speaker_0 <NA> <NA>\n')
else:
  sys.exit(f'unsupported command {sys.argv[1:]}')
