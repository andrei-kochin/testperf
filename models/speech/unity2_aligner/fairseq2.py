import torch

from ..common import SpeechModel, get_arg, has_flag, torch_device, torch_dtype, torch_sync

KMEANS_URI = 'https://dl.fbaipublicfiles.com/seamlessM4T/models/unit_extraction/kmeans_10k.npy'
STAGES = ('full', 'units', 'aligner')
UNIT_LAYER = 35


class Model(SpeechModel):
  """SeamlessM4T UnitY2 speech-text alignment inference with using fairseq2 (seamless_communication).

  Needs reference transcripts (refs.tsv, see --refs); files without one are skipped.
  Batch N processes N files of similar length per run. By default they go through the
  extractor one by one (its API is per utterance).
    --stage full|units|aligner   extract_alignment, unit extraction only, or aligner given
                                 precomputed units (default full)
    --dtype fp16|bf16|fp32       (default fp16)
    --batched                    extract units of the N files in one padded XLS-R forward;
                                 the aligner still runs per utterance
    --verify                     with --batched, report the share of units identical to the
                                 per-utterance extraction
    --audio-on-device            move and cast the waveforms to the device in prepare(), so the
                                 timed runs exclude the host-to-device copy and dtype cast
  Requires fairseq2 0.2 and seamless_communication, see dockers/speech/Dockerfile_unity2.
  """
  def __init__(self):
    super().__init__()
    self.device = torch_device()
    self.dtype = torch_dtype('fp16')
    self.stage = get_arg('--stage', 'full')
    if self.stage not in STAGES:
      raise Exception(f'Unsupported --stage {self.stage}, use one of {", ".join(STAGES)}')
    self.batched = has_flag('--batched')
    if self.batched and self.stage == 'aligner':
      raise Exception('--batched applies to unit extraction, use --stage full or units')
    self.verify = has_flag('--verify')
    self.audio_on_device = has_flag('--audio-on-device')
    self.extractor = None
    self.waves = {}
    self.units_cache = {}

  def prepare_batch(self, batch_size):
    super().prepare_batch(batch_size)
    self.details['Stage'] = self.stage
    self.details['Unit Extraction'] = 'batched' if self.batched else 'per utterance'
    self.details['Audio In Timed Runs'] = 'on device' if self.audio_on_device else 'host, copied and cast per run'
    self.details['Device / DType'] = f'{self.device} / {self.dtype}'
    self.details['Aligner'] = f'nar_t2u_aligner + xlsr2_1b_v2 layer {UNIT_LAYER} + kmeans_10k'

  def read(self):
    from seamless_communication.models.aligner.alignment_extractor import AlignmentExtractor
    self.extractor = AlignmentExtractor(
      aligner_model_name_or_card='nar_t2u_aligner',
      unit_extractor_model_name_or_card='xlsr2_1b_v2',
      unit_extractor_output_layer=UNIT_LAYER,
      unit_extractor_kmeans_model_uri=KMEANS_URI,
      device=self.device,
      dtype=self.dtype,
    )

  def make_units(self, batch_size):
    with_refs = [i for i in range(len(self.corpus)) if self.corpus.reference(i)]
    if not with_refs:
      raise Exception('No reference transcripts: pass --refs FILE or use --download')
    self.details['Files With References'] = len(with_refs)
    return self.corpus.groups(batch_size, with_refs)

  def prepare(self):
    super().prepare()
    with torch.inference_mode():
      for unit in self.get_units():
        for index in unit:
          if index not in self.waves:
            self.waves[index] = torch.from_numpy(self.corpus.audio(index))
            if self.audio_on_device:
              self.waves[index] = self.extractor.prepare_audio(self.waves[index])
          if self.stage == 'aligner' and index not in self.units_cache:
            self.units_cache[index] = self.extractor.extract_units(self.extractor.prepare_audio(self.waves[index]))
      if self.batched and self.verify:
        self.verify_batched()

  def extract_units_batched(self, indices):
    """Units of several utterances from one padded XLS-R forward, then one k-means lookup."""
    from fairseq2.models.sequence import SequenceBatch
    from fairseq2.nn.padding import PaddingMask
    extractor = self.extractor.unit_extractor
    seqs = []
    for index in indices:
      wave = self.extractor.prepare_audio(self.waves[index])
      if wave.numel() % 2:
        # The per-utterance Collater pads to an even length with 1
        wave = torch.cat([wave, wave.new_ones(1)])
      seqs.append(torch.nn.functional.layer_norm(wave, wave.shape))
    lengths = torch.tensor([s.numel() for s in seqs], device=self.device)
    padded = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    padding_mask = PaddingMask(lengths, padded.size(1)) if len(seqs) > 1 else None
    layer_model = extractor.model
    frames, frame_mask = layer_model.encoder_frontend(padded, padding_mask)
    captured = {}

    def hook(layer_idx, layer_output, layer_padding_mask, num_layers):
      if layer_idx == UNIT_LAYER - 1:
        captured['features'] = layer_output
        return False
      return True

    with layer_model.encoder.register_layer_output_hook(hook):
      layer_model.encoder(frames, frame_mask)
    features = captured['features']
    frame_lengths = frame_mask.seq_lens.tolist() if frame_mask is not None else [features.size(1)]
    valid = torch.cat([features[b, :n] for b, n in enumerate(frame_lengths)])
    return list(extractor.kmeans_model(valid).split(frame_lengths))

  def verify_batched(self):
    """Share of identical units: batched vs per utterance, and per utterance vs itself.

    fp16 per-utterance extraction is not bit-reproducible run to run, so its self-agreement
    is the baseline the batched figure should be compared with.
    """
    key = f'Batched Unit Agreement, batch {self.batch_size}'
    if key in self.details:
      return
    batched = repeat = total = 0
    for unit in self.get_units():
      for index, units in zip(unit, self.extract_units_batched(unit)):
        audio = self.extractor.prepare_audio(self.waves[index])
        reference = self.extractor.extract_units(audio)
        again = self.extractor.extract_units(audio)
        count = min(reference.numel(), units.numel())
        batched += int((reference[:count] == units[:count]).sum())
        repeat += int((reference == again).sum())
        total += max(reference.numel(), units.numel())
    self.details[key] = f'{100.0 * batched / total:.2f}% (per-utterance repeat {100.0 * repeat / total:.2f}%)'
    print(f'{{ "Batched Unit Agreement": {{ "Batch Size": {self.batch_size}, "Percent": {100.0 * batched / total:.4f}, '
          f'"Per Utterance Repeat Percent": {100.0 * repeat / total:.4f}, "Units": {total} }} }},', flush=True)

  def inference(self):
    with torch.inference_mode():
      indices = self.current_unit()
      if self.batched:
        units = self.extract_units_batched(indices)
        if self.stage == 'full':
          for index, unit_ids in zip(indices, units):
            self.extractor.extract_alignment(unit_ids, self.corpus.reference(index), plot=False, add_trailing_silence=False)
        torch_sync(self.device)
        return
      for index in indices:
        if self.stage == 'units':
          self.extractor.extract_units(self.extractor.prepare_audio(self.waves[index]))
          continue
        source = self.units_cache[index] if self.stage == 'aligner' else self.waves[index]
        self.extractor.extract_alignment(source, self.corpus.reference(index), plot=False, add_trailing_silence=False)
      torch_sync(self.device)

  def shutdown(self):
    if self.extractor is not None:
      del self.extractor
      self.extractor = None
      self.units_cache = {}
      if self.device.type == 'cuda':
        torch.cuda.empty_cache()
