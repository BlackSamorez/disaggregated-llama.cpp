#!/usr/bin/env python3
"""Package the original Qwen3.8-27B ODP blocks with their matching decoder metadata."""
import argparse
import logging
from pathlib import Path

import gguf
import numpy as np


def repack(decoder: Path, blocks: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    base = gguf.GGUFReader(decoder)
    arch = base.fields['general.architecture'].contents()
    count = base.fields[arch + '.block_count'].contents()
    # Each trained variant is paired with one decoder quantization.
    variant = decoder.stem.partition('-UD-')[2]
    if not variant or not decoder.stem.startswith('Qwen3.8-27B-UD-'):
        raise ValueError('Expected the original Qwen3.8-27B-UD-<variant>.gguf filename')
    files = sorted(blocks.glob(f'Qwen3.8-27B-ODP-{variant}-*-of-*.gguf'))
    if len(files) != count:
        raise ValueError(f'Expected {count} GGUFs, found {len(files)}')

    writer = gguf.GGUFWriter(output, arch)
    for name, f in base.fields.items():
        if name.startswith(('GGUF.', 'split.', 'quantize.', 'general.tensor_extra.')) or name in (
                'general.architecture', 'general.file_type', 'general.quantized_by', 'general.name'):
            continue
        writer.add_key_value(name, f.contents(), f.types[0], f.types[1] if len(f.types) > 1 else None)
    writer.add_name('Qwen3.8-27B NVFP4 prefiller')
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_NVFP4)

    replacements = {}
    for i, path in enumerate(files):
        block = gguf.GGUFReader(path)
        fields = block.fields
        if fields['general.architecture'].contents() != 'odp' or fields['odp.layer'].contents() != i:
            raise ValueError(path)
        linear = fields['odp.kind'].contents() == 0
        mapping = {'gate': 'ffn_gate', 'up': 'ffn_up', 'down': 'ffn_down'}
        if linear:
            mapping.update(q='attn_qkv', z='attn_gate', out='ssm_out')
        else:
            mapping.update(q='attn_q', k='attn_k', v='attn_v', out='attn_output')
        tensors = {t.name.removesuffix('.weight'): t for t in block.tensors}
        if set(tensors) != set(mapping) | ({'ba'} if linear else set()):
            raise ValueError(path)
        for key, target in mapping.items():
            t = tensors[key]
            if t.tensor_type != gguf.GGMLQuantizationType.NVFP4:
                raise ValueError(t.name)
            scales = [fields[f'odp.{s}.{key}'].contents() for s in ('scale', 'act_scale')]
            replacements[f'blk.{i}.{target}.weight'] = t.data, t.tensor_type, scales
        if linear:
            # The prototype packed beta rows before alpha rows.
            t = tensors['ba']
            if t.tensor_type != gguf.GGMLQuantizationType.BF16:
                raise ValueError(t.name)
            for name, data in zip(('beta', 'alpha'), np.split(t.data, 2)):
                replacements[f'blk.{i}.ssm_{name}.weight'] = data, t.tensor_type, []

    logging.info('Replacing %d tensors in %d blocks', len(replacements), count)
    for t in base.tensors:
        data, dtype, scales = replacements.pop(t.name, (t.data, t.tensor_type, []))
        if data.dtype == np.uint8 and tuple(gguf.quant_shape_from_byte_shape(data.shape, dtype)) != tuple(reversed(t.shape)):
            raise ValueError(t.name)
        writer.add_tensor(t.name, data, raw_dtype=dtype)
        for suffix, value in zip(('scale', 'input_scale'), scales):
            writer.add_tensor(t.name.removesuffix('weight') + suffix, np.array([value], dtype=np.float32))
    if replacements:
        raise ValueError(list(replacements))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    logging.info('Wrote %s (%d bytes)', output, output.stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('decoder', type=Path, help='Original Unsloth Qwen3.8-27B UD GGUF')
    parser.add_argument('blocks', type=Path, help='Directory with ISTA-DASLab NVFP4 prefiller shards')
    parser.add_argument('output', type=Path, help='New complete prefiller GGUF')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    repack(args.decoder, args.blocks, args.output)
