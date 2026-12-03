# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Convert Ergo-1's SentencePiece `tokenizer.model` to a HF `tokenizer.json`.

The Rust frontend loads only `tokenizer.json`. The output directory also gets a
copy of `tokenizer.model`, so one `--tokenizer <out_dir>` serves both frontends.

Usage: `python -m vllm.models.ergo.convert_tokenizer <model_dir> <out_dir>`
"""

import argparse
import json
import shutil
from pathlib import Path

from sentencepiece import sentencepiece_model_pb2 as pb
from tokenizers import AddedToken, Tokenizer, decoders, normalizers
from tokenizers.models import BPE

NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED = 1, 2, 3, 4, 5
SPECIAL_TYPES = (CONTROL, UNKNOWN)


def load_proto(model_file: Path) -> pb.ModelProto:
    m = pb.ModelProto()
    m.ParseFromString(model_file.read_bytes())
    n = m.normalizer_spec
    if not (
        m.trainer_spec.model_type == pb.TrainerSpec.BPE
        and m.trainer_spec.byte_fallback
        and not m.trainer_spec.treat_whitespace_as_suffix
        and n.name == "identity"
        and not n.precompiled_charsmap
        and not n.add_dummy_prefix
        and not n.remove_extra_whitespaces
        and n.escape_whitespaces
    ):
        raise ValueError(f"{model_file} is not an Ergo-style SentencePiece BPE model")
    return m


def build(m: pb.ModelProto) -> Tokenizer:
    """BPE over all pieces in id order, merges ranked by the merged piece's score.

    CONTROL and UNKNOWN pieces become special added tokens; USER_DEFINED pieces
    become non-special added tokens matched on normalized text, like
    SentencePiece's prefix matcher. They also stay mergeable, so encoding
    without added-token matching still builds whitespace runs. Merges never
    produce CONTROL, UNKNOWN or BYTE pieces.
    """
    pieces = m.pieces
    vocab = {p.piece: i for i, p in enumerate(pieces)}
    if len(vocab) != len(pieces):
        raise ValueError("duplicate pieces")
    if any(p.type == UNUSED for p in pieces):
        raise ValueError("UNUSED pieces are not supported")
    mergeable = {p.piece for p in pieces if p.type in (NORMAL, USER_DEFINED)}
    merges = []
    for i, p in enumerate(pieces):
        if p.piece not in mergeable or len(p.piece) < 2:
            continue
        s = p.piece
        for k in range(1, len(s)):
            left, right = s[:k], s[k:]
            if left in mergeable and right in mergeable:
                merges.append((-p.score, i, vocab[left], vocab[right], left, right))
    merges.sort()
    tok = Tokenizer(
        BPE(
            vocab,
            [(left, right) for *_, left, right in merges],
            unk_token=m.trainer_spec.unk_piece,
            fuse_unk=True,
            byte_fallback=True,
        )
    )
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    )
    added = []
    for p in pieces:
        if p.type in SPECIAL_TYPES:
            added.append(AddedToken(p.piece, normalized=False, special=True))
        elif p.type == USER_DEFINED:
            added.append(AddedToken(p.piece, normalized=True, special=False))
    tok.add_tokens(added)
    for p in pieces:
        if (p.type in SPECIAL_TYPES or p.type == USER_DEFINED) and tok.token_to_id(
            p.piece
        ) != vocab[p.piece]:
            raise ValueError(f"added token {p.piece!r} did not keep its model id")
    return tok


def convert(model_dir: Path, out_dir: Path) -> None:
    model_file = model_dir / "tokenizer.model"
    tok = build(load_proto(model_file))
    cfg_file = model_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
    # Text never encodes to special ids (`split_special_tokens`), as in
    # SentencePiece. EOS is the turn end `<ctrl100>`; config.json's `<eos>`
    # stays an extra stop.
    cfg.update(
        tokenizer_class="PreTrainedTokenizerFast",
        eos_token="<ctrl100>",
        add_bos_token=False,
        add_eos_token=False,
        split_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_dir / "tokenizer.json"))
    (out_dir / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if model_file.resolve() != (out_dir / "tokenizer.model").resolve():
        shutil.copyfile(model_file, out_dir / "tokenizer.model")
    print(f"wrote {out_dir / 'tokenizer.json'}: vocab {tok.get_vocab_size()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model_dir", type=Path, help="checkpoint dir with tokenizer.model")
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()
    convert(a.model_dir, a.out_dir)


if __name__ == "__main__":
    main()
