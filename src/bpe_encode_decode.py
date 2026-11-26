import regex as re
import heapq
from collections import Counter
from collections import defaultdict
from src.find_chunk_boundaries import find_chunk_boundaries
from multiprocessing import Pool
import pickle
from tqdm import tqdm
from typing import Iterable, Iterator
import numpy as np

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
SIMPLE_PAT = r"\S+"
PATH = "/Users/nathanhittesdorf/Desktop/CS336 Language Modeling/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt"
special_tokens = ["<|endoftext|>"]
special_tokens = sorted(special_tokens, reverse=True)



class Tokenizer:
    def __init__(self, vocab, merges, special_tokens = None, pretoken_pattern = PAT):
        self.vocab = vocab # id -> bytes
        self.inverse_vocab = {v: k for k, v in vocab.items()} # bytes -> id
        self.merges = merges
        self.special_tokens = special_tokens
        # special pattern is for cutting text at every special token, so nothing merges across them (EOF delimeters)
        self.special_pattern = None
        self.pretoken_pattern = pretoken_pattern
        self.pretoken_cache: dict[tuple[bytes, ...], list[int]] = {}

        self.merge_to_index = {}
        for index, merge in enumerate(self.merges):
            self.merge_to_index[merge] = index


        if special_tokens:
            special_tokens = sorted(special_tokens, key = lambda x: len(x), reverse=True)
            special_pattern = "|".join(re.escape(token) for token in special_tokens)
            special_pattern = f"({special_pattern})"
            self.special_pattern = special_pattern

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens = None, pretoken_pattern = PAT):
        with open(vocab_filepath, "rb") as f:
            vocab  = pickle.load(f)

        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens, pretoken_pattern = pretoken_pattern)

    """
    Transforms text into a sequence of token IDs
    """

    def _pretokenize_text(self, text: str):

        pretokens = []
        matches = re.finditer(self.pretoken_pattern, text)
        for match in matches:
            pretoken = tuple(bytes([b]) for b in match.group().encode("utf-8"))
            pretokens.append(pretoken)

        return pretokens

    """
    Takes a pretoken bytes tuple and performs the merge sequence, converts to list of intenger indexes.
    """
    def _merge_pretoken(self, pretoken: tuple[bytes, ...]):
        pretoken = list(pretoken)

        # since we want to apply merges in order of creation
        # we can record the min index of byte pairs, and apply that way
        while True:

            min_merge_pos = None
            min_bp_index = None
            for index in range(len(pretoken) - 1):

                b1, b2 = pretoken[index], pretoken[index + 1]
                bp = b1, b2

                # handle case when bp never shows up in merge list
                if bp not in self.merge_to_index.keys():
                    continue

                bp_merge_pos = self.merge_to_index[bp]

                if min_merge_pos is None or bp_merge_pos < min_merge_pos:
                    min_merge_pos = bp_merge_pos
                    min_bp_index = index

            # pop and insert
            if min_bp_index is not None:
                bp1 = pretoken.pop(min_bp_index)
                bp2 = pretoken.pop(min_bp_index)
                pretoken.insert(min_bp_index, bp1 + bp2)
            else:
                return [self.inverse_vocab[x] for x in pretoken]

    def encode(self, text: str) -> list[int]:

        # Stage 1: Convert to an ordered lsit of byte tuples, handling special tokens as their vocab id

        pretokens: list[tuple[bytes, ...] | int] = [] 

        if self.special_pattern:

            # break into pieces of either text, or special token
            chunks = re.split(self.special_pattern, text)

            for chunk in chunks:
                if chunk in self.special_tokens:
                    pretokens.append(self.inverse_vocab[chunk.encode("utf-8")])

                else:
                    pretokens.extend(self._pretokenize_text(chunk))
        else:
            pretokens.extend(self._pretokenize_text(text))

        # Stage 2: Merge each byte tuple, skipping vocab ints

        # map of (tuple of bytes) -> list of token ids
        pretokens_stage_2 = []

        for pretoken in pretokens:
            if type(pretoken) == int:
                pretokens_stage_2.append(pretoken)
            else:
                if pretoken in self.pretoken_cache:
                    pretokens_stage_2.extend(self.pretoken_cache[pretoken])
                else:
                    merged_tokens: list[int] = self._merge_pretoken(pretoken)
                    self.pretoken_cache[pretoken] = merged_tokens
                    pretokens_stage_2.extend(merged_tokens)

    
        return pretokens_stage_2

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        
        for text in iterable:
            token_ids = self.encode(text)

            yield from token_ids

    def decode(self, ids: list[int]) -> str:

        data = b''.join(self.vocab[token_id] for token_id in ids)

        return data.decode(encoding="utf-8", errors="replace")



input_path = "data/TinyStoriesV2-GPT4-train.txt"
output_path = "data/tinystories_train.bin"



if __name__ == '__main__':

    with open("bpe_model.pkl", "rb") as f:
        vocab, merges = pickle.load(f)

    tokenizer = Tokenizer(vocab, merges, special_tokens = ["<|endoftext|>"])

    tokenized = tokenizer.encode("the cat ate")


    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            f,
            desired_num_chunks=200,
            split_special_token=b"<|endoftext|>",
        )

    with open(input_path, "rb") as f, open(output_path, "wb") as out:
        for start, end in tqdm(zip(boundaries[:-1], boundaries[1:]), total=len(boundaries) - 1, unit = "chunk", desc = "Tokenizing Data"):
            f.seek(start)
            text = f.read(end - start).decode("utf-8")

            token_ids = tokenizer.encode(text)

            np.asarray(token_ids, dtype=np.uint16).tofile(out)





