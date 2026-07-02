# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, GraphFst, convert_space, insert_space
from nemo_text_processing.text_normalization.en.utils import get_abs_path


class AccountNumberFst(GraphFst):
    """
    Finite state transducer for classifying bank-style account numbers that follow a
    recognizable cue phrase, reading the digits in groups of four rather than as one large
    cardinal. Gated on a cue (see data/finance/account_cue.tsv) the same way telephone.py is
    gated on phone-shaped punctuation and money.py is gated on a currency symbol -- without
    this, an unbroken 6-17 digit string would be ambiguous with an ordinary large cardinal
    and this tagger would incorrectly capture every such number in a sentence.
    e.g.
        account number 123456789012 -> tokens { name: "account number one two three four, five six seven eight, nine zero one two" }

    Reuses the same digit-inversion primitive as taggers/telephone.py.

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="account_number", kind="classify", deterministic=deterministic)

        zero = pynini.cross("0", "zero")
        digit = pynini.invert(pynini.string_file(get_abs_path("data/number/digit.tsv"))).optimize() | zero

        group_of_four = digit + pynini.closure(insert_space + digit, 3, 3)
        last_group = digit + pynini.closure(insert_space + digit, 0, 3)  # 1-4 digits, no trailing comma
        number_part = pynini.closure(group_of_four + pynutil.insert(", "), 0) + last_group
        number_part = pynini.compose(NEMO_DIGIT ** (6, 17), number_part)

        cue = pynini.string_file(get_abs_path("data/finance/account_cue.tsv"))

        graph = cue + pynini.accep(" ") + number_part
        self.graph = graph.optimize()
        self.fst = (pynutil.insert('name: "') + convert_space(self.graph) + pynutil.insert('"')).optimize()
