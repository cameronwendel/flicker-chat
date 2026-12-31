"""The optional diagnostic counts token IDs, not keys in a BatchEncoding."""
import unittest
from unittest.mock import Mock

from case_studies.granite_tokenizer_check import count_chat_tokens


class TokenizerCheckTests(unittest.TestCase):
    def test_counts_mapping_and_list_token_ids(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = {'input_ids': [10, 11, 12], 'attention_mask': [1, 1, 1]}
        self.assertEqual(3, count_chat_tokens(tokenizer, [{'role': 'user', 'content': 'hello'}]))
        tokenizer.apply_chat_template.return_value = [1, 2, 3, 4]
        self.assertEqual(4, count_chat_tokens(tokenizer, []))


if __name__ == '__main__':
    unittest.main()
