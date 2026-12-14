import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / 'src' / 'rag' / 'tools.py'

spec = importlib.util.spec_from_file_location('rag_tools', MODULE_PATH)
rag_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag_tools)


class FakeVectorStore:
    """Mimics the part of LangChain's Chroma used by get_list_of_available_docs."""

    def __init__(self, metadatas):
        self.metadatas = metadatas
        self.include = None

    def get(self, include=None):
        self.include = include
        return {'ids': [str(i) for i in range(len(self.metadatas))], 'metadatas': self.metadatas}


class RagToolsDateFormattingTest(unittest.TestCase):
    def test_get_list_of_available_docs_formats_numeric_dates(self):
        store = FakeVectorStore([{
            'source': 'uploads/test.pdf',
            'title': 'Testdokument',
            'valid_from': 20220101,
            'valid_to': 20221231,
        }])

        result = rag_tools.get_list_of_available_docs(store)

        self.assertIn('gültig von 01.01.2022 bis 31.12.2022', result)
        self.assertEqual(store.include, ['metadatas'])

    def test_one_line_per_source_sorted_without_index(self):
        store = FakeVectorStore([
            {'source': 'b.pdf', 'title': 'Beta', 'valid_from': 20200101, 'valid_to': 20201231},
            {'source': 'a.pdf', 'title': 'alpha', 'valid_from': 20210101, 'valid_to': 20211231},
            {'source': 'b.pdf', 'title': 'Beta', 'valid_from': 20200101, 'valid_to': 20201231},
            {'source': 'document_index', 'title': 'Index der verfügbaren Dokumente'},
            None,
        ])

        lines = rag_tools.get_list_of_available_docs(store).splitlines()

        self.assertEqual(lines, [
            'Zur Verfügung stehende Dokumente:',
            '- alpha (gültig von 01.01.2021 bis 31.12.2021)',
            '- Beta (gültig von 01.01.2020 bis 31.12.2020)',
        ])

    def test_empty_store(self):
        result = rag_tools.get_list_of_available_docs(FakeVectorStore([]))
        self.assertEqual(result, 'Zur Verfügung stehende Dokumente:\n')


if __name__ == '__main__':
    unittest.main()
