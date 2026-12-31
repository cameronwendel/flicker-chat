"""Run the standard harness benchmark on separately authored synthetic scenarios.

Example: python3 -m case_studies.independent_eval --model MODEL --profile PROFILE --output PATH
The scenarios are synthetic, and the indexed conversations are isolated from the user's data.
"""
from . import expansive_eval, independent_corpus


def main():
    expansive_eval.generate = independent_corpus.generate
    expansive_eval.main()


if __name__ == '__main__':
    main()
